"""nanochat's `run_chat_eval` at the manifest's commit on each chat task, with
`lib/nanochat.py`'s model and a tokenizer trained on the case's corpus, over
generated rows in the hub's parquet layout: the reference's `evaluate` is
wrapped to record each problem's answer (the chosen letter, or the
completion) and outcome. tyr evaluates the same rows in the reference's
order. Compared: answers, outcomes and accuracies."""

import json
import os
import random
from pathlib import Path

from lib import nanochat, probe
from lib.compare import FloatsClose, ListsEqual
from lib.test import Test
from tests.nanochat_base_run import bits
from tests.nanochat_tasks import write_hub

TEST = Test(
    name="nanochat_chat_eval",
    weights=None,
    reference_weights="nanochat-92d63d4",
    probe="NanoChatChatEval",
    devices=("cpu", "cuda"),
    gpu_dtype="float32",
    cases=["nanochat_chat_eval/small"],
    env="nanochat",
)

TASKS = {"ARC-Easy": ("allenai/ai2_arc", "ARC-Easy", "test"), "ARC-Challenge": ("allenai/ai2_arc", "ARC-Challenge", "test"),
         "MMLU": ("cais/mmlu", "all", "test"), "GSM8K": ("openai/gsm8k", "main", "test"),
         "HumanEval": ("openai/openai_humaneval", "openai_humaneval", "test")}
CHECKS = [ListsEqual(keys=tuple(f"{t}.answers" for t in TASKS) + tuple(f"{t}.passed" for t in TASKS)),
          FloatsClose(atol={"accuracy": 0.0})]


def rows(spec: dict) -> dict:
    rng = random.Random(spec["seed"])
    words = nanochat.WORDS
    n = spec["rows"]

    def text(lo, hi):
        return " ".join(rng.choice(words) for _ in range(rng.randint(lo, hi)))

    def arc(i):
        labels = ["A", "B", "C", "D"] if i % 3 else ["1", "2", "3"]
        return {"id": str(i), "question": text(3, 9), "choices": {"text": [text(1, 3) for _ in labels], "label": labels},
                "answerKey": rng.choice(labels)}

    def mmlu():
        return {"question": text(3, 9), "subject": "x", "choices": [text(1, 3) for _ in range(4)], "answer": rng.randrange(4)}

    def gsm8k():
        a, b = rng.randint(1, 99), rng.randint(1, 99)
        return {"question": text(3, 9), "answer": f"{text(2, 5)} <<{a}+{b}={a + b}>>{a + b}\n#### {a + b}"}

    def humaneval(i):
        return {"task_id": f"HumanEval/{i}", "prompt": f"def f{i}(x):\n    # {text(2, 5)}\n",
                "canonical_solution": "    return x\n", "test": f"def check(candidate):\n    assert candidate(3) == 3\n",
                "entry_point": f"f{i}"}

    return {"ARC-Easy": [arc(i) for i in range(n["arc_easy"])], "ARC-Challenge": [arc(i) for i in range(n["arc_challenge"])],
            "MMLU": [mmlu() for _ in range(n["mmlu"])], "GSM8K": [gsm8k() for _ in range(n["gsm8k"])],
            "HumanEval": [humaneval(i) for i in range(n["humaneval"])]}


def reference(case, weights, device, dtype, out):
    spec = json.loads(case.read_text())
    out.mkdir(parents=True, exist_ok=True)
    os.environ["NANOCHAT_BASE_DIR"] = str(out)
    os.environ["NANOCHAT_DTYPE"] = dtype
    tok = nanochat.train_tokenizer(Path(weights), out, spec["corpus"], spec["config"]["vocab_size"])
    for name, table in rows(spec).items():
        repo, subset, split = TASKS[name]
        write_hub(out, {"repo": repo, "subset": subset, "split": split, "shards": [table]})
    case_file = out / "case.json"
    config = spec["config"] | {"vocab_size": tok.get_vocab_size()}
    case_file.write_text(json.dumps({"config": config, "tokens": [[0]], "targets": [[0]]}))
    model_spec, model, _, _ = nanochat.model(case_file, weights, device, dtype)
    nanochat.save_weights(model_spec, model, out)
    model.eval()
    from nanochat.engine import Engine
    from scripts.chat_eval import run_chat_eval
    from tasks.arc import ARC
    from tasks.gsm8k import GSM8K
    from tasks.humaneval import HumanEval
    from tasks.mmlu import MMLU

    recorded = []
    for cls in (ARC, MMLU, GSM8K, HumanEval):
        def wrap(original):
            def evaluate(self, conversation, answer):
                outcome = original(self, conversation, answer)
                recorded.append((answer, int(bool(outcome))))
                return outcome
            return evaluate
        cls.evaluate = wrap(cls.evaluate)
    tasks = {"ARC-Easy": ARC(subset="ARC-Easy", split="test"), "ARC-Challenge": ARC(subset="ARC-Challenge", split="test"),
             "MMLU": MMLU(subset="all", split="test"), "GSM8K": GSM8K(subset="main", split="test"), "HumanEval": HumanEval()}
    s = spec["settings"]
    result = {"accuracy": []}
    for name, task in tasks.items():
        recorded.clear()
        acc = run_chat_eval(name, model, tok, Engine(model, tok), batch_size=s["batch_size"], num_samples=s["num_samples"],
                            max_new_tokens=s["max_new_tokens"], temperature=s["temperature"], top_k=s["top_k"])
        result[f"{name}.order"] = [int(i) for i in task.ds.permutation]
        result[f"{name}.answers"] = [a for a, _ in recorded]
        result[f"{name}.passed"] = [[p for _, p in recorded]]
        result["accuracy"].append(acc)
    result["accuracy"] = bits(result["accuracy"])
    (out / "result.json").write_text(json.dumps(result))


def tyr(case, weights, device, dtype, out):
    spec = json.loads(case.read_text())
    ref = out.parent / "reference"
    result = json.loads((ref / "result.json").read_text())
    request = {"dtype": dtype, "settings": spec["settings"],
               "tasks": [{"name": n, "repo": r, "subset": s, "split": p, "order": result[f"{n}.order"]}
                         for n, (r, s, p) in TASKS.items()]}
    probe.run(TEST.probe, request, ref, device, out)

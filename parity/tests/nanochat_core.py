"""nanochat's `evaluate_core` at the manifest's commit with `lib/nanochat.py`'s
model, a tokenizer trained on the case's text, and an eval bundle of the
case's generated tasks (multiple choice, schema and language modeling, with
and without few-shot examples). The reference's shuffle of each task and its
few-shot draws are given to tyr. Compared: each example's correctness, each
task's accuracy and centered accuracy, and the CORE metric."""

import json
import os
import random
from pathlib import Path

from lib import nanochat, probe
from lib.compare import FloatsClose, ListsEqual
from lib.test import Test
from tests.nanochat_base_run import bits

TEST = Test(
    name="nanochat_core",
    weights=None,
    reference_weights="nanochat-92d63d4",
    probe="NanoChatCore",
    devices=("cpu", "cuda"),
    gpu_dtype="float32",
    cases=["nanochat_core/small"],
    env="nanochat",
)

# CORE: Python's `sum` of floats compensates its rounding (since 3.12); tyr adds in order.
CHECKS = [ListsEqual(keys=("correct",)), FloatsClose(atol={"accuracy": 0.0, "centered": 0.0, "core": 1e-15})]


def bundle(spec: dict, out: Path) -> list[str]:
    rng = random.Random(spec["seed"])
    words = nanochat.WORDS

    def text(lo, hi):
        return " ".join(rng.choice(words) for _ in range(rng.randint(lo, hi)))

    def item(kind):
        if kind == "multiple_choice":
            choices = [text(1, 4) for _ in range(rng.randint(2, 4))]
            return {"query": text(3, 10), "choices": choices, "gold": rng.randrange(len(choices))}
        if kind == "schema":
            options = [text(2, 6) for _ in range(2)]
            return {"context_options": options, "continuation": text(1, 4), "gold": rng.randrange(2)}
        return {"context": text(3, 10) + rng.choice(["", " ", "  \n"]), "continuation": text(1, 3)}

    root = out / "eval_bundle"
    (root / "eval_data").mkdir(parents=True, exist_ok=True)
    yaml = ["icl_tasks:"]
    csv = ['Eval Task,Task Category,Task Type,#shots,#datapoints,Random baseline,Centered Metric?,Description']
    texts = []
    for t in spec["tasks"]:
        rows = [item(t["type"]) for _ in range(t["items"])]
        texts += [json.dumps(r) for r in rows]
        (root / "eval_data" / f"{t['label']}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        yaml += ["-", f"  label: {t['label']}", f"  dataset_uri: {t['label']}.jsonl", f"  num_fewshot: [{t['fewshot']}]",
                 f"  icl_task_type: {t['type']}"]
        if "delimiter" in t:
            yaml.append(f"  continuation_delimiter: {json.dumps(t['delimiter'])}")
        csv.append(f'{t["label"]},x,y,{t["fewshot"]},{t["items"]},{t["baseline"]},,"a task, with commas ""quoted"""')
    (root / "core.yaml").write_text("\n".join(yaml) + "\n")
    (root / "eval_meta_data.csv").write_text("\n".join(csv) + "\n")
    return texts


def greedy(spec: dict, out: Path, tok, model, device) -> None:
    """Every other item of a zero-shot language modeling task with an empty
    delimiter gets as continuation the model's two greedy tokens after its
    context, where the prompt with them encodes to the context's tokens and
    those two, so that some are predicted."""
    import torch

    for t in spec["tasks"]:
        if t["type"] != "language_modeling" or t["fewshot"] != 0 or t.get("delimiter") != "":
            continue
        path = out / "eval_bundle" / "eval_data" / f"{t['label']}.jsonl"
        rows = [json.loads(l) for l in path.read_text().splitlines()]
        for row in rows[::2]:
            ids = tok.encode(row["context"].strip(), prepend=tok.get_bos_token_id())
            with torch.no_grad():
                for _ in range(2):
                    ids.append(int(model(torch.tensor([ids], device=device))[0, -1].argmax()))
            text = tok.decode(ids[-2:])
            if tok.encode(row["context"].strip() + text, prepend=tok.get_bos_token_id()) == ids:
                row["continuation"] = text
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def reference(case, weights, device, dtype, out):
    spec = json.loads(case.read_text())
    out.mkdir(parents=True, exist_ok=True)
    os.environ["NANOCHAT_BASE_DIR"] = str(out)
    os.environ["NANOCHAT_DTYPE"] = dtype
    texts = bundle(spec, out)
    tok = nanochat.train_tokenizer(Path(weights), out, texts, spec["vocab_size"])
    config = spec["config"] | {"vocab_size": tok.get_vocab_size()}
    case_file = out / "case.json"
    case_file.write_text(json.dumps({"config": config, "tokens": [[0]], "targets": [[0]]}))
    model_spec, model, _, _ = nanochat.model(case_file, weights, device, dtype)
    nanochat.save_weights(model_spec, model, out)
    model.eval()
    greedy(spec, out, tok, model, device)
    import nanochat.core_eval as core_eval
    from scripts.base_eval import evaluate_core

    correct = []
    original = core_eval.evaluate_example
    core_eval.evaluate_example = lambda idx, *a: (correct.append(bool(original(idx, *a))) or correct[-1])
    results = evaluate_core(model, tok, device)
    orders, fewshot = {}, {}
    for t in spec["tasks"]:
        order = list(range(t["items"]))
        random.Random(1337).shuffle(order)
        orders[t["label"]] = order
        shots = []
        for idx in range(t["items"]):
            if t["fewshot"] > 0:
                rng = random.Random(1234 + idx)
                shots.append(rng.sample([i for i in range(t["items"]) if i != idx], t["fewshot"]))
            else:
                shots.append([])
        fewshot[t["label"]] = shots
    labels = [t["label"] for t in spec["tasks"]]
    (out / "result.json").write_text(json.dumps({
        "correct": [[int(c) for c in correct]], "order": orders, "fewshot": fewshot,
        "accuracy": bits([results["results"][l] for l in labels]),
        "centered": bits([results["centered_results"][l] for l in labels]), "core": bits([results["core_metric"]])}))


def tyr(case, weights, device, dtype, out):
    ref = out.parent / "reference"
    result = json.loads((ref / "result.json").read_text())
    probe.run(TEST.probe, {"dtype": dtype, "order": result["order"], "fewshot": result["fewshot"]}, ref, device, out)

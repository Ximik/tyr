"""nanochat's `scripts/chat_sft.py` at the manifest's commit, from a base
model that `base_train.py` trains for a few steps on generated shards, on
generated SmolTalk, MMLU and GSM8K rows in the hub's parquet layout. tyr's
`ChatSFT` starts from the same base model and takes the reference's order of
the training and validation mixtures. Compared: each step's smoothed loss and
each validation bits per byte as upstream prints them, and the saved model."""

import json
import os
import random
import shutil
import sys
from pathlib import Path

from lib import nanochat, probe
from lib.compare import FloatsClose, TensorGroupsClose
from lib.test import Test
from tests.nanochat_base_run import PARAM_ATOL, base_train, bits
from tests.nanochat_tasks import write_hub

TEST = Test(
    name="nanochat_sft",
    weights=None,
    reference_weights="nanochat-92d63d4",
    probe="NanoChatSFT",
    devices=("cpu",),
    gpu_dtype="float32",
    cases=["nanochat_sft/small"],
    env="nanochat",
)

# Parameters: upstream compiles the model; see `nanochat_base_run` for the
# differences that makes. `transformer.wte`: on Modal's CPU one element of one
# row (token "or") differs by 0.08 after moving 0.33, the others by at most
# 8e-3.
# Upstream prints the loss with six decimals and the bits per byte with four.
CHECKS = [FloatsClose(atol={"loss": 2e-6, "bpb": 6e-5}), TensorGroupsClose(atol={f"param.{p}": a for p, a in (PARAM_ATOL | {"transformer.wte": 0.1}).items()})]

SFT = "import sys, types, runpy; sys.modules['wandb'] = types.ModuleType('wandb'); " \
      "sys.argv = ['chat_sft.py'] + sys.argv[1:]; runpy.run_path('scripts/chat_sft.py', run_name='__main__')"

SOURCES = [("HuggingFaceTB/smol-smoltalk", "default", "train"), ("cais/mmlu", "all", "auxiliary_train"),
           ("openai/gsm8k", "main", "train"), ("HuggingFaceTB/smol-smoltalk", "default", "test"),
           ("cais/mmlu", "all", "test"), ("openai/gsm8k", "main", "test")]


def rows(spec: dict) -> dict:
    rng = random.Random(spec["seed"])
    words = nanochat.WORDS

    def text(lo, hi):
        return " ".join(rng.choice(words) for _ in range(rng.randint(lo, hi)))

    def smol():
        messages = [{"role": "system", "content": text(2, 6)}] if rng.random() < 0.3 else []
        for _ in range(rng.randint(1, 2)):
            messages += [{"role": "user", "content": text(2, 10)}, {"role": "assistant", "content": text(2, 14)}]
        return {"messages": messages}

    def mmlu():
        return {"question": text(2, 8), "subject": "x", "choices": [text(1, 3) for _ in range(4)], "answer": rng.randrange(4)}

    def gsm8k():
        a, b = rng.randint(1, 99), rng.randint(1, 99)
        return {"question": text(3, 10), "answer": f"{text(2, 6)} <<{a}+{b}={a + b}>>{a + b} {text(1, 4)}\n#### {a + b}"}

    n = spec["rows"]
    return {SOURCES[0]: [smol() for _ in range(n["smoltalk_train"])], SOURCES[1]: [mmlu() for _ in range(n["mmlu_aux"])],
            SOURCES[2]: [gsm8k() for _ in range(n["gsm8k_train"])], SOURCES[3]: [smol() for _ in range(n["smoltalk_test"])],
            SOURCES[4]: [mmlu() for _ in range(n["mmlu_test"])], SOURCES[5]: [gsm8k() for _ in range(n["gsm8k_test"])]}


ORDERS = """
import json, sys
sys.argv = ['chat_sft.py'] + sys.argv[1:]
from tasks.common import TaskMixture
from tasks.gsm8k import GSM8K
from tasks.mmlu import MMLU
from tasks.smoltalk import SmolTalk
mmlu_epochs, gsm8k_epochs = int(sys.argv[1]), int(sys.argv[2])
sources = [SmolTalk(split="train"), MMLU(subset="all", split="auxiliary_train"), GSM8K(subset="main", split="train"),
           SmolTalk(split="test"), MMLU(subset="all", split="test", stop=5200), GSM8K(subset="main", split="test", stop=420)]
def order(tasks, ids):
    mix = TaskMixture(tasks)
    return [[ids[t], int(tasks[t].ds.permutation[tasks[t].start + i * tasks[t].step])] for t, i in mix.index_map]
train = [sources[0]] + [sources[1]] * mmlu_epochs + [sources[2]] * gsm8k_epochs
print(json.dumps({"train": order(train, [0] + [1] * mmlu_epochs + [2] * gsm8k_epochs),
                  "val": order(sources[3:], [3, 4, 5])}))
"""


def option(args: list[str], name: str) -> str:
    return args[args.index(name) + 1]


def reference(case, weights, device, dtype, out):
    import re

    import torch
    from safetensors.torch import save_file

    spec = json.loads(case.read_text())
    source = Path(weights)
    out.mkdir(parents=True, exist_ok=True)
    data = nanochat.documents(spec["files"], spec["row_groups_per_file"], spec["docs_per_row_group"], spec["seed"])
    nanochat.write_shards(out, data)
    tables = rows(spec)
    texts = [d for g in data for docs in g for d in docs] + [json.dumps(r) for t in tables.values() for r in t[:50]]
    nanochat.train_tokenizer(source, out, texts, spec["vocab_size"])
    for (repo, subset, split), table in tables.items():
        write_hub(out, {"repo": repo, "subset": subset, "split": split, "shards": [table]})
    base_train(source, out, spec["base_args"])
    ckpt = out / "base_checkpoints" / "d2"
    initial = out / "initial"
    initial.mkdir(exist_ok=True)
    model = torch.load(ckpt / "model_000003.pt", map_location="cpu")
    save_file({k: v.contiguous() for k, v in model.items()}, str(initial / "model_000003.safetensors"))
    shutil.copy(ckpt / "meta_000003.json", initial / "meta_000003.json")

    args = spec["args"]
    orders = base_train(source, out, [option(args, "--mmlu-epochs"), option(args, "--gsm8k-epochs")], ORDERS)
    (out / "orders.json").write_text(orders.strip().splitlines()[-1])
    log = base_train(source, out, args, SFT)
    losses = [float(m) for m in re.findall(r"^step \d+ \(.*?\) \| loss: ([0-9.]+)", log, re.M)]
    bpbs = [float(m) for m in re.findall(r"^Step \d+ \| Validation bpb: ([0-9.]+)", log, re.M)]
    (out / "result.json").write_text(json.dumps({"loss": bits(losses), "bpb": bits(bpbs)}))
    sft = out / "chatsft_checkpoints" / "d2"
    last = max(int(p.stem.split("_")[1]) for p in sft.glob("model_*.pt"))
    final = torch.load(sft / f"model_{last:06d}.pt", map_location="cpu")
    save_file({f"param.{k}": v.float().contiguous() for k, v in final.items()}, str(out / "tensors.safetensors"))


def tyr(case, weights, device, dtype, out):
    spec = json.loads(case.read_text())
    ref = out.parent / "reference"
    out.mkdir(parents=True, exist_ok=True)
    shutil.copytree(ref / "tokenizer", out / "tokenizer")
    shutil.copytree(ref / "task_data", out / "task_data")
    ckpt = out / "base_checkpoints" / "d2"
    ckpt.mkdir(parents=True)
    shutil.copy(ref / "initial" / "model_000003.safetensors", ckpt)
    meta = json.loads((ref / "initial" / "meta_000003.json").read_text())
    loop = meta["loop_state"]
    loop["min_val_bpb"] = None if loop["min_val_bpb"] == float("inf") else loop["min_val_bpb"]
    (ckpt / "meta_000003.json").write_text(json.dumps(meta))
    orders = json.loads((ref / "orders.json").read_text())
    os.environ["NANOCHAT_BASE_DIR"] = str(out)
    request = {"args": spec["args"], "tasks": [{"repo": r, "subset": s, "split": p} for r, s, p in SOURCES],
               "train": orders["train"], "val": orders["val"]}
    probe.run(TEST.probe, request, Path(""), device, out)

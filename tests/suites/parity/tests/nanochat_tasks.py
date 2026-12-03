"""nanochat's tasks at the manifest's commit over the case's rows, written as
the hub's parquet export with a manifest so that `load_hub_dataset` reads
them without downloading: each task's rows in its shuffled order, their
`render_conversation` ids and mask, `render_for_completion` ids, and
`evaluate` of the case's replies (each choice letter for multiple choice).
tyr reads the same files with its order taken from the reference."""

import json
import os
from pathlib import Path

from lib import nanochat, probe
from lib.compare import ListsEqual
from lib.test import Test

TEST = Test(
    name="nanochat_tasks",
    weights=None,
    reference_weights="nanochat-92d63d4",
    probe="NanoChatTasks",
    devices=("cpu",),
    gpu_dtype="float32",
    cases=["nanochat_tasks/small"],
    env="nanochat",
)

TASKS = ("smoltalk", "arc", "mmlu", "gsm8k", "humaneval")
CHECKS = [ListsEqual(keys=tuple(f"{t}.{f}" for t in TASKS for f in ("ids", "mask", "completion"))
                     + tuple(f"{t}.scores" for t in TASKS[1:]))]


def write_hub(base: Path, task: dict) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    out = base / "task_data" / task["repo"].replace("/", "--") / task["subset"] / task["split"]
    out.mkdir(parents=True, exist_ok=True)
    names = []
    for i, rows in enumerate(task["shards"]):
        names.append(f"{i:05d}.parquet")
        pq.write_table(pa.Table.from_pylist(rows), out / names[-1])
    (out / "manifest.json").write_text(json.dumps(names))


def reference(case, weights, device, dtype, out):
    spec = json.loads(case.read_text())
    out.mkdir(parents=True, exist_ok=True)
    os.environ["NANOCHAT_BASE_DIR"] = str(out)
    tok = nanochat.train_tokenizer(Path(weights), out, spec["corpus"], spec["vocab_size"])
    for task in spec["tasks"].values():
        write_hub(out, task)
    from tasks.arc import ARC
    from tasks.gsm8k import GSM8K
    from tasks.humaneval import HumanEval
    from tasks.mmlu import MMLU
    from tasks.smoltalk import SmolTalk

    tasks = {"smoltalk": SmolTalk(split="train"), "arc": ARC(subset="ARC-Easy", split="train"),
             "mmlu": MMLU(subset="all", split="auxiliary_train"), "gsm8k": GSM8K(subset="main", split="train"),
             "humaneval": HumanEval()}
    result = {}
    for name, task in tasks.items():
        rows = [task[i] for i in range(len(task))]
        rendered = [tok.render_conversation(c) for c in rows]
        result[f"{name}.order"] = [int(task.ds.permutation[i]) for i in range(len(task))]
        result[f"{name}.ids"] = [ids for ids, _ in rendered]
        result[f"{name}.mask"] = [mask for _, mask in rendered]
        result[f"{name}.completion"] = [tok.render_for_completion(c) for c in rows]
        if name != "smoltalk":
            result[f"{name}.scores"] = [
                [int(bool(task.evaluate(c, r))) for r in (c["letters"] if "letters" in c else spec["replies"][name])]
                for c in rows]
    (out / "result.json").write_text(json.dumps(result))


def tyr(case, weights, device, dtype, out):
    spec = json.loads(case.read_text())
    ref = out.parent / "reference"
    result = json.loads((ref / "result.json").read_text())
    request = {"tasks": {name: {"repo": t["repo"], "subset": t["subset"], "split": t["split"],
                                "order": result[f"{name}.order"]}
                         for name, t in spec["tasks"].items()},
               "replies": spec["replies"]}
    probe.run(TEST.probe, request, ref, device, out)

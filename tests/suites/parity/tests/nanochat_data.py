"""nanochat's pretraining loader at the manifest's commit
(`tokenizing_distributed_data_loader_with_state_bos_bestfit`): the reference
writes parquet shards of generated documents under `base_data_climbmix`,
trains a small tokenizer on them, and reads `batches` batches on rank `rank`
of `world`, then `resume_batches` more resuming after the position of batch
`resume_at`. Compared: inputs, targets and positions."""

import json
import os
from pathlib import Path

from lib import nanochat, probe
from lib.compare import ListsEqual
from lib.test import Test

TEST = Test(
    name="nanochat_data",
    weights=None,
    reference_weights="nanochat-92d63d4",
    probe="NanoChatData",
    devices=("cpu",),
    gpu_dtype="float32",
    cases=["nanochat_data/single", "nanochat_data/rank1of2", "nanochat_data/val"],
    env="nanochat",
)

CHECKS = [ListsEqual(keys=("inputs", "targets", "positions", "resumed_inputs", "resumed_positions"))]


def run(spec, tok, resume, count):
    from nanochat.dataloader import tokenizing_distributed_data_loader_with_state_bos_bestfit
    rank, world = spec["rank"], spec["world"]
    os.environ |= {"RANK": str(rank), "LOCAL_RANK": str(rank), "WORLD_SIZE": str(world)}
    loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(
        tok, spec["B"], spec["T"], spec["split"], device="cpu", resume_state_dict=resume)
    out = []
    for _ in range(count):
        x, y, state = next(loader)
        out.append((x.tolist(), y.tolist(), [state["pq_idx"], state["rg_idx"], state["epoch"]]))
    return out


def reference(case, weights, device, dtype, out):
    spec = json.loads(case.read_text())
    out.mkdir(parents=True, exist_ok=True)
    os.environ["NANOCHAT_BASE_DIR"] = str(out)
    data = nanochat.documents(spec["files"], spec["row_groups_per_file"], spec["docs_per_row_group"], spec["seed"])
    nanochat.write_shards(out, data)
    tok = nanochat.train_tokenizer(Path(weights), out, [d for g in data for docs in g for d in docs], spec["vocab_size"])

    first = run(spec, tok, None, spec["batches"])
    p = first[spec["resume_at"]][2]
    resumed = run(spec, tok, {"pq_idx": p[0], "rg_idx": p[1], "epoch": p[2]}, spec["resume_batches"])
    result = {
        "inputs": [x for x, _, _ in first], "targets": [y for _, y, _ in first],
        "positions": [s for _, _, s in first],
        "resumed_inputs": [x for x, _, _ in resumed], "resumed_positions": [s for _, _, s in resumed],
    }
    (out / "result.json").write_text(json.dumps(result))


def tyr(case, weights, device, dtype, out):
    probe.run(TEST.probe, json.loads(case.read_text()), out.parent / "reference", device, out)

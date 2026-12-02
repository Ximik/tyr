"""nanochat's pretraining loader at the manifest's commit
(`tokenizing_distributed_data_loader_with_state_bos_bestfit`): the reference
writes parquet shards of generated documents under `base_data_climbmix`,
trains a small tokenizer on them, and reads `batches` batches on rank `rank`
of `world`, then `resume_batches` more resuming after the position of batch
`resume_at`. Compared: inputs, targets and positions."""

import base64
import json
import os
import random
import sys
from pathlib import Path

from lib import probe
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

WORDS = ["the", "data", "loader", "packs", "documents", "into", "rows", "of", "tokens", "Hello", "world",
         "42", "2026", "naïve", "café", "日本", "🌍", "!", "?", "\n", "   "]


def documents(spec: dict, rng: random.Random) -> list[list[str]]:
    """Per file and row group, the documents."""
    def doc():
        n = rng.choice([rng.randint(1, 6), rng.randint(5, 40), rng.randint(30, 120)])
        return " ".join(rng.choice(WORDS) for _ in range(n))
    return [[[doc() for _ in range(spec["docs_per_row_group"])] for _ in range(spec["row_groups_per_file"])]
            for _ in range(spec["files"])]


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
    import pyarrow as pa
    import pyarrow.parquet as pq

    spec = json.loads(case.read_text())
    out.mkdir(parents=True, exist_ok=True)
    os.environ["NANOCHAT_BASE_DIR"] = str(out)
    sys.path.insert(0, str(weights))
    from nanochat.tokenizer import RustBPETokenizer

    data = documents(spec, random.Random(spec["seed"]))
    data_dir = out / "base_data_climbmix"
    data_dir.mkdir()
    for f, groups in enumerate(data):
        writer = pq.ParquetWriter(str(data_dir / f"shard_{f:05d}.parquet"), pa.schema([("text", pa.string())]))
        for docs in groups:
            writer.write_table(pa.table({"text": docs}))
        writer.close()
    all_docs = [d for groups in data for docs in groups for d in docs]
    tok = RustBPETokenizer.train_from_iterator(iter(all_docs), spec["vocab_size"])
    ranks = sorted(tok.enc._mergeable_ranks.items(), key=lambda kv: kv[1])
    (out / "tokenizer.tiktoken").write_text("".join(f"{base64.b64encode(b).decode()} {r}\n" for b, r in ranks))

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

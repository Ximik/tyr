"""The reference GPT of karpathy/nanochat for the nanochat tests: the upstream
source tree is the test's reference weights directory. Upstream's
`init_weights` zeroes the output projections and `smear_lambda`, which would
leave attention, the MLPs and the smear out of the logits, so every parameter
gets Gaussian noise added after it."""

import base64
import json
import os
import random
import sys
from pathlib import Path

SEED = 0
NOISE = 0.05


def model(case: Path, source: Path, device: str, dtype: str):
    """The case's `config` and `tokens`/`targets` as tensors, and the model."""
    os.environ["NANOCHAT_DTYPE"] = dtype
    sys.path.insert(0, str(source))
    import torch
    from nanochat.gpt import GPT, GPTConfig

    spec = json.loads(case.read_text())
    with torch.device("meta"):
        gpt = GPT(GPTConfig(**spec["config"]))
    gpt.to_empty(device=device)
    torch.manual_seed(SEED)
    gpt.init_weights()
    with torch.no_grad():
        for p in gpt.parameters():
            p.add_(torch.randn_like(p) * NOISE)
    tokens = torch.tensor(spec["tokens"], device=device)
    targets = torch.tensor(spec["targets"], device=device)
    return spec, gpt, tokens, targets


def save_weights(spec: dict, gpt, out: Path) -> None:
    """`model.safetensors` and `config.json`, as the tyr probes read them."""
    from safetensors.torch import save_file

    out.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in gpt.state_dict().items()}, str(out / "model.safetensors"))
    (out / "config.json").write_text(json.dumps(spec["config"]))


WORDS = ["the", "data", "loader", "packs", "documents", "into", "rows", "of", "tokens", "Hello", "world",
         "42", "2026", "naïve", "café", "日本", "🌍", "!", "?", "\n", "   "]


def documents(files: int, row_groups: int, docs: int, seed: int) -> list[list[list[str]]]:
    """Per file and row group, generated documents of a few up to 120 words."""
    rng = random.Random(seed)

    def doc():
        n = rng.choice([rng.randint(1, 6), rng.randint(5, 40), rng.randint(30, 120)])
        return " ".join(rng.choice(WORDS) for _ in range(n))
    return [[[doc() for _ in range(docs)] for _ in range(row_groups)] for _ in range(files)]


def write_shards(base: Path, data: list[list[list[str]]]) -> None:
    """`base/base_data_climbmix/shard_<i>.parquet`, one row group per list."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    data_dir = base / "base_data_climbmix"
    data_dir.mkdir(parents=True)
    for f, groups in enumerate(data):
        writer = pq.ParquetWriter(str(data_dir / f"shard_{f:05d}.parquet"), pa.schema([("text", pa.string())]))
        for docs in groups:
            writer.write_table(pa.table({"text": docs}))
        writer.close()


def train_tokenizer(source: Path, base: Path, texts: list[str], vocab_size: int):
    """Upstream's tokenizer trained on `texts`, saved as `tok_train.py` does in
    `base/tokenizer/`, with `tokenizer.tiktoken` and `token_bytes.safetensors`
    for tyr next to it."""
    import torch
    from safetensors.torch import save_file

    sys.path.insert(0, str(source))
    from nanochat.tokenizer import RustBPETokenizer

    tok = RustBPETokenizer.train_from_iterator(iter(texts), vocab_size)
    out = base / "tokenizer"
    tok.save(str(out))
    special = {tok.encode_special(s) for s in tok.get_special_tokens()}
    counts = [0 if i in special else len(tok.decode_single_token_bytes(i)) for i in range(tok.get_vocab_size())]
    token_bytes = torch.tensor(counts, dtype=torch.int32)
    torch.save(token_bytes, out / "token_bytes.pt")
    save_file({"token_bytes": token_bytes}, str(out / "token_bytes.safetensors"))
    ranks = sorted(tok.enc._mergeable_ranks.items(), key=lambda kv: kv[1])
    (out / "tokenizer.tiktoken").write_text("".join(f"{base64.b64encode(b).decode()} {r}\n" for b, r in ranks))
    return tok

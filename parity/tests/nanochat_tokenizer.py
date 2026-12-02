"""nanochat's tokenizer (`nanochat/tokenizer.py`) at the manifest's commit:
rustbpe training on the case's corpus (the listed files of the upstream source
tree plus `extra_texts`), and tiktoken encoding and decoding, and the byte count of each token, with the
reference's trained tokenizer, which tyr loads from its `.tiktoken` file. The
reference passes the corpus on in `corpus.json`."""

import base64
import json
import sys
from pathlib import Path

from lib import probe
from lib.compare import IntsEqual, ListsEqual
from lib.test import Test

TEST = Test(
    name="nanochat_tokenizer",
    weights=None,
    reference_weights="nanochat-92d63d4",
    probe="NanoChatTokenizer",
    devices=("cpu",),
    gpu_dtype="float32",
    cases=["nanochat_tokenizer/small"],
    env="nanochat",
)

CHECKS = [ListsEqual(keys=("ranks", "encoded", "decoded")),
          IntsEqual(keys=("special_ids", "vocab_size", "token_bytes"))]


def corpus(case: Path, source: Path) -> list[str]:
    spec = json.loads(case.read_text())
    return [(source / f).read_text() for f in spec["corpus_files"]] + spec["extra_texts"]


def token_bytes(tok) -> list[int]:
    """The byte count of each id as `scripts/tok_train.py` computes it."""
    special = {tok.encode_special(s) for s in tok.get_special_tokens()}
    return [0 if i in special else len(tok.decode_single_token_bytes(i)) for i in range(tok.get_vocab_size())]


def reference(case, weights, device, dtype, out):
    sys.path.insert(0, str(weights))
    from nanochat.tokenizer import RustBPETokenizer, SPECIAL_TOKENS

    spec = json.loads(case.read_text())
    texts = corpus(case, Path(weights))
    tok = RustBPETokenizer.train_from_iterator(iter(texts), spec["vocab_size"])
    ranks = sorted(tok.enc._mergeable_ranks.items(), key=lambda kv: kv[1])
    lines = [f"{base64.b64encode(b).decode()} {r}" for b, r in ranks]
    out.mkdir(parents=True, exist_ok=True)
    (out / "corpus.json").write_text(json.dumps(texts))
    (out / "tokenizer.tiktoken").write_text("".join(line + "\n" for line in lines))
    result = {
        "ranks": lines,
        "encoded": [tok.encode(t) for t in spec["encode"]],
        "decoded": [tok.decode(ids) for ids in spec["decode"]] + [tok.decode([tok.encode_special(s)]) for s in SPECIAL_TOKENS],
        "special_ids": [tok.encode_special(s) for s in SPECIAL_TOKENS],
        "vocab_size": [tok.get_vocab_size()],
        "token_bytes": token_bytes(tok),
    }
    (out / "result.json").write_text(json.dumps(result, ensure_ascii=False))


def tyr(case, weights, device, dtype, out):
    spec = json.loads(case.read_text())
    texts = json.loads((out.parent / "reference" / "corpus.json").read_text())
    request = {"texts": texts, "vocab_size": spec["vocab_size"],
               "encode": spec["encode"], "decode": spec["decode"]}
    probe.run(TEST.probe, request, out.parent / "reference", device, out)

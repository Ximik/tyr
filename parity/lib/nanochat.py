"""The reference GPT of karpathy/nanochat for the nanochat tests: the upstream
source tree is the test's reference weights directory. Upstream's
`init_weights` zeroes the output projections and `smear_lambda`, which would
leave attention, the MLPs and the smear out of the logits, so every parameter
gets Gaussian noise added after it."""

import json
import os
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

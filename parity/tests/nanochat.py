"""The GPT of karpathy/nanochat at the manifest's commit, from the case's
`model_config`. Upstream's `init_weights` zeroes the output projections and
`smear_lambda`, which would leave attention, the MLPs and the smear out of the
logits, so every parameter gets Gaussian noise added after it; the reference
saves the weights for tyr."""

import json
import os
import sys

from lib import probe
from lib.compare import TensorsClose
from lib.test import Test

TEST = Test(
    name="nanochat",
    weights=None,
    reference_weights="nanochat-92d63d4",
    probe="NanoChat",
    devices=("cpu", "cuda"),
    gpu_dtype="bfloat16",
    cases=["nanochat/short", "nanochat/window"],
)

SEED = 0
NOISE = 0.05

CHECKS = [TensorsClose(atol={"logits": 5e-2, "loss": 1e-2}, cpu_atol={"logits": 1e-4, "loss": 1e-5})]


def reference(case, weights, device, dtype, out):
    os.environ["NANOCHAT_DTYPE"] = dtype
    sys.path.insert(0, str(weights))
    import torch
    from safetensors.torch import save_file
    from nanochat.gpt import GPT, GPTConfig

    spec = json.loads(case.read_text())
    with torch.device("meta"):
        model = GPT(GPTConfig(**spec["config"]))
    model.to_empty(device=device)
    torch.manual_seed(SEED)
    model.init_weights()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * NOISE)

    tokens = torch.tensor(spec["tokens"], device=device)
    targets = torch.tensor(spec["targets"], device=device)
    with torch.no_grad():
        logits = model(tokens)
        loss = model(tokens, targets)

    out.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(out / "model.safetensors"))
    (out / "config.json").write_text(json.dumps(spec["config"]))
    (out / "result.json").write_text("{}")
    save_file({"logits": logits.float().cpu().contiguous(), "loss": loss.float().cpu().reshape(())},
              str(out / "tensors.safetensors"))


def tyr(case, weights, device, dtype, out):
    spec = json.loads(case.read_text())
    request = {"dtype": dtype, "tokens": spec["tokens"], "targets": spec["targets"]}
    probe.run(TEST.probe, request, out.parent / "reference", device, out)

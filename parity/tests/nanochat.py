"""Logits and loss of the GPT of karpathy/nanochat at the manifest's commit
(`lib/nanochat.py`)."""

import json

from lib import nanochat, probe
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

CHECKS = [TensorsClose(atol={"logits": 5e-2, "loss": 1e-2}, cpu_atol={"logits": 1e-4, "loss": 1e-5})]


def reference(case, weights, device, dtype, out):
    import torch
    from safetensors.torch import save_file

    spec, model, tokens, targets = nanochat.model(case, weights, device, dtype)
    with torch.no_grad():
        logits = model(tokens)
        loss = model(tokens, targets)
    nanochat.save_weights(spec, model, out)
    (out / "result.json").write_text("{}")
    save_file({"logits": logits.float().cpu().contiguous(), "loss": loss.float().cpu().reshape(())},
              str(out / "tensors.safetensors"))


def tyr(case, weights, device, dtype, out):
    spec = json.loads(case.read_text())
    request = {"dtype": dtype, "tokens": spec["tokens"], "targets": spec["targets"]}
    probe.run(TEST.probe, request, out.parent / "reference", device, out)

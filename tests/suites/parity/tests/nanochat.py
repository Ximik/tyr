"""Logits, loss and bits per byte (`evaluate_bpb`) of the GPT of
karpathy/nanochat at the manifest's commit (`lib/nanochat.py`). The byte
counts per token are random, with zeros; the reference passes them on in
`token_bytes.safetensors`."""

import json
import struct

from lib import nanochat, probe
from lib.compare import FloatsClose, TensorsClose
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

CHECKS = [TensorsClose(atol={"logits": 5e-2, "loss": 1e-2}, cpu_atol={"logits": 1e-4, "loss": 1e-5}),
          FloatsClose(atol={"bpb": 1e-2}, cpu_atol={"bpb": 1e-6})]


def reference(case, weights, device, dtype, out):
    import torch
    from safetensors.torch import save_file

    spec, model, tokens, targets = nanochat.model(case, weights, device, dtype)
    from nanochat.loss_eval import evaluate_bpb
    generator = torch.Generator().manual_seed(nanochat.SEED)
    token_bytes = torch.randint(0, 6, (spec["config"]["vocab_size"],), generator=generator, dtype=torch.int32)
    with torch.no_grad():
        logits = model(tokens)
        loss = model(tokens, targets)
    bpb = evaluate_bpb(model, [(tokens, targets)], 1, token_bytes.to(device))
    nanochat.save_weights(spec, model, out)
    save_file({"token_bytes": token_bytes}, str(out / "token_bytes.safetensors"))
    (out / "result.json").write_text(json.dumps({"bpb": [struct.unpack("<Q", struct.pack("<d", bpb))[0]]}))
    save_file({"logits": logits.float().cpu().contiguous(), "loss": loss.float().cpu().reshape(())},
              str(out / "tensors.safetensors"))


def tyr(case, weights, device, dtype, out):
    spec = json.loads(case.read_text())
    request = {"dtype": dtype, "tokens": spec["tokens"], "targets": spec["targets"]}
    probe.run(TEST.probe, request, out.parent / "reference", device, out)

"""Training steps of the GPT of karpathy/nanochat (`lib/nanochat.py`) with its
`MuonAdamW`, on the case's batch. The learning rates and the unscaled Muon
weight decay are `scripts/base_train.py`'s defaults, the learning rates at its
reference batch size. Compared: each step's loss, the gradients of the first
step and the parameters after the last."""

import json

from lib import nanochat, probe
from lib.compare import TensorGroupsClose
from lib.test import Test

TEST = Test(
    name="nanochat_train",
    weights=None,
    reference_weights="nanochat-92d63d4",
    probe="NanoChatTrain",
    devices=("cpu", "cuda"),
    gpu_dtype="float32",
    cases=["nanochat/short", "nanochat/window"],
)

STEPS = 3
SETUP = {"unembedding_lr": 0.008, "embedding_lr": 0.3, "matrix_lr": 0.02, "scalar_lr": 0.5}
MOMENTUM = 0.95
WEIGHT_DECAY = 0.28

# Float32 on both devices: in BFloat16, AdamW's first steps (nearly
# `lr * sign(g)`) flip with the rounding of near-zero gradients. Parameters:
# upstream itself, run with and without `torch.compile`, differs by up to
# 1.7e-3 after these steps on CPU; the orthogonalization of these low-rank
# gradients amplifies rounding.
CHECKS = [TensorGroupsClose(atol={"losses": 1e-4, "grad.": 1e-5, "param.": 1e-2},
                            cpu_atol={"losses": 1e-5, "grad.": 1e-6, "param.": 1e-2})]


def reference(case, weights, device, dtype, out):
    import torch
    from safetensors.torch import save_file

    spec, model, tokens, targets = nanochat.model(case, weights, device, dtype)
    nanochat.save_weights(spec, model, out)
    optimizer = model.setup_optimizer(**SETUP, weight_decay=WEIGHT_DECAY)
    for group in optimizer.param_groups:
        if group["kind"] == "muon":
            group["momentum"] = MOMENTUM
    names = {p: name for name, p in model.named_parameters()}
    losses, grads = [], {}
    for step in range(STEPS):
        loss = model(tokens, targets)
        loss.backward()
        if step == 0:
            grads = {f"grad.{names[p]}": p.grad.float().cpu() for p in model.parameters()}
        losses.append(loss.item())
        optimizer.step()
        model.zero_grad(set_to_none=True)
    params = {f"param.{name}": p.detach().float().cpu() for name, p in model.named_parameters()}
    (out / "result.json").write_text("{}")
    save_file({"losses": torch.tensor(losses)} | grads | params, str(out / "tensors.safetensors"))


def tyr(case, weights, device, dtype, out):
    spec = json.loads(case.read_text())
    request = {"dtype": dtype, "tokens": spec["tokens"], "targets": spec["targets"], "steps": STEPS,
               "setup": SETUP, "momentum": MOMENTUM, "weight_decay": WEIGHT_DECAY}
    probe.run(TEST.probe, request, out.parent / "reference", device, out)

from lib import lm, timing
from lib.compare import LmTokens, ValueCopies
from lib.test import Test

TEST = Test(
    name="gemma4_moe",
    weights="gemma-4-26b-a4b-it",
    probe="Gemma4",
    devices=("cuda",),
    gpu_dtype="bfloat16",
    cases=["gemma4_moe/short", "gemma4_moe/long", "gemma4_moe/batch"],
)

CHECKS = [LmTokens(margin=1.0, logits_atol=6.0), ValueCopies()]


def reference(case, weights, device, dtype, out):
    import torch
    from transformers import AutoModelForCausalLM

    model = timing.part("load", device, lambda: AutoModelForCausalLM.from_pretrained(
        weights, dtype=getattr(torch, dtype), device_map=device).eval())
    lm.reference(model, case, device, out)


def tyr(case, weights, device, dtype, out):
    lm.tyr(TEST.probe, case, weights, device, dtype, out)

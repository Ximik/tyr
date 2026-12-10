from lib import lm, timing
from lib.compare import LmTokens, ValueCopies
from lib.test import Test

TEST = Test(
    name="qwen25omni",
    weights="qwen2.5-omni-3b",
    probe="Qwen25Omni",
    devices=("cpu", "cuda"),
    gpu_dtype="float32",
    cases=["qwen25omni/short", "qwen25omni/long", "qwen25omni/batch"],
)

CHECKS = [LmTokens(margin=1e-3, logits_atol=5e-4), ValueCopies()]


def reference(case, weights, device, dtype, out):
    import torch
    from transformers import Qwen2_5OmniForConditionalGeneration

    with timing.part("load", device):
        model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
            weights, dtype=getattr(torch, dtype), enable_audio_output=False, device_map=device).thinker.eval()
    lm.reference(model, case, device, out)


def tyr(case, weights, device, dtype, out):
    lm.tyr(TEST.probe, case, weights, device, dtype, out)

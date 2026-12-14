"""The protocol for models that emit tokens: the reference decodes greedily and
keeps every step's logits and top-1/top-2 gap; tyr decodes greedily with its
KV cache, then is fed the reference's tokens to give logits at the same steps.

A case file holds `{"prompts": [[token, ...], ...]}`."""

import json
from pathlib import Path

from lib import probe, timing

STEPS = 64


def prompts(case: Path) -> list[list[int]]:
    return json.loads(case.read_text())["prompts"]


def reference(model, case: Path, device: str, out: Path) -> None:
    """Greedy decoding of `model` (a Hugging Face causal LM) over the case's
    prompts, left-padded into one batch, for `STEPS` tokens without stopping."""
    import inspect

    import torch
    from safetensors.torch import save_file

    rows = prompts(case)
    width = max(len(p) for p in rows)
    ids = torch.zeros(len(rows), width, dtype=torch.long)
    mask = torch.zeros(len(rows), width, dtype=torch.long)
    for i, p in enumerate(rows):
        ids[i, width - len(p):] = torch.tensor(p)
        mask[i, width - len(p):] = 1
    ids, mask = ids.to(device), mask.to(device)
    positions = (mask.cumsum(-1) - 1).clamp(min=0)
    prompt_mask = mask

    last_only = {"logits_to_keep": 1} if "logits_to_keep" in inspect.signature(model.forward).parameters else {}

    def decode(mask, positions):
        tokens, logits, margins = [], [], []
        output = model(input_ids=ids, attention_mask=mask, position_ids=positions, use_cache=True, **last_only)
        for step in range(STEPS):
            last = output.logits[:, -1, :].float()
            top2 = last.topk(2, dim=-1).values
            token = last.argmax(dim=-1)
            tokens.append(token)
            logits.append(last)
            margins.append(top2[:, 0] - top2[:, 1])
            if step + 1 == STEPS:
                break
            mask = torch.cat([mask, torch.ones_like(mask[:, :1])], dim=1)
            positions = positions[:, -1:] + 1
            output = model(
                input_ids=token[:, None], attention_mask=mask, position_ids=positions,
                past_key_values=output.past_key_values, use_cache=True,
            )
        return tokens, logits, margins

    with torch.inference_mode():
        tokens, logits, margins = timing.part("generate", device, lambda: decode(mask, positions))

    if timing.SPEED_RUNS:
        fast_generate(model, device, input_ids=ids, attention_mask=prompt_mask)

    def write() -> None:
        out.mkdir(parents=True, exist_ok=True)
        (out / "result.json").write_text(json.dumps({"tokens": torch.stack(tokens, 1).tolist()}))
        save_file(
            {"logits": torch.stack(logits, 1).cpu().contiguous(),
             "margin": torch.stack(margins, 1).cpu().contiguous()},
            str(out / "tensors.safetensors"),
        )

    timing.part("write", device, write)


def fast_generate(model, device: str, **inputs) -> None:
    """`model.generate` on `inputs` for `STEPS` greedy tokens on Hugging Face's
    fast path, `timing.SPEED_RUNS` times as the parts `speed_generate_1` and on,
    after one untimed run. The fast path is a static KV cache, with which
    `generate` compiles the model's forward itself on CUDA and not on CPU."""
    import torch

    kwargs = inputs | {"max_new_tokens": STEPS, "min_new_tokens": STEPS, "do_sample": False,
                       "cache_implementation": "static"}
    with torch.inference_mode():
        for run in range(1, timing.SPEED_RUNS + 1):
            timing.part(f"speed_generate_{run}", device, lambda: model.generate(**kwargs), warm=run == 1)


def tyr(probe_name: str, case: Path, weights: Path, device: str, dtype: str, out: Path) -> None:
    """Run the probe with the case's prompts and the reference's tokens, which
    `run.py` has written to `out.parent / "reference"`."""
    forced = json.loads((out.parent / "reference" / "result.json").read_text())["tokens"]
    request = {"dtype": dtype, "prompts": prompts(case), "max_new_tokens": STEPS, "forced": forced}
    probe.run(probe_name, request, weights, device, out)

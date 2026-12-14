"""The protocol for models that read an image and emit tokens, as in `lib.lm`:
the reference decodes greedily for `lm.STEPS` tokens and keeps each step's
logits and top-1/top-2 gap; tyr decodes greedily from the same inputs, then is
fed the reference's tokens.

A case file holds `{"image": <path under tests/suites/parity/cases>, "prompt"}`, one user
turn of the image followed by the prompt, or `{"video": <directory of PNG or JPEG
frames, in name order>, "fps", "prompt"}`, the frames a video at `fps` that the processor samples
with its per-frame pixel cap. The inputs are the model's own
processor output: `input_ids` and the processor's integer tensors go to
`result.json` under `inputs`, its real-valued tensors (`pixel_values`) to the
tensor file."""

import json
from pathlib import Path

from lib import lm, probe, timing

CASES = Path(__file__).resolve().parents[1] / "cases"


def reference(case: Path, weights: Path, device: str, dtype: str, out: Path, chat: dict | None = None) -> None:
    import torch
    from PIL import Image
    from safetensors.torch import save_file
    from transformers import AutoModelForImageTextToText, AutoProcessor

    spec = json.loads(case.read_text())
    processor, model = timing.part("load", device, lambda: (
        AutoProcessor.from_pretrained(weights),
        AutoModelForImageTextToText.from_pretrained(weights, dtype=getattr(torch, dtype), device_map=device).eval()))
    if "video" in spec:
        import numpy as np
        frames = np.stack([np.asarray(Image.open(path).convert("RGB"))
                           for path in sorted((CASES / spec["video"]).iterdir())
                           if path.suffix in (".png", ".jpg")])
        messages = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": spec["prompt"]}]}]
        text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, **(chat or {}))
        metadata = {"fps": spec["fps"], "total_num_frames": len(frames), "duration": len(frames) / spec["fps"],
                    "height": frames.shape[1], "width": frames.shape[2]}
        inputs = processor(text=[text], videos=[frames], video_metadata=[metadata], return_tensors="pt",
                           do_sample_frames=True, cap_pixels_per_frame=True)
    else:
        image = Image.open(CASES / spec["image"]).convert("RGB")
        messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": spec["prompt"]}]}]
        inputs = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True,
                                               return_tensors="pt", **(chat or {}))
    saved_inputs = {k: v.tolist() for k, v in inputs.items() if not v.is_floating_point()}
    floats = {k: v.float().contiguous() for k, v in inputs.items() if v.is_floating_point()}
    inputs = {k: (v.to(device, getattr(torch, dtype)) if v.is_floating_point() else v.to(device)) for k, v in inputs.items()}

    # The model's own `generate` keeps its multimodal positions; without an EOS
    # it runs the full `lm.STEPS`, and `output_logits` are the unprocessed logits.
    model.generation_config.eos_token_id = None
    with torch.inference_mode():
        generated = timing.part("generate", device, lambda: model.generate(
            **inputs, max_new_tokens=lm.STEPS, do_sample=False, output_logits=True, return_dict_in_generate=True))
    logits = [step.float() for step in generated.logits]
    tokens = generated.sequences[:, inputs["input_ids"].shape[1]:]
    stacked = torch.stack(logits, 1)
    if not torch.equal(stacked.gather(-1, tokens[..., None]).squeeze(-1), stacked.max(-1).values):
        raise RuntimeError("`generate` chose a token that is not the argmax of its unprocessed logits")
    margins = [step.topk(2, dim=-1).values for step in logits]
    margins = [top2[:, 0] - top2[:, 1] for top2 in margins]
    if timing.SPEED_RUNS:
        lm.fast_generate(model, device, **inputs)

    def write() -> None:
        out.mkdir(parents=True, exist_ok=True)
        (out / "result.json").write_text(json.dumps({"tokens": tokens.tolist(), "inputs": saved_inputs}))
        save_file({"logits": stacked.cpu().contiguous(),
                   "margin": torch.stack(margins, 1).cpu().contiguous(), **floats},
                  str(out / "tensors.safetensors"))

    timing.part("write", device, write)


def tyr(probe_name: str, weights: Path, device: str, dtype: str, out: Path) -> None:
    """The probe gets the reference's processor inputs and tokens."""
    reference_out = out.parent / "reference"
    result = json.loads((reference_out / "result.json").read_text())
    request = {"dtype": dtype, "prompts": result["inputs"]["input_ids"], "inputs": result["inputs"],
               "tensors": str(reference_out / "tensors.safetensors"), "max_new_tokens": lm.STEPS,
               "forced": result["tokens"]}
    probe.run(probe_name, request, weights, device, out)

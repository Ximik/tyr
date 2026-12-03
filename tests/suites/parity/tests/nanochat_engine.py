"""nanochat's inference at the manifest's commit: `Engine.generate_batch` at
temperature 0 from a prompt, then the logits of each step with the
reference's tokens fed through `KVCache`, the frequencies of many tokens
sampled by `sample_next_token` from the first step's logits, and `use_calculator` on a list of
expressions. The model is `lib/nanochat.py`'s with the case's config; its
tokenizer is trained on the case's corpus. The prompt and the generated
tokens run past the short attention window."""

import json
import os
from pathlib import Path

from lib import nanochat, probe
from lib.compare import ListsEqual, LmTokens, TensorsClose
from lib.test import Test

TEST = Test(
    name="nanochat_engine",
    weights=None,
    reference_weights="nanochat-92d63d4",
    probe="NanoChatEngine",
    devices=("cpu", "cuda"),
    gpu_dtype="float32",
    cases=["nanochat_engine/small"],
    env="nanochat",
)

# The draws of both sides are independent: with `draws` 50000 each frequency
# differs by a standard deviation of at most 0.0032.
CHECKS = [LmTokens(margin=1e-3, logits_atol=1e-3), ListsEqual(keys=("calculator",)),
          TensorsClose(atol={"frequencies": 0.02})]


def reference(case, weights, device, dtype, out):
    os.environ["NANOCHAT_DTYPE"] = dtype
    import torch
    from safetensors.torch import save_file

    spec = json.loads(case.read_text())
    out.mkdir(parents=True, exist_ok=True)
    tok = nanochat.train_tokenizer(Path(weights), out, spec["corpus"], spec["config"]["vocab_size"])
    case_file = out / "case.json"
    case_file.write_text(json.dumps({"config": spec["config"], "tokens": [[0]], "targets": [[0]]}))
    spec_model, model, _, _ = nanochat.model(case_file, weights, device, dtype)
    nanochat.save_weights(spec_model, model, out)
    from nanochat.common import COMPUTE_DTYPE
    from nanochat.engine import Engine, KVCache, sample_next_token, use_calculator

    prompt = tok.encode(spec["prompt_text"] * spec["prompt_repeat"], prepend=tok.get_bos_token_id())
    results, _ = Engine(model, tok).generate_batch(prompt, num_samples=1, max_tokens=spec["max_tokens"], temperature=0.0)
    generated = results[0][len(prompt):]
    m = model.config
    cache = KVCache(batch_size=1, num_heads=m.n_kv_head, seq_len=len(prompt) + len(generated),
                    head_dim=m.n_embd // m.n_head, num_layers=m.n_layer, device=device, dtype=COMPUTE_DTYPE)
    steps = []
    with torch.no_grad():
        logits = model.forward(torch.tensor([prompt], device=device), kv_cache=cache)
        for t in generated:
            steps.append(logits[0, -1].float())
            logits = model.forward(torch.tensor([[t]], device=device), kv_cache=cache)
    logits = torch.stack(steps)
    sample = spec["sample"]
    rng = torch.Generator(device=device)
    rng.manual_seed(42)
    drawn = sample_next_token(logits[:1].expand(sample["draws"], -1), rng, sample["temperature"], sample["top_k"] or None)
    frequencies = torch.bincount(drawn.view(-1), minlength=logits.size(-1)).double() / sample["draws"]
    top2 = logits.topk(2, dim=-1).values
    (out / "prompt.json").write_text(json.dumps(prompt))
    calc = [str(use_calculator(e)) for e in spec["calculator"]]
    (out / "result.json").write_text(json.dumps({"tokens": [generated], "calculator": calc}))
    save_file({"logits": logits[None].cpu().contiguous(), "frequencies": frequencies.float().cpu(),
               "margin": (top2[:, 0] - top2[:, 1])[None].cpu().contiguous()},
              str(out / "tensors.safetensors"))


def tyr(case, weights, device, dtype, out):
    spec = json.loads(case.read_text())
    ref = out.parent / "reference"
    request = {"dtype": dtype, "prompt": json.loads((ref / "prompt.json").read_text()),
               "max_tokens": spec["max_tokens"], "forced": json.loads((ref / "result.json").read_text())["tokens"][0],
               "calculator": spec["calculator"], **spec["sample"]}
    probe.run(TEST.probe, request, ref, device, out)

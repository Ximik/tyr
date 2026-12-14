import json

from lib import audio, lm, probe, timing
from lib.compare import IntsEqual, LmTokens, TensorsClose, ValueCopies
from lib.test import Test

TEST = Test(
    name="qwen3asr",
    weights="qwen3-asr-0.6b",
    reference_weights="qwen3-asr-0.6b-hf",
    probe="Qwen3ASR",
    devices=("cpu", "cuda"),
    gpu_dtype="float32",
    cases=["qwen3asr/short", "qwen3asr/long", "qwen3asr/batch"],
)

CHECKS = [
    IntsEqual(keys=("prompt",)),
    TensorsClose(atol={"mel": 1e-4, "encoder": 1e-3}),
    LmTokens(margin=1e-3, logits_atol=1e-3),
    ValueCopies(),
]


def audios(case):
    """The WAV files of a case: `"audio"`, or each of `"audios"`."""
    spec = json.loads(case.read_text())
    return [audio.CASES / name for name in spec.get("audios", [spec.get("audio")])]


def reference(case, weights, device, dtype, out):
    """`transformers`' Qwen3-ASR on the converted `-hf` checkpoint; the prompt is
    its transcription request with the language forced. Each audio's features
    and prompt are built alone; a batch pads the prompts on the left and the
    features on the right."""
    import torch
    from safetensors.torch import save_file
    from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration

    language = json.loads(case.read_text())["language"]
    processor = AutoProcessor.from_pretrained(weights)
    rows = [processor.apply_transcription_request(audio=audio.read(path)[1], language=language, return_tensors="pt")
            for path in audios(case)]
    torch_dtype = getattr(torch, dtype)
    model = timing.part("load", device, lambda: Qwen3ASRForConditionalGeneration.from_pretrained(
        weights, dtype=torch_dtype, device_map=device).eval())

    width = max(r["input_ids"].shape[1] for r in rows)
    frames = max(r["input_features"].shape[-1] for r in rows)
    mels = rows[0]["input_features"].shape[1]
    prompt = torch.full((len(rows), width), processor.tokenizer.pad_token_id, dtype=torch.long)
    mask = torch.zeros(len(rows), width, dtype=torch.long)
    features = torch.zeros(len(rows), mels, frames)
    features_mask = torch.zeros(len(rows), frames, dtype=rows[0]["input_features_mask"].dtype)
    for i, r in enumerate(rows):
        n, f = r["input_ids"].shape[1], r["input_features"].shape[-1]
        prompt[i, width - n:] = r["input_ids"][0]
        mask[i, width - n:] = 1
        features[i, :, :f] = r["input_features"][0]
        features_mask[i, :f] = r["input_features_mask"][0]
    prompt, mask = prompt.to(device), mask.to(device)
    features, features_mask = features.to(device, torch_dtype), features_mask.to(device)
    positions = (mask.cumsum(-1) - 1).clamp(min=0)
    prompt_mask = mask

    def encode():
        return torch.cat([
            model.get_audio_features(features[i:i + 1], features_mask[i:i + 1]).pooler_output.reshape(-1, model.config.text_config.hidden_size)
            for i in range(len(rows))])

    def decode(mask, positions):
        tokens, logits, margins = [], [], []
        output = model(input_ids=prompt, input_features=features, input_features_mask=features_mask,
                       attention_mask=mask, position_ids=positions, use_cache=True)
        for step in range(lm.STEPS):
            last = output.logits[:, -1, :].float()
            top2 = last.topk(2, dim=-1).values
            token = last.argmax(dim=-1)
            tokens.append(token)
            logits.append(last)
            margins.append(top2[:, 0] - top2[:, 1])
            if step + 1 == lm.STEPS:
                break
            mask = torch.cat([mask, torch.ones_like(mask[:, :1])], dim=1)
            positions = positions[:, -1:] + 1
            output = model(input_ids=token[:, None], attention_mask=mask, position_ids=positions,
                           past_key_values=output.past_key_values, use_cache=True)
        return tokens, logits, margins

    with torch.inference_mode():
        encoder = timing.part("encoder", device, encode)
        tokens, logits, margins = timing.part("generate", device, lambda: decode(mask, positions))

    if timing.SPEED_RUNS:
        lm.fast_generate(model, device, input_ids=prompt, input_features=features,
                         input_features_mask=features_mask, attention_mask=prompt_mask)

    def write() -> None:
        out.mkdir(parents=True, exist_ok=True)
        (out / "result.json").write_text(json.dumps(
            {"tokens": torch.stack(tokens, 1).tolist(), "prompt": [t for r in rows for t in r["input_ids"][0].tolist()]}))
        save_file({
            "mel": torch.cat([r["input_features"][..., :int(r["input_features_mask"].sum())] for r in rows], -1).float().contiguous(),
            "encoder": encoder.float().cpu().contiguous(),
            "logits": torch.stack(logits, 1).cpu().contiguous(),
            "margin": torch.stack(margins, 1).cpu().contiguous(),
        }, str(out / "tensors.safetensors"))

    timing.part("write", device, write)


def tyr(case, weights, device, dtype, out):
    forced = json.loads((out.parent / "reference" / "result.json").read_text())["tokens"]
    request = {"dtype": dtype, "audios": [str(path) for path in audios(case)],
               "language": json.loads(case.read_text())["language"], "max_new_tokens": lm.STEPS, "forced": forced}
    probe.run(TEST.probe, request, weights, device, out)

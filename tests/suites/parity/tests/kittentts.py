"""Kokoro-82M from phonemes. A case's phonemes are its text's words looked up in
misaki 0.9.4's US dictionaries."""

import json

from lib import probe
from lib.compare import IntsEqual, TensorsClose
from lib.test import Test

TEST = Test(
    name="kittentts",
    weights="kokoro-82m",
    probe="KittenTTS",
    devices=("cpu", "cuda"),
    gpu_dtype="float32",
    cases=["kittentts/short", "kittentts/long"],
    env="kokoro",
)

SEED = 0
SPEED = 1.0
VOICE = "voices/af_heart.safetensors"

CHECKS = [IntsEqual(keys=("durations",)), TensorsClose(atol={
    "f0": 0.2,
    "n": 5e-3,
    # Not reproducible yet: the vocoder's noise comes from `torch.rand`/`randn_like`
    # on a non-contiguous view, which tyr's contiguous CPU draws do not reproduce.
    # "wave": 1e-3,
})]


def reference(case, weights, device, dtype, out):
    """The `kokoro` package's `KModel.forward_with_tokens`, with the voice row
    `KPipeline` picks; F0 and N are taken from inside it. `KModel` reads only a
    pickle of per-module state dicts, so `model.safetensors` is regrouped into
    one under `out`."""
    import torch
    from safetensors.torch import load_file, save_file
    from kokoro.model import KModel

    phonemes = json.loads(case.read_text())["phonemes"]
    state_dicts = {}
    for name, tensor in load_file(str(weights / "model.safetensors")).items():
        module, parameter = name.split(".", 1)
        state_dicts.setdefault(module, {})[parameter] = tensor
    out.mkdir(parents=True, exist_ok=True)
    torch.save(state_dicts, out / "model.pth")
    model = KModel(repo_id="hexgrad/Kokoro-82M", config=str(weights / "config.json"),
                   model=str(out / "model.pth")).to(device).eval()
    (out / "model.pth").unlink()
    ids = [0, *(model.vocab[p] for p in phonemes if p in model.vocab), 0]
    style = load_file(str(weights / VOICE))["voice"][len(phonemes) - 1].to(device)
    captured = {}
    f0n = model.predictor.F0Ntrain

    def capture(x, s):
        captured["f0"], captured["n"] = f0n(x, s)
        return captured["f0"], captured["n"]

    model.predictor.F0Ntrain = capture
    torch.manual_seed(SEED)
    with torch.no_grad():
        wave, durations = model.forward_with_tokens(torch.tensor([ids], device=device), style, SPEED)
    (out / "result.json").write_text(json.dumps({"durations": durations.tolist()}))
    save_file({name: t.reshape(1, 1, -1).float().cpu().contiguous()
               for name, t in (("f0", captured["f0"]), ("n", captured["n"]), ("wave", wave))},
              str(out / "tensors.safetensors"))


def tyr(case, weights, device, dtype, out):
    phonemes = json.loads(case.read_text())["phonemes"]
    request = {"phonemes": phonemes, "voice": str((weights / VOICE).resolve()), "speed": SPEED, "seed": SEED}
    probe.run(TEST.probe, request, weights, device, out)

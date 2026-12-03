#!/usr/bin/env python3
"""Download the pinned Kokoro-82M revision and write the directory
`Tyr.KittenTTS.Model.loadFromPretrained` reads: `config.json`,
`model.safetensors` and `voices/<name>.safetensors`.

    python scripts/kokoro_to_safetensors.py <out dir>

Needs torch and safetensors."""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

import torch
from safetensors.torch import save_file

REPO = "hexgrad/Kokoro-82M"
REVISION = "f3ff3571791e39611d31c381e3a41a3af07b4987"
CHECKPOINT = "kokoro-v1_0.pth"
CHECKPOINT_SHA256 = "496dba118d1a58f5f3db2efc88dbdc216e0483fc89fe6e47ee1f2c53f18ad1e4"


def download(name: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}", dst)


def convert_checkpoint(src: Path, dst: Path) -> None:
    """Each tensor of each top-level state dict as `<part>.<name>`, without a
    leading `module.` in the name."""
    parts = torch.load(src, map_location="cpu", weights_only=True)
    save_file({f"{part}.{name.removeprefix('module.')}": tensor.contiguous()
               for part, state in parts.items() for name, tensor in state.items()}, str(dst))


def convert_voice(src: Path, dst: Path) -> None:
    """The voicepack tensor as `voice`."""
    save_file({"voice": torch.load(src, map_location="cpu", weights_only=True).contiguous()}, str(dst))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path, help="directory to write")
    out = parser.parse_args().out
    raw = out / "raw"

    download("config.json", out / "config.json")
    download(CHECKPOINT, raw / CHECKPOINT)
    digest = hashlib.sha256((raw / CHECKPOINT).read_bytes()).hexdigest()
    if digest != CHECKPOINT_SHA256:
        raise SystemExit(f"{CHECKPOINT}: sha256 {digest}, expected {CHECKPOINT_SHA256}")
    convert_checkpoint(raw / CHECKPOINT, out / "model.safetensors")

    with urllib.request.urlopen(f"https://huggingface.co/api/models/{REPO}/revision/{REVISION}") as response:
        files = [entry["rfilename"] for entry in json.load(response)["siblings"]]
    (out / "voices").mkdir(exist_ok=True)
    for name in files:
        if name.startswith("voices/") and name.endswith(".pt"):
            download(name, raw / name)
            convert_voice(raw / name, out / "voices" / (Path(name).stem + ".safetensors"))


if __name__ == "__main__":
    main()

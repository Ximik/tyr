"""Kokoro's PyTorch checkpoint and voicepacks as the safetensors tyr reads."""

from pathlib import Path


def convert_checkpoint(src: Path, dst: Path) -> None:
    """Each tensor of each top-level state dict as `<part>.<name>`, without a
    leading `module.` in the name."""
    import torch
    from safetensors.torch import save_file

    parts = torch.load(src, map_location="cpu", weights_only=True)
    tensors = {f"{part}.{name.removeprefix('module.')}": tensor.contiguous()
               for part, state in parts.items() for name, tensor in state.items()}
    save_file(tensors, str(dst))


def convert_voice(src: Path, dst: Path) -> None:
    """The voicepack tensor as `voice`."""
    import torch
    from safetensors.torch import save_file

    save_file({"voice": torch.load(src, map_location="cpu", weights_only=True).contiguous()}, str(dst))

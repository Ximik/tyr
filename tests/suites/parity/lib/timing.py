"""Wall time of named parts of a stage, written by `run.py` to the stage's
`stats.json`, where a probe writes its own parts."""

import gc
import time
from typing import Callable, TypeVar

T = TypeVar("T")

PARTS: dict[str, dict[str, float]] = {}

# How many warm runs on the fast path the stage times (`run.py --speed`); 0
# for none. When it is not 0, every part is timed warm.
SPEED_RUNS = 0


def _sync(device: str) -> None:
    if device == "cuda":
        import torch

        torch.cuda.synchronize()


def _release(device: str) -> None:
    gc.collect()
    if device == "cuda":
        import torch

        torch.cuda.empty_cache()


def part(name: str, device: str, action: Callable[[], T], warm: bool = True) -> T:
    """`action()`, its wall time recorded as the part `name`. On CUDA the device
    is synchronized before and after, so work `action` queues counts in it.
    With `SPEED_RUNS` and `warm`, `action` first runs once untimed and its
    result is released, so the timed run finds files, kernels and allocator
    warm; a load is then timed as the second load of the same files."""
    if SPEED_RUNS and warm:
        action()
        _release(device)
    _sync(device)
    start = time.monotonic()
    result = action()
    _sync(device)
    PARTS[name] = {"seconds": time.monotonic() - start}
    return result

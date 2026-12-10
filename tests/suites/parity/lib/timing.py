"""Wall time of named parts of a stage, written by `run.py` to the stage's
`stats.json`, where a probe writes its own parts."""

import time
from contextlib import contextmanager

PARTS: dict[str, dict[str, float]] = {}

# How many warm runs on the fast path the stage times (`run.py --speed`); 0
# for none.
SPEED_RUNS = 0


def _sync(device: str) -> None:
    if device == "cuda":
        import torch

        torch.cuda.synchronize()


@contextmanager
def part(name: str, device: str):
    """The block's wall time as the part `name`. On CUDA the device is
    synchronized before and after, so work the block queues counts in it."""
    _sync(device)
    start = time.monotonic()
    yield
    _sync(device)
    PARTS[name] = {"seconds": time.monotonic() - start}

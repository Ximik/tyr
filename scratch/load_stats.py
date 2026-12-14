"""Header statistics and warm single-thread read throughput of SafeTensors checkpoints.

    python scratch/load_stats.py <dir> [<dir> ...]
"""

import collections
import json
import os
import re
import struct
import sys
import time
from pathlib import Path


def headers(directory: Path):
    for path in sorted(directory.glob("*.safetensors")):
        with open(path, "rb") as f:
            (size,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(size))
        header.pop("__metadata__", None)
        yield path, 8 + size, header


def read_all(path: Path, start: int, chunk: int = 64 << 20) -> int:
    buffer = bytearray(chunk)
    view = memoryview(buffer)
    total = 0
    with open(path, "rb", buffering=0) as f:
        offset = start
        while True:
            n = os.preadv(f.fileno(), [view], offset)
            if n <= 0:
                return total
            total += n
            offset += n


for name in sys.argv[1:]:
    directory = Path(name)
    files = list(headers(directory))
    tensors = [(k, v) for _, _, h in files for k, v in h.items()]
    sizes = [v["data_offsets"][1] - v["data_offsets"][0] for _, v in tensors]
    dtypes = collections.Counter(v["dtype"] for _, v in tensors)
    patterns = collections.Counter(re.sub(r"\.\d+\.", ".N.", k) for k, _ in tensors)
    print(f"== {directory.name}: {len(files)} files, {len(tensors)} tensors, {sum(sizes) / 1e9:.2f} GB, "
          f"median tensor {sorted(sizes)[len(sizes) // 2] / 1e6:.2f} MB, dtypes {dict(dtypes)}")
    for pattern, count in patterns.most_common(8):
        print(f"   {count:6d} {pattern}")
    for attempt in ("first", "second"):
        start = time.monotonic()
        total = sum(read_all(path, offset) for path, offset, _ in files)
        seconds = time.monotonic() - start
        print(f"   read ({attempt}, one thread): {total / 1e9:.2f} GB in {seconds:.2f} s, {total / 1e9 / seconds:.2f} GB/s")

#!/usr/bin/env python3
"""Check that no C symbol is defined twice in a process: fails if, for an
executable in `.lake/build/bin` or a module library in `.lake/build/lib/lean`, a
C symbol (name not starting with `_Z`) is defined by two of: the binary itself
and the libraries it loads (`ldd`). Not compared: glibc's libc, libm, libdl,
librt and libpthread, and the symbol `free_sized`. Linux only.

    python3 tests/suites/link/check_symbol_overlap.py   (after the build)
"""

import functools
import os
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
GLIBC = re.compile(r"/lib(c|m|dl|rt|pthread)\.so")
IGNORED = {"__bss_start", "_edata", "_end", "_init", "_fini", "free_sized"}


@functools.cache
def symbols(path: Path) -> frozenset[str]:
    """The C symbols `path` defines and exports."""
    out = subprocess.run(["nm", "-D", "--defined-only", str(path)], capture_output=True, text=True,
                         check=True).stdout
    names = (line.split()[-1].split("@")[0] for line in out.splitlines() if line.strip())
    return frozenset(name for name in names if not name.startswith("_Z") and name not in IGNORED)


def libraries(binary: Path) -> list[Path]:
    out = subprocess.run(["ldd", str(binary)], capture_output=True, text=True, check=True).stdout
    paths = (fields[2] for fields in map(str.split, out.splitlines()) if len(fields) > 2)
    return [Path(path).resolve() for path in paths if path.startswith("/") and not GLIBC.search(path)]


def main() -> int:
    binaries = [path for path in sorted((REPO / ".lake/build/bin").iterdir())
                if path.is_file() and os.access(path, os.X_OK)]
    binaries += sorted((REPO / ".lake/build/lib/lean").glob("*.so"))
    failed = False
    for binary in binaries:
        definers: dict[str, list[str]] = defaultdict(list)
        for file in [binary.resolve(), *libraries(binary)]:
            for symbol in symbols(file):
                definers[symbol].append(file.name)
        duplicates = {symbol: files for symbol, files in definers.items() if len(files) > 1}
        if duplicates:
            failed = True
            print(f"error: {binary}: symbols defined more than once:")
            for symbol, files in sorted(duplicates.items()):
                print(f"  {symbol}: {' '.join(files)}")
    if not failed:
        print(f"No duplicate C symbols in {len(binaries)} binaries or the libraries they load.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

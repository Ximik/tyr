#!/usr/bin/env python3
"""Check that the Examples library and every executable of the package build
with --wfail. Only builds; nothing is run.

    python3 .github/scripts/build_executables.py   (from the repo root)
"""

import subprocess
import sys

out = subprocess.run(["lake", "script", "run", "executables"], capture_output=True, text=True,
                     check=True).stdout
names = [line.split()[0] for line in out.splitlines()]
sys.exit(subprocess.call(["lake", "build", "--wfail", "Examples", *names]))

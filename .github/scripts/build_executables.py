#!/usr/bin/env python3
"""Check that the Examples library and every executable of the package build
with --wfail. Only builds; nothing is run. Off macOS, the demos that use the
macOS audio input are not built: they do not link elsewhere.

    python3 .github/scripts/build_executables.py   (from the repo root)
"""

import platform
import subprocess
import sys

MACOS_ONLY = {"Qwen3ASRLiveMic", "Qwen3ASRLiveMicTrueStream", "WhisperVoiceMode"}

out = subprocess.run(["lake", "script", "run", "executables"], capture_output=True, text=True,
                     check=True).stdout
names = [line.split()[0] for line in out.splitlines()]
if platform.system() != "Darwin":
    names = [name for name in names if name not in MACOS_ONLY]
sys.exit(subprocess.call(["lake", "build", "--wfail", "Examples", *names]))

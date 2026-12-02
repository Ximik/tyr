#!/usr/bin/env python3
"""Check Tyr's fatal failure paths with the built `ffi_crash_probe`:

- `libtorch`: an uncaught libtorch error at the Lean FFI boundary aborts
  (SIGABRT) with Tyr's libtorch error report;
- `admission`: `Tensor.ofRaw!` given a handle that contradicts its spec aborts
  with the native tensor contract report;
- `admission-ok`: a matching claim is admitted and the probe exits 0.

Each mode's output is written to `output/ci/ffi-crash-probe-<mode>.log`.

    python3 tests/suites/lean/check_ffi_crash_probe.py   (after lake build ffi_crash_probe)
"""

import signal
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
PROBE = REPO / ".lake/build/bin/ffi_crash_probe"
CASES = (
    ("libtorch", -signal.SIGABRT, "[tyr] fatal: uncaught libtorch error"),
    ("admission", -signal.SIGABRT, "[tyr] native tensor contract violation: "
     "Tests.FfiCrashProbe.wrongShapeBinding: Expected shape #[3], got #[2, 2]"),
    ("admission-ok", 0, "admitted: #[1.000000, 1.000000, 1.000000, 1.000000]"),
)


def main() -> int:
    logs = REPO / "output/ci"
    logs.mkdir(parents=True, exist_ok=True)
    failed = 0
    for mode, status, message in CASES:
        result = subprocess.run([str(PROBE), mode], cwd=REPO, capture_output=True, text=True)
        output = result.stdout + result.stderr
        (logs / f"ffi-crash-probe-{mode}.log").write_text(output)
        if result.returncode != status:
            print(f"FAIL {mode}: expected status {status}, got {result.returncode}\n{output}")
            failed += 1
        elif message not in output:
            print(f"FAIL {mode}: output lacks '{message}'\n{output}")
            failed += 1
        else:
            print(f"PASS {mode}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

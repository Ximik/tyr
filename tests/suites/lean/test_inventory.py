#!/usr/bin/env python3
"""Check test routing and build/run the required CPU suites from one manifest.

The executables rooted in `Tests` come from Lake's configuration (the lakefile
script `executables`); each module's imports and LeanTest tests come from
its `.olean` (`TestModules`), so every module of `tests/Tests` must be built
before the check: `--build` builds them first.
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


REPO = Path(__file__).resolve().parents[3]
MANIFEST = "tests/suites/lean/test_suites.json"


def executables() -> dict[str, str]:
    """Each executable whose root is a `Tests` module, with that root."""
    out = subprocess.run(["lake", "script", "run", "executables"], cwd=REPO,
                         capture_output=True, text=True, check=True).stdout
    return {name: root for name, root in map(str.split, out.splitlines())
            if root.split(".")[0] == "Tests"}


def modules() -> dict[str, dict]:
    """`Tests` and its submodules: whether built, their imports and test count."""
    out = subprocess.run(["lake", "exe", "TestModules", "tests/Tests", "Tests"], cwd=REPO,
                         capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def closure(modules: dict[str, dict], roots: set[str]) -> set[str]:
    """`roots` and the modules of `modules` they import, transitively."""
    seen: set[str] = set()
    pending = list(roots)
    while pending:
        module = pending.pop()
        if module in seen or module not in modules:
            continue
        seen.add(module)
        pending.extend(modules[module].get("imports", []))
    return seen


def validate(executables: dict[str, str], modules: dict[str, dict], manifest: dict) -> list[str]:
    required = set(manifest["required"])
    optional = set(manifest["optional"])
    errors = []
    unknown = (required | optional) - executables.keys()
    if unknown:
        errors.append("Unknown test executable(s): " + ", ".join(sorted(unknown)))
    if required & optional:
        errors.append("Required and optional suites overlap")
    for target, reason in manifest["optional"].items():
        if not reason.strip():
            errors.append(f"Optional suite {target} needs a reason")
    for module, description in sorted(modules.items()):
        if not description["built"]:
            errors.append(f"Module built by no target: {module}")

    required_modules = closure(modules, {executables[t] for t in required if t in executables})
    optional_modules = closure(modules, {executables[t] for t in optional if t in executables})
    test_modules = {module for module, description in modules.items() if description.get("tests")}
    for module in sorted(test_modules - required_modules - optional_modules):
        errors.append(f"Unrouted @[test] module: {module}")
    for target, root in executables.items():
        if target in required | optional:
            continue
        # Focused runners are covered by their imported tests. Standalone
        # assertions (e.g. Laguna's mains) need an explicit suite assignment.
        imported_tests = closure(modules, {root}) & test_modules
        if not imported_tests or not imported_tests <= required_modules | optional_modules:
            errors.append(f"Standalone test executable needs a suite assignment: {target}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--build", action="store_true")
    mode.add_argument("--run", action="store_true")
    parser.add_argument("--report", type=Path, help="Write per-suite status, timing and logs (with --run)")
    parser.add_argument("--wfail", action="store_true", help="Fail the build on any warning (with --build)")
    args = parser.parse_args()
    manifest = json.loads((REPO / MANIFEST).read_text())
    targets = manifest["required"]
    if args.build:
        status = subprocess.call(["lake", "build", *(["--wfail"] if args.wfail else []), "Tests", *targets],
                                 cwd=REPO)
        if status:
            return status
    errors = validate(executables(), modules(), manifest)
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print(f"Test inventory: {len(targets)} required, {len(manifest['optional'])} optional suites", flush=True)
    if args.run:
        report = {"suites": {target: {"status": "not_run"} for target in targets}}
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(report, indent=2) + "\n")
        for target, arguments in targets.items():
            print(f"Running required suite: {target}", flush=True)
            started = time.monotonic()
            command = [str(REPO / ".lake/build/bin" / target), *arguments]
            if args.report:
                log_path = args.report.parent / (target + ".log")
                with log_path.open("w") as log:
                    with subprocess.Popen(command, cwd=REPO, stdout=subprocess.PIPE,
                                          stderr=subprocess.STDOUT, text=True) as process:
                        for line in process.stdout:
                            print(line, end="", flush=True)
                            log.write(line)
                        result = process.wait()
            else:
                result = subprocess.call(command, cwd=REPO)
            report["suites"][target] = {"status": "passed" if result == 0 else "failed",
                                       "exit_code": result, "seconds": time.monotonic() - started}
            if args.report:
                args.report.write_text(json.dumps(report, indent=2) + "\n")
            if result:
                return result
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

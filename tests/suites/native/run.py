#!/usr/bin/env python3
"""Build and run the native tests: C++ programs that call libTyrC's exports, or
libtorch alone, directly.

    python3 tests/suites/native/run.py [--tests a,b] [--device cpu|cuda]

Each test is compiled with the system C++ compiler (`CXX`, default `c++`)
against the built `cc/build/libTyrC` (`lake build` first), Lean's runtime and the
pinned libtorch in `external/`, then run. A failing test does not stop the
others; the exit code is non-zero if any failed. On Linux a failing program is
rerun under gdb, and its exit status, libraries and backtrace are written to
`output/ci/native-<program>-failure.log`. With `--device cuda` the tests that
take a device run their tensors on CUDA."""

import argparse
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Callable

SUITE = Path(__file__).resolve().parent
REPO = SUITE.parents[2]
TORCH = REPO / "external/wheels/torch"
NATIVE = REPO / "cc/build"
LINUX = platform.system() == "Linux"


class Failed(Exception):
    pass


def lean_prefix() -> Path:
    return Path(subprocess.run(["lean", "--print-prefix"], capture_output=True, text=True,
                               check=True).stdout.strip())


def cxx_flags() -> list[str]:
    """Compiler flags every test shares. libtorch's string ABI is the one its
    CMake config records."""
    flags = ["-std=c++20", "-O2", "-pthread"]
    config = TORCH / "share/cmake/Torch/TorchConfig.cmake"
    if config.exists():
        abi = re.search(r"-D_GLIBCXX_USE_CXX11_ABI=([01])", config.read_text())
        if abi:
            flags.append(f"-D_GLIBCXX_USE_CXX11_ABI={abi.group(1)}")
    return flags


def torch_link() -> list[str]:
    return [f"-L{TORCH}/lib", f"-Wl,-rpath,{TORCH}/lib", "-ltorch", "-ltorch_cpu", "-lc10"]


def tyr_link(lean: Path) -> list[str]:
    """Lean's runtime, libTyrC and libtorch. On Linux, Lean ships its own C++
    exception runtime; the system libstdc++ and its unwinder must come before
    libleanshared in DT_NEEDED, whatever the driver's as-needed default, so
    exception symbols resolve to the runtime libtorch and libTyrC were built with."""
    flags = [f"-L{lean}/lib/lean", f"-Wl,-rpath,{lean}/lib/lean"]
    if LINUX:
        flags += ["-Wl,--push-state,--no-as-needed", "-lstdc++", "-lgcc_s", "-Wl,--pop-state", "-ldl"]
    return flags + ["-lleanshared", f"-L{NATIVE}", f"-Wl,-rpath,{NATIVE}", "-lTyrC", *torch_link()]


def includes(lean: Path) -> list[str]:
    return [f"-I{REPO}/cc/include", f"-I{REPO}/cc/src", f"-I{lean}/include",
            f"-I{TORCH}/include", f"-I{TORCH}/include/torch/csrc/api/include"]


class Context:
    def __init__(self, work: Path, device: str):
        self.work = work
        self.device = device
        self.lean = lean_prefix()
        self.flags = cxx_flags()

    def compile(self, name: str, sources: list[Path], *, tyr: bool = True, extra: list[str] = ()) -> Path:
        output = self.work / name
        link = tyr_link(self.lean) if tyr else torch_link()
        command = [os.environ.get("CXX", "c++"), *self.flags, *extra, *includes(self.lean),
                   *map(str, sources), *link, "-o", str(output)]
        if subprocess.run(command).returncode != 0:
            raise Failed(f"compiling {name} failed")
        return output

    def run(self, program: Path, *args: str) -> None:
        """Run `program`, which reports its own cases; on failure write the
        diagnostics log."""
        status = subprocess.run([str(program), *args]).returncode
        if status == 0:
            return
        log = REPO / "output/ci" / f"native-{program.name}-failure.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("w") as out:
            out.write(f"Native test exited with status {status}: {program} {' '.join(args)}\n")
            out.flush()
            if LINUX:
                for tool in (["ldd"], ["readelf", "-d"]):
                    if shutil.which(tool[0]):
                        subprocess.run([*tool, str(program)], stdout=out, stderr=subprocess.STDOUT)
                if shutil.which("gdb"):
                    subprocess.run(["gdb", "--batch", "-ex", "set pagination off", "-ex", "run",
                                    "-ex", "thread apply all bt 30", "--args", str(program), *args],
                                   stdout=out, stderr=subprocess.STDOUT, timeout=60)
                else:
                    out.write("gdb unavailable; no native backtrace captured.\n")
        sys.stderr.write(log.read_text())
        raise Failed(f"{program.name} exited with status {status}")


def source(name: str) -> Path:
    return SUITE / name


def simple(file: str, *args: str, tyr: bool = True) -> Callable[[Context], None]:
    """A test that is one program reporting its own cases."""
    def test(ctx: Context) -> None:
        ctx.run(ctx.compile(Path(file).stem, [source(file)], tyr=tyr),
                *[a.format(work=ctx.work, device=ctx.device) for a in args])
    return test


def dtype_promotion(ctx: Context) -> None:
    """libtorch's promotion table, compared by a Lean probe with Lean's."""
    program = ctx.compile("test_dtype_promotion", [source("test_dtype_promotion.cpp")], tyr=False)
    table = ctx.work / "native.tsv"
    with table.open("w") as out:
        if subprocess.run([str(program)], stdout=out).returncode != 0:
            raise Failed("test_dtype_promotion failed")
    if subprocess.run(["lake", "env", "lean", "--run", "tests/Tests/DTypePromotionProbe.lean", str(table)],
                      cwd=REPO).returncode != 0:
        raise Failed("DTypePromotionProbe failed")


def tensor_errors(ctx: Context) -> None:
    """Recoverable errors, then each invalid call to an unguarded export, which
    must abort through Tyr's terminate handler with its libtorch message."""
    ctx.run(ctx.compile("test_tensor_errors", [source("test_tensor_errors.cpp")]))
    aborts = ctx.compile("test_tensor_aborts", [source("test_tensor_aborts.cpp")])
    cases = subprocess.run([str(aborts)], capture_output=True, text=True, check=True).stdout
    failed = 0
    for line in cases.splitlines():
        name, fragment = (line.split("\t", 1) + [""])[:2]
        result = subprocess.run([str(aborts), "--abort-case", name], capture_output=True, text=True)
        output = result.stdout + result.stderr
        ok = result.returncode == -signal.SIGABRT and "[tyr] fatal:" in output and fragment in output
        print(f"{'PASS' if ok else 'FAIL'} abort/{name}" + ("" if ok else f" (status {result.returncode})\n{output}"))
        failed += not ok
    if failed:
        raise Failed(f"{failed} native abort failures")


def distributed_recovery(ctx: Context) -> None:
    """The exports against the real library, then the implementation compiled
    in with fake Work and Backend state."""
    ctx.run(ctx.compile("test_distributed_recovery", [source("test_distributed_recovery.cpp")]))
    unit = ctx.compile("test_distributed_state", [source("test_distributed_recovery.cpp")],
                       extra=["-DTYR_DISTRIBUTED_UNIT", f"-I{REPO}/external/git/gloo"])
    ctx.run(unit)


CALLBACK_MODULE = "Tests.Native.FunctionalGradCallback"


def functional_grad_callback(ctx: Context) -> None:
    """Lean callbacks compiled by Lean, linked with the modules they import."""
    query = subprocess.run(["lake", "query", f"+{CALLBACK_MODULE}:transImports"], cwd=REPO,
                           capture_output=True, text=True, check=True).stdout.split()
    modules = [CALLBACK_MODULE, *(m for m in query if m.split(".")[0] in ("Tyr", "Tests"))]
    objects = subprocess.run(["lake", "query", *(f"+{m}:o.export" for m in modules)], cwd=REPO,
                             capture_output=True, text=True, check=True).stdout.split()
    program = ctx.compile("callback-test", [source("test_functional_grad_callback.cpp"), *map(Path, objects)])
    for mode in ("success", "setup-error", "result-error"):
        ctx.run(program, mode)
    result = subprocess.run([str(program), "callback-error"], capture_output=True, text=True, timeout=20)
    if not (result.returncode == -signal.SIGABRT
            and "unrecoverable native exception in pure Lean callback" in result.stderr
            and "shape" in result.stderr):
        raise Failed(f"callback-error: status {result.returncode}\n{result.stderr}")
    print("callback-error terminated with the expected diagnostic")


TESTS: dict[str, Callable[[Context], None]] = {
    "exception_runtime": simple("test_native_exception_runtime.cpp"),
    "attention": simple("test_attention.cpp", "cpu", tyr=False),
    "attention_effects": simple("test_attention_effects.cpp"),
    "experts": simple("test_experts.cpp", "{device}", tyr=False),
    "tensor_metadata": simple("test_tensor_metadata.cpp", "{work}"),
    "dtype_promotion": dtype_promotion,
    "tensor_ownership": simple("test_tensor_ownership.cpp"),
    "tensor_values": simple("test_tensor_value_semantics.cpp", "{device}"),
    "autograd_lifetime": simple("test_autograd_lifetime.cpp"),
    "tensor_errors": tensor_errors,
    "torch_recovery": simple("test_torch_recovery.cpp"),
    "distributed_recovery": distributed_recovery,
    "functional_grad_callback": functional_grad_callback,
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tests", help="comma-separated: " + ", ".join(TESTS))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    selected = args.tests.split(",") if args.tests else list(TESTS)
    unknown = [t for t in selected if t not in TESTS]
    if unknown:
        parser.error("unknown tests: " + ", ".join(unknown))
    if not any((NATIVE / f"libTyrC.{ext}").exists() for ext in ("so", "dylib")):
        sys.exit(f"{NATIVE} has no libTyrC; run lake build first")
    failed = []
    for name in selected:
        print(f"== {name}", flush=True)
        with tempfile.TemporaryDirectory(prefix=f"tyr-native-{name}-") as work:
            try:
                TESTS[name](Context(Path(work), args.device))
            except (Failed, subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
                failed.append(name)
                print(f"FAIL {name}: {error}", flush=True)
    print(f"native tests: {len(selected) - len(failed)} passed, {len(failed)} failed"
          + (": " + ", ".join(failed) if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

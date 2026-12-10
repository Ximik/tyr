"""Run a command of the current commit on Modal, on a CPU machine and on an H100.

    python tests/modal/run_modal.py start [--prepare '<command>'] [--only cpu|gpu] '<command>'
    python tests/modal/run_modal.py status <sandbox id>
    python tests/modal/run_modal.py download <sandbox id> [--tensors]

Commands are shell commands run from the root of the checkout, as they would be
run locally; `{device}` in the run command becomes `cpu` or `cuda`.

`start` builds the image, which holds the toolchain and the native dependencies
but no commit. A build sandbox then fetches HEAD from the remote that has it
into the tree of the last build in the volume `tyr-tests-build`, configures a
CUDA (H100) build, runs `lake build` and the `--prepare` command, so only what
changed is rebuilt or prepared, and stores the tree there under the commit.
`start` then starts the run command on each machine, each on a copy of that
tree, prints the sandboxes' ids and returns.

`output/cache/` of the checkout is the volume `tyr-tests-cache` in every
sandbox: what a command keeps there (downloaded weights, say) outlives the run.
`output/results/` and the command's output (`output/results/output.log`) are
copied every minute to `<sandbox id>/` in the volume `tyr-tests-results`.
`status` shows whether a sandbox is running or its exit code, and the end of its
output so far; `download` copies its results, without `*.safetensors` files
unless `--tensors`, to `output/modal/<sandbox id>/`.

Runs itself in `tests/modal/.venv`, created on first use with
`tests/modal/requirements.txt`. `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET` (a
Modal API token) and `HF_TOKEN` (gated Hugging Face repositories) are read from
the environment or the repository's `.env`."""

import argparse
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import env, venv  # noqa: E402

venv.ensure(Path(__file__).resolve().parent / ".venv", Path(__file__).resolve().parent / "requirements.txt")
env.load()

import modal  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
# Read only here, never in the image, so they may differ from the commit.
LOCAL_ONLY = ("tests/modal/run_modal.py", "tests/modal/requirements.txt")
BASE_IMAGE = "nvidia/cuda:13.0.2-devel-ubuntu24.04"
CHECKOUT = "/opt/tyr"
CACHE = f"{CHECKOUT}/output/cache"
RESULTS = "/results"
BUILD = "/build"
# Builds the build volume keeps; the runs of a build copy it right after it is stored.
KEEP_BUILDS = 3
TIMEOUT = 6 * 3600
MACHINES = {"cpu": ("cpu", {"cpu": 16.0, "memory": 65536}),
            "gpu": ("cuda", {"gpu": os.environ.get("TYR_MODAL_GPU", "H100"), "cpu": 8.0, "memory": 65536})}


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True).stdout


def https_url(url: str) -> str:
    if url.startswith("git@"):
        host, path = url[len("git@"):].split(":", 1)
        return f"https://{host}/{path}"
    if url.startswith("ssh://"):
        return "https://" + url[len("ssh://"):].split("@", 1)[-1]
    return url


def checked_commit() -> tuple[str, str]:
    """HEAD and an https URL of a remote with a branch containing it; exits if
    the tree has other changes or no remote branch contains HEAD. Markdown
    changes are allowed: nothing the image builds or runs reads them."""
    dirty = [path for path in (line[3:] for line in git("status", "--porcelain").splitlines())
             if path not in LOCAL_ONLY and not path.endswith(".md")]
    if dirty:
        sys.exit("the working tree has changes besides " + ", ".join(LOCAL_ONLY) + " and Markdown files:\n  "
                 + "\n  ".join(dirty))
    sha = git("rev-parse", "HEAD").strip()
    branches = [line.strip().split(" -> ")[0] for line in git("branch", "-r", "--contains", sha).splitlines()]
    if not branches:
        sys.exit(f"{sha} is on no remote-tracking branch; push it first")
    remote = branches[0].split("/", 1)[0]
    return sha, https_url(git("remote", "get-url", remote).strip())


def build_image() -> modal.Image:
    toolchain = (REPO / "lean-toolchain").read_text().strip()
    return (
        modal.Image.from_registry(BASE_IMAGE, add_python="3.12")
        # The base image's entrypoint prints a banner and a missing-driver warning on CPU machines.
        .entrypoint([])
        .apt_install("ca-certificates", "git", "curl", "unzip", "make", "g++", "nasm")
        .run_commands("curl -sSf https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh"
                      " | sh -s -- -y --default-toolchain none")
        .env({"PATH": "/root/.elan/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"})
        .run_commands(f"elan toolchain install {toolchain}")
        .add_local_dir(REPO / "deps", f"{CHECKOUT}/deps", copy=True)
        .run_commands(f"cd {CHECKOUT} && TYR_DEPS_CACHE=/tmp/wheels deps/fetch.sh cuda && rm -rf /tmp/wheels deps")
    )


def sandbox(command: str, sync: str, **options) -> modal.Sandbox:
    """Start `command` in the checkout; the shell command `sync` runs every
    minute and once more when `command` exits."""
    script = (f"(while sleep 60; do {sync}; done) & syncer=$!; {command} 2>&1; status=$?; "
              f"kill $syncer; {sync}; exit $status")
    return modal.Sandbox.create("bash", "-c", script, workdir=CHECKOUT, timeout=TIMEOUT, **options)


def checkout(sha: str) -> str:
    """The command that unpacks the tree built for `sha` into the checkout. The
    image's `external/` is not in the archive. A Volume reads one large file far
    faster than thousands of small ones, so a build is stored as one tar file."""
    return f"tar -xf {BUILD}/builds/{sha}.tar -C {CHECKOUT}"


def wait(run: modal.Sandbox, label: str) -> int:
    """Print the sandbox's output and return its exit code."""
    reader = threading.Thread(target=lambda: [print(f"[{label}] {line}", end="", flush=True) for line in run.stdout])
    reader.start()
    run.wait(raise_on_termination=False)
    reader.join()
    return run.returncode if run.returncode is not None else 1


def build(sha: str, url: str, prepare: str | None, volumes: dict, **options) -> int:
    """Build `sha` from the tree of the last stored build, run `prepare`, and
    store the result as `builds/<sha>.tar`, then point `latest` at it."""
    builds = f"{BUILD}/builds"
    script = " && ".join([
        f"latest=$(cat {BUILD}/latest 2>/dev/null || true)",
        f'if [ -n "$latest" ] && [ -f {builds}/$latest.tar ]; then tar -xf {builds}/$latest.tar; fi',
        "if [ ! -d .git ]; then git init -q; fi",
        f"git fetch -q --depth 1 {url} {sha}",
        "git checkout -q --force --detach FETCH_HEAD",
        "deps/fetch.sh cuda",
        # Any target fixes the configuration; this one needs neither libTyrC nor CUDA.
        "lake -R -Kcuda=/usr/local/cuda -Kgpu=H100 build GenerateFfiHeader",
        f"lake build {os.environ.get('TYR_MODAL_TARGETS', '')}".strip(),
        *([f"({prepare})"] if prepare else []),
        f"mkdir -p {builds}",
        f"tar -cf {builds}/{sha}.tar.partial --exclude=./external --exclude=./output/cache --exclude=./output/results .",
        f"mv {builds}/{sha}.tar.partial {builds}/{sha}.tar",
        f"echo {sha} > {BUILD}/latest.partial",
        f"mv {BUILD}/latest.partial {BUILD}/latest",
        f"(cd {builds} && ls -1t | grep -v '\\.partial$' | tail -n +{KEEP_BUILDS + 1} | xargs -r rm -rf)",
    ])
    return wait(sandbox(script, f"sync {BUILD} {CACHE}", volumes=volumes, cpu=16.0, memory=65536, **options),
                "build")


def start(args) -> int:
    sha, url = checked_commit()
    app = modal.App.lookup("tyr-tests", create_if_missing=True)
    builds = modal.Volume.from_name("tyr-tests-build", create_if_missing=True)
    cache = modal.Volume.from_name("tyr-tests-cache", create_if_missing=True)
    results = modal.Volume.from_name("tyr-tests-results", create_if_missing=True)
    secrets = [modal.Secret.from_dict({"HF_TOKEN": os.environ["HF_TOKEN"]})] if "HF_TOKEN" in os.environ else []
    common = {"app": app, "image": build_image(), "secrets": secrets}

    with modal.enable_output():
        if build(sha, url, args.prepare, {BUILD: builds, CACHE: cache}, **common) != 0:
            print("building or preparing failed", file=sys.stderr)
            return 1
    for machine in args.only or MACHINES:
        device, resources = MACHINES[machine]
        command = args.command.replace("{device}", device)
        target = f"{RESULTS}/$MODAL_SANDBOX_ID"
        sync = f"mkdir -p {target} && cp -ru output/results/. {target}/ && sync {RESULTS}"
        # The pipeline's status is the command's, not tee's.
        run = sandbox(f"{checkout(sha)} && mkdir -p output/results && ({command}) 2>&1 | tee output/results/output.log;"
                      " (exit ${PIPESTATUS[0]})", sync,
                      volumes={BUILD: builds.read_only(), CACHE: cache, RESULTS: results}, **resources, **common)
        run.set_tags({"sha": sha, "machine": machine, "command": command[:250]})
        print(f"{machine}: {run.object_id}")
    return 0


def tagged(sandbox_id: str) -> tuple[modal.Sandbox, dict]:
    """The sandbox `start` created and its tags."""
    run = modal.Sandbox.from_id(sandbox_id)
    tags = run.get_tags()
    if "sha" not in tags or "machine" not in tags:
        sys.exit(f"{sandbox_id} is not a sandbox `start` created")
    return run, tags


def results(volume: modal.Volume, source: str) -> list[str]:
    """The files under `source` in the results volume, or none yet."""
    try:
        return [e.path for e in volume.listdir(source, recursive=True) if e.type == modal.volume.FileEntryType.FILE]
    except Exception:
        return []


def status(args) -> int:
    run, tags = tagged(args.id)
    code = run.poll()
    print(f"{tags['sha']} {tags['machine']}: {tags.get('command', '')}\n"
          + ("running" if code is None else f"exited {code}"))
    volume = modal.Volume.from_name("tyr-tests-results")
    log = f"{args.id}/output.log"
    if log in results(volume, args.id):
        lines = b"".join(volume.read_file(log)).decode(errors="replace").splitlines()
        print("\n".join(lines[-args.lines:]))
    return 0


def download(args) -> int:
    tagged(args.id)
    volume = modal.Volume.from_name("tyr-tests-results")
    target = REPO / "output" / "modal" / args.id
    shutil.rmtree(target, ignore_errors=True)
    copied = 0
    for path in results(volume, args.id):
        if path.endswith(".safetensors") and not args.tensors:
            continue
        local = target / Path(path).relative_to(args.id)
        local.parent.mkdir(parents=True, exist_ok=True)
        with open(local, "wb") as f:
            for chunk in volume.read_file(path):
                f.write(chunk)
        copied += 1
    print(f"{copied} files to {target}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="action", required=True)
    start_parser = commands.add_parser("start", help="build, prepare, and start the command on each machine")
    start_parser.add_argument("--prepare", help="a command run on the build, before it is stored")
    start_parser.add_argument("--only", choices=list(MACHINES), action="append", help="repeatable; default: both")
    start_parser.add_argument("command", help="the command run on each machine; {device} is cpu or cuda")
    status_parser = commands.add_parser("status", help="a run's state and the end of its output")
    status_parser.add_argument("id", help="a sandbox id `start` printed")
    status_parser.add_argument("--lines", type=int, default=20)
    download_parser = commands.add_parser("download", help="copy a run's results")
    download_parser.add_argument("id", help="a sandbox id `start` printed")
    download_parser.add_argument("--tensors", action="store_true", help="also the *.safetensors files")
    args = parser.parse_args()
    return {"start": start, "status": status, "download": download}[args.action](args)


if __name__ == "__main__":
    sys.exit(main())

"""Weight files from `manifest.json`, downloaded to `<root>/<key>/` and checked
against their sha256. A file verified for the same hash is not read again; the
record of that is one file per weight file under `.verified/`, so concurrent
runs writing a shared directory do not overwrite each other's records. Gated
repositories need `HF_TOKEN`."""

import hashlib
import json
from pathlib import Path

MANIFEST = Path(__file__).resolve().parents[1] / "manifest.json"
VERIFIED = ".verified"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(key: str, root: Path) -> Path:
    """The directory holding the verified files of manifest entry `key`;
    raises if a file cannot be downloaded or its hash differs. An entry with
    `archive` is a `.tar.gz` URL and its sha256; the directory holds the
    archive's contents without its top-level directory."""
    from huggingface_hub import hf_hub_download

    entry = json.loads(MANIFEST.read_text())["weights"][key]
    target = root / key
    if "archive" in entry:
        return fetch_archive(key, entry["archive"], entry["sha256"], target)
    for name, expected in entry["files"].items():
        path = target / name
        record = target / VERIFIED / name
        if path.exists() and record.exists() and record.read_text() == expected:
            continue
        print(f"{key}: {name}", flush=True)
        target.mkdir(parents=True, exist_ok=True)
        hf_hub_download(entry["repo"], name, revision=entry["revision"], local_dir=target)
        actual = sha256(path)
        if actual != expected:
            path.unlink()
            raise ValueError(f"{key}/{name}: sha256 {actual}, manifest {expected}")
        record.parent.mkdir(parents=True, exist_ok=True)
        record.write_text(expected)
    return target


def fetch_archive(key: str, url: str, expected: str, target: Path) -> Path:
    import shutil
    import tarfile
    import urllib.request

    record = target / VERIFIED / "archive"
    if record.exists() and record.read_text() == expected:
        return target
    print(f"{key}: {url}", flush=True)
    shutil.rmtree(target, ignore_errors=True)
    target.mkdir(parents=True)
    archive = target.with_name(target.name + ".tar.gz")
    urllib.request.urlretrieve(url, archive)
    try:
        actual = sha256(archive)
        if actual != expected:
            raise ValueError(f"{key}: sha256 {actual}, manifest {expected}")
        with tarfile.open(archive) as tar:
            members = tar.getmembers()
            top = members[0].name.split("/")[0]
            for member in members:
                member.name = member.name.removeprefix(top).lstrip("/")
            tar.extractall(target, members=[m for m in members if m.name], filter="data")
    finally:
        archive.unlink()
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(expected)
    return target

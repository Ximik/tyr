"""Checks that compare a case's `reference/` and `tyr/` outputs and return a
verdict with the measured numbers."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lib import probe

VERDICTS = ("PASS", "TIE", "FAIL", "ERROR")
CPU_LOGITS_ATOL = 1e-3


def worst(verdicts) -> str:
    return max(verdicts, key=VERDICTS.index, default="PASS")


@dataclass(frozen=True)
class LmTokens:
    """Greedy tokens must match and the forced run's logits must be within
    `logits_atol` of the reference at every step; on CPU, which runs in fp32,
    within `CPU_LOGITS_ATOL` instead. Where the tokens first differ, the case is
    a TIE if the reference's logit of tyr's token there is less than `margin`
    below its top logit and the logits are within `logits_atol`; on CPU there
    are no ties.

    Reads `tokens` from both `result.json` files, `logits` (`[batch, steps,
    vocab]`) from both tensor files and `margin` (`[batch, steps]`) from the
    reference's."""

    margin: float
    logits_atol: float
    name: str = "lm_tokens"

    def __call__(self, case_dir: Path, device: str) -> dict:
        ref, ref_tensors = probe.read(case_dir / "reference")
        tyr, tyr_tensors = probe.read(case_dir / "tyr")
        ref_tokens = np.asarray(ref["tokens"])
        tyr_tokens = np.asarray(tyr["tokens"])
        ref_logits = ref_tensors["logits"]
        tyr_logits = tyr_tensors["logits"]
        if ref_tokens.shape != tyr_tokens.shape:
            raise ValueError(f"tokens: reference {ref_tokens.shape}, tyr {tyr_tokens.shape}")
        if ref_logits.shape != tyr_logits.shape:
            raise ValueError(f"logits: reference {ref_logits.shape}, tyr {tyr_logits.shape}")

        step_diff = np.abs(ref_logits.astype(np.float64) - tyr_logits).max(axis=-1)
        max_diff = float(step_diff.max())
        limit = CPU_LOGITS_ATOL if device == "cpu" else self.logits_atol
        rows = []
        for row in range(ref_tokens.shape[0]):
            differ = np.flatnonzero(ref_tokens[row] != tyr_tokens[row])
            entry = {"max_logit_diff": float(step_diff[row].max()), "max_logit_diff_step": int(step_diff[row].argmax())}
            if differ.size == 0:
                entry["verdict"] = "PASS" if entry["max_logit_diff"] <= limit else "FAIL"
            else:
                step = int(differ[0])
                reference_token, tyr_token = int(ref_tokens[row, step]), int(tyr_tokens[row, step])
                at_step = ref_logits[row, step].astype(np.float64)
                gap = float(at_step[reference_token] - at_step[tyr_token])
                tie = device != "cpu" and gap < self.margin and max_diff <= self.logits_atol
                entry.update(
                    verdict="TIE" if tie else "FAIL",
                    step=step,
                    reference_token=reference_token,
                    tyr_token=tyr_token,
                    margin=float(ref_tensors["margin"][row, step]),
                    tyr_token_gap=gap,
                )
            rows.append(entry)
        return {"verdict": worst(r["verdict"] for r in rows), "max_logit_diff": max_diff, "rows": rows}


@dataclass(frozen=True)
class ValueCopies:
    """In each of `parts`, every value update of the tyr probe wrote in place:
    none copied its destination. Reads each part's `copies` and `copy_bytes`
    from tyr's `stats.json`."""

    parts: tuple[str, ...] = ("generate", "forced")
    name: str = "value_copies"

    def __call__(self, case_dir: Path, device: str) -> dict:
        stats = json.loads((case_dir / "tyr" / "stats.json").read_text())
        missing = [part for part in self.parts if part not in stats]
        if missing:
            raise ValueError(f"tyr timed no part {', '.join(missing)}")
        parts = {part: {"copies": stats[part]["copies"], "copy_bytes": stats[part]["copy_bytes"]}
                 for part in self.parts}
        verdict = "PASS" if all(p["copies"] == 0 for p in parts.values()) else "FAIL"
        return {"verdict": verdict, "parts": parts}


@dataclass(frozen=True)
class TensorsClose:
    """Each named tensor in both `tensors.safetensors` files has the same shape
    and differs from the reference by at most its tolerance in `atol`; on CPU,
    by at most its tolerance in `cpu_atol` where that names it."""

    atol: dict[str, float]
    cpu_atol: dict[str, float] | None = None
    name: str = "tensors"

    def __call__(self, case_dir: Path, device: str) -> dict:
        _, ref_tensors = probe.read(case_dir / "reference")
        _, tyr_tensors = probe.read(case_dir / "tyr")
        tensors = {}
        for name, atol in self.atol.items():
            if device == "cpu" and self.cpu_atol is not None:
                atol = self.cpu_atol.get(name, atol)
            ref, tyr = ref_tensors[name], tyr_tensors[name]
            if ref.shape != tyr.shape:
                raise ValueError(f"{name}: reference {ref.shape}, tyr {tyr.shape}")
            diff = float(np.abs(ref.astype(np.float64) - tyr).max())
            tensors[name] = {"verdict": "PASS" if diff <= atol else "FAIL", "max_abs_diff": diff, "atol": atol}
        return {"verdict": worst(t["verdict"] for t in tensors.values()), "tensors": tensors}


@dataclass(frozen=True)
class TensorGroupsClose:
    """For each name prefix in `atol`, the tensors whose names start with it are
    the same set in both `tensors.safetensors` files, each with the same shape
    and within the prefix's tolerance of the reference; on CPU, within its
    tolerance in `cpu_atol` where that names it. Reports the largest difference
    and the tensor it is in."""

    atol: dict[str, float]
    cpu_atol: dict[str, float] | None = None
    name: str = "tensor_groups"

    def __call__(self, case_dir: Path, device: str) -> dict:
        _, ref_tensors = probe.read(case_dir / "reference")
        _, tyr_tensors = probe.read(case_dir / "tyr")
        groups = {}
        for prefix, atol in self.atol.items():
            if device == "cpu" and self.cpu_atol is not None:
                atol = self.cpu_atol.get(prefix, atol)
            names = sorted(n for n in ref_tensors if n.startswith(prefix))
            tyr_names = sorted(n for n in tyr_tensors if n.startswith(prefix))
            if not names:
                raise ValueError(f"{prefix}: no reference tensors")
            if names != tyr_names:
                raise ValueError(f"{prefix}: reference {names}, tyr {tyr_names}")
            worst_name, worst_diff = names[0], 0.0
            for name in names:
                ref, tyr = ref_tensors[name], tyr_tensors[name]
                if ref.shape != tyr.shape:
                    raise ValueError(f"{name}: reference {ref.shape}, tyr {tyr.shape}")
                diff = float(np.abs(ref.astype(np.float64) - tyr).max())
                if diff >= worst_diff:
                    worst_name, worst_diff = name, diff
            groups[prefix] = {"verdict": "PASS" if worst_diff <= atol else "FAIL", "count": len(names),
                              "max_abs_diff": worst_diff, "in": worst_name, "atol": atol}
        return {"verdict": worst(g["verdict"] for g in groups.values()), "groups": groups}


@dataclass(frozen=True)
class FloatsClose:
    """Each named list in both `result.json` files holds float64 values as
    their IEEE-754 bit patterns (unsigned 64-bit integers); the lists have the
    same length and each value is within the name's tolerance in `atol` of the
    reference; on CPU, within its tolerance in `cpu_atol` where that names it."""

    atol: dict[str, float]
    cpu_atol: dict[str, float] | None = None
    name: str = "floats"

    def __call__(self, case_dir: Path, device: str) -> dict:
        ref, _ = probe.read(case_dir / "reference")
        tyr, _ = probe.read(case_dir / "tyr")
        fields = {}
        for key, atol in self.atol.items():
            if device == "cpu" and self.cpu_atol is not None:
                atol = self.cpu_atol.get(key, atol)
            a = np.asarray(ref[key], dtype=np.uint64).view(np.float64)
            b = np.asarray(tyr[key], dtype=np.uint64).view(np.float64)
            if a.size == 0:
                raise ValueError(f"{key}: empty in the reference")
            if a.shape != b.shape:
                fields[key] = {"verdict": "FAIL", "reference_count": int(a.size), "tyr_count": int(b.size)}
                continue
            diff = float(np.abs(a - b).max())
            fields[key] = {"verdict": "PASS" if diff <= atol else "FAIL", "max_abs_diff": diff, "atol": atol}
        return {"verdict": worst(f["verdict"] for f in fields.values()), "fields": fields}


@dataclass(frozen=True)
class IntsEqual:
    """Each named integer list in both `result.json` files is the same and not
    empty; on a difference, the first differing flat index and both values."""

    keys: tuple[str, ...]
    name: str = "ints"

    def __call__(self, case_dir: Path, device: str) -> dict:
        ref, _ = probe.read(case_dir / "reference")
        tyr, _ = probe.read(case_dir / "tyr")
        fields = {}
        for key in self.keys:
            a = np.asarray(ref[key]).ravel()
            b = np.asarray(tyr[key]).ravel()
            if a.size == 0 and b.size == 0:
                raise ValueError(f"{key}: empty in the reference and in tyr")
            entry = {"verdict": "PASS", "count": int(a.size)}
            if a.shape != b.shape:
                entry.update(verdict="FAIL", reference_count=int(a.size), tyr_count=int(b.size))
            elif (differ := np.flatnonzero(a != b)).size:
                i = int(differ[0])
                entry.update(verdict="FAIL", differing=int(differ.size), index=i,
                             reference=int(a[i]), tyr=int(b[i]))
            fields[key] = entry
        return {"verdict": worst(f["verdict"] for f in fields.values()), "fields": fields}


@dataclass(frozen=True)
class ListsEqual:
    """Each named list of integer lists or strings in both `result.json` files is
    the same, item by item; on a difference, how many items differ and, for the
    first, its index, the first differing position and both lengths."""

    keys: tuple[str, ...]
    name: str = "lists"

    def __call__(self, case_dir: Path, device: str) -> dict:
        ref, _ = probe.read(case_dir / "reference")
        tyr, _ = probe.read(case_dir / "tyr")
        fields = {}
        for key in self.keys:
            a, b = ref[key], tyr[key]
            entry = {"verdict": "PASS", "count": len(a)}
            if len(a) != len(b):
                entry.update(verdict="FAIL", reference_count=len(a), tyr_count=len(b))
            elif differ := [i for i, (x, y) in enumerate(zip(a, b)) if x != y]:
                i = differ[0]
                x, y = a[i], b[i]
                at = next((j for j, (u, v) in enumerate(zip(x, y)) if u != v), min(len(x), len(y)))
                entry.update(verdict="FAIL", differing=len(differ), item=i, position=at,
                             reference_length=len(x), tyr_length=len(y),
                             reference=x[at:at + 8], tyr=y[at:at + 8])
            fields[key] = entry
        return {"verdict": worst(f["verdict"] for f in fields.values()), "fields": fields}


@dataclass(frozen=True)
class IntsTiedWhereUnstable:
    """The integer list `key` in both `result.json` files is the same and not
    empty, except that off the CPU a difference where the reference's own
    `unstable` list (the same computation on the CPU) differs from its `key` is
    a tie."""

    key: str
    unstable: str
    name: str = "ints_tied"

    def __call__(self, case_dir: Path, device: str) -> dict:
        ref, _ = probe.read(case_dir / "reference")
        tyr, _ = probe.read(case_dir / "tyr")
        a = np.asarray(ref[self.key]).ravel()
        b = np.asarray(tyr[self.key]).ravel()
        if a.size == 0 and b.size == 0:
            raise ValueError(f"{self.key}: empty in the reference and in tyr")
        if a.shape != b.shape:
            return {"verdict": "FAIL", "reference_count": int(a.size), "tyr_count": int(b.size)}
        differ = np.flatnonzero(a != b)
        if differ.size == 0:
            return {"verdict": "PASS", "count": int(a.size)}
        unstable = np.zeros(a.shape, dtype=bool)
        if device != "cpu":
            unstable = a != np.asarray(ref[self.unstable]).ravel()
        failing = differ[~unstable[differ]]
        entry = {"count": int(a.size), "differing": int(differ.size), "unstable": int(unstable.sum())}
        if failing.size:
            i = int(failing[0])
            return {"verdict": "FAIL", **entry, "index": i, "reference": int(a[i]), "tyr": int(b[i])}
        return {"verdict": "TIE", **entry}

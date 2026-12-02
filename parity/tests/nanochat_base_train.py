"""The arithmetic of karpathy/nanochat's `scripts/base_train.py` before
training: the model of the depth, parameter counts, FLOPs per token, horizon,
batch size, learning-rate and weight-decay scaling, and the learning-rate,
Muon momentum and weight-decay schedules over all steps. The reference runs
those definitions and statements of the script itself, taken from its source,
on the case's arguments. A case holds the script's arguments (`-1` for
"unset") and `vocab_size`."""

import ast
import json
import math
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

from lib import probe
from lib.compare import FloatsClose, IntsEqual
from lib.test import Test

TEST = Test(
    name="nanochat_base_train",
    weights=None,
    reference_weights="nanochat-92d63d4",
    probe="NanoChatBaseTrain",
    devices=("cpu",),
    gpu_dtype="float32",
    cases=[f"nanochat_base_train/{c}" for c in ("d12", "d20", "d26", "d6_iterations", "d8_flops", "d5_odd")],
)

INTS = ("model_config", "scaling_params", "flops_per_token", "target_tokens", "total_batch_size", "num_iterations")
# The learning-rate warmdown is `progress + (1 - progress) * final` with
# `progress` counted from the end; tyr's `Scheduler.linear` counts from the
# start, which can differ in the last bit.
CHECKS = [IntsEqual(keys=INTS), FloatsClose(atol={
    "reference_tokens": 0.0, "batch_lr_scale": 0.0, "weight_decay": 0.0,
    "lr_multiplier": 1e-15, "muon_momentum": 0.0, "muon_weight_decay": 0.0})]


def _statements(module: ast.Module, first: str, last: str, source: str) -> str:
    """The top-level statements from the one whose source starts with `first`
    to the one whose source starts with `last`, both included."""
    body = [ast.get_source_segment(source, node) for node in module.body]
    start = next(i for i, text in enumerate(body) if text.startswith(first))
    stop = next(i for i, text in enumerate(body) if i >= start and text.startswith(last))
    return "\n".join(body[start:stop + 1])


def _bits(values) -> list[int]:
    return [struct.unpack("<Q", struct.pack("<d", v))[0] for v in values]


def reference(case, weights, device, dtype, out):
    import torch

    sys.path.insert(0, str(weights))
    from nanochat.gpt import GPT, GPTConfig

    spec = json.loads(case.read_text())
    source = (Path(weights) / "scripts" / "base_train.py").read_text()
    module = ast.parse(source)
    functions = [ast.get_source_segment(source, node) for node in module.body
                 if isinstance(node, ast.FunctionDef) and node.name in
                 ("build_model_meta", "get_lr_multiplier", "get_muon_momentum", "get_weight_decay")]
    scaling = _statements(module, "param_counts = model.num_scaling_params()", "if weight_decay_scaled !=", source)
    horizon = _statements(module, "assert args.num_iterations > 0", "total_tokens =", source)
    namespace = {"args": SimpleNamespace(**spec), "vocab_size": spec["vocab_size"], "math": math, "torch": torch,
                 "GPT": GPT, "GPTConfig": GPTConfig, "print0": lambda *a, **k: None}
    exec("\n".join(functions), namespace)
    exec("model = build_model_meta(args.depth)\n" + scaling + "\n" + horizon, namespace)
    ns = SimpleNamespace(**namespace)
    config = ns.model.config
    counts = ns.param_counts
    steps = range(ns.num_iterations)
    result = {
        "model_config": [config.sequence_len, config.vocab_size, config.n_layer, config.n_head,
                         config.n_kv_head, config.n_embd],
        "scaling_params": [counts[k] for k in ("wte", "value_embeds", "lm_head", "transformer_matrices", "scalars", "total")],
        "flops_per_token": [ns.num_flops_per_token],
        "target_tokens": [ns.target_tokens],
        "total_batch_size": [ns.total_batch_size],
        "num_iterations": [ns.num_iterations],
    }
    result |= {
        "reference_tokens": _bits([ns.D_REF]), "batch_lr_scale": _bits([ns.batch_lr_scale]),
        "weight_decay": _bits([ns.weight_decay_scaled]),
        "lr_multiplier": _bits([ns.get_lr_multiplier(i) for i in steps]),
        "muon_momentum": _bits([ns.get_muon_momentum(i) for i in steps]),
        "muon_weight_decay": _bits([ns.get_weight_decay(i) for i in steps]),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(result))


def tyr(case, weights, device, dtype, out):
    probe.run(TEST.probe, json.loads(case.read_text()), Path(weights), device, out)

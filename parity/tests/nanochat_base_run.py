"""nanochat's `scripts/base_train.py` at the manifest's commit, run on
generated shards with a small tokenizer: the script up to the optimizer's
setup builds the initial model and optimizer, saved as step 0 with upstream's
`save_checkpoint`; then the case's run resumes from step 0, and again from
step `resume_at`. tyr's `TrainNanoChat` does the same two runs from the same
initial weights. Compared: each step's smoothed loss and each validation bits
per byte as upstream prints them (six decimals), and the model after each
run."""

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from lib import nanochat, probe
from lib.compare import FloatsClose, TensorGroupsClose
from lib.test import Test

TEST = Test(
    name="nanochat_base_run",
    weights=None,
    reference_weights="nanochat-92d63d4",
    probe="NanoChatBaseRun",
    devices=("cpu",),
    gpu_dtype="float32",
    cases=["nanochat_base_run/small"],
    env="nanochat",
)

# Parameters: upstream with and without `torch.compile` differs by up to 1.5e-4
# in the block matrices, 3e-3 in the value embeddings, 9e-3 in `x0_lambdas` and
# 0.11 in `backout_lambda`, whose gradient is near zero while the output
# projections start at zero and whose AdamW steps (lr 0.2) are nearly
# `lr * sign(g)`.
PARAM_ATOL = {"transformer.h.": 1e-3, "transformer.wte": 1e-2, "value_embeds": 1e-2, "lm_head": 1e-2,
              "resid_lambdas": 2e-2, "x0_lambdas": 2e-2, "smear": 2e-2, "backout_lambda": 0.25}
CHECKS = [FloatsClose(atol={"loss_full": 1e-5, "bpb_full": 1e-5, "loss_resumed": 1e-5, "bpb_resumed": 1e-5}),
          TensorGroupsClose(atol={f"param.{run}.{p}": a for run in ("full", "resumed") for p, a in PARAM_ATOL.items()})]

RUNNER = "import sys, types, runpy; sys.modules['wandb'] = types.ModuleType('wandb'); " \
         "sys.argv = ['base_train.py'] + sys.argv[1:]; runpy.run_path('scripts/base_train.py', run_name='__main__')"


def bits(values):
    import struct
    return [struct.unpack("<Q", struct.pack("<d", v))[0] for v in values]


def base_train(source: Path, base: Path, args: list[str], runner: str = RUNNER) -> str:
    env = os.environ | {"NANOCHAT_BASE_DIR": str(base), "NANOCHAT_DTYPE": "float32", "PYTHONPATH": str(source)}
    for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE"):
        env.pop(key, None)
    done = subprocess.run([sys.executable, "-c", runner, *args], cwd=source, env=env,
                          capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"base_train.py failed:\n{done.stdout}\n{done.stderr}")
    return done.stdout


def parse(log: str) -> tuple[list[float], list[float]]:
    losses = [float(m) for m in re.findall(r"^step \d+/\d+ \(.*?\) \| loss: ([0-9.]+)", log, re.M)]
    bpbs = [float(m) for m in re.findall(r"^Step \d+ \| Validation bpb: ([0-9.]+)", log, re.M)]
    return losses, bpbs


INITIAL = """
import sys, types
sys.modules['wandb'] = types.ModuleType('wandb')
sys.argv = ['base_train.py'] + sys.argv[1:]
source = open('scripts/base_train.py').read()
setup = source[:source.index('# GradScaler for fp16 training')]
exec(compile(setup, 'scripts/base_train.py', 'exec'))
from nanochat.checkpoint_manager import save_checkpoint
meta = {'step': 0, 'val_bpb': None, 'model_config': model_config_kwargs, 'user_config': user_config,
        'device_batch_size': args.device_batch_size, 'max_seq_len': args.max_seq_len,
        'total_batch_size': total_batch_size, 'dataloader_state_dict': None,
        'loop_state': {'min_val_bpb': float('inf'), 'smooth_train_loss': 0, 'total_training_time': 0}}
save_checkpoint(checkpoint_dir, 0, orig_model.state_dict(), optimizer.state_dict(), meta)
"""


def reference(case, weights, device, dtype, out):
    import torch
    from safetensors.torch import save_file

    spec = json.loads(case.read_text())
    source = Path(weights)
    out.mkdir(parents=True, exist_ok=True)
    data = nanochat.documents(spec["files"], spec["row_groups_per_file"], spec["docs_per_row_group"], spec["seed"])
    nanochat.write_shards(out, data)
    nanochat.train_tokenizer(source, out, [d for g in data for docs in g for d in docs], spec["vocab_size"])
    args = spec["args"]
    ckpt = out / "base_checkpoints" / "d2"
    base_train(source, out, args, INITIAL)
    init = torch.load(ckpt / "model_000000.pt", map_location="cpu")
    initial = out / "initial"
    initial.mkdir()
    save_file({k: v.contiguous() for k, v in init.items()}, str(initial / "model_000000.safetensors"))
    shutil.copy(ckpt / "meta_000000.json", initial / "meta_000000.json")

    full = parse(base_train(source, out, args + ["--resume-from-step", "0"]))
    full_model = torch.load(ckpt / f"model_{6:06d}.pt", map_location="cpu")
    resumed = parse(base_train(source, out, args + ["--resume-from-step", str(spec["resume_at"])]))
    resumed_model = torch.load(ckpt / f"model_{6:06d}.pt", map_location="cpu")
    result = {"loss_full": bits(full[0]), "bpb_full": bits(full[1]),
              "loss_resumed": bits(resumed[0]), "bpb_resumed": bits(resumed[1])}
    (out / "result.json").write_text(json.dumps(result))
    save_file({f"param.full.{k}": v.float() for k, v in full_model.items()}
              | {f"param.resumed.{k}": v.float() for k, v in resumed_model.items()},
              str(out / "tensors.safetensors"))


def tyr(case, weights, device, dtype, out):
    spec = json.loads(case.read_text())
    ref = out.parent / "reference"
    out.mkdir(parents=True, exist_ok=True)
    shutil.copytree(ref / "base_data_climbmix", out / "base_data_climbmix")
    shutil.copytree(ref / "tokenizer", out / "tokenizer")
    ckpt = out / "base_checkpoints" / "d2"
    ckpt.mkdir(parents=True)
    shutil.copy(ref / "initial" / "model_000000.safetensors", ckpt)
    meta = json.loads((ref / "initial" / "meta_000000.json").read_text())
    loop = meta["loop_state"]
    loop["min_val_bpb"] = None if loop["min_val_bpb"] == float("inf") else loop["min_val_bpb"]
    (ckpt / "meta_000000.json").write_text(json.dumps(meta))
    os.environ["NANOCHAT_BASE_DIR"] = str(out)
    probe.run(TEST.probe, {"args": spec["args"], "resume_at": spec["resume_at"], "steps": 6}, Path(""), device, out)

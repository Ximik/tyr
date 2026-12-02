"""nanochat's `scripts/chat_rl.py` at the manifest's commit, from
`lib/nanochat.py`'s model saved as an SFT checkpoint, on generated GSM8K rows
in the hub's parquet layout. The reference's `Engine.generate_batch` returns
completions drawn by the test (random tokens, half of them ending in the
answer's `#### 7`) so that rewards differ within each example; tyr is given
the same draws and the reference's row order. Compared: each pass's loss and
pass@k as upstream prints them, each step's mean reward, and the saved
model."""

import json
import os
import random
import re
from pathlib import Path

from lib import nanochat, probe
from lib.compare import FloatsClose, TensorGroupsClose
from lib.test import Test
from tests.nanochat_base_run import base_train, bits
from tests.nanochat_tasks import write_hub

TEST = Test(
    name="nanochat_rl",
    weights=None,
    reference_weights="nanochat-92d63d4",
    probe="NanoChatRL",
    devices=("cpu",),
    gpu_dtype="float32",
    cases=["nanochat_rl/small"],
    env="nanochat",
)

# Upstream prints the loss with six decimals and pass@k with four.
# `backout_lambda`: on this case its first-step gradient is about 1e-6 against
# 0.3 for the other scalars, and reversing the rows of the batch changes it by
# 46% in float32; AdamW makes each of its two steps about `lr` (0.1) whatever
# that gradient's size. `value_embeds`: on Modal's CPU it differs by 8.6e-5,
# here by 1e-6.
CHECKS = [FloatsClose(atol={"loss": 6e-7, "pass_at_k": 6e-5, "reward": 0.0}),
          TensorGroupsClose(atol={"param.backout_lambda": 0.2, "param.transformer": 1e-5, "param.lm_head": 1e-5,
                                  "param.value_embeds": 1e-3, "param.resid_lambdas": 1e-5, "param.x0_lambdas": 1e-5,
                                  "param.smear": 1e-5})]

RL = """
import json, os, random, sys, types, runpy
sys.modules['wandb'] = types.ModuleType('wandb')
from nanochat.engine import Engine
draws = []
rng = random.Random(int(os.environ['DRAW_SEED']))
def generate_batch(self, tokens, num_samples=1, max_tokens=None, **kwargs):
    answer = self.tokenizer.encode(' #### 7')
    specials = {self.tokenizer.encode_special(s) for s in self.tokenizer.get_special_tokens()}
    ordinary = [i for i in range(self.tokenizer.get_vocab_size()) if i not in specials]
    results, masks = [], []
    for _ in range(num_samples):
        body = [rng.choice(ordinary) for _ in range(rng.randint(1, max_tokens - len(answer)))]
        body = body + answer if rng.random() < 0.5 else body
        results.append(list(tokens) + body)
        masks.append([0] * len(tokens) + [1] * len(body))
    draws.append({'prompt': list(tokens), 'sequences': results, 'masks': masks})
    return results, masks
Engine.generate_batch = generate_batch
sys.argv = ['chat_rl.py'] + sys.argv[1:]
try:
    runpy.run_path('scripts/chat_rl.py', run_name='__main__')
finally:
    open(os.environ['DRAWS'], 'w').write(json.dumps(draws))
"""

ORDERS = """
import json
from tasks.gsm8k import GSM8K
print(json.dumps({'train': [int(i) for i in GSM8K(subset='main', split='train').ds.permutation],
                  'test': [int(i) for i in GSM8K(subset='main', split='test').ds.permutation]}))
"""


def rows(n: int, rng: random.Random) -> list[dict]:
    return [{"question": f"She had {rng.randint(1, 5)} apples and got some more. How many?",
             "answer": f"Count <<3+4=7>>7 apples.\n#### 7"} for _ in range(n)]


def reference(case, weights, device, dtype, out):
    import torch
    from safetensors.torch import save_file

    spec = json.loads(case.read_text())
    source = Path(weights)
    out.mkdir(parents=True, exist_ok=True)
    os.environ["NANOCHAT_BASE_DIR"] = str(out)
    os.environ["NANOCHAT_DTYPE"] = "float32"
    tok = nanochat.train_tokenizer(source, out, spec["corpus"] * spec["corpus_repeat"], spec["vocab_size"])
    rng = random.Random(spec["seed"])
    for split, n in (("train", spec["train_rows"]), ("test", spec["test_rows"])):
        write_hub(out, {"repo": "openai/gsm8k", "subset": "main", "split": split, "shards": [rows(n, rng)]})
    config = spec["config"] | {"vocab_size": tok.get_vocab_size()}
    case_file = out / "case.json"
    case_file.write_text(json.dumps({"config": config, "tokens": [[0]], "targets": [[0]]}))
    _, model, _, _ = nanochat.model(case_file, weights, device, dtype)
    from nanochat.checkpoint_manager import save_checkpoint
    sft = out / "chatsft_checkpoints" / "d2"
    meta = {"step": 0, "val_bpb": None, "model_config": config, "user_config": {}}
    save_checkpoint(str(sft), 0, model.state_dict(), None, meta)
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(sft / "model_000000.safetensors"))

    orders = base_train(source, out, [], ORDERS)
    (out / "orders.json").write_text(orders.strip().splitlines()[-1])
    os.environ["DRAWS"] = str(out / "draws.json")
    os.environ["DRAW_SEED"] = str(spec["seed"])
    log = base_train(source, out, spec["args"], RL)
    losses = [float(m) for m in re.findall(r"^Step \d+/\d+ \| Example step \d+ \| Pass \d+ \| loss: (-?[0-9.]+)", log, re.M)]
    rewards = [float(m) for m in re.findall(r"^Step \d+/\d+ \| Average reward: (\S+) \|", log, re.M)]
    passk = [float(m) for line in re.findall(r"^Step \d+ \| (Pass@.*)$", log, re.M)
             for m in re.findall(r"Pass@\d+: ([0-9.]+)", line)]
    (out / "result.json").write_text(json.dumps({"loss": bits(losses), "reward": bits(rewards), "pass_at_k": bits(passk)}))
    rl = out / "chatrl_checkpoints" / "d2"
    last = max(int(p.stem.split("_")[1]) for p in rl.glob("model_*.pt"))
    final = torch.load(rl / f"model_{last:06d}.pt", map_location="cpu")
    save_file({f"param.{k}": v.float().contiguous() for k, v in final.items()}, str(out / "tensors.safetensors"))


def tyr(case, weights, device, dtype, out):
    import shutil

    spec = json.loads(case.read_text())
    ref = out.parent / "reference"
    out.mkdir(parents=True, exist_ok=True)
    shutil.copytree(ref / "tokenizer", out / "tokenizer")
    shutil.copytree(ref / "task_data", out / "task_data")
    sft = out / "chatsft_checkpoints" / "d2"
    sft.mkdir(parents=True)
    shutil.copy(ref / "chatsft_checkpoints" / "d2" / "model_000000.safetensors", sft)
    shutil.copy(ref / "chatsft_checkpoints" / "d2" / "meta_000000.json", sft)
    orders = json.loads((ref / "orders.json").read_text())
    os.environ["NANOCHAT_BASE_DIR"] = str(out)
    request = {"args": spec["args"], "train": orders["train"], "test": orders["test"],
               "draws": json.loads((ref / "draws.json").read_text())}
    probe.run(TEST.probe, request, Path(""), device, out)

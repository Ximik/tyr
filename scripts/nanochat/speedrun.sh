#!/usr/bin/env bash
# nanochat's runs/speedrun.sh with tyr's executables: pretraining shards,
# tokenizer, base model and its evaluation, SFT and its evaluation, on one
# node of NPROC_PER_NODE GPUs (8 by default). Unlike upstream: no FP8 and no
# tok_eval; the compute dtype is NANOCHAT_DTYPE (bfloat16 by default).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
export NANOCHAT_DTYPE="${NANOCHAT_DTYPE:-bfloat16}"
mkdir -p "$NANOCHAT_BASE_DIR"
NPROC="${NPROC_PER_NODE:-8}"
BIN=.lake/build/bin
RUN=(torchrun --standalone --nproc_per_node="$NPROC" --no_python)

lake build NanoChatDataset NanoChatTokTrain TrainNanoChat NanoChatBaseEval NanoChatSFT NanoChatEval

"$BIN/NanoChatDataset" -n 8
"$BIN/NanoChatDataset" -n 170 &
DATASET_DOWNLOAD_PID=$!
"$BIN/NanoChatTokTrain"
echo "Waiting for dataset download to complete..."
wait "$DATASET_DOWNLOAD_PID"

"${RUN[@]}" "$BIN/TrainNanoChat" --device-type cuda --dtype "$NANOCHAT_DTYPE" --depth=24 \
  --target-param-data-ratio=8 --device-batch-size=16
"${RUN[@]}" "$BIN/NanoChatBaseEval" --device-type cuda --device-batch-size=16
"${RUN[@]}" "$BIN/NanoChatSFT" --device-type cuda --dtype "$NANOCHAT_DTYPE"
"${RUN[@]}" "$BIN/NanoChatEval" -i sft --device-type cuda

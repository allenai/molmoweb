#!/usr/bin/env bash
# Train one config. Run the same command on every node; for multi-node set NNODES, NODE_RANK, MASTER_ADDR, MASTER_PORT.
#   WORK_DIR=/path/to/work bash train.sh configs/9B_stage1.yaml
set -euo pipefail
: "${WORK_DIR:?set WORK_DIR}"
[ $# -eq 1 ] || { echo "usage: train.sh CONFIG.yaml"; exit 1; }
source "$WORK_DIR/venv/bin/activate"

export SFT_DIR="$(cd "$(dirname "$0")" && pwd)"   # the configs' deepspeed files live here
export LOGITS_ON_LABELS="${LOGITS_ON_LABELS:-1}"   # from llamafactory.patch: same loss, needed to fit 80 GB GPUs

# Expand ${WORK_DIR} and ${SFT_DIR} in the config.
mkdir -p "$WORK_DIR/configs"
CONFIG="$WORK_DIR/configs/$(basename "$1")"
python -c 'import os, sys; open(sys.argv[2], "w").write(os.path.expandvars(open(sys.argv[1]).read()))' "$1" "$CONFIG.$$"
mv "$CONFIG.$$" "$CONFIG"

export FORCE_TORCHRUN=1 NNODES="${NNODES:-1}" NODE_RANK="${NODE_RANK:-0}"
export MASTER_ADDR="${MASTER_ADDR:-localhost}" MASTER_PORT="${MASTER_PORT:-29500}"
export DS_BUILD_OPS=0   # DeepSpeed 0.19.2 also runs `nvcc -V` at import: install nvcc if it is missing

cd "$WORK_DIR/LlamaFactory"
llamafactory-cli train "$CONFIG"

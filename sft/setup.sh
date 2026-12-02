#!/usr/bin/env bash
# LlamaFactory at the commit we trained with (plus llamafactory.patch), and a venv with the exact package versions.
#   WORK_DIR=/path/to/work bash setup.sh            # Blackwell / CUDA 13 (requirements.txt)
#   WORK_DIR=/path/to/work bash setup.sh hopper     # H100 / CUDA 12.8 (requirements_hopper.txt)
set -euo pipefail
: "${WORK_DIR:?set WORK_DIR}"
HERE="$(cd "$(dirname "$0")" && pwd)"
LF_COMMIT=9c0b4b38357262e53baca2b26f00499a5c243c56
REQ="$HERE/requirements.txt"; [ "${1:-}" = hopper ] && REQ="$HERE/requirements_hopper.txt"

[ -d "$WORK_DIR/LlamaFactory" ] || git clone https://github.com/hiyouga/LlamaFactory.git "$WORK_DIR/LlamaFactory"
git -C "$WORK_DIR/LlamaFactory" checkout -q "$LF_COMMIT"
# Two small additions used by the runs: a fix for transformers 5.6.0's flash_attention_2 (flash_attn: fa2) and
# LOGITS_ON_LABELS (logits only where the next token is supervised; same loss, less memory). See the patch.
git -C "$WORK_DIR/LlamaFactory" apply --reverse --check "$HERE/llamafactory.patch" 2>/dev/null \
  || git -C "$WORK_DIR/LlamaFactory" apply "$HERE/llamafactory.patch"   # skipped when already applied

command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; source "$HOME/.local/bin/env"; }
uv venv --seed --python 3.12 "$WORK_DIR/venv"
# The requirements are a full freeze, so install without resolving.
uv pip install --python "$WORK_DIR/venv/bin/python" --no-deps --index-strategy unsafe-best-match -r "$REQ"
uv pip install --python "$WORK_DIR/venv/bin/python" --no-deps -e "$WORK_DIR/LlamaFactory"
echo "ready: source $WORK_DIR/venv/bin/activate"

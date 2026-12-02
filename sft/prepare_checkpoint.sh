#!/usr/bin/env bash
# Make a trained checkpoint servable: LlamaFactory saves its own chat template and no image/video preprocessor configs.
# Serving such a checkpoint as is gives wrong prompts and image sizes (scores drop by 15+ points), so this copies in
# chat_template.jinja (the template the model was trained with) and the base model's preprocessor configs.
# The original chat template is kept as chat_template.jinja.llamafactory_orig.
#   bash prepare_checkpoint.sh $WORK_DIR/checkpoints/9B_stage2/checkpoint-3521 Qwen/Qwen3.5-9B
set -euo pipefail
[ $# -eq 2 ] || { echo "usage: prepare_checkpoint.sh CHECKPOINT_DIR BASE_MODEL (HF id or local dir)"; exit 1; }
CKPT=$1; BASE=$2
HERE="$(cd "$(dirname "$0")" && pwd)"
if [ ! -d "$BASE" ]; then
  BASE=$(python -c 'import sys; from huggingface_hub import snapshot_download as s; print(s(sys.argv[1], allow_patterns=["*preprocessor_config.json"]))' "$BASE")
fi
[ -f "$CKPT/chat_template.jinja.llamafactory_orig" ] || cp "$CKPT/chat_template.jinja" "$CKPT/chat_template.jinja.llamafactory_orig"
cp "$HERE/chat_template.jinja" "$CKPT/chat_template.jinja"
cp "$BASE/preprocessor_config.json" "$BASE/video_preprocessor_config.json" "$CKPT/"
echo "ready to serve: $CKPT"

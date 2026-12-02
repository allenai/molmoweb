# Qwen3.5-4B (Qwen3_5ForConditionalGeneration): same layout as qwen3.5-9B.sh with 4B sizes and
# tied input/output embeddings. Values read from the HF config's text_config.
# Same bridge-mode caveats as qwen3.5-9B.sh.
MODEL_ARGS=(
   --spec "slime_plugins.models.qwen3_5" "get_qwen3_5_spec"

   --disable-bias-linear
   --qk-layernorm
   --group-query-attention
   --num-attention-heads 16
   --num-query-groups 4
   --kv-channels 256
   --num-layers 32
   --hidden-size 2560
   --ffn-hidden-size 9216
   --use-gated-attention

   --normalization RMSNorm
   --apply-layernorm-1p
   --position-embedding-type rope
   --norm-epsilon 1e-6
   --rotary-percent 0.25
   --swiglu
   --vocab-size 248320

   --rotary-base 10000000

   # qwen3.5 specific
   --attention-output-gate
)

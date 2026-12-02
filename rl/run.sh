#!/usr/bin/env bash
# Online RL for a MolmoWeb checkpoint: slime GRPO, Browser-Use cloud browsers, LLM-judge reward.
#
# Run the same command on every node (NODE_RANK 0 trains, the others join its Ray cluster):
#   MODEL_PATH=/path/to/hf_checkpoint SAVE_DIR=/path/to/run \
#   BROWSER_USE_API_KEY=... OPENAI_API_KEY=... bash rl/run.sh
#
# Every setting below can be overridden from the environment. Re-running with the same SAVE_DIR
# resumes from its latest checkpoint.
set -euo pipefail

RL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${RL_ROOT}"
export MOLMOWEB_ROOT="$(dirname "${RL_ROOT}")"

MODEL_PATH="${MODEL_PATH:?MODEL_PATH (HF checkpoint dir) is required}"
SAVE_DIR="${SAVE_DIR:?SAVE_DIR is required}"
MODEL_CONFIG="${MODEL_CONFIG:-qwen3.5-9B}"            # model_configs/<name>.sh
TRAIN_DATA="${TRAIN_DATA:-allenai/molmoweb2-rl-tasks}" # HF dataset id or parquet: prompt, metadata{task_id, task, start_url}
MEGATRON_PATH="${MEGATRON_PATH:-/root/Megatron-LM}"
: "${BROWSER_USE_API_KEY:?}" "${OPENAI_API_KEY:?}"

# ---- RL ----
NUM_ROLLOUT="${NUM_ROLLOUT:-840}"                  # train steps (absolute: a resumed run stops here too)
MAX_STEPS="${MAX_STEPS:-50}"                       # browser actions per episode
ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-20}"     # tasks per train step
N_SAMPLES_PER_PROMPT="${N_SAMPLES_PER_PROMPT:-18}" # episodes started per task (GRPO group)
GROUP_KEEP_FIRST="${GROUP_KEEP_FIRST:-16}"         # train on the first k to finish, cancel the rest; 0 = all
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-1200}"     # turns per optimizer step
LR="${LR:-5e-7}"
KL_LOSS_COEF="${KL_LOSS_COEF:-0}"                  # KL penalty to MODEL_PATH; 0 = off
TEMPERATURE="${TEMPERATURE:-0.8}"
MAX_RESPONSE_LEN="${MAX_RESPONSE_LEN:-1024}"       # tokens per model turn
SAVE_INTERVAL="${SAVE_INTERVAL:-10}"               # Megatron checkpoint every N steps
SAVE_HF_INTERVAL="${SAVE_HF_INTERVAL:-50}"         # HF weights to SAVE_DIR/hf/step_N every N steps (a multiple of SAVE_INTERVAL)
export ROLLOUT_TASK_TIMEOUT="${ROLLOUT_TASK_TIMEOUT:-540}"                  # seconds per episode
export BROWSER_USE_SESSION_TIMEOUT_MIN="${BROWSER_USE_SESSION_TIMEOUT_MIN:-20}"
export JUDGE_MODEL="${JUDGE_MODEL:-gpt-6-luna}"

# ---- Cluster: SGLang on ROLLOUT_NUM_GPUS GPUs, Megatron on the rest; rollouts stream during training ----
NUM_NODES="${NUM_NODES:-1}"
NODE_RANK="${NODE_RANK:-0}"
NUM_GPUS="${NUM_GPUS:-8}"                          # per node
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"            # NODE_RANK 0's IP when NUM_NODES > 1
ROLLOUT_NUM_GPUS="${ROLLOUT_NUM_GPUS:-$(( NUM_NODES > 1 ? NUM_GPUS : NUM_GPUS / 2 ))}"
TP_SIZE="${TP_SIZE:-2}"
STREAM_SHARDS="${STREAM_SHARDS:-8}"                # rollout worker processes
STREAM_INFLIGHT_GROUPS="${STREAM_INFLIGHT_GROUPS:-32}"
SGLANG_CONCURRENCY="${SGLANG_CONCURRENCY:-128}"    # requests per engine
ACTOR_GPUS=$((NUM_NODES * NUM_GPUS - ROLLOUT_NUM_GPUS))
if [ "${NUM_NODES}" -gt 1 ]; then
  [ $((ACTOR_GPUS % NUM_GPUS)) -eq 0 ] || { echo "with several nodes the trainer must fill whole nodes"; exit 1; }
  ACTOR_NODES=$((ACTOR_GPUS / NUM_GPUS)); ACTOR_GPUS_PER_NODE="${NUM_GPUS}"
else
  ACTOR_NODES=1; ACTOR_GPUS_PER_NODE="${ACTOR_GPUS}"
fi

# ---- Ray ----
export MASTER_ADDR PYTHONPATH="${RL_ROOT}:${MEGATRON_PATH}"
RAY_ARGS=(--num-gpus "${NUM_GPUS}" --disable-usage-stats)
ray stop --force >/dev/null 2>&1 || true
if [ "${NODE_RANK}" != "0" ]; then
  until ray start --address "${MASTER_ADDR}:6379" "${RAY_ARGS[@]}"; do sleep 15; done
  while ray status --address "${MASTER_ADDR}:6379" >/dev/null 2>&1; do sleep 60; done
  exit 0
fi
# SGLang's fused Qwen3.5 norm+rope kernel drops the 2-D rotary positions of image tokens.
python patch_sglang_qwen35_mrope.py
ray start --head --node-ip-address "${MASTER_ADDR}" "${RAY_ARGS[@]}"
until [ "$(python -c "import ray; ray.init(address='auto', log_to_driver=False); print(int(ray.cluster_resources().get('GPU', 0)))" 2>/dev/null)" = "$((NUM_NODES * NUM_GPUS))" ]; do
  echo "waiting for $((NUM_NODES * NUM_GPUS)) GPUs to join Ray"; sleep 15
done

# ---- train.py ----
mkdir -p "${SAVE_DIR}"
[ -f "${TRAIN_DATA}" ] || TRAIN_DATA="$(python -c 'import sys; from huggingface_hub import hf_hub_download
print(hf_hub_download(sys.argv[1], "data/train.parquet", repo_type="dataset"))' "${TRAIN_DATA}")"
LOAD="${MODEL_PATH}"
[ -f "${SAVE_DIR}/latest_checkpointed_iteration.txt" ] && LOAD="${SAVE_DIR}"
source "model_configs/${MODEL_CONFIG}.sh"   # sets MODEL_ARGS
ARGS=(
  "${MODEL_ARGS[@]}"
  --hf-checkpoint "${MODEL_PATH}" --load "${LOAD}" --save "${SAVE_DIR}" --save-interval "${SAVE_INTERVAL}" --async-save
  --save-hf "${SAVE_DIR}/hf/step_{step}"
  # data and rollout: streaming groups, one Sample per model turn (molmoweb_rl/rollout.py)
  --prompt-data "${TRAIN_DATA}" --input-key prompt --rollout-shuffle
  --data-source-path "${RL_ROOT}/slime/rollout/data_source.py:RolloutDataSourceWithBuffer"
  --rollout-function-path slime.rollout.streaming_rollout.generate_rollout
  --custom-generate-function-path molmoweb_rl.rollout.generate
  --dynamic-sampling-filter-path slime.rollout.filter_hub.dynamic_sampling_filters.check_reward_nonempty_nonzero_std
  --use-fault-tolerance --rollout-health-check-interval 30 --rollout-health-check-timeout 30 --rollout-health-check-first-wait 180
  --max-steps "${MAX_STEPS}" --num-rollout "${NUM_ROLLOUT}"
  --rollout-batch-size "${ROLLOUT_BATCH_SIZE}" --n-samples-per-prompt "${N_SAMPLES_PER_PROMPT}"
  --global-batch-size "${GLOBAL_BATCH_SIZE}"
  --rollout-max-response-len "${MAX_RESPONSE_LEN}" --rollout-max-context-len 32768
  --rollout-temperature "${TEMPERATURE}" --rollout-top-p 1.0 --seed 1234
  # GRPO with per-token loss and truncated importance sampling against the SGLang log-probs
  --advantage-estimator grpo --ppo-epochs 1 --eps-clip 0.2 --eps-clip-high 0.28
  --kl-coef 0 --kl-loss-coef "${KL_LOSS_COEF}" --kl-loss-type low_var_kl --entropy-coef 0
  --use-tis --tis-clip 2.0 --calculate-per-token-loss
  --optimizer adam --lr "${LR}" --lr-decay-style constant --weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.98
  --use-precision-aware-optimizer --no-check-for-nan-in-loss-and-grad
  # Megatron; Qwen3.5's linear-attention layers cannot take packed sequences, hence bshd
  --train-backend megatron --megatron-to-hf-mode bridge
  --tensor-model-parallel-size "${TP_SIZE}" --sequence-parallel --pipeline-model-parallel-size 1
  --context-parallel-size 1 --expert-model-parallel-size 1 --expert-tensor-parallel-size 1
  --micro-batch-size 2 --qkv-format bshd --attention-backend auto --attention-dropout 0.0 --hidden-dropout 0.0
  --moe-token-dispatcher-type alltoall
  --recompute-granularity full --recompute-method uniform --recompute-num-layers 1 --distributed-timeout-minutes 60
  --actor-num-nodes "${ACTOR_NODES}" --actor-num-gpus-per-node "${ACTOR_GPUS_PER_NODE}" --rollout-num-gpus "${ROLLOUT_NUM_GPUS}"
  --train-env-vars "{\"PYTORCH_CUDA_ALLOC_CONF\":\"expandable_segments:True\",\"SLIME_BSHD_TOKEN_BUDGET\":\"32768\",\"SLIME_RESPONSE_ONLY_LOGITS\":\"1\",\"SLIME_TE_NO_FUSED\":\"1\",\"SLIME_SAVE_HF_INTERVAL\":\"${SAVE_HF_INTERVAL}\"}"
  # SGLang
  --rollout-num-gpus-per-engine 1 --sglang-mem-fraction-static 0.85 --sglang-chunked-prefill-size 8192
  --sglang-server-concurrency "${SGLANG_CONCURRENCY}" --sglang-max-running-requests "${SGLANG_CONCURRENCY}"
  --sglang-mm-attention-backend triton_attn --sglang-log-level warning --sglang-log-level-http warning
)
[ "${KL_LOSS_COEF}" != "0" ] && ARGS+=(--use-kl-loss --ref-load "${MODEL_PATH}")
[ "${LOAD}" = "${SAVE_DIR}" ] && ARGS+=(--override-opt_param-scheduler)
if [ -n "${WANDB_API_KEY:-}" ]; then
  # one W&B run per SAVE_DIR, resumed across restarts
  [ -s "${SAVE_DIR}/wandb_run_id" ] || python -c "import uuid; print(uuid.uuid4().hex[:8], end='')" > "${SAVE_DIR}/wandb_run_id"
  ARGS+=(--use-wandb --wandb-project "${WANDB_PROJECT:-molmoweb-rl}" --wandb-group "$(basename "${SAVE_DIR}")"
         --wandb-key "${WANDB_API_KEY}" --wandb-dir "${SAVE_DIR}/wandb" --disable-wandb-random-suffix
         --wandb-run-id "$(cat "${SAVE_DIR}/wandb_run_id")")
  [ -n "${WANDB_ENTITY:-}" ] && ARGS+=(--wandb-team "${WANDB_ENTITY}")
fi

# Ray workers take their environment from here.
RUNTIME_ENV=$(python - <<EOF
import json, os
env = {k: os.environ[k] for k in ["PYTHONPATH", "MOLMOWEB_ROOT", "MASTER_ADDR", "BROWSER_USE_API_KEY", "OPENAI_API_KEY",
                                  "JUDGE_MODEL", "ROLLOUT_TASK_TIMEOUT", "BROWSER_USE_SESSION_TIMEOUT_MIN"]}
env.update(
    CUDA_DEVICE_MAX_CONNECTIONS="1", no_proxy="127.0.0.1,${MASTER_ADDR}", SGLANG_VLM_CACHE_SIZE_MB="0",
    SLIME_LAZY_PIXELS="1", SLIME_STREAM_PREFETCH="1", SLIME_GROUP_KEEP_FIRST="${GROUP_KEEP_FIRST}",
    SLIME_STREAM_SHARDS="${STREAM_SHARDS}", SLIME_STREAM_INFLIGHT_GROUPS="${STREAM_INFLIGHT_GROUPS}",
    SLIME_STREAM_MIN_INFLIGHT_GROUPS=str(${STREAM_INFLIGHT_GROUPS} * 3 // 4),
    SLIME_STREAM_MAX_READY_GROUPS=str((${ROLLOUT_BATCH_SIZE} * 6 + 4) // 5),  # drop finished groups beyond ~1.2 batches
    SLIME_STREAM_MAX_VERSION_LAG="6",                                         # and episodes > 6 weight updates old
)
print(json.dumps({"env_vars": env}))
EOF
)
mkdir -p "${SAVE_DIR}/run_config"
cp "${RL_ROOT}/run.sh" "${SAVE_DIR}/run_config/run.sh"
export no_proxy=127.0.0.1
ray job submit --address=http://127.0.0.1:8265 --runtime-env-json="${RUNTIME_ENV}" -- python3 train.py "${ARGS[@]}"

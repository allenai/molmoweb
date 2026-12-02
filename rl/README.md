# MolmoWeb2 Online RL

The reinforcement-learning code from [Ai2](https://allenai.org)'s MolmoWeb2 release. It trains a
MolmoWeb2 checkpoint with GRPO on live websites: each step plays browser episodes with the current
policy, scores them with an LLM judge, and updates the model on every turn of every episode. The
defaults in `run.sh` are the recipe we use for MolmoWeb2.

## How it works

- **Episodes** are MolmoWeb's own evaluation loop (`utils/eval_utils/episode.py`,
  `utils/envs.BrowserUseEnv`, `agent/molmoweb2_vllm.py`), so the policy is trained on exactly the
  prompt it is evaluated with. Only the model call changes: it goes through SGLang and is recorded
  for training (`molmoweb_rl/rollout.py`).
- **Reward** (`molmoweb_rl/judge.py`): an OpenAI model reads the task, every action and the last 8
  screenshots, and returns 1 (completed) or 0. Three turns in a row without a valid tool call give -1.
  Episodes cut short by the browser, a timeout or an unreachable judge are dropped, not scored.
- **Training**: GRPO over groups of episodes per task, one sample per model turn, per-token loss and
  truncated importance sampling against the SGLang log-probs. Groups where every episode got the same
  reward carry no signal and are skipped.
- **Asynchronous**: SGLang serves the policy on its own GPUs and keeps playing episodes while
  Megatron trains; new weights are pushed to SGLang after every step.
- **Stack**: [slime](https://github.com/THUDM/slime) (Megatron + SGLang), vendored here
  (see [Credits](#credits)); browsers from [Browser-Use](https://browser-use.com) cloud.

## Requirements

- **GPUs**: NVIDIA, 8 per node. One node runs the 4B and 9B models (half serves, half trains);
  with several nodes, whole nodes serve and whole nodes train.
- **API keys**: `BROWSER_USE_API_KEY` (cloud browsers) and `OPENAI_API_KEY` (judge). With the
  defaults each step runs 360 browser episodes (20 tasks × 18) and as many judge calls, so budget
  for both.
- **Software**: slime's training stack. We use a container built from slime's Docker image with
  `torch 2.11 (CUDA 12.9)`, `sglang 0.5.15.post1`, `transformers 5.12.1`, `transformer_engine 2.16.1`,
  `flash_attn 2.8.3`, `flash-linear-attention 0.4.2`, `ray 2.58`,
  Megatron-LM `1dcf0dafa884ad52ffb243625717a3471643e087` (`MEGATRON_PATH`, default `/root/Megatron-LM`),
  Megatron-Bridge `radixark/Megatron-Bridge@582783a05442245647239e4c5e7d733d7f0e00ea`,
  plus MolmoWeb's dependencies (`playwright`, `openai`, `tenacity`).
- **Model**: a MolmoWeb2 HuggingFace checkpoint (Qwen3.5 architecture: 4B, 9B or 27B).

## Quick start: 4B on two nodes

Run from the repository root, on both nodes (node 0 trains, node 1 serves the policy):

```bash
MODEL_PATH=/path/to/molmoweb2-4b MODEL_CONFIG=qwen3.5-4B TP_SIZE=1 \
SAVE_DIR=/path/to/runs/molmoweb2-4b-rl \
BROWSER_USE_API_KEY=... OPENAI_API_KEY=... \
NUM_NODES=2 NODE_RANK=0 MASTER_ADDR=10.0.0.1 \
bash rl/run.sh            # NODE_RANK=1 on the second node; MASTER_ADDR is node 0's IP
```

`MODEL_PATH` must be readable from both nodes and `SAVE_DIR` from node 0. For the 9B model drop
`MODEL_CONFIG` and `TP_SIZE` (the defaults); for more nodes raise `NUM_NODES` (the last
`ROLLOUT_NUM_GPUS` GPUs serve the policy, the rest train).

## Configuration

Every variable at the top of `run.sh` can be set from the environment. The ones you are most likely
to change:

| Variable | Default | Meaning |
|---|---|---|
| `MODEL_CONFIG` | `qwen3.5-9B` | model definition in `model_configs/` (`qwen3.5-4B`, `qwen3.5-9B`, `qwen3.5-27B`) |
| `TP_SIZE` | 2 | trainer tensor parallelism (1 for 4B) |
| `NUM_ROLLOUT` | 840 | training steps (at least 2) |
| `ROLLOUT_BATCH_SIZE` × `N_SAMPLES_PER_PROMPT` | 20 × 18 | tasks per step × episodes per task |
| `GROUP_KEEP_FIRST` | 16 | train on the first 16 episodes of a task to finish, cancel the rest |
| `MAX_STEPS` | 50 | browser actions per episode |
| `LR` | 5e-7 | learning rate (constant) |
| `KL_LOSS_COEF` | 0 | KL penalty to the starting model |
| `JUDGE_MODEL` | `gpt-6-luna` | OpenAI model used as the judge |
| `TRAIN_DATA` | `allenai/molmoweb2-rl-tasks` | HuggingFace dataset id or local parquet (format below) |
| `ROLLOUT_NUM_GPUS` | one node | GPUs serving the policy |

## Data

By default `run.sh` downloads the 20,000 training tasks from
[allenai/molmoweb2-rl-tasks](https://huggingface.co/datasets/allenai/molmoweb2-rl-tasks), a subset of
[microsoft/webgym_tasks](https://huggingface.co/datasets/microsoft/webgym_tasks) (CDLA-Permissive-2.0). To train on
your own tasks, set `TRAIN_DATA` to a parquet with:

```
prompt:   [{"role": "user", "content": <task>}]
metadata: {"task_id": <id>, "task": <task>, "start_url": <url>}
```

## Outputs, resuming and evaluation

- `SAVE_DIR/iter_*`: Megatron checkpoints every `SAVE_INTERVAL` steps (default 10).
- `SAVE_DIR/hf/step_*`: HuggingFace weights every `SAVE_HF_INTERVAL` steps (default 50; a multiple
  of `SAVE_INTERVAL`). Evaluate them like any MolmoWeb2 checkpoint with the benchmarks in
  `benchmarks/` (`agent_type=molmoweb2`).
- `SAVE_DIR/run_config/run.sh`: the exact launcher used.
- Re-running with the same `SAVE_DIR` resumes from the latest checkpoint.
- Set `WANDB_API_KEY` (optionally `WANDB_PROJECT`, `WANDB_ENTITY`) to log to Weights & Biases;
  `rollout/raw_reward_mean` is the training success rate.

## Layout

```
run.sh                 launcher (all settings)
molmoweb_rl/rollout.py one MolmoWeb episode -> one training sample per model turn
molmoweb_rl/judge.py   LLM-judge reward
model_configs/         Megatron definitions of the Qwen3.5 sizes
tests/                 unit tests (no GPU or API key needed)
slime/ slime_plugins/ train.py patch_sglang_qwen35_mrope.py   vendored slime and its Qwen3.5 fixes
```

## Tests

```bash
PYTHONPATH=rl python -m pytest -q rl/tests
```

The rollout tests play whole episodes against a fake browser, model and judge.

## Credits

`slime/`, `slime_plugins/` and `train.py` are a modified copy of [slime](https://github.com/THUDM/slime)
(Apache-2.0), taken from the copy vendored in [OpenWebRL](https://github.com/OpenWebRL/OpenWebRL) (Apache-2.0).
The changes add streaming rollouts with turn-level samples, truncated importance sampling and Qwen3.5 support.
The rest of this directory is released by Ai2 under the repository's Apache-2.0 license.

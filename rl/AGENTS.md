# AGENTS.md: MolmoWeb2 online RL (`rl/`)

Guidance for coding agents working in this directory. Read `README.md` first for what the code
does and how to run it.

## What is ours and what is vendored

- **Ours (~700 lines)**: `molmoweb_rl/` (rollout + judge), `run.sh`, `tests/`, `model_configs/`,
  `patch_sglang_qwen35_mrope.py`. Changes normally belong here.
- **Vendored slime** (~25k lines): `slime/`, `slime_plugins/`, `train.py`. Treat as a library. Edit
  only to fix a bug, keep the change small, and explain it in a comment.
- **MolmoWeb itself** (`../agent`, `../utils`) provides the agent, browser and episode loop. RL
  imports them; do not copy them into `rl/`.

## Invariants

- **Train and eval prompts must match.** The rollout reuses `Molmoweb2VLLMAgent` and `Episode`
  unchanged and only swaps the agent's `predictor`. Do not build prompts in `rl/`; a prompt change
  belongs in `agent/molmoweb2_vllm.py`, where it changes eval too.
- **One `Sample` per model turn.** `rollout.generate` returns the episode's turns. slime reads
  `metadata` keys `trajectory_id`, `turn_index`, `is_last_turn`, `num_turns_in_trajectory`,
  `weight_version` and `terminate_reason`. Keep them.
- **Rewards**: judge 1/0, format failure -1, infrastructure failures `remove_sample=True` (dropped,
  never scored 0). A broken browser must not look like a policy failure.
- **Clicks are in 0-1000 coordinates** (Qwen's native point space), as in the agent.
- Qwen3.5 must train with `--megatron-to-hf-mode bridge` and `--qkv-format bshd`. Direct mode has no
  vision mappings and silently drops the vision tower; packed sequences break its linear-attention
  layers.

## Non-obvious code, keep it

- `rollout.py` binds the `agent`/`utils` module names to MolmoWeb's folders before importing them:
  they are namespace packages, and the training image ships its own `utils`.
- `rollout.py` starts Playwright one thread at a time; concurrent starts race in asyncio's subprocess
  spawn.
- `slime/utils/megatron_bridge_utils.py:mirror_tied_lm_head`: without it the HF export of
  tied-embedding checkpoints (4B) writes no weights.
- `patch_sglang_qwen35_mrope.py`: SGLang's fused Qwen3.5 norm+rope kernel drops the image tokens'
  2-D positions; `run.sh` applies it at startup.

## Testing

- Unit tests, no GPU or API key: `PYTHONPATH=rl python -m pytest -q rl/tests` (needs the training
  stack installed). Run them after any change to `molmoweb_rl/`.
- Smoke run (real browsers and judge, one 8-GPU node, ~20 min): `run.sh` with `NUM_ROLLOUT=2
  ROLLOUT_BATCH_SIZE=4 N_SAMPLES_PER_PROMPT=4 GROUP_KEEP_FIRST=0 GLOBAL_BATCH_SIZE=32 MAX_STEPS=15
  STREAM_SHARDS=2 STREAM_INFLIGHT_GROUPS=8 SGLANG_CONCURRENCY=64`. Check the log for two
  `event=drain` lines, `train/loss` lines, and no `no model turns` warnings.

## Gotchas

- `NUM_ROLLOUT` must be at least 2 (Megatron's LR scheduler rejects 1).
- `SAVE_HF_INTERVAL` only fires on checkpoint steps, so keep it a multiple of `SAVE_INTERVAL`.
- `NUM_ROLLOUT` is absolute: a resumed run stops at the same step.
- With several nodes the trainer must fill whole nodes: `NUM_NODES * 8 - ROLLOUT_NUM_GPUS` must be a
  multiple of 8.
- Ray workers do not inherit the shell environment; new environment variables have to be added to
  `RUNTIME_ENV` in `run.sh`.

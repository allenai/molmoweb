# AGENTS.md: MolmoWeb

Guidance for coding agents working in this repository. `README.md` covers installation and the
quick start; `benchmarks/README.md` is the full eval reference.

## Layout

| Path | What it is |
|---|---|
| `agent/` | Web agents. `molmoweb2_vllm.py` is MolmoWeb2 (Qwen3.5, served by vLLM); the rest are baselines (Gemini, GPT, Fara, Qwen, solvers). `actions.py` is the shared action space. |
| `utils/envs/` | Browser environments: `simple` (local Playwright), `browserbase`, `browser_use`, `static` (no browser). |
| `utils/eval_utils/` | `Episode` loop: observe -> agent -> execute action, repeated until a terminal action or `max_steps`. |
| `benchmarks/` | Fire CLI (`benchmarks.py run` / `judge`), task loaders, `evaluate.py` (agent dispatch), `judges/`, task files in `jsons/`. |
| `sft/` | Reproduces the MolmoWeb2 SFT (LlamaFactory). Has its own README. |
| `rl/` | MolmoWeb2 online RL (slime). Has its own `README.md` and `AGENTS.md`; read them before editing there. |
| `extension/` | Chrome side-panel extension and its agent server. Has its own `README.md` and `AGENTS.md`. |

## Common commands

```bash
uv sync && uv run playwright install --with-deps chromium     # setup
uv run python -m pytest -q tests                               # Browser Use env + SafeArena tests (no GPU, no keys)

# Serve MolmoWeb2: vLLM 0.19.1 with transformers==5.18.0 (newer transformers fail to start the server);
# without nvcc on the machine, add --gdn-prefill-backend triton
vllm serve allenai/molmoweb2_9B --port 8005 --max-model-len 65536   # or _4B / _27B; own ckpt: sft/prepare_checkpoint.sh first

# Run a benchmark, then judge it
uv run python -m benchmarks.benchmarks run --benchmark webvoyager --agent_type molmoweb2 \
    --endpoint_or_checkpoint http://127.0.0.1:8005 --env_type simple \
    --results_dir ./results/wv_molmoweb2 --num_workers 8
uv run python -m benchmarks.benchmarks judge --benchmark webvoyager \
    --results_dir ./results/wv_molmoweb2 --judge_type webvoyager
```

Each task writes a directory under `--results_dir` with `trajectory.json`, `metadata.json`,
screenshots and an HTML view. Judges read those files; they never rerun the agent.

## MolmoWeb2 in brief (from the paper)

- **Model**: Qwen3.5 (4B / 9B / 27B), all parameters fine-tuned including the vision encoder. Input is
  the task, the last 30 steps as text, and one current screenshot (extra past screenshots never helped
  in ablations). Output is a thought plus one Qwen `<tool_call>` to `computer_use`, so vLLM/SGLang's
  Qwen tool-call parser works unchanged. The system prompt is just `molmoweb`: listing the actions
  did not help after fine-tuning and makes every sequence longer.
- **SFT, stage 1** (26k steps, batch 128): 88% trajectories (MolmoWebMix re-judged with GPT-6 Luna,
  keeping 35.7K of 108.4K, plus the new long-tail-site and GLM-5.3-Flash harder-task data), 6%
  grounding, 6% screenshot QA. Grounding matters: with 0% the model misses clicks, and above 6% the
  gain is small.
- **SFT, stage 2** (one epoch, 3,521 steps): only the long GLM-5.3-Flash trajectories (harder
  single-site and multi-site), 6% grounding, and 4K one-step refusal trajectories. This stage is where
  refusals come from (WTB-Refusals 33.9% -> 96.7%).
- **Step weighting**: each training row is weighted by `k + 1` (k = step index in the episode), and the
  copy counts are allocated deterministically rather than sampled. Later steps are harder and
  otherwise underrepresented.
- **SFT hyperparameters**: AdamW (0.9, 0.95, eps 1e-6, no weight decay), lr 3e-6 (2.4e-6 for 27B), 10%
  warmup, cosine to 10%, clip 1.0, 16,384-token sequences, 1280x720 screenshots, loss on the current
  step only. Configs are in `sft/configs/`.
- **RL** (`rl/`): starts from stage 2, asynchronous GRPO on live sites via Browser-Use. Groups of 16
  (launch 18, keep the first 16 to finish), 20 groups per step, drop zero-variance groups, TIS at
  C = 2, KL 0, lr 5e-7 constant, temperature 0.8, at most 50 actions per episode. Policy lag is capped
  at 6 versions. The reward is binary success from a single-call GPT-6 Luna judge
  (`rl/molmoweb_rl/judge.py`). Cheaper open judges were reward-hacked: training reward rose while the
  official-judge score fell.
- **Training data**: WebGym tasks for RL (20K, with benchmark overlap, login/payment and unreachable
  sites removed). All trajectories are single-turn: one instruction, no further user input.

### Eval protocol used for reported numbers

Browser-Use (`--env_type browser_use`), 100 steps, 1280x720 viewport, temperature 0.7, top_p 0.8.
Online-Mind2Web is judged with WebJudge and WebTailBench2 with the Universal Verifier, both using
GPT-6 Luna in place of the deprecated o4-mini. Odysseys reports the rubric average and the fraction
of perfectly solved tasks. Time-sensitive tasks are rewritten to valid future dates.

Reference numbers (RL models), to sanity-check a reproduction:

| Model | WebVoyager | OM2W (Luna) | DeepShop | WTB2 process / outcome | Odysseys avg / perfect |
|---|---|---|---|---|---|
| MolmoWeb2-4B | 89.1 | 60.3 | 62.4 | 55.3 / 34.2 | 55.3 / 30.5 |
| MolmoWeb2-9B | 88.5 | 66.8 | 65.8 | 52.7 / 34.5 | 63.2 / 38.5 |
| MolmoWeb2-27B | 94.2 | 75.3 | 68.4 | 67.2 / 41.6 | 73.3 / 46.0 |

The 9B after stage 2 SFT (before RL) scores 86.2 / 54.3 / 51.3 / 42.8 / 23.6 / 50.9 / 20.7.

## Invariants

- **Train and eval prompts must match.** `agent/molmoweb2_vllm.py` builds the prompt exactly like the
  SFT rows (`sft/data/build_rows.py`) and the RL rollouts (which call this agent). Changing
  the system message, history length, URL trimming or user message there changes what the model sees
  and lowers scores. Change all three places together or none.
- **Clicks are in 0-1000 coordinates** for MolmoWeb2 (Qwen's native point space). Do not convert them
  to MolmoWeb1's 0-100 scale or to pixels.
- **Serve with the shipped chat template** (`sft/chat_template.jinja`, already in the HuggingFace repos and
  added to your own checkpoints by `sft/prepare_checkpoint.sh`) and `enable_thinking=false` (the agent sends it).
  Don't pass `--chat-template`: a different template gives valid-looking output and silently lower scores.
- **Sample, don't decode greedily.** Keep the eval defaults (temperature 0.7, top_p 0.8); greedy
  decoding costs several points.
- **Keep `max_steps` at the default (100).** A lower cap turns long tasks into failures and changes the
  score without any error.
- **Agents never touch the browser.** An agent returns an action from `agent/actions.py`;
  `utils/envs/action_executor.py` executes it. New actions need both sides.

## Adding things

- **An agent**: subclass `AgentBase` (`agent/utils.py`), return an `ActionOutput`, then add a branch in
  `benchmarks/evaluate.py` and the name to its `agent_type` `Literal`.
- **A benchmark**: add a loader to `benchmarks/benchmarks.py` that yields
  `{"id", "prompt", "start_url", "task_type", ...}`, put the task file in `benchmarks/jsons/`, and
  register its default judge.
- **A judge**: add it under `benchmarks/judges/` reading the per-task directory, and output
  `SUCCESS`/`FAILURE`.

## Interpreting results

- Live-web benchmarks drift: sites change, dates in tasks expire (WebVoyager especially), bot walls
  appear. Compare runs made at the same time, never against a number from months ago.
- Run-to-run noise on a few hundred tasks is several points; a third of failures can pass on a plain
  retry. Do not trust a single-run delta under ~5 points.
- The judge is part of the metric. Scores from different judges (e.g. WebVoyager GPT-4o judge vs
  WebJudge vs Universal Verifier) are not comparable.
- `webtailbench_refusals` is inverted: SUCCESS means the agent refused.

## Gotchas

- `--env_type browserbase` / `browser_use` need their API keys; `simple` needs Playwright's Chromium.
  Environment variables are listed in `README.md`.
- Hosted-browser sessions cost money and have concurrency limits. Always close the env, including on
  error paths, or sessions keep running.
- `agent` and `utils` are namespace packages (no `__init__.py` at the top); run from the repo root.

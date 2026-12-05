# MolmoWeb 2 SFT

Code to reproduce the supervised fine-tuning of the MolmoWeb 2 models (4B, 9B, 27B). Training uses
[LlamaFactory](https://github.com/hiyouga/LlamaFactory) and runs in two stages:

| stage | starts from | data | steps (batch 128) |
|---|---|---|---|
| stage 1 | Qwen3.5-4B / Qwen3.5-9B / Qwen3.6-27B | 88% web trajectories, 6% grounding, 6% screenshot QA | 26,000 |
| stage 2 | the stage 1 checkpoint | 94% web trajectories, 6% grounding, plus safety data | 3,521 (one epoch) |

Each training row is one step of a recorded browser episode: the task, the last 30 steps as text, the current
screenshot, and the model's reply (a thought plus a `computer_use` tool call). Learning rate is 3e-6 (2.4e-6 for the
27B), with 10% warmup and a cosine decay to 10%.

## Files

- `setup.sh`: clones LlamaFactory at the commit we used, applies `llamafactory.patch`, and creates a venv from
  `requirements.txt` (Blackwell, CUDA 13) or `requirements_hopper.txt` (H100).
- `llamafactory.patch`: two additions the runs used:
  - a fix for transformers 5.6.0's `flash_attention_2`, which crashes without it (`flash_attn: fa2`);
  - `LOGITS_ON_LABELS=1`: logits only at supervised positions. Same loss, much less memory; 80 GB GPUs need it.
- `data/prepare_data.py`: downloads the training data from HuggingFace
  ([MolmoWebMix2](https://huggingface.co/datasets/allenai/MolmoWebMix2),
  [MolmoWebMix2-Grounding](https://huggingface.co/datasets/allenai/MolmoWebMix2-Grounding) and
  [MolmoWebMix2-VQA](https://huggingface.co/datasets/allenai/MolmoWebMix2-VQA)) and writes it to `DATA_DIR` in the
  layout `build_mixture.py` reads: one folder per episode, and the grounding, screenshot QA and safety rows exactly as
  trained.
- `data/build_rows.py`: turns one recorded episode into training rows.
- `data/build_mixture.py`: builds a stage's training set from `DATA_DIR`. The layout is in its docstring.
  `data/episode_lists_*.json.gz` list, in training order, the episodes of each source by their `sample_id` in
  MolmoWebMix2 (and, for stage 2, which safety rows come from each safety set).
- `configs/`: LlamaFactory configs, one per model size and stage, and the DeepSpeed configs they use.
- `tokenize_data.py`: optional. Tokenizes a config's data on CPU ahead of time.
- `train.sh`: runs one config.
- `prepare_checkpoint.sh`: makes a trained checkpoint servable (chat template and preprocessor configs).
- `chat_template.jinja`: the chat template the model was trained with and is served with.

## Run

```bash
export WORK_DIR=/path/to/work DATA_DIR=/path/to/data

bash setup.sh hopper   # H100, as in most configs; plain `bash setup.sh` for B300 (27B stage 1)

python data/prepare_data.py --data_dir $DATA_DIR   # ~240 GB download (kept in $DATA_DIR/hf), about as much again unpacked
python data/build_mixture.py --stage stage1 --data_dir $DATA_DIR --out $WORK_DIR/data/stage1 --total 3328000 --traj_budget 2928640
python data/build_mixture.py --stage stage2 --data_dir $DATA_DIR --out $WORK_DIR/data/stage2 --traj_p 0.94

bash train.sh configs/9B_stage1.yaml   # writes $WORK_DIR/checkpoints/9B_stage1
bash train.sh configs/9B_stage2.yaml   # starts from 9B_stage1/checkpoint-26000
bash prepare_checkpoint.sh $WORK_DIR/checkpoints/9B_stage2/checkpoint-3521 Qwen/Qwen3.5-9B
```

For multiple nodes, run `train.sh` on each node with `NNODES`, `NODE_RANK`, `MASTER_ADDR` and `MASTER_PORT` set.
Use 8 or more GPUs. On 2 GPUs the weights turned NaN at the first optimizer step, at any learning rate and with
ZeRO-1 or ZeRO-2. Our original training code did the same, and we did not find the cause.
Both builds are deterministic. Their `stats.json` should show 3,328,000 rows (26,000 steps) for stage 1 and
450,605 rows (3,521 steps) for stage 2.

## Configs

Each config matches the run that produced the released checkpoint:

| config | hardware | GPUs x per GPU x accumulation | attention | ZeRO | loss, last 10% of steps |
|---|---|---|---|---|---|
| `4B_stage1` | H100 | 64 x 1 x 2 | fa2 | 1 | 0.195 |
| `9B_stage1` | H100 | 64 x 1 x 2 | fa2 | 1 | 0.186 |
| `27B_stage1` | B300 | 32 x 4 x 1 | sdpa | 2 | 0.212 |
| `4B_stage2` | H100 | 32 x 1 x 4 | fa2 | 1 | 0.219 |
| `9B_stage2` | H100 | 32 x 1 x 4 | fa2 | 1 | 0.209 |
| `27B_stage2` | H100 | 64 x 1 x 2 | fa2 | 3 | 0.217 |

The global batch is always 128 = GPUs x `per_device_train_batch_size` x `gradient_accumulation_steps`. On a
different GPU count, change only `gradient_accumulation_steps`. Only `requirements_hopper.txt` installs flash-attn.
To run an fa2 config on Blackwell, set `flash_attn: sdpa`: it computes the same attention, without the fused kernel.

Keep `per_device_train_batch_size` as given. Qwen3.5's loss is the token mean over one micro-batch, so the per-GPU
batch decides how rows are weighted:
- With 1 row per GPU, every row counts the same.
- With 4 rows per GPU, rows with longer replies count more. The logged loss also reads higher, which is why the
  27B stage 1 sits above the 9B stage 1 in the table.

When the 9B stage 1 was trained with 4 rows per GPU instead (sdpa, ZeRO-2), its clicks on 2560x1440 ScreenSpot web
screenshots got much worse: 70.6% vs 89.9% with these settings.

## Evaluation

Serve the output of `prepare_checkpoint.sh` with vLLM and run the agent in `agent/molmoweb2_vllm.py`. A raw
LlamaFactory checkpoint has the wrong chat template and no preprocessor configs; served as is, it scored about 20
points lower on ScreenSpot. The agent builds the prompt exactly like the training rows: system `molmoweb`, the goal
plus the last 30 steps, and only the newest screenshot.

Resize screenshots to 1280x720 (the training size), or cap them at 921,600 pixels. Full-size high-resolution
screenshots lower scores because the clicks miss.

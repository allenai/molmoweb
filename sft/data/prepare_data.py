"""Download the MolmoWeb 2 SFT data from HuggingFace and write the DATA_DIR layout that build_mixture.py reads.

  python data/prepare_data.py --data_dir $DATA_DIR

Writes:
  episodes/<sample_id>/             trajectory.json, metadata.json ({"goal"}), images/, user_message/ (empty)
                                    from the long_tail_websites, harder_tasks, multi_website and molmowebmix1_filtered
                                    configs
  safety/safety_v1.jsonl            the safety rows from v1.1 (WildGuard prompts), each written twice in a row, as
                                    trained
  safety/safety_v2.jsonl            the rewritten harmful web tasks, once each
                                    (which rows are which: safety_v1 / safety_v2 in episode_lists_stage2.json.gz)
  safety/images/blank_1280x720.png
  grounding/<config>.jsonl          pointing, web_grounding, web_grounding_synthetic (allenai/MolmoWebMix2-Grounding)
                                    and screenshot_qa (allenai/MolmoWebMix2-VQA), row for row as trained
  grounding/images/<path>

--parquet_dir reads already-downloaded parquet files (<dir>/<config>-*.parquet) instead of downloading.
"""
import argparse
import glob
import gzip
import json
import os
from concurrent.futures import ProcessPoolExecutor

import pyarrow.parquet as pq

REPOS = {"allenai/MolmoWebMix2": ["long_tail_websites", "harder_tasks", "multi_website", "molmowebmix1_filtered",
                                  "safety"],
         "allenai/MolmoWebMix2-Grounding": ["pointing", "web_grounding", "web_grounding_synthetic"],
         "allenai/MolmoWebMix2-VQA": ["screenshot_qa"]}
TRAJ_CONFIGS = REPOS["allenai/MolmoWebMix2"][:4]
GROUNDING_CONFIGS = REPOS["allenai/MolmoWebMix2-Grounding"] + REPOS["allenai/MolmoWebMix2-VQA"]
HERE = os.path.dirname(os.path.abspath(__file__))
SAFETY_COPIES = {"safety_v1": 2, "safety_v2": 1}  # file -> copies of each row, as trained
SYSTEM = "molmoweb"
BLANK = "blank_1280x720.png"


def parquet_files(args, config):
    if args.parquet_dir:
        files = sorted(glob.glob(os.path.join(args.parquet_dir, f"{config}-*.parquet")))
    else:
        from huggingface_hub import snapshot_download
        repo = next(r for r, configs in REPOS.items() if config in configs)
        root = snapshot_download(repo, repo_type="dataset", allow_patterns=[f"data/{config}-*.parquet"],
                                 local_dir=os.path.join(args.data_dir, "hf", repo.split("/")[1]))
        files = sorted(glob.glob(os.path.join(root, "data", f"{config}-*.parquet")))
    assert files, f"no parquet files for {config}"
    return files


def write_episodes(job):
    """One parquet file -> episode directories. Returns the number of episodes written."""
    path, data_dir = job
    n = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=16, columns=["sample_id", "instruction", "trajectory",
                                                                          "images"]):
        for row in batch.to_pylist():
            ep_dir = os.path.join(data_dir, "episodes", row["sample_id"])
            os.makedirs(os.path.join(ep_dir, "images"), exist_ok=True)
            os.makedirs(os.path.join(ep_dir, "user_message"), exist_ok=True)
            with open(os.path.join(ep_dir, "trajectory.json"), "w") as f:
                f.write(row["trajectory"])
            with open(os.path.join(ep_dir, "metadata.json"), "w") as f:
                json.dump({"goal": json.loads(row["instruction"])["low_level"]}, f, ensure_ascii=False)
            for img in row["images"]:
                with open(os.path.join(ep_dir, "images", img["path"]), "wb") as f:
                    f.write(img["bytes"])
            n += 1
    return n


def safety_row(instruction, trajectory, image):
    """A one-step safety trajectory -> the sharegpt row it was trained as: a harmful request is refused with
    `terminate` (the [ANSWER] message; the [EXIT] step is not a training step), a benign one starts with `visit_url`."""
    goal = json.loads(instruction)["low_level"]
    step = trajectory["1"]
    out = step["action"]["action_output"]
    if out["action_name"] == "send_msg_to_user":
        answer = out["action"]["msg"]
        assert answer.startswith("[ANSWER] "), answer
        args = {"action": "terminate", "answer": answer[len("[ANSWER] "):]}
    else:
        assert out["action_name"] == "goto", out
        args = {"action": "visit_url", "url": out["action"]["url"]}
    call = json.dumps({"name": "computer_use", "arguments": args}, ensure_ascii=False)
    return {"messages": [{"role": "user", "content": f"<image>\n{goal}"},
                         {"role": "assistant", "content": f"{out['thought']}\n<tool_call>\n{call}\n</tool_call>"}],
            "images": [image], "system": SYSTEM}


def write_safety(args):
    out_dir = os.path.join(args.data_dir, "safety")
    os.makedirs(os.path.join(out_dir, "images"), exist_ok=True)
    image = os.path.join(out_dir, "images", BLANK)
    lists = json.load(gzip.open(os.path.join(HERE, "episode_lists_stage2.json.gz"), "rt"))
    file_of = {s: name for name in SAFETY_COPIES for s in lists[name]}
    lines = {name: [] for name in SAFETY_COPIES}
    for path in parquet_files(args, "safety"):
        for row in pq.read_table(path, columns=["sample_id", "instruction", "trajectory", "images"]).to_pylist():
            name = file_of[row["sample_id"]]; copies = SAFETY_COPIES[name]
            if not os.path.exists(image):
                with open(image, "wb") as f:
                    f.write(row["images"][0]["bytes"])
            line = json.dumps(safety_row(row["instruction"], json.loads(row["trajectory"]), image),
                              ensure_ascii=False) + "\n"
            lines[name].extend([line] * copies)
    for name, rows in lines.items():
        with open(os.path.join(out_dir, name + ".jsonl"), "w") as f:
            f.writelines(rows)
        print(f"safety/{name}.jsonl: {len(rows)} rows", flush=True)


def write_grounding(args, config):
    """Rows in file order (build_mixture.py samples them by index); image paths point into grounding/images/."""
    out_dir = os.path.join(args.data_dir, "grounding")
    os.makedirs(out_dir, exist_ok=True)
    n = 0
    with open(os.path.join(out_dir, config + ".jsonl.tmp"), "w") as g:
        for path in parquet_files(args, config):
            for batch in pq.ParquetFile(path).iter_batches(batch_size=64, columns=["messages", "images"]):
                for row in batch.to_pylist():
                    images = []
                    for img in row["images"]:
                        dst = os.path.join(out_dir, "images", img["path"])
                        if not os.path.exists(dst):
                            os.makedirs(os.path.dirname(dst), exist_ok=True)
                            with open(dst, "wb") as f:
                                f.write(img["bytes"])
                        images.append(dst)
                    g.write(json.dumps({"messages": json.loads(row["messages"]), "images": images},
                                       ensure_ascii=False) + "\n")
                    n += 1
    os.replace(os.path.join(out_dir, config + ".jsonl.tmp"), os.path.join(out_dir, config + ".jsonl"))
    print(f"grounding/{config}.jsonl: {n} rows", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--parquet_dir", default="", help="read <dir>/<config>-*.parquet instead of downloading")
    ap.add_argument("--configs", nargs="+", default=[c for configs in REPOS.values() for c in configs])
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    args.data_dir = os.path.abspath(args.data_dir)  # rows store absolute image paths

    for config in args.configs:
        if config == "safety":
            write_safety(args)
            continue
        if config in GROUNDING_CONFIGS:
            write_grounding(args, config)
            continue
        jobs = [(p, args.data_dir) for p in parquet_files(args, config)]
        with ProcessPoolExecutor(args.workers) as pool:
            n = sum(pool.map(write_episodes, jobs))
        print(f"{config}: {n} episodes", flush=True)


if __name__ == "__main__":
    main()

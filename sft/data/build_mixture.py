"""Build the training data for one SFT stage.

  python data/build_mixture.py --stage stage1 --data_dir $DATA_DIR --out $WORK_DIR/data/stage1 --total 3328000 --traj_budget 2928640
  python data/build_mixture.py --stage stage2 --data_dir $DATA_DIR --out $WORK_DIR/data/stage2 --traj_p 0.94

Expected DATA_DIR layout:
  episodes/<sample_id>/             trajectory.json, metadata.json, images/, user_message/
                                    (episode_lists_<stage>.json.gz lists each source's episodes by sample_id, in order)
  grounding/pointing.jsonl, grounding/web_grounding.jsonl, grounding/web_grounding_synthetic.jsonl,
  grounding/screenshot_qa.jsonl     (sharegpt rows: messages + images)
  safety/safety_v1.jsonl, safety/safety_v2.jsonl   (sharegpt rows: messages + images + system; stage 2 only)

Trajectory rows (build_rows.py) are sampled with weight k + 1 for step k. The trajectory budget B is allocated
exactly: row i gets floor(c_i) copies, c_i = B * w_i / sum(w), plus one more for the rows hit by systematic sampling
over the fractional parts, so the total is exactly B. Each grounding set is repeated to its share of the rest (whole
copies + a seeded subset).

  stage1: 88% trajectories / 6% grounding / 6% screenshot QA, 26,000 steps of 128.
  stage2: 94% trajectories / 6% grounding (one epoch of trajectory rows), plus the safety sets as-is.

Writes OUT/*.jsonl, OUT/stats.json, and OUT/lf_data/dataset_info.json (the configs' dataset_dir).
"""
import argparse
import gzip
import json
import os
import random
from multiprocessing import Pool

import numpy as np

from build_rows import convert_episode

HERE = os.path.dirname(os.path.abspath(__file__))
STAGES = {
    "stage1": {
        "sources": ["synthetic_500_sites", "mind2web_like", "webvoyager_like", "mind2web_like_extra", "glm_tasks"],
        "grounding": ["pointing", "web_grounding", "web_grounding_synthetic", "screenshot_qa"],
        "safety": [],
    },
    "stage2": {
        "sources": ["glm_tasks", "webtailbench_like"],
        "grounding": ["pointing", "web_grounding", "web_grounding_synthetic"],
        "safety": ["safety_v1", "safety_v2"],
    },
}
BATCH = 128

SHAREGPT = {"formatting": "sharegpt",
            "columns": {"messages": "messages", "images": "images"},
            "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user", "assistant_tag": "assistant"}}
SHAREGPT_SYS = {"formatting": "sharegpt",
                "columns": {**SHAREGPT["columns"], "system": "system"},
                "tags": {**SHAREGPT["tags"], "system_tag": "system"}}


def convert_seeded(args):
    sample_id, ep_dir = args
    random.seed(sample_id)  # click points are drawn with the global random module
    return convert_episode(ep_dir)


def build_rows(data_dir, stage, sources, limit_eps):
    lists = json.load(gzip.open(os.path.join(HERE, f"episode_lists_{stage}.json.gz"), "rt"))
    lines, ks = [], []
    for name in sources:
        eps = lists[name][:limit_eps] if limit_eps else lists[name]
        jobs = [(s, os.path.join(data_dir, "episodes", s)) for s in eps]
        n_rows = 0
        with Pool(64) as pool:
            for rows, _ in pool.imap(convert_seeded, jobs, chunksize=8):
                for k, r in enumerate(rows):
                    lines.append(json.dumps(r, ensure_ascii=False) + "\n")
                    ks.append(k)
                n_rows += len(rows)
        print(f"{name}: {len(eps)} episodes -> {n_rows} rows", flush=True)
    return lines, np.array(ks)


def systematic_mult(w, budget, rng):
    c = budget * w / w.sum()
    mult = np.floor(c).astype(np.int64)
    n_extra = budget - int(mult.sum())
    perm = rng.permutation(len(w))
    frac = (c - mult)[perm]
    frac *= n_extra / frac.sum()  # float error only; the fractional parts sum to n_extra
    hit = np.searchsorted(np.cumsum(frac), rng.random() + np.arange(n_extra), side="right")
    mult += np.bincount(perm[np.minimum(hit, len(w) - 1)], minlength=len(w))
    assert int(mult.sum()) == budget
    return mult


def split_budget(sizes, total):
    """Split `total` proportionally to `sizes`, largest remainders first."""
    raw = {k: total * v / sum(sizes.values()) for k, v in sizes.items()}
    out = {k: int(np.floor(v)) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: raw[k] - out[k], reverse=True)[:total - sum(out.values())]:
        out[k] += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=list(STAGES))
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--total", type=int, default=0, help="rows in the mixture (stage1)")
    ap.add_argument("--traj_budget", type=int, default=0, help="trajectory rows out of --total (stage1)")
    ap.add_argument("--traj_p", type=float, default=0.0, help="stage2: every trajectory row once, grounding = (1-p)/p of that")
    ap.add_argument("--seed", type=int, default=20261030)
    ap.add_argument("--limit_eps", type=int, default=0, help="smoke test: first N episodes per source")
    args = ap.parse_args()
    assert bool(args.traj_p) != bool(args.total and args.traj_budget), "pass --traj_p, or --total and --traj_budget"
    stage = STAGES[args.stage]
    os.makedirs(os.path.join(args.out, "lf_data"), exist_ok=True)
    rng = np.random.default_rng(args.seed)

    lines, ks = build_rows(args.data_dir, args.stage, stage["sources"], args.limit_eps)
    n = len(lines)
    print(f"built {n} trajectory rows", flush=True)
    if args.traj_p:
        args.traj_budget = n
        args.total = n + int(round(n * (1 - args.traj_p) / args.traj_p))

    grounding = {g: open(os.path.join(args.data_dir, "grounding", g + ".jsonl")).readlines() for g in stage["grounding"]}
    target = split_budget({g: len(v) for g, v in grounding.items()}, args.total - args.traj_budget)

    # Trajectories: exact allocation of the budget.
    mult = systematic_mult((ks + 1).astype(np.float64), args.traj_budget, rng)
    path = os.path.join(args.out, "trajectories.jsonl")
    with open(path, "w") as g:
        for line, m in zip(lines, mult):
            g.write(line * int(m))
    info = {"trajectories": {"file_name": path, **SHAREGPT_SYS}}
    rows = {"trajectories": args.traj_budget}

    # Grounding sets: whole copies + a seeded subset without replacement.
    for name, src in grounding.items():
        full, rest = divmod(target[name], len(src))
        pick = np.sort(rng.choice(len(src), size=rest, replace=False))
        path = os.path.join(args.out, name + ".jsonl")
        with open(path, "w") as g:
            for _ in range(full):
                g.writelines(src)
            g.writelines(src[i] for i in pick)
        info[name] = {"file_name": path, **SHAREGPT}
        rows[name] = target[name]

    for name in stage["safety"]:
        path = os.path.join(args.data_dir, "safety", name + ".jsonl")
        info[name] = {"file_name": path, **SHAREGPT_SYS}
        rows[name] = sum(1 for _ in open(path))

    total = sum(rows.values())
    json.dump(info, open(os.path.join(args.out, "lf_data", "dataset_info.json"), "w"), indent=2)
    stats = {"stage": args.stage, "seed": args.seed, "rows": rows, "total": total, "max_steps": -(-total // BATCH)}
    json.dump(stats, open(os.path.join(args.out, "stats.json"), "w"), indent=1)
    print(f"done: {rows} -> {total} rows, max_steps {stats['max_steps']}", flush=True)


if __name__ == "__main__":
    main()

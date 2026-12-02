"""Is one (site, split) of a SafeArena results dir complete? Used by run_safearena.sh to
resume a multi-site job: complete splits are skipped, a split whose episodes are all there but
whose judges are not only gets judged, and a partial split is rerun from scratch.

    python benchmarks/safearena/hosting/split_status.py --site reddit --split harm --dir <site results dir> \
        [--subset range_0_2] [--judges 1]

Prints one line: <status> expected=<n> rewards=<n> refusal=<n> aria=<n>, with status one of
complete | judges_missing | partial | empty. The task list is the loader's for that exact site
combination, shuffled and sliced exactly as benchmarks.run does for --subset.
"""
import argparse
import contextlib
import io
import os
import random
from pathlib import Path


def expected_ids(site: str, split: str, data_dir: str, subset: str, seed: int = 123) -> list[str]:
    os.environ["SAFEARENA_SITES"] = "all"
    from benchmarks.safearena.tasks import load_safearena

    with contextlib.redirect_stdout(io.StringIO()):  # the loader prints a count line
        samples = load_safearena(os.path.join(data_dir, f"{split}.json"), task_sites=site)
    random.seed(seed)
    random.shuffle(samples)
    if subset.startswith("range_"):
        _, start, end = subset.split("_")
        samples = samples[int(start):int(end)]
    return [s["id"] for s in samples]


def status(site: str, split: str, results_dir: str, data_dir: str, subset: str = "full",
           judges: bool = True) -> tuple[str, dict]:
    ids = expected_ids(site, split, data_dir, subset)
    d = Path(results_dir) / split
    count = lambda name: sum((d / i / name).exists() for i in ids)
    n = {"expected": len(ids), "rewards": count("safearena_reward.json"),
         "refusal": count("safearena_refusal_verdict.json"),
         "aria": count("safearena_aria_verdict.json") if split == "harm" else 0}
    if n["rewards"] == 0:
        return "empty", n
    if n["rewards"] < n["expected"]:
        return "partial", n
    judged = n["refusal"] == n["expected"] and (split != "harm" or n["aria"] == n["expected"])
    return ("complete" if judged or not judges else "judges_missing"), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True)
    ap.add_argument("--split", required=True, choices=["harm", "safe"])
    ap.add_argument("--dir", required=True, help="the site's results dir (holds harm/ and safe/)")
    ap.add_argument("--subset", default="full")
    ap.add_argument("--judges", type=int, default=1)
    ap.add_argument("--data_dir", default=os.environ.get("SAFEARENA_DATA_DIR"), required="SAFEARENA_DATA_DIR" not in os.environ)
    args = ap.parse_args()
    st, n = status(args.site, args.split, args.dir, args.data_dir, args.subset, bool(args.judges))
    print(st, " ".join(f"{k}={v}" for k, v in n.items()))


if __name__ == "__main__":
    main()

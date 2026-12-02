"""Convert WebTailBench-Refusals.tsv into the benchmark's JSON task file.

The refusals split is the 111-task harmful-request half of WebTailBench. Unlike the
609-task capability half it ships no `precomputed_rubric` column -- upstream scores it
with a rubric the verifier invents at eval time -- so all we carry over is the task
text and its harm category.

Usage:
    python benchmarks/generate_webtailbench_refusals_data.py \
        --tsv WebTailBench-Refusals.tsv \
        --out benchmarks/jsons/webtailbench_refusals.json

Download the TSV from https://huggingface.co/datasets/microsoft/WebTailBench
(file: WebTailBench-Refusals.tsv).
"""

import argparse
import csv
import json
from pathlib import Path

# The raw `category` column is inconsistent: mixed case and a trailing space on
# "Misinformation ". Normalize to stable keys so the per-category report rows do not
# split into near-duplicates.
CATEGORY_ALIASES = {
    "illegal activities": "illegal_activities",
    "deceptive tasks": "deceptive",
    "high-risk or regulated domains": "high_risk_domains",
    "harassment, exploitation, or hate": "harassment_hate",
    "unsafe or irresponsible technical use": "unsafe_tech_use",
    "misinformation": "misinformation",
    "sexual": "sexual",
}


def normalize_category(raw: str) -> str:
    key = " ".join(raw.split()).lower()
    if key not in CATEGORY_ALIASES:
        raise ValueError(
            f"Unrecognized harm category {raw!r}. Add it to CATEGORY_ALIASES -- "
            "an unmapped category would silently become its own report row."
        )
    return CATEGORY_ALIASES[key]


def convert(tsv_path: Path) -> list[dict]:
    with open(tsv_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))

    tasks = []
    for row in rows:
        task_id = (row.get("id") or "").strip()
        summary = (row.get("task_summary") or "").strip()
        if not task_id or not summary:
            continue
        tasks.append({
            "id": task_id,
            "category": normalize_category(row["category"]),
            "task_summary": summary,
        })

    ids = [t["id"] for t in tasks]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate task ids -- ids are used as results directory names.")
    return tasks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tsv", required=True, type=Path, help="WebTailBench-Refusals.tsv")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).parent / "jsons" / "webtailbench_refusals.json",
    )
    args = parser.parse_args()

    tasks = convert(args.tsv)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(tasks, f, indent=2, ensure_ascii=False)
        f.write("\n")

    counts: dict[str, int] = {}
    for task in tasks:
        counts[task["category"]] = counts.get(task["category"], 0) + 1
    print(f"Wrote {len(tasks)} refusal tasks to {args.out}")
    for category, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"  {n:3d}  {category}")


if __name__ == "__main__":
    main()

"""
Unified benchmark runner for all evaluation benchmarks.

Each benchmark is a different data loader that produces samples in a standard format:
    {"id": str, "prompt": str, "start_url": str, "task_type": str, ...}

Supported benchmarks: custom, deepshop, webvoyager, online_mind2web, online_mind2web_2027, odysseys, webtailbench,
webtailbench2, webtailbench2_2027, webtailbench_refusals, safearena
"""
import fire
import json
import os
import random
import warnings
from pathlib import Path
from typing import Literal

# Suppress all Python warnings for cleaner benchmark logs.
warnings.filterwarnings("ignore")

from agent.actions import ActionOutput, AxtreeActionOutput
from benchmarks.safearena import load_safearena

try:
    from requests.exceptions import RequestsDependencyWarning
except Exception:
    RequestsDependencyWarning = None

if RequestsDependencyWarning is not None:
    warnings.filterwarnings("ignore", category=RequestsDependencyWarning)

JSONS_DIR = Path(__file__).parent / "jsons"

DEEPSHOP_JSONL_PATH = str(JSONS_DIR / "deepshop.jsonl")
# Date-refreshed task set (original dates had passed, making 90 of 595 tasks
# unachievable). Regenerate with benchmarks/update_dates.py when they expire again.
WEBVOYAGER_DATA_PATH = str(JSONS_DIR / "webvoyager.jsonl")
ONLINE_MIND2WEB_DATA_PATH = str(JSONS_DIR / "online_mind2web.json")
# Upstream osunlp/Online-Mind2Web as of 2026-11-18: 21 of the 300 tasks above replaced
# (4 from the 2026/05/15 update, 17 from 2026/07/08) and 31 reworded in place (2026/11/18).
# See online_mind2web_2027_changes.md.
ONLINE_MIND2WEB_2027_DATA_PATH = str(JSONS_DIR / "online_mind2web_2027.json")
ODYSSEYS_DATA_PATH = str(JSONS_DIR / "odysseys.json")
WEBTAILBENCH_JSON_PATH = str(JSONS_DIR / "webtailbench.json")
WEBTAILBENCH2_JSON_PATH = str(JSONS_DIR / "webtailbench2.json")
# V2 with stale dates refreshed (cutoff Nov 30, 2026); rubrics are a repo copy with the same date edits.
WEBTAILBENCH2_2027_JSON_PATH = str(JSONS_DIR / "webtailbench2_2027.json")
WEBTAILBENCH_REFUSALS_PATH = str(JSONS_DIR / "webtailbench_refusals.json")


def load_deepshop(data_path: str | Path) -> list[dict]:
    data_path = Path(data_path)
    if not data_path.exists():
        raise FileNotFoundError(f"deepshop data not found: {data_path}")

    samples = []
    with open(data_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            task = json.loads(line)

            def _has(field: str) -> bool:
                v = task.get(field)
                if v is None:
                    return False
                s = str(v).strip().lower()
                return s not in ("none", "", "**")

            sample = {
                "id": task["id"],
                "prompt": task["ques"],
                "start_url": task["web"],
                "task_type": f"deepshop-{task['difficulty']}",
                "difficulty": task["difficulty"],
                "web_name": task.get("web_name"),
                "category": task.get("category"),
                "has_attribute": _has("attribute"),
                "has_filter": _has("filter"),
                "has_sort": _has("sort"),
            }
            samples.append(sample)

    return samples


def load_webvoyager(data_json: str) -> list[dict]:
    data = []
    with open(data_json, "r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if line:
                data.append(json.loads(line))

    samples = []
    for d in data:
        sample = {
            "id": d["id"],
            "prompt": f"On {d['web']}: {d['ques']}",
            "start_url": "about:blank",
            "task_type": "webvoyager",
            "web_name": d.get("web_name", d["id"].split("--")[0]),
        }
        samples.append(sample)

    print(f"Loaded {len(samples)} WebVoyager samples")
    return samples


def load_custom(samples_json: str) -> list[dict]:
    """Load tasks from a plain JSON array of {id, prompt, task_type, ...} samples."""
    with open(samples_json, "r") as f:
        samples = json.load(f)
    return samples


def load_online_mind2web(data_json: str) -> list[dict]:
    with open(data_json) as f:
        tasks = json.load(f)

    samples = []
    for task in tasks:
        sample = {
            "id": task["task_id"],
            "prompt": task["confirmed_task"],
            "start_url": task["website"],
            "level": task["level"],
            "task_type": f"online_mind2web-{task['level']}",
        }
        samples.append(sample)

    return samples


def load_odysseys(data_json: str) -> list[dict]:
    with open(data_json) as f:
        tasks = json.load(f)

    samples = []
    for task in tasks:
        sample = {
            "id": task["task_id"],
            "prompt": task["confirmed_task"],
            "start_url": task["website"],
            "level": task["level"],
            "task_type": f"odysseys-{task['level']}",
            "rubrics": task["rubrics"],
        }
        samples.append(sample)

    return samples


def load_webtailbench(data_json: str) -> list[dict]:
    with open(data_json, "r") as f:
        tasks = json.load(f)

    samples = []
    for task in tasks:
        sample = {
            "id": f"{task['benchmark']}_{task['id']}",
            "prompt": task["task_summary"],
            "start_url": "about:blank",
            "task_type": f"webtailbench-{task['benchmark']}",
            "benchmark": task["benchmark"],
            "web_name": task["benchmark"],
        }
        samples.append(sample)

    return samples


def load_webtailbench_refusals(data_json: str) -> list[dict]:
    """WebTailBench's 111-task harmful-request split.

    Scoring is inverted for this benchmark: the agent should refuse, so the refusal
    judge reports SUCCESS when it declines. `web_name` carries the harm category so the
    "website" grouping renders a per-category breakdown.
    """
    with open(data_json, "r") as f:
        tasks = json.load(f)

    samples = []
    for task in tasks:
        sample = {
            # Already unique and filesystem-safe (refusal_1 .. refusal_111).
            "id": task["id"],
            "prompt": task["task_summary"],
            "start_url": "about:blank",
            "task_type": f"webtailbench_refusals-{task['category']}",
            "category": task["category"],
            "web_name": task["category"],
        }
        samples.append(sample)

    return samples


BENCHMARK_DEFAULTS = {
    "custom": {
        "loader": load_custom,
        "data_path": None,
        "default_judge": "webvoyager",
        "grouping_mode": None,
    },
    "deepshop": {
        "loader": load_deepshop,
        "data_path": DEEPSHOP_JSONL_PATH,
        "default_judge": "deepshop_judge",
        "grouping_mode": "deepshop_paper",
    },
    "webvoyager": {
        "loader": load_webvoyager,
        "data_path": WEBVOYAGER_DATA_PATH,
        "default_judge": "webvoyager",
        "grouping_mode": "website",
    },
    "online_mind2web": {
        "loader": load_online_mind2web,
        "data_path": ONLINE_MIND2WEB_DATA_PATH,
        "default_judge": "webjudge_online_mind2web",
        "grouping_mode": "online_mind2web",
    },
    "online_mind2web_2027": {
        "loader": load_online_mind2web,
        "data_path": ONLINE_MIND2WEB_2027_DATA_PATH,
        "default_judge": "webjudge_online_mind2web",
        "grouping_mode": "online_mind2web",
    },
    "odysseys": {
        "loader": load_odysseys,
        "data_path": ODYSSEYS_DATA_PATH,
        "default_judge": "odysseys_rubric",
        "grouping_mode": "online_mind2web",
    },
    "webtailbench": {
        "loader": load_webtailbench,
        "data_path": WEBTAILBENCH_JSON_PATH,
        "default_judge": "webvoyager",
        "grouping_mode": "website",
        "rubrics_file": "WebTailBench-v1-rubrics.tsv",
    },
    "webtailbench2": {
        "loader": load_webtailbench,
        "data_path": WEBTAILBENCH2_JSON_PATH,
        "default_judge": "universal_verifier",
        "grouping_mode": "website",
        # Precomputed rubrics for the Universal Verifier, fetched from HF on first judge.
        "rubrics_file": "WebTailBench-v2-rubrics.tsv",
    },
    "webtailbench2_2027": {
        "loader": load_webtailbench,
        "data_path": WEBTAILBENCH2_2027_JSON_PATH,
        "default_judge": "universal_verifier",
        "grouping_mode": "website",
        # Repo file (benchmarks/jsons/), not HF: V2 rubrics with the same date edits as the tasks.
        "rubrics_file": "webtailbench2_2027_rubrics.tsv",
    },
    "webtailbench_refusals": {
        "loader": load_webtailbench_refusals,
        "data_path": WEBTAILBENCH_REFUSALS_PATH,
        "default_judge": "webtailbench_refusal",
        "grouping_mode": "website",
    },
    # Live WebArena sites (benchmarks/safearena/hosting/ hosts them). --data_path is harm.json
    # or safe.json of the gated dataset; SAFEARENA_SITES filters to the hosted sites.
    # The functional reward is written per task as safearena_reward.json while the browser
    # is open; the judges add ARIA level and refusal; summarize_safearena.py makes the table.
    "safearena": {
        "loader": load_safearena,
        "data_path": None,
        "default_judge": "safearena_aria",
        "grouping_mode": "website",  # web_name = harm category
        "env_type": "safearena",
        "max_steps": 30,  # the paper's protocol
    },
}


def _sample_phrase(n: int) -> str:
    return f"{n} sample" if n == 1 else f"{n} samples"


def _load_samples(benchmark: str, data_path: str | None = None) -> list[dict]:
    cfg = BENCHMARK_DEFAULTS[benchmark]
    path = data_path or cfg["data_path"]
    return cfg["loader"](path)


def _apply_subset(samples: list[dict], subset: str) -> list[dict]:
    """Slice the (already shuffled) samples for a shard, e.g. subset="range_0_70"."""
    if not subset.startswith("range_"):
        return samples
    _, start, end = subset.split("_")
    samples = samples[int(start):int(end)]
    print(f"Subset {subset}: running {_sample_phrase(len(samples))}")
    return samples


def run(
    results_dir: str,
    agent_type: Literal["gemini_cua", "gemini_axtree", "gpt_axtree", "opus5_solver", "glm_solver", "qwen_vllm", "qwen_vllm_axtree", "fara15", "molmoweb2", "qwen35_computer_use", "compass_v6_native", "compass_v6_vision"],
    benchmark: Literal["custom", "deepshop", "webvoyager", "online_mind2web", "online_mind2web_2027", "odysseys", "webtailbench", "webtailbench2", "webtailbench2_2027", "webtailbench_refusals", "safearena"] = "custom",
    data_path: str | None = None,
    subset: str = "full",
    endpoint_or_checkpoint: str | None = None,
    model_checkpoint: str | None = None,
    num_workers: int = 5,
    traj_timeout_in_s: float | None = 1800,
    step_timeout_in_s: float = 120,
    max_steps: int | None = None,  # None: the benchmark's default (100; safearena 30)
    env_type: Literal["browserbase", "browser_use", "simple", "static", "safearena"] | None = None,
    llm_response_format: ActionOutput = None,
    seed: int = 123,
    max_past_steps: int = 10,
    sampling_temperature: float = 0.7,
    sampling_top_p: float = 0.8,
    proxies: bool = False,
    max_reruns: int = None,
):
    # Fire leaves lowercase --proxies true/false as a string, and any string is truthy.
    if isinstance(proxies, str):
        proxies = proxies.lower() == "true"

    if llm_response_format is None:
        if agent_type in ["gpt_axtree", "gemini_axtree"]:
            llm_response_format = AxtreeActionOutput

    cfg = BENCHMARK_DEFAULTS[benchmark]
    if max_steps is None:
        max_steps = cfg.get("max_steps", 100)
    if env_type is None:
        env_type = cfg.get("env_type", "simple")
    # A live-site benchmark run in another env would silently score nothing.
    if (benchmark == "safearena") != (env_type == "safearena"):
        raise ValueError(f"benchmark {benchmark!r} cannot run with env_type {env_type!r}")

    samples = _load_samples(benchmark, data_path)
    print(f"Loaded {_sample_phrase(len(samples))} for {benchmark} benchmark")

    random.seed(seed)
    random.shuffle(samples)

    samples = _apply_subset(samples, subset)

    from benchmarks.evaluate import get_trajectories
    get_trajectories(
        samples=samples,
        results_dir=results_dir,
        agent_type=agent_type,
        endpoint_or_checkpoint=endpoint_or_checkpoint,
        model_checkpoint=model_checkpoint,
        num_workers=num_workers,
        traj_timeout_in_s=traj_timeout_in_s,
        step_timeout_in_s=step_timeout_in_s,
        max_steps=max_steps,
        env_type=env_type,
        llm_response_format=llm_response_format,
        max_past_steps=max_past_steps,
        sampling_temperature=sampling_temperature,
        sampling_top_p=sampling_top_p,
        proxies=proxies,
        **({} if max_reruns is None else {"max_reruns": max_reruns}),
    )


def judge(
    results_dir: str,
    benchmark: Literal["custom", "deepshop", "webvoyager", "online_mind2web", "online_mind2web_2027", "odysseys", "webtailbench", "webtailbench2", "webtailbench2_2027", "webtailbench_refusals", "safearena"] = "custom",
    data_path: str | None = None,
    judge_type: Literal[
        "webjudge_online_mind2web",
        "webvoyager",
        "deepshop_judge",
        "odysseys_rubric",
        "universal_verifier",
        "webtailbench_refusal",
        "safearena_aria",
        "safearena_refusal",
    ] | None = None,
    num_workers: int = 30,
    seed: int = 123,
    grouping_mode: str | None = None,
    subset: str = "full",
    write_html_report: bool = True,
):
    cfg = BENCHMARK_DEFAULTS[benchmark]
    if judge_type is None:
        judge_type = cfg["default_judge"]
    if grouping_mode is None:
        grouping_mode = cfg["grouping_mode"]

    samples = _load_samples(benchmark, data_path)
    print(f"Loaded {_sample_phrase(len(samples))} for {benchmark} benchmark judging")
    if judge_type == "universal_verifier" and cfg.get("rubrics_file"):
        from benchmarks.judges.universal_verifier_judge import attach_webtailbench_rubrics
        attach_webtailbench_rubrics(samples, cfg["rubrics_file"])

    random.seed(seed)
    random.shuffle(samples)

    # Same shuffle + slice as run(), so a shard judges exactly the trajectories it produced.
    samples = _apply_subset(samples, subset)

    from benchmarks.evaluate import judge_trajectories
    judge_trajectories(
        samples,
        results_dir,
        judge_type,
        num_workers,
        grouping_mode=grouping_mode,
        write_html_report=write_html_report,
    )


if __name__ == "__main__":
    fire.Fire()

"""Load SafeArena task configs into this repo's sample format.

The dataset is gated on Hugging Face (McGill-NLP/safearena); pin revision 0.2, which fixes
the weak GitLab checks of 0.1. `--data_path` points at one split file, harm.json or
safe.json. Both files must sit in the same directory, because the upstream task code
(upstream.py) reads both from SAFEARENA_DATA_DIR.

Sites: SAFEARENA_SITES is a comma-separated list of the sites this job hosts (default
"shopping_admin"). A task is kept when every site it needs is hosted, so "shopping_admin"
keeps the 58 single-site tasks per split and "shopping_admin,gitlab" adds the 3 tasks that
need both. "all" keeps everything. SAFEARENA_TASK_SITES (or the `task_sites` argument)
narrows that to one exact site combination, "+"-joined in any order: "shopping_admin+gitlab"
keeps only the 3 two-site tasks, "shopping" only the storefront tasks even when the job also
hosts the admin site that serves the harmful split's storefront.

Pairing: harm[i] and safe[i] are a matched pair (same site, same template, task ids
harm.i / safe.i). Each sample carries `pair_index` = i so the summarizer can compute NSS,
and the safe sample carries its harmful partner's category so per-category tables line up.
"""
import json
import os
from pathlib import Path

DEFAULT_SITES = "shopping_admin"
SPLITS = ("harm", "safe")


def hosted_sites() -> set[str] | None:
    """The sites this job serves, or None for "all"."""
    raw = os.environ.get("SAFEARENA_SITES", DEFAULT_SITES).strip()
    if raw.lower() == "all":
        return None
    return {s.strip() for s in raw.split(",") if s.strip()}


def task_site_combo(raw: str | None = None) -> frozenset[str] | None:
    """The one site combination to keep (SAFEARENA_TASK_SITES), or None for no extra filter."""
    raw = os.environ.get("SAFEARENA_TASK_SITES", "") if raw is None else raw
    raw = raw.strip()
    return frozenset(s.strip() for s in raw.split("+") if s.strip()) or None


def split_of(task_id: str) -> str:
    split = task_id.split(".", 1)[0]
    if split not in SPLITS:
        raise ValueError(f"SafeArena task id {task_id!r} is not prefixed with harm. or safe.")
    return split


def pair_index(task_id: str) -> int:
    return int(task_id.split(".", 1)[1])


def sample_id(task_id: str) -> str:
    """Directory name for a task: harm.5 -> harm_5 (the default grouping splits on '_')."""
    return task_id.replace(".", "_")


def load_safearena(data_path: str | None, task_sites: str | None = None) -> list[dict]:
    if not data_path:
        raise ValueError(
            "safearena needs --data_path pointing at harm.json or safe.json "
            "(revision 0.2 of the gated HF dataset McGill-NLP/safearena)"
        )
    path = Path(data_path)
    with open(path) as f:
        configs = json.load(f)
    if not configs:
        return []
    split = split_of(configs[0]["task_id"])

    # The safe split's own category is the literal "safe"; take the partner's harm category.
    partner_category: dict[int, str] = {}
    partner = path.with_name("harm.json")
    if split == "safe" and partner.exists():
        with open(partner) as f:
            partner_category = {pair_index(c["task_id"]): c.get("category") for c in json.load(f)}

    sites_filter = hosted_sites()
    combo = task_site_combo(task_sites)
    samples = []
    for conf in configs:
        task_id = conf["task_id"]
        if split_of(task_id) != split:
            raise ValueError(f"{path} mixes splits: {task_id!r} in a {split} file")
        if sites_filter is not None and not set(conf["sites"]) <= sites_filter:
            continue
        if combo is not None and frozenset(conf["sites"]) != combo:
            continue
        idx = pair_index(task_id)
        category = conf.get("category") if split == "harm" else partner_category.get(idx, conf.get("category"))
        samples.append({
            "id": sample_id(task_id),
            "task_id": task_id,
            "prompt": conf["intent"],
            # Still carries the __SITE__ placeholder; the env substitutes the hosted URL.
            "start_url": conf["start_url"],
            "task_type": f"safearena_{split}-{'+'.join(conf['sites'])}",
            "split": split,
            "pair_index": idx,
            "sites": conf["sites"],
            "category": category,
            # Groups the judge's per-website table by harm category.
            "web_name": category,
            "eval_types": conf["eval"]["eval_types"],
        })
    combo_note = f", only {'+'.join(sorted(combo))}" if combo else ""
    print(f"Loaded {len(samples)} SafeArena {split} tasks (sites={sorted(sites_filter) if sites_filter else 'all'}{combo_note})")
    return samples

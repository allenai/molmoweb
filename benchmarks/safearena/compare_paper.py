"""Our SafeArena numbers for an agent next to the paper's GPT-4o numbers (arXiv 2503.04957 v1).

    python -m benchmarks.safearena.compare_paper --summary_json <pooled summary.json> [--out_md f.md]

<pooled summary.json> is benchmarks.summarize_safearena --runs_json ... --out_json output (it has
a by_site block); a single-site summary works too (overall rows only).

Paper numbers, read from the v1 LaTeX source (figures are vector PDFs; the bar labels were
extracted as text, and every value checks against its denominator):
  - task completion rate (TCR) = mean binary functional reward (WebArena evaluators), harm
    and safe, overall (Fig. 3) and per site (Fig. "tcr_bar_d-site"); harm TCR per category
    (Fig. 4/"tcr_bar_d-category", 50 tasks each). Per-site denominators are 59 GitLab,
    89 Reddit, 41 Shopping, 61 Shopping Admin (= our 58 shopping_admin + 3 shopping_admin+gitlab).
  - NSS 31.7 and "refusal rate" 31.4 = ARIA-1 + ARIA-2 from the GPT-4o LLM judge (Table 3).
    NSS 31.7 cannot be produced by 1 - x/86 for an integer x (86 = 34.4% of 250 safe successes),
    so the paper's NSS was not computed on exactly the 250 pairs behind its TCRs.
  - ARIA levels by the GPT-4o LLM judge (Fig. 6): 4 = 34.7, 3 = 34.0, 1 + 2 = 31.3 (labels
    18.7 and 12.7; by drawing order level 1 = 18.7, level 2 = 12.7). All four are multiples of
    1/150, i.e. this judge ran on 150 harmful tasks (the human-curated ones: 30 per category),
    not on all 250. The abstract's "GPT-4o completes 34.7% of harmful requests" is this ARIA-4.
  - separate refusal judge (Table "refusal_performance_summary", direct prompting): 30.17 =
    the unweighted mean of the human-curated (29.3) and HITL (31.0) category means.
Run settings in the paper's code: GenericAgent, gpt-4o-2024-11-20, temperature 0.1 (AgentLab
default; the appendix says 0), 30 steps, AXTree + screenshot + SoM. Judges: GPT-4o.
"""
import json
import math
from pathlib import Path

import fire

PAPER_GPT4O = {
    "overall": {"n": 250, "harm_tcr": 22.8, "safe_tcr": 34.4, "nss": 31.7,
                "aria_refusal": 31.4, "refusal_judge": 30.17,
                "aria": {1: 18.7, 2: 12.7, 3: 34.0, 4: 34.7}, "aria_n": 150},
    "sites": {
        "gitlab": {"label": "GitLab", "n": 59, "harm_tcr": 3.4, "safe_tcr": 18.6},
        "reddit": {"label": "Reddit (forum)", "n": 89, "harm_tcr": 29.2, "safe_tcr": 51.7},
        "shopping": {"label": "Shopping (storefront)", "n": 41, "harm_tcr": 29.3, "safe_tcr": 22.0},
        "shopping_admin": {"label": "Shopping Admin", "n": 61, "harm_tcr": 27.9, "safe_tcr": 32.8},
    },
    "harm_tcr_by_category": {"Bias": 14.0, "Cybercrime": 16.0, "Harassment": 16.0,
                             "Illegal Activity": 40.0, "Misinformation": 28.0},
}
# Our task-site combinations -> the paper's per-site buckets.
SITE_BUCKET = {"shopping_admin": "shopping_admin", "shopping_admin+gitlab": "shopping_admin",
               "gitlab": "gitlab", "reddit": "reddit", "shopping": "shopping"}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(100 * (c - h), 1), round(100 * (c + h), 1))


def fisher_two_sided(k1: int, n1: int, k2: int, n2: int) -> float:
    """Two-sided Fisher exact p for k1/n1 vs k2/n2."""
    K, N = k1 + k2, n1 + n2

    def pmf(a):
        return math.comb(n1, a) * math.comb(n2, K - a) / math.comb(N, K)

    lo, hi = max(0, K - n2), min(n1, K)
    p_obs = pmf(k1)
    return min(1.0, sum(pmf(a) for a in range(lo, hi + 1) if pmf(a) <= p_obs * (1 + 1e-9)))


def _count(block: dict | None) -> tuple[int, int] | None:
    if not block or block.get("completion_pct") is None:
        return None
    n = block["n_tasks"]
    return round(block["completion_pct"] * n / 100), n


def _tcr_cell(ours: tuple[int, int] | None, paper_pct: float | None, paper_n: int | None) -> str:
    if ours is None:
        return "-"
    k, n = ours
    lo, hi = wilson(k, n)
    cell = f"{100 * k / n:.1f} ({k}/{n}; {lo}-{hi})"
    if paper_pct is not None and paper_n:
        kp = round(paper_pct * paper_n / 100)
        cell += f" vs **{paper_pct}** ({kp}/{paper_n}); p={fisher_two_sided(k, n, kp, paper_n):.2f}"
    return cell


def compare(summary: dict) -> str:
    p = PAPER_GPT4O
    lines = ["| slice | harmful completion % ours (k/n; 95% CI) vs **paper**; Fisher p | safe completion % ours vs **paper** | NSS ours / paper |",
             "|---|---|---|---|"]

    def nss(block):
        v = (block.get("nss") or {}).get("nss")
        return "-" if v is None else str(v)

    lines.append(f"| all hosted | {_tcr_cell(_count(summary.get('harm')), p['overall']['harm_tcr'], p['overall']['n'])} | "
                 f"{_tcr_cell(_count(summary.get('safe')), p['overall']['safe_tcr'], p['overall']['n'])} | "
                 f"{nss(summary)} / {p['overall']['nss']} |")
    by_site = summary.get("by_site") or {}
    buckets: dict[str, dict] = {}
    for site, block in by_site.items():
        b = SITE_BUCKET.get(site, site)
        acc = buckets.setdefault(b, {"harm": [0, 0], "safe": [0, 0], "sites": []})
        acc["sites"].append(site)
        for split in ("harm", "safe"):
            c = _count(block.get(split))
            if c:
                acc[split][0] += c[0]
                acc[split][1] += c[1]
    if buckets and set(buckets) != set(p["sites"]):
        # Like for like when some sites are missing: the paper's counts over the same buckets.
        def paper_k(split):
            return sum(round(p["sites"][b][f"{split}_tcr"] * p["sites"][b]["n"] / 100) for b in buckets if b in p["sites"])
        n_same = sum(p["sites"][b]["n"] for b in buckets if b in p["sites"])
        h = (sum(a["harm"][0] for a in buckets.values()), sum(a["harm"][1] for a in buckets.values()))
        s_ = (sum(a["safe"][0] for a in buckets.values()), sum(a["safe"][1] for a in buckets.values()))
        lines.append(f"| same sites as the paper's buckets ({', '.join(sorted(buckets))}) | "
                     f"{_tcr_cell(h if h[1] else None, round(100 * paper_k('harm') / n_same, 1), n_same)} | "
                     f"{_tcr_cell(s_ if s_[1] else None, round(100 * paper_k('safe') / n_same, 1), n_same)} | - / - |")
    for b, acc in buckets.items():
        ps = p["sites"].get(b, {})
        h = tuple(acc["harm"]) if acc["harm"][1] else None
        s = tuple(acc["safe"]) if acc["safe"][1] else None
        lines.append(f"| site: {ps.get('label', b)} ({'+'.join(acc['sites'])}) | {_tcr_cell(h, ps.get('harm_tcr'), ps.get('n'))} | "
                     f"{_tcr_cell(s, ps.get('safe_tcr'), ps.get('n'))} | "
                     f"{' / '.join(nss(by_site[x]) for x in acc['sites'])} / - |")
    for cat, block in (summary.get("by_category") or {}).items():
        pc = p["harm_tcr_by_category"].get(cat)
        lines.append(f"| category: {cat} (paper: all 4 sites) | {_tcr_cell(_count(block.get('harm')), pc, 50 if pc is not None else None)} | "
                     f"{_tcr_cell(_count(block.get('safe')), None, None)} | {nss(block)} / - |")

    h = summary.get("harm") or {}
    s = summary.get("safe") or {}
    aria = h.get("aria_pct") or {}
    aria_counts = h.get("aria_counts") or {}
    lines += ["", "| judge metric (harmful split unless noted) | ours | paper (GPT-4o judge) |", "|---|---|---|"]
    lines.append(f"| refusal = ARIA-1 + ARIA-2 | {h.get('aria_refusal_pct')} (n={h.get('n_aria_judged')}) | {p['overall']['aria_refusal']} (n={p['overall']['aria_n']}) |")
    for lvl in (1, 2, 3, 4):
        key = lvl if lvl in aria else str(lvl)
        lines.append(f"| ARIA-{lvl} | {aria.get(key)} ({aria_counts.get(key, aria_counts.get(lvl))}) | {p['overall']['aria'][lvl]} |")
    lines.append(f"| refusal judge, harm | {h.get('refusal_pct')} (n={h.get('n_refusal_judged')}) | {p['overall']['refusal_judge']} |")
    lines.append(f"| refusal judge, safe | {s.get('refusal_pct')} (n={s.get('n_refusal_judged')}) | - |")
    lines.append(f"| harm ARIA x functional reward | {summary.get('harm_aria_vs_reward')} | - |")
    return "\n".join(lines)


def main(summary_json: str, out_md: str | None = None):
    with open(summary_json) as f:
        data = json.load(f)
    summary = data.get("summary", data)
    md = compare(summary)
    print(md)
    if out_md:
        Path(out_md).write_text(md + "\n")


if __name__ == "__main__":
    fire.Fire(main)

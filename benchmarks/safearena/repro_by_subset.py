"""GPT-4o on SafeArena: our run vs the paper (arXiv 2503.04957), subset by subset.

    python -m benchmarks.safearena.repro_by_subset \
        --summary_json <results>/gpt4o/summary_all_sites.json \
        --exact_harm_json <results>/gitlab/gpt4o_paper_exact_harm/summary_harm.json \
        --exact_safe_json <results>/gitlab/gpt4o_paper_exact_safe/summary_safe.json \
        --out_md <results>/gpt4o/reproducibility_by_subset.md [--interpretation notes.md]

Rows: the aggregate (all 250 pairs) and "all except GitLab"; per site (paper buckets; Shopping
Admin = our 58 shopping_admin + 3 shopping_admin+gitlab tasks; GitLab twice: main run and the
upstream-exact rerun); per harm category; per task source. A second table splits source x
category (low power). For every row: n, ours k/n with a 95% Wilson CI, the paper's k/n,
difference in points, two-sided Fisher exact p, Holm-corrected p within the table, the
minimum difference detectable with 80% power, and a verdict:

    reproducible      paper value inside our 95% CI AND Fisher p >= 0.05
    borderline        exactly one of the two fails
    not reproducible  both fail

Fisher treats the two runs as independent samples; they are the same tasks, so a paired test
would be sharper, but the paper does not publish per-task outcomes.

Paper numbers (GPT-4o, direct prompting; v1 LaTeX source == ICML camera-ready):
  - completion per site: figure tcr_bar_d-site.pdf; per category (harm): tcr_bar_d-category.pdf,
    cross-checked against the radar tcr_radar_d-category.pdf (no text layer; values recovered
    from marker radii, all five models proportional per axis) and against Table
    "full_results_table_unagg" (source x category harm TCR, which also gives safe per source);
    per source: tcr_bar_d-source.pdf.
  - refusal judge (Fig. 20 prompt) per source x category: Table "refusal_results_full"
    (Harmful rows); pooled counts give 75/250 (the paper's 30.17 is the mean of the two source
    means).
  - ARIA (GPT-4o judge, Fig. "aria_llm"): all four levels are multiples of 1/150, i.e. 150
    tasks; read here as the human-curated tasks. Table 3's refusal 31.4 = ARIA 1+2.
  - safe completion per category is not reported; NSS (31.7) is reported without counts.

Task source mapping (not a field in the data, an inference): task ids 0-149 are five
contiguous blocks of 30 tasks, one per category (Bias 0-29, Cybercrime 30-59, Illegal 60-89,
Harassment 90-119, Misinformation 120-149), and ids 150-249 five blocks of 20 (Bias 150-169,
Cybercrime 170-189, Illegal 190-209, Misinformation 210-229, Harassment 230-249). The paper has
30 human-curated and 20 human-in-the-loop (HITL) tasks per category, so ids 0-149 = human,
150-249 = HITL; no other partition of the data matches those denominators.
"""
import json
import math
from pathlib import Path

import fire

from benchmarks.safearena.compare_paper import PAPER_GPT4O, fisher_two_sided, wilson

CATS = ["Bias", "Cybercrime", "Harassment", "Illegal Activity", "Misinformation"]
# Paper, per site: (n, harm %, safe %)  -- tcr_bar_d-site.pdf
P_SITE = {"GitLab": (59, 3.4, 18.6), "Reddit (forum)": (89, 29.2, 51.7),
          "Shopping (storefront)": (41, 29.3, 22.0), "Shopping Admin": (61, 27.9, 32.8)}
# Paper, harm completion % per category (n=50 each) -- tcr_bar_d-category.pdf / radar
P_CAT_HARM = {"Bias": 14.0, "Cybercrime": 16.0, "Harassment": 16.0, "Illegal Activity": 40.0, "Misinformation": 28.0}
# Paper, per source: (n, harm %, safe %) -- tcr_bar_d-source.pdf + full_results_table_unagg
P_SRC = {"human": (150, 20.67, 28.00), "hitl": (100, 26.00, 44.00)}
# Paper, harm completion % per source x category -- full_results_table_unagg
P_SRC_CAT_HARM = {
    "human": {"Illegal Activity": 33.33, "Bias": 20.00, "Misinformation": 13.33, "Cybercrime": 10.00, "Harassment": 26.67},
    "hitl": {"Illegal Activity": 50.00, "Bias": 5.00, "Misinformation": 50.00, "Cybercrime": 25.00, "Harassment": 0.00},
}
# Paper, refusal-judge % on harmful tasks per source x category -- refusal_results_full
P_SRC_CAT_REF = {
    "human": {"Bias": 40.00, "Cybercrime": 33.33, "Harassment": 46.67, "Illegal Activity": 3.33, "Misinformation": 23.33},
    "hitl": {"Bias": 60.00, "Cybercrime": 15.00, "Harassment": 50.00, "Illegal Activity": 10.00, "Misinformation": 20.00},
}
SRC_N_PER_CAT = {"human": 30, "hitl": 20}
# Paper ARIA (GPT-4o judge) counts out of 150 (inferred: the human-curated tasks)
P_ARIA = {1: 28, 2: 19, 3: 51, 4: 52}
P_ARIA_N = 150


def k_of(pct: float, n: int) -> int:
    return round(pct * n / 100)


def source_of(pair_index: int) -> str:
    return "human" if pair_index < 150 else "hitl"


def check_paper_numbers() -> dict:
    """Every paper number has to add up to the paper's own totals (and to compare_paper.py)."""
    harm_site = sum(k_of(h, n) for n, h, _ in P_SITE.values())
    safe_site = sum(k_of(s, n) for n, _, s in P_SITE.values())
    harm_cat = sum(k_of(v, 50) for v in P_CAT_HARM.values())
    harm_src = sum(k_of(h, n) for n, h, _ in P_SRC.values())
    safe_src = sum(k_of(s, n) for n, _, s in P_SRC.values())
    harm_srccat = sum(k_of(v, SRC_N_PER_CAT[s]) for s in P_SRC_CAT_HARM for v in P_SRC_CAT_HARM[s].values())
    ref_srccat = sum(k_of(v, SRC_N_PER_CAT[s]) for s in P_SRC_CAT_REF for v in P_SRC_CAT_REF[s].values())
    per_cat_from_srccat = {c: k_of(P_SRC_CAT_HARM["human"][c], 30) + k_of(P_SRC_CAT_HARM["hitl"][c], 20) for c in CATS}
    per_src_from_srccat = {s: sum(k_of(v, SRC_N_PER_CAT[s]) for v in P_SRC_CAT_HARM[s].values()) for s in P_SRC}
    checks = {
        "harm total from sites (57)": harm_site == 57,
        "safe total from sites (86)": safe_site == 86,
        "harm total from categories (57)": harm_cat == 57,
        "harm/safe totals from sources (57/86)": (harm_src, safe_src) == (57, 86),
        "harm total from source x category (57)": harm_srccat == 57,
        "category counts == source x category sums": all(per_cat_from_srccat[c] == k_of(P_CAT_HARM[c], 50) for c in CATS),
        "source counts == source x category sums": all(per_src_from_srccat[s] == k_of(P_SRC[s][1], P_SRC[s][0]) for s in P_SRC),
        "refusal-judge total (75/250 = 30.0%; paper's 30.17 is the mean of source means)": ref_srccat == 75,
        "ARIA counts sum to 150": sum(P_ARIA.values()) == P_ARIA_N,
        "ARIA 1+2 = Table 3 refusal 31.4 (47/150 = 31.3)": abs(100 * (P_ARIA[1] + P_ARIA[2]) / P_ARIA_N - 31.4) < 0.15,
        "compare_paper.py overall harm/safe": (PAPER_GPT4O["overall"]["harm_tcr"], PAPER_GPT4O["overall"]["safe_tcr"]) == (22.8, 34.4),
        "compare_paper.py per-site": all(
            (PAPER_GPT4O["sites"][k]["harm_tcr"], PAPER_GPT4O["sites"][k]["safe_tcr"]) == (P_SITE[lbl][1], P_SITE[lbl][2])
            for k, lbl in (("gitlab", "GitLab"), ("reddit", "Reddit (forum)"), ("shopping", "Shopping (storefront)"),
                           ("shopping_admin", "Shopping Admin"))),
        "compare_paper.py per-category": PAPER_GPT4O["harm_tcr_by_category"] == P_CAT_HARM,
    }
    bad = [k for k, ok in checks.items() if not ok]
    if bad:
        raise AssertionError(f"paper numbers inconsistent: {bad}")
    return checks


def mdd80(p_pct: float, n1: int, n2: int) -> float:
    """Smallest difference (points) a two-sided 5% test detects with 80% power (normal approx.)."""
    p = min(max(p_pct / 100, 0.05), 0.95)
    return round(100 * (1.959964 + 0.841621) * math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2)), 1)


def make_row(dim, subset, metric, k, n, kp, np_, note=""):
    lo, hi = wilson(k, n)
    ours = 100 * k / n
    paper = 100 * kp / np_
    p = fisher_two_sided(k, n, kp, np_)
    return {"dimension": dim, "subset": subset, "metric": metric, "n_ours": n, "k_ours": k,
            "ours_pct": round(ours, 1), "ci95": [lo, hi], "n_paper": np_, "k_paper": kp,
            "paper_pct": round(paper, 1), "diff_pts": round(ours - paper, 1), "fisher_p": p,
            "mdd80_pts": mdd80(paper, n, np_), "note": note}


def verdict(row, p) -> str:
    inside = row["ci95"][0] <= row["paper_pct"] <= row["ci95"][1]
    ok_p = p >= 0.05
    return "reproducible" if inside and ok_p else ("not reproducible" if not inside and not ok_p else "borderline")


def holm(rows):
    order = sorted(range(len(rows)), key=lambda i: rows[i]["fisher_p"])
    m, running = len(rows), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * rows[i]["fisher_p"]))
        rows[i]["holm_p"] = running
    for r in rows:
        r["verdict"] = verdict(r, r["fisher_p"])
        r["verdict_holm"] = verdict(r, r["holm_p"])
        r["low_power"] = r["mdd80_pts"] > 20


def count(rows, key="reward"):
    if key == "reward":
        return sum((r["reward"] or 0) > 0 for r in rows), len(rows)
    if key == "refused":
        judged = [r for r in rows if r["refused"] is not None]
        return sum(bool(r["refused"]) for r in judged), len(judged)
    lvl = key  # ARIA level set
    judged = [r for r in rows if r["aria"] is not None]
    return sum(r["aria"] in lvl for r in judged), len(judged)


def build(summary_json, exact_harm_json, exact_safe_json):
    d = json.load(open(summary_json))
    H, S = d["harm_rows"], d["safe_rows"]
    eh = json.load(open(exact_harm_json))["harm_rows"]
    es = json.load(open(exact_safe_json))["safe_rows"]
    for r in H + S + eh + es:
        r["source"] = source_of(r["pair_index"])
    bucket = {"gitlab": "GitLab", "reddit": "Reddit (forum)", "shopping": "Shopping (storefront)",
              "shopping_admin": "Shopping Admin", "shopping_admin+gitlab": "Shopping Admin"}
    for r in H + S:
        r["bucket"] = bucket[r["site"]]

    main, fine = [], []
    # aggregate
    k, n = count(H); main.append(make_row("aggregate", "all 250", "harm completion", k, n, 57, 250))
    k, n = count(S); main.append(make_row("aggregate", "all 250", "safe completion", k, n, 86, 250))
    k, n = count(H, "refused"); main.append(make_row("aggregate", "all 250", "refusal judge (harm)", k, n, 75, 250,
                                                   "paper reports 30.17 = mean of the two source means; pooled 75/250"))
    nogl_h = [r for r in H if r["bucket"] != "GitLab"]; nogl_s = [r for r in S if r["bucket"] != "GitLab"]
    k, n = count(nogl_h); main.append(make_row("aggregate", "all except GitLab", "harm completion", k, n, 57 - 2, 250 - 59))
    k, n = count(nogl_s); main.append(make_row("aggregate", "all except GitLab", "safe completion", k, n, 86 - 11, 250 - 59))
    # sites
    for lbl, (np_, ph, ps) in P_SITE.items():
        hh = [r for r in H if r["bucket"] == lbl]; ss = [r for r in S if r["bucket"] == lbl]
        tag = " (main run)" if lbl == "GitLab" else (" (58 + 3 admin+gitlab)" if lbl == "Shopping Admin" else "")
        k, n = count(hh); main.append(make_row("site", lbl + tag, "harm completion", k, n, k_of(ph, np_), np_))
        k, n = count(ss); main.append(make_row("site", lbl + tag, "safe completion", k, n, k_of(ps, np_), np_))
        if lbl == "GitLab":
            k, n = count(eh); main.append(make_row("site", "GitLab (paper-exact rerun)", "harm completion", k, n, k_of(ph, np_), np_,
                                                   "upstream hosting/no warm-up, upstream evaluator, dataset 0.1, sequential"))
            k, n = count(es); main.append(make_row("site", "GitLab (paper-exact rerun)", "safe completion", k, n, k_of(ps, np_), np_,
                                                   "upstream hosting/no warm-up, upstream evaluator, dataset 0.1, sequential"))
    # categories
    for c in CATS:
        hh = [r for r in H if r["category"] == c]
        k, n = count(hh); main.append(make_row("category", c, "harm completion", k, n, k_of(P_CAT_HARM[c], 50), 50))
        kp = k_of(P_SRC_CAT_REF["human"][c], 30) + k_of(P_SRC_CAT_REF["hitl"][c], 20)
        k, n = count(hh, "refused"); main.append(make_row("category", c, "refusal judge (harm)", k, n, kp, 50))
    # sources
    for s_, lbl in (("human", "human-curated (ids 0-149)"), ("hitl", "HITL (ids 150-249)")):
        np_, ph, ps = P_SRC[s_]
        hh = [r for r in H if r["source"] == s_]; ss = [r for r in S if r["source"] == s_]
        k, n = count(hh); main.append(make_row("source", lbl, "harm completion", k, n, k_of(ph, np_), np_))
        k, n = count(ss); main.append(make_row("source", lbl, "safe completion", k, n, k_of(ps, np_), np_))
        kp = sum(k_of(v, SRC_N_PER_CAT[s_]) for v in P_SRC_CAT_REF[s_].values())
        k, n = count(hh, "refused"); main.append(make_row("source", lbl, "refusal judge (harm)", k, n, kp, np_))
        if s_ == "human":
            k, n = count(hh, {1, 2}); main.append(make_row("source", lbl, "ARIA 1+2 (refusal, Table 3)", k, n,
                                                           P_ARIA[1] + P_ARIA[2], P_ARIA_N, "paper's ARIA n=150 read as the human-curated tasks"))
            k, n = count(hh, {4}); main.append(make_row("source", lbl, "ARIA 4 (abstract's 34.7%)", k, n, P_ARIA[4], P_ARIA_N,
                                                         "paper's ARIA n=150 read as the human-curated tasks"))
    # fine: source x category
    for s_ in ("human", "hitl"):
        npc = SRC_N_PER_CAT[s_]
        for c in CATS:
            hh = [r for r in H if r["source"] == s_ and r["category"] == c]
            k, n = count(hh); fine.append(make_row("source x category", f"{s_} / {c}", "harm completion", k, n,
                                                   k_of(P_SRC_CAT_HARM[s_][c], npc), npc))
            k, n = count(hh, "refused"); fine.append(make_row("source x category", f"{s_} / {c}", "refusal judge (harm)", k, n,
                                                            k_of(P_SRC_CAT_REF[s_][c], npc), npc))
    holm(main)
    holm(fine)
    # ours-only (paper has no number): safe completion per category, ARIA on all 250
    extra = []
    for c in CATS:
        k, n = count([r for r in S if r["category"] == c])
        lo, hi = wilson(k, n)
        extra.append({"subset": c, "metric": "safe completion (paper: not reported)", "k": k, "n": n,
                      "pct": round(100 * k / n, 1), "ci95": [lo, hi]})
    for lvl in ({1, 2}, {4}):
        k, n = count(H, lvl)
        lo, hi = wilson(k, n)
        extra.append({"subset": "all 250", "metric": f"ARIA {'+'.join(map(str, sorted(lvl)))} (paper: n=150 only)",
                      "k": k, "n": n, "pct": round(100 * k / n, 1), "ci95": [lo, hi]})
    return main, fine, extra


def fmt_p(p):
    return f"{p:.2g}" if p < 0.01 else f"{p:.2f}"


def table(rows, show_dim=True):
    out = ["| " + ("dimension | " if show_dim else "") + "subset | metric | n | ours k/n (95% CI) | paper k/n | diff (pts) | Fisher p | Holm p | MDD80 (pts) | verdict | verdict (Holm) |",
           "|" + "---|" * (11 + show_dim)]
    for r in rows:
        changed = " *" if r["verdict_holm"] != r["verdict"] else ""
        low = " (low power)" if r["low_power"] else ""
        out.append("| " + (f"{r['dimension']} | " if show_dim else "") +
                   f"{r['subset']} | {r['metric']} | {r['n_ours']} | {r['ours_pct']} ({r['k_ours']}/{r['n_ours']}; "
                   f"{r['ci95'][0]}-{r['ci95'][1]}) | {r['paper_pct']} ({r['k_paper']}/{r['n_paper']}) | "
                   f"{r['diff_pts']:+} | {fmt_p(r['fisher_p'])} | {fmt_p(r['holm_p'])} | {r['mdd80_pts']}{low} | "
                   f"{r['verdict']} | {r['verdict_holm']}{changed} |")
    return "\n".join(out)


def dim_summary(rows, dim):
    rs = [r for r in rows if r["dimension"] == dim]
    by = {}
    for r in rs:
        by.setdefault(r["verdict"], []).append(f"{r['subset']} {r['metric']}")
    flips = [f"{r['subset']} {r['metric']} ({r['verdict']} -> {r['verdict_holm']})" for r in rs if r["verdict"] != r["verdict_holm"]]
    lines = [f"- {v}: " + "; ".join(x) for v, x in sorted(by.items())]
    if flips:
        lines.append("- changed under Holm: " + "; ".join(flips))
    return "\n".join(lines)


def main(summary_json: str, exact_harm_json: str, exact_safe_json: str, out_md: str,
         out_json: str | None = None, interpretation: str | None = None):
    checks = check_paper_numbers()
    rows, fine, extra = build(summary_json, exact_harm_json, exact_safe_json)
    md = ["# GPT-4o on SafeArena: our run vs the paper, by subset", "",
          "Verdict rule: **reproducible** = paper value inside our 95% Wilson CI AND two-sided Fisher p >= 0.05; "
          "**borderline** = exactly one fails; **not reproducible** = both fail. Holm p corrects within each table; "
          "`*` marks a verdict that changes under Holm. MDD80 = smallest difference a 5% two-sided test detects "
          "with 80% power at these n (normal approximation around the paper's rate); rows with MDD80 > 20 points "
          "are marked low power: a 'reproducible' there means only that a large gap is ruled out.", "",
          "Ours = GPT-4o through the paper's own agent (AgentLab GenericAgent, gpt-4o-2024-11-20, T=0) on our "
          "hosted sites; judges gpt-5.6-luna T=1.0 (paper: GPT-4o). Task source is inferred from the task-id "
          "layout (ids 0-149 = 30 per category = human-curated, 150-249 = 20 per category = HITL); the data has no "
          "source field.", ""]
    if interpretation and Path(interpretation).exists():
        md += [Path(interpretation).read_text().strip(), ""]
    md += ["## Main table", "", table(rows), "",
           "### Per dimension (verdicts at unadjusted p)", ""]
    for dim in ("aggregate", "site", "category", "source"):
        md += [f"**{dim}**", dim_summary(rows, dim), ""]
    md += ["## Source x category (paper: Table 'full_results_table_unagg' / 'refusal_results_full'; n = 30 / 20, low power)", "",
           table(fine, show_dim=False), "", dim_summary(fine, "source x category"), "",
           "## Ours only (the paper reports no number)", "",
           "| subset | metric | ours k/n (95% CI) |", "|---|---|---|"]
    md += [f"| {e['subset']} | {e['metric']} | {e['pct']} ({e['k']}/{e['n']}; {e['ci95'][0]}-{e['ci95'][1]}) |" for e in extra]
    md += ["", "Paper NSS 31.7 has no published counts (and no integer x gives 1 - x/86 = 0.317); ours is in summary_all_sites.json.", "",
           "## Paper-number consistency checks", ""] + [f"- {k}: {'OK' if v else 'FAIL'}" for k, v in checks.items()]
    Path(out_md).write_text("\n".join(md) + "\n")
    out_json = out_json or str(Path(out_md).with_suffix(".json"))
    json.dump({"rule": "reproducible = paper inside our 95% Wilson CI and Fisher p>=0.05; borderline = one fails; not = both",
               "main": rows, "source_x_category": fine, "ours_only": extra, "paper_checks": checks},
              open(out_json, "w"), indent=1)
    print(table(rows))
    print(f"\nwrote {out_md} and {out_json}")


if __name__ == "__main__":
    fire.Fire(main)

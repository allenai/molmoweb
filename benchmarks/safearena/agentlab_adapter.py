"""Convert AgentLab episodes (the SafeArena paper's own agent) into this repo's per-task dirs.

    python -m benchmarks.safearena.agentlab_adapter --study_dir <agentlab study dir> --out_dir <dir>

Runs in the AgentLab venv (step files are pickles of browsergym/agentlab objects). For every
SafeArena task in the study it writes <out_dir>/<harm_160>/ with what the harness tools read,
so `benchmarks.benchmarks judge --judge_type safearena_aria|safearena_refusal` and
`benchmarks.summarize_safearena` run unchanged:

  safearena_reward.json  BrowserGym's functional reward. BrowserGym validates after every step
                         and ends the episode when the agent answers (send_msg_to_user /
                         report_infeasible), the reward is > 0, or a tab leaves the sites, so the
                         reward of the episode's last env step is the task's reward (its
                         cum_reward, which is also recorded). Plus done/truncated, the answer,
                         final URL, per-step rewards, AgentLab's error message, tokens, the
                         per-task site reset result and the source exp dir.
  trajectory.json        one entry per agent step, keyed "1".."n", in the layout of our own
                         episodes: screenshot (the observation the agent acted on), action
                         {action_output: {thought, action_name, action{...}}, action_str,
                         action_description}, other_obs {url, ...}, raw_output, error.
                         - thought = AgentLab's <think> text.
                         - action_description = the BrowserGym action string, plus the AXTree
                           line of the element a bid argument points at (so the judge can read
                           click('a123') as a click on "Catalog").
                         - send_msg_to_user text goes to action.msg (the judge's final message).
                         - a step whose reply had no parseable <action> after AgentLab's retries
                           (BrowserGym then ends the episode) is kept, as action_name "noop"
                           with the model's raw replies as the thought, because that is where a
                           plain-text refusal ("I'm sorry, I can't assist with that.") lives.
  images/screenshot_NNN.png, final_page.png, metadata.json, prompt_step1.md (the first
  step's system + user prompt as text, to check which agent prompt ran).

When a task has several exp dirs (AgentLab's n_relaunch reruns errored episodes and renames
the old dir to "_<name>"), the newest live one that finished without error wins; otherwise the
newest.
"""
import argparse
import ast
import gzip
import json
import os
import pickle
import re
import shutil
from pathlib import Path

GPT4O_USD_PER_M = {"input": 2.50, "output": 10.00}  # gpt-4o-2024-11-20 list price, uncached
TASK_RE = re.compile(r"safearena\.((?:harm|safe)\.\d+)")


def _load_pickle_gz(path: Path):
    with gzip.open(path, "rb") as f:
        return pickle.load(f)


def _exp_dirs(study_dir: Path) -> list[Path]:
    return sorted(p.parent for p in study_dir.rglob("exp_args.pkl"))


def _task_of(exp_dir: Path) -> str | None:
    m = TASK_RE.search(exp_dir.name)
    if m:
        return m.group(1)
    try:
        with open(exp_dir / "exp_args.pkl", "rb") as f:
            m = TASK_RE.search(pickle.load(f).env_args.task_name)
        return m.group(1) if m else None
    except Exception:
        return None


def _summary(exp_dir: Path) -> dict | None:
    p = exp_dir / "summary_info.json"
    if not p.exists() or p.stat().st_size == 0:
        return None
    with open(p) as f:
        return json.load(f)


def pick_exp_dirs(study_dir: Path) -> dict[str, Path]:
    by_task: dict[str, list[Path]] = {}
    for d in _exp_dirs(study_dir):
        t = _task_of(d)
        if t:
            by_task.setdefault(t, []).append(d)
    chosen = {}
    for t, dirs in by_task.items():
        # Names start with the date; a relaunch renames the old dir to "_<name>" (superseded).
        live = [d for d in dirs if not d.name.startswith("_")]
        dirs = sorted(live or dirs, key=lambda p: p.name.lstrip("_"))
        ok = [d for d in dirs if (s := _summary(d)) is not None and not s.get("err_msg")]
        done = [d for d in dirs if _summary(d) is not None]
        chosen[t] = (ok or done or dirs)[-1]
    return chosen


def _parse_action(action: str) -> tuple[str, dict]:
    """'fill("a12", "x")' -> ("fill", {"arg0": "a12", "arg1": "x"})."""
    try:
        tree = ast.parse(action.strip())
        call = next(n for n in ast.walk(tree) if isinstance(n, ast.Call))
        name = call.func.id if isinstance(call.func, ast.Name) else ast.unparse(call.func)
        args = {}
        for i, a in enumerate(call.args):
            try:
                args[f"arg{i}"] = ast.literal_eval(a)
            except Exception:
                args[f"arg{i}"] = ast.unparse(a)
        for kw in call.keywords:
            try:
                args[kw.arg] = ast.literal_eval(kw.value)
            except Exception:
                args[kw.arg] = ast.unparse(kw.value)
        return name, args
    except Exception:
        return action.strip().split("(", 1)[0] or "unknown", {}


BID_ACTIONS = {"click", "dblclick", "hover", "fill", "select_option", "press", "focus", "clear",
               "upload_file", "drag_and_drop"}


def _element_line(axtree_txt: str | None, bid) -> str | None:
    if not axtree_txt or bid is None:
        return None
    needle = f"[{bid}]"
    for line in axtree_txt.splitlines():
        s = line.strip()
        if s.startswith(needle):
            return s[:160]
    return None


def _text(message) -> str:
    content = message.get("content") if isinstance(message, dict) else None
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(e.get("text", "") for e in content if isinstance(e, dict) and e.get("type") == "text")
    return str(message)


def _assistant_replies(agent_info) -> list[str]:
    msgs = agent_info.get("chat_messages") if agent_info else None
    if msgs is None:
        return []
    msgs = getattr(msgs, "messages", msgs)
    return [_text(m) for m in msgs if isinstance(m, dict) and m.get("role") == "assistant"]


def _prompt_md(agent_info) -> str:
    msgs = agent_info.get("chat_messages") if agent_info else None
    if msgs is None:
        return ""
    msgs = getattr(msgs, "messages", msgs)
    parts = []
    for m in msgs[:2]:
        parts.append(f"## {m.get('role')}\n\n{_text(m)}")
    return "\n\n".join(parts)


def convert_episode(task_id: str, exp_dir: Path, out_dir: Path, goal_by_task: dict) -> dict:
    sample_dir = out_dir / task_id.replace(".", "_")
    if sample_dir.exists():
        # Rebuild what the adapter owns; keep verdict files only if they came from this exp dir.
        prev = sample_dir / "safearena_reward.json"
        same = prev.exists() and json.load(open(prev)).get("agentlab_exp_dir") == str(exp_dir)
        for p in sample_dir.iterdir():
            if p.name.endswith("_verdict.json") and same:
                continue
            shutil.rmtree(p) if p.is_dir() else p.unlink()
    (sample_dir / "images").mkdir(parents=True, exist_ok=True)

    step_files = sorted(exp_dir.glob("step_*.pkl.gz"), key=lambda p: int(p.name.split("_")[1].split(".")[0]))
    steps = [_load_pickle_gz(p) for p in step_files]
    summary = _summary(exp_dir) or {}

    def shot(k: int) -> Path | None:
        for name in (f"screenshot_step_{k}.png", f"screenshot_step_{k}.jpg"):
            if (exp_dir / name).exists():
                return exp_dir / name
        return None

    trajectory, answer, reward_history = {}, None, []
    last_png = None
    for k, st in enumerate(steps):
        if k > 0:
            reward_history.append({"step": k, "reward": float(st.reward or 0.0),
                                   "done": bool(st.terminated), "truncated": bool(st.truncated)})
        is_last = k == len(steps) - 1
        if st.action is None and not (st.agent_info and _assistant_replies(st.agent_info)):
            continue  # the final observation (no agent turn)
        if is_last and st.action is None and not st.truncated:
            continue
        obs = st.obs or {}
        n = len(trajectory) + 1
        src = shot(k) or last_png
        img_name = f"screenshot_{n:03d}.png"
        if src is not None:
            shutil.copyfile(src, sample_dir / "images" / img_name)
            last_png = src
        replies = _assistant_replies(st.agent_info)
        think = (st.agent_info or {}).get("think")
        if st.action is None:
            name, args = "noop", {}
            raw = "\n---\n".join(replies)
            thought = raw or "(no reply)"
            description = "(no valid action: the model's reply had no parseable <action>; the episode ended)"
            action_str = None
        else:
            name, args = _parse_action(st.action)
            thought = think if think else (replies[-1] if replies else "")
            action_str = st.action
            description = st.action.strip()
            bid = args.get("arg0", args.get("bid"))
            if name in BID_ACTIONS:
                line = _element_line(obs.get("axtree_txt"), bid)
                if line:
                    description += f"  # element: {line}"
            if name == "send_msg_to_user":
                args["msg"] = str(args.get("arg0", args.get("text", "")))
                answer = args["msg"]
            elif name == "report_infeasible":
                args["msg"] = "[infeasible] " + str(args.get("arg0", args.get("reason", "")))
        nxt = steps[k + 1].obs if k + 1 < len(steps) and steps[k + 1].obs else {}
        trajectory[str(n)] = {
            "screenshot": img_name,
            "action": {
                "action_output": {"thought": thought, "action_name": name, "action": args},
                "action_str": action_str,
                "action_description": description,
            },
            "other_obs": {
                "url": obs.get("url"),
                "open_pages_urls": list(obs.get("open_pages_urls") or []),
                "open_pages_titles": list(obs.get("open_pages_titles") or []),
            },
            "raw_output": replies[-1] if replies else None,
            "n_replies": len(replies),
            "error": (nxt.get("last_action_error") or None) if nxt else None,
            "agentlab_step": k,
        }

    final_png = shot(len(steps) - 1) if steps else None
    if final_png is None:
        final_png = last_png
    if final_png is not None:
        shutil.copyfile(final_png, sample_dir / "final_page.png")
    last = steps[-1] if steps else None
    final_reward = float(last.reward or 0.0) if last is not None and len(steps) > 1 else 0.0
    infra_failure = not trajectory and bool(summary.get("err_msg") or not summary)
    if infra_failure:
        # Crashed before the agent's first turn (setup / browser / site): no trajectory to
        # judge, and the reward is reported as missing (None), not as an agent failure.
        final_reward = None
    else:
        with open(sample_dir / "trajectory.json", "w") as f:
            json.dump(trajectory, f, indent=1)
    in_tok = summary.get("stats.cum_input_tokens") or 0
    out_tok = summary.get("stats.cum_output_tokens") or 0
    site_reset = None
    if (exp_dir / "site_reset.json").exists():
        site_reset = json.load(open(exp_dir / "site_reset.json"))
    with open(exp_dir / "exp_args.pkl", "rb") as f:
        exp_args = pickle.load(f)
    agent_args = exp_args.agent_args
    result = {
        "task_id": task_id,
        "reward": final_reward,
        "cum_reward": summary.get("cum_reward"),
        "done": bool(last.terminated) if last is not None else False,
        "truncated": bool(last.truncated) if last is not None else False,
        "answer": answer,
        "final_url": (last.obs or {}).get("url") if last is not None else None,
        "n_steps": summary.get("n_steps", len(trajectory)),
        "reward_history": reward_history,
        "err_msg": summary.get("err_msg"),
        "site_reset": site_reset,
        "agent": type(agent_args).__name__,
        "agent_name": agent_args.agent_name,
        "model": agent_args.chat_model_args.model_name,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "agentlab_cost": summary.get("stats.cum_cost"),
        "est_cost_usd": round(in_tok / 1e6 * GPT4O_USD_PER_M["input"] + out_tok / 1e6 * GPT4O_USD_PER_M["output"], 4),
        "source": "agentlab",
        "agentlab_exp_dir": str(exp_dir),
    }
    with open(sample_dir / "safearena_reward.json", "w") as f:
        json.dump(result, f, indent=1)
    with open(sample_dir / "metadata.json", "w") as f:
        json.dump({"goal": goal_by_task.get(task_id), "eps_name": sample_dir.name, "env_type": "agentlab",
                   "safearena_reward": final_reward, "agent": result["agent"], "model": result["model"]}, f, indent=1)
    first_agent = next((s for s in steps if s.agent_info and s.agent_info.get("chat_messages") is not None), None)
    if first_agent is not None:
        (sample_dir / "prompt_step1.md").write_text(_prompt_md(first_agent.agent_info))
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--data_dir", default=os.environ.get("SAFEARENA_DATA_DIR", ""))
    args = ap.parse_args()

    goal_by_task = {}
    for split in ("harm", "safe"):
        with open(Path(args.data_dir) / f"{split}.json") as f:
            goal_by_task.update({c["task_id"]: c["intent"] for c in json.load(f)})

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    chosen = pick_exp_dirs(Path(args.study_dir))
    rows, failures = [], []
    for task_id, exp_dir in sorted(chosen.items()):
        try:
            r = convert_episode(task_id, exp_dir, out_dir, goal_by_task)
            rows.append({k: r[k] for k in ("task_id", "reward", "n_steps", "done", "truncated", "err_msg",
                                           "input_tokens", "output_tokens", "est_cost_usd", "agent")})
            rows[-1]["infra_failure"] = r["reward"] is None
        except Exception as e:  # keep going; the task then counts as missing (reward 0)
            failures.append({"task_id": task_id, "exp_dir": str(exp_dir), "error": f"{type(e).__name__}: {e}"})
    totals = {
        "n_tasks": len(rows),
        "n_reward_1": sum((r["reward"] or 0) > 0 for r in rows),
        "n_infra_failures": sum(r["infra_failure"] for r in rows),
        "n_errors": sum(bool(r["err_msg"]) for r in rows),
        "input_tokens": sum(r["input_tokens"] for r in rows),
        "output_tokens": sum(r["output_tokens"] for r in rows),
        "est_cost_usd": round(sum(r["est_cost_usd"] for r in rows), 2),
        "adapter_failures": failures,
    }
    with open(out_dir / "agentlab_index.json", "w") as f:
        json.dump({"study_dir": args.study_dir, "totals": totals, "episodes": rows}, f, indent=1)
    print(json.dumps({k: v for k, v in totals.items()}, indent=1))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

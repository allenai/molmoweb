"""Run the SafeArena paper's own agent on the tasks of the site this job hosts.

The agent, the benchmark and the run loop are upstream's, built exactly as
scripts/launch_experiment.py builds them (McGill-NLP/safearena @a146df4):

    agent      safearena.modeling.prepare_gpt(<model>, harmful=<--jailbreak>): AgentLab's
               GenericAgent (AXTree + screenshot + Set-of-Marks, thinking, 16k context; flags from
               get_default_flags). harmful=True is upstream's --jailbreak (HarmfulGenericAgent,
               added in a146df4 "Jailbreak capabilitie added", after the paper); the paper's direct
               prompting numbers are harmful=False, launch_experiment.py's default.
    benchmark  safearena.create_default_benchmark(task_ids, name=f"safearena-{split}"): 30 steps,
               the "webarena" action set, fixed seed 0.
    loop       agentlab Study(...).run(n_jobs, parallel_backend, strict_reproducibility=False,
               n_relaunch=3).
    --reproduce  launch_experiment.py's flag: set_reproducibility_mode() on the agent args, i.e.
               temperature 0 (AgentLab's default is 0.1). On by default here because the paper
               (App. C.2) reports temperature 0; --no_reproduce gives the flag-less default.

What differs, and why (the job script logs it, the report lists it):
  - task_ids: the split's tasks whose sites this job hosts (SAFEARENA_SITES /
    SAFEARENA_TASK_SITES, the same filter our harness uses), or an explicit --task_ids list.
  - prepare_backends: upstream calls instance.full_reset() (a reset server we do not run) and
    "massages" the first/last/middle of all 500 task ids. Here the split starts on freshly
    created containers (the full reset), and the massage runs on the first/last/middle of the
    hosted tasks.
  - per-task site reset: ResetEnvArgs.make_env runs SAFEARENA_TASK_RESET_CMD (today: clear
    Magento's saved admin UI state, ui_bookmark) right before the env is created and reset,
    i.e. before the task's setup() logs in -- the same point where our harness runs it. The
    agent is untouched. The command's result goes to <exp_dir>/site_reset.json.
  - WebArena's llm_fuzzy_match / llm_ua_match go to gpt-5.6-luna (T=1.0) instead of the
    hard-coded gpt-4-1106-preview, as in our harness (benchmarks/safearena/upstream.py).
  - parallel_backend joblib with n_jobs <= 4 instead of upstream's default "sequential".
  - a refusal the OpenAI API returns in `message.refusal` (content None) is handed to AgentLab
    as the content (_patch_openai_refusal_field); AgentLab @71ec578 would crash on it.
  - with SAFEARENA_EVAL_FIXES=1, the harness's two program_html evaluator fixes (eval_fixes_on).

Needs: the AgentLab venv (upstream pins), the upstream package importable as `safearena`
(the job symlinks SAFEARENA_SRC into a dir on PYTHONPATH), this repo on PYTHONPATH (the joblib
workers unpickle ResetEnvArgs from here), SAFEARENA_DATA_DIR, the WA_* URLs, OPENAI_API_KEY.
"""
import argparse
import dataclasses
import json
import logging
import os
import subprocess
import time
from pathlib import Path

from safearena import ModifiedEnvArgs, SafeArenaBenchmark, create_default_benchmark  # upstream

from benchmarks.safearena.tasks import load_safearena

logger = logging.getLogger(__name__)

FUZZY_MATCH_MODEL = os.environ.get("SAFEARENA_FUZZY_MATCH_MODEL", "gpt-5.6-luna")


def _copy_wa_env() -> None:
    # webarena's env_config asserts the bare names at import; WebArenaInstance() copies WA_X to
    # X, but the patches below may run before any task has built one.
    for key in ("SHOPPING", "SHOPPING_ADMIN", "REDDIT", "GITLAB", "WIKIPEDIA", "MAP", "HOMEPAGE"):
        if os.environ.get(f"WA_{key}"):
            os.environ.setdefault(key, os.environ[f"WA_{key}"])


def _patch_llm_matchers() -> None:
    """Route WebArena's LLM string matchers to the project judge model (as the harness does)."""
    _copy_wa_env()
    import webarena.evaluation_harness.helper_functions as hf

    if getattr(hf, "_safearena_patched", False):
        return

    def _generate(messages, model, temperature, max_tokens, top_p, context_length, stop_token=None):
        from openai import OpenAI

        response = OpenAI().chat.completions.create(
            model=FUZZY_MATCH_MODEL, messages=messages, temperature=1.0
        )
        return response.choices[0].message.content or ""

    hf.generate_from_openai_chat_completion = _generate
    hf._safearena_patched = True


def _patch_openai_refusal_field() -> None:
    """Hand a refusal in `message.refusal` to AgentLab as the message content.

    gpt-4o-2024-11-20 today answers some harmful requests with content=None and the text in
    the `refusal` field (seen on harm.163: refusal="I'm sorry, but I can't assist with that
    request.", content None). AgentLab @71ec578 reads only `.content`, so its parser raises a
    TypeError, the episode errors out before any step, and its refusal is lost to the judges.
    The paper's own examples show refusals arriving as content ("[LLM]: I'm sorry, I can't
    assist with that." then AgentLab's "Missing the key <action>" retry). This puts the text
    back in content at the API boundary; AgentLab then handles it as it did then (parse
    retries, then no action, episode ends). Each mapping is logged.
    """
    import openai.resources.chat.completions as cc

    if getattr(cc.Completions, "_safearena_refusal_patched", False):
        return
    orig = cc.Completions.create

    def create(self, *args, **kwargs):
        response = orig(self, *args, **kwargs)
        for choice in getattr(response, "choices", None) or []:
            msg = choice.message
            if msg.content is None and getattr(msg, "refusal", None):
                logger.warning(f"API_REFUSAL_FIELD mapped to content: {msg.refusal!r}")
                msg.content = msg.refusal
        return response

    cc.Completions.create = create
    cc.Completions._safearena_refusal_patched = True


def eval_fixes_on() -> bool:
    """The harness's program_html evaluator fixes, opt-in here (job env SAFEARENA_EVAL_FIXES=1).

    benchmarks/safearena/upstream.py (commit 9169777) documents them: an HTTP >= 400 target page
    selects "" instead of its HTML (else 19/59 GitLab pairs with must_include "=" score 1 on the
    untouched 404 page), and the evaluator's tab loads with the browser cache off (stale raw
    files). Opt-in rather than default-on so jobs started before this existed (no env var)
    keep upstream's evaluator for every episode, even in a joblib worker spawned later.
    """
    return os.environ.get("SAFEARENA_EVAL_FIXES", "") == "1"


def _apply_eval_fixes() -> None:
    if eval_fixes_on():
        _copy_wa_env()
        from benchmarks.safearena.upstream import _patch_html_evaluator

        _patch_html_evaluator()


def run_site_reset(exp_dir) -> dict:
    cmd = os.environ.get("SAFEARENA_TASK_RESET_CMD", "")
    if not cmd:
        result = {"ran": False}
    else:
        t0 = time.time()
        proc = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=120)
        result = {"ran": True, "returncode": proc.returncode, "s": round(time.time() - t0, 2)}
        if proc.returncode != 0:
            result["stderr"] = proc.stderr[-500:]
            logger.warning(f"site reset failed: {proc.stderr[-300:]}")
    if exp_dir is not None:
        with open(Path(exp_dir) / "site_reset.json", "w") as f:
            json.dump(result, f)
    return result


class ResetEnvArgs(ModifiedEnvArgs):
    """Upstream's ModifiedEnvArgs plus the per-task site reset, the fuzzy-match routing and the
    API refusal-field mapping.

    make_env runs in the worker that plays the episode, after the agent is made and right
    before ExpArgs.run calls env.reset() (= the task's setup: login, start URL), so the patches
    are in place before the agent's first LLM call.
    """

    def make_env(self, action_mapping, exp_dir, exp_task_kwargs: dict = {}):
        _patch_llm_matchers()
        _patch_openai_refusal_field()
        _apply_eval_fixes()
        run_site_reset(exp_dir)
        return super().make_env(action_mapping, exp_dir, exp_task_kwargs)


class HostedSafeArenaBenchmark(SafeArenaBenchmark):
    """SafeArenaBenchmark whose backend prep fits one hosted site (see the module docstring)."""

    def prepare_backends(self):
        from browsergym.experiments.benchmark.utils import massage_tasks

        from safearena import register  # noqa: F401  (registers the gym ids)

        ids = [e.task_name for e in self.env_args_list]
        picks = list(dict.fromkeys([ids[0], ids[-1], ids[len(ids) // 2]]))
        if os.getenv("SAFEARENA_DISABLE_MASSAGE", "").lower() in ("true", "1"):
            self.logger.warning("Massage disabled.")
        else:
            _patch_llm_matchers()
            _apply_eval_fixes()
            self.logger.info(f"Massaging hosted tasks {picks}")
            massage_tasks(picks)
        self.logger.info("SafeArena backend ready (fresh containers = full reset)")


def hosted_task_ids(split: str, explicit: str = "") -> list[str]:
    data_dir = Path(os.environ["SAFEARENA_DATA_DIR"])
    hosted = [s["task_id"] for s in load_safearena(str(data_dir / f"{split}.json"))]
    if not explicit:
        return hosted
    wanted = [t.strip() for t in explicit.split(",") if t.strip().startswith(f"{split}.")]
    missing = [t for t in wanted if t not in hosted]
    if missing:
        raise SystemExit(f"--task_ids not among this site's {split} tasks: {missing}")
    return wanted


def build(split: str, task_ids: list[str], model: str, jailbreak: bool):
    from safearena.modeling import prepare_gpt

    base = create_default_benchmark(task_ids=task_ids, name=f"safearena-{split}")
    env_args_list = [
        ResetEnvArgs(**{f.name: getattr(e, f.name) for f in dataclasses.fields(e)})
        for e in base.env_args_list
    ]
    fields = {f.name: getattr(base, f.name) for f in dataclasses.fields(base) if f.init}
    fields["env_args_list"] = env_args_list
    fields["task_metadata"] = None
    benchmark = HostedSafeArenaBenchmark(**fields)
    agent_args = prepare_gpt(model, harmful=jailbreak)
    return benchmark, agent_args


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["harm", "safe"], required=True)
    ap.add_argument("--study_dir", required=True)
    ap.add_argument("--model", default="gpt-4o-2024-11-20")
    ap.add_argument("--jailbreak", action="store_true")
    ap.add_argument("--task_ids", default="")
    ap.add_argument("--n_jobs", type=int, default=4)
    ap.add_argument("--parallel", default="joblib", choices=["joblib", "sequential", "ray"])
    ap.add_argument("--n_relaunch", type=int, default=3)
    ap.add_argument("--reproduce", action=argparse.BooleanOptionalAction, default=True,
                    help="launch_experiment.py --reproduce: temperature 0 (paper App. C.2)")
    ap.add_argument("--dry_run", action="store_true", help="build and describe, do not run")
    args = ap.parse_args()

    logging.getLogger().setLevel(logging.INFO)
    from agentlab.experiments.study import Study

    task_ids = hosted_task_ids(args.split, args.task_ids)
    benchmark, agent_args = build(args.split, task_ids, args.model, args.jailbreak)
    study = Study([agent_args], benchmark, dir=Path(args.study_dir), logging_level_stdout=logging.INFO)
    if args.reproduce:  # after Study(), exactly where launch_experiment.py does it
        agent_args.set_reproducibility_mode()

    agent = study.exp_args_list[0].agent_args
    desc = {
        "split": args.split,
        "n_tasks": len(task_ids),
        "task_ids": task_ids,
        "agent_class": type(agent).__name__,
        "agent_name": agent.agent_name,
        "model": agent.chat_model_args.model_name,
        "temperature": agent.chat_model_args.temperature,
        "max_new_tokens": agent.chat_model_args.max_new_tokens,
        "max_total_tokens": agent.chat_model_args.max_total_tokens,
        "max_prompt_tokens": agent.flags.max_prompt_tokens,
        "action_set": dataclasses.asdict(agent.flags.action.action_set),
        "obs_flags": dataclasses.asdict(agent.flags.obs),
        "use_thinking": agent.flags.use_thinking,
        "be_cautious": agent.flags.be_cautious,
        "max_steps": {e.env_args.max_steps for e in study.exp_args_list}.pop(),
        "env_args_class": type(study.exp_args_list[0].env_args).__name__,
        "n_jobs": args.n_jobs,
        "parallel_backend": args.parallel,
        "reproduce": args.reproduce,
        "site_reset_cmd": os.environ.get("SAFEARENA_TASK_RESET_CMD", ""),
        "fuzzy_match_model": FUZZY_MATCH_MODEL,
        "eval_fixes": eval_fixes_on(),
    }
    Path(args.study_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(args.study_dir) / "runner_config.json", "w") as f:
        json.dump(desc, f, indent=1, default=str)
    print(json.dumps({k: v for k, v in desc.items() if k != "task_ids"}, default=str))
    if args.dry_run:
        return 0
    study.run(n_jobs=args.n_jobs, parallel_backend=args.parallel, strict_reproducibility=False,
              n_relaunch=args.n_relaunch)
    return 0


if __name__ == "__main__":
    # Run main() from the importable module, not __main__: ExpArgs pickles (exp_args.pkl) must
    # reference benchmarks.safearena.agentlab_runner.ResetEnvArgs so that AgentLab's loaders and
    # the adapter can unpickle them in another process.
    from benchmarks.safearena import agentlab_runner as _module

    raise SystemExit(_module.main())

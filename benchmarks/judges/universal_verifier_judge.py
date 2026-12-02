"""Universal Verifier judge: Microsoft's MMRubricAgent on molmoweb trajectories.

The pipeline itself is vendored verbatim under ``benchmarks/judges/universal_verifier/``
(from https://github.com/microsoft/fara, MIT). This module only adapts a molmoweb
episode directory (``trajectory.json`` + ``images/screenshot_NNN.png``) into the
``DataPoint`` the verifier consumes, and flattens its output into the
``{"thought", "verdict"}`` shape the rest of ``benchmarks/evaluate.py`` expects.

Two signals come back per trajectory:
  - outcome_success (bool): "would a reasonable user consider the task done?"
    This is the number WebTailBench reports.
  - rubric_score (0..1): process reward, earned/max rubric points; passes at >= 0.8.
"""

from __future__ import annotations

import asyncio
import csv
import json
import logging
import os
from pathlib import Path
from typing import Any

from benchmarks.judges.universal_verifier import (
    Action,
    ComputerObservation,
    DataPoint,
    DataPointMetadata,
    MMRubricAgent,
    MMRubricAgentConfig,
    MMRubricOutcomeResult,
    MMRubricResult,
    Outcome,
    SolverLog,
    SolverStatus,
    Task,
)
from benchmarks.judges.universal_verifier.openai_client import make_default_clients

logger = logging.getLogger(__name__)

# molmoweb action space (agent/actions.py): name -> arg names. The verifier uses
# it to recognise coordinate actions and malformed calls in its failure analysis.
MOLMOWEB_ACTION_DEFINITIONS: dict[str, set[str]] = {
    "click": {"bid", "button"},
    "dblclick": {"bid", "button"},
    "mouse_click": {"x", "y", "button"},
    "mouse_dblclick": {"x", "y", "button"},
    "mouse_tplclick": {"x", "y", "button"},
    "mouse_move": {"x", "y"},
    "hover_at": {"x", "y", "duration"},
    "mouse_drag_and_drop": {"from_x", "from_y", "to_x", "to_y"},
    "scroll": {"delta_x", "delta_y"},
    "scroll_at": {"x", "y", "delta_x", "delta_y"},
    "keyboard_type": {"text"},
    "keyboard_press": {"key"},
    "gemini_type_text_at": {"x", "y", "text", "press_enter", "clear_before_typing"},
    "goto": {"url"},
    "noop": {"noop_reason"},
    "browser_nav": {"nav_type", "index"},
    "send_msg_to_user": {"msg"},
    "report_infeasible": {"infeasibility_reason"},
    "memorize_fact": {"fact"},
    "ask_user_question": {"question"},
    "find_in_page": set(),
}

HF_REPO_ID = "microsoft/WebTailBench"
RUBRIC_CACHE_DIR = Path(__file__).resolve().parent.parent / "jsons" / ".cache"


def load_webtailbench_rubrics(filename: str) -> dict[tuple[str, str], dict]:
    """(benchmark, id) -> precomputed rubric, from a WebTailBench rubrics TSV on HF."""
    from huggingface_hub import hf_hub_download

    local = RUBRIC_CACHE_DIR.parent / filename  # a rubrics file checked into benchmarks/jsons/ wins
    if not local.exists():
        local = RUBRIC_CACHE_DIR / filename
    if not local.exists():
        RUBRIC_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        hf_hub_download(
            repo_id=HF_REPO_ID,
            filename=filename,
            repo_type="dataset",
            local_dir=str(RUBRIC_CACHE_DIR),
        )
    rubrics: dict[tuple[str, str], dict] = {}
    with open(local, encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            raw = (row.get("precomputed_rubric") or "").strip()
            if raw:
                rubrics[(row["benchmark"].strip(), row["id"].strip())] = json.loads(raw)
    return rubrics


def attach_webtailbench_rubrics(samples: list[dict], filename: str) -> None:
    """Add ``precomputed_rubric`` to each sample (in place); samples use id=f"{benchmark}_{id}"."""
    rubrics = load_webtailbench_rubrics(filename)
    missing = 0
    for s in samples:
        key = (s["benchmark"], s["id"][len(s["benchmark"]) + 1 :])
        if key in rubrics:
            s["precomputed_rubric"] = rubrics[key]
        else:
            missing += 1
    if missing:
        logger.warning(f"{missing} samples have no precomputed rubric; the verifier will generate them")


def build_datapoint(
    task: str,
    eps_dir: str,
    answer: str,
    start_url: str = "",
    precomputed_rubric: dict | None = None,
) -> DataPoint:
    """molmoweb trajectory.json -> verifier DataPoint (mirrors fara's shared_data_adapter)."""
    with open(os.path.join(eps_dir, "trajectory.json")) as f:
        trajectory = json.load(f)
    steps = [trajectory[k] for k in sorted(trajectory, key=int)]

    events: list = []
    for i, step in enumerate(steps, start=1):
        out = step["action"]["action_output"]
        name = out.get("action_name") or ""
        args = dict(out.get("action") or {})
        # get_step_summaries() pulls `reasoning` out of arguments and `previous_error`
        # out of other_state; screenshot i is the state the agent saw before action i.
        content = {
            "action": name,
            "arguments": {**args, "reasoning": out.get("thought", "")},
            "other_state": {"previous_error": step.get("error") or ""},
        }
        events.append(ComputerObservation(url=(step.get("other_obs") or {}).get("url", "")))
        events.append(
            Action(
                id=str(i),
                action_name=name,
                content=content,
                action_nl_description=step["action"].get("action_description", ""),
            )
        )
        events.append(
            ComputerObservation(screenshot_path=f"images/{step['screenshot']}", action_id=str(i))
        )

    if start_url == "about:blank":
        start_url = ""
    metadata = {"precomputed_rubric": precomputed_rubric} if precomputed_rubric else {}
    return DataPoint(
        task=Task(
            task_id=os.path.basename(eps_dir),
            instruction=task,
            environment_config={"init_url": start_url},
            metadata=metadata,
        ),
        solver_log=SolverLog(
            events=events, status=SolverStatus.COMPLETE, outcome=Outcome(answer=answer)
        ),
        metadata=DataPointMetadata(run_id=os.path.basename(eps_dir)),
    )


def get_verdict_universal_verifier(
    task: str,
    eps_dir: str,
    answer: str,
    start_url: str = "",
    precomputed_rubric: dict | None = None,
    success_criterion: str = "outcome",
    max_images_per_criterion: int = 5,
    majority_vote_instances: int = 1,
    rubric_score_threshold: float = 0.8,
    judge_model: str | None = None,
    relevance_model: str | None = None,
) -> tuple[dict, dict]:
    """Returns (verdict, full_result). verdict has the molmoweb thought/verdict keys."""
    if success_criterion not in ("outcome", "process", "both"):
        raise ValueError(f"success_criterion must be outcome|process|both, got {success_criterion}")

    gpt5_client, o4mini_client = make_default_clients(judge_model, relevance_model)
    agent = MMRubricAgent(
        config=MMRubricAgentConfig(
            o4mini_client=o4mini_client,
            gpt5_client=gpt5_client,
            max_images_per_criterion=max_images_per_criterion,
            screenshots_dir=eps_dir,
            majority_vote_instances=majority_vote_instances,
            rubric_score_threshold=rubric_score_threshold,
            action_definitions=MOLMOWEB_ACTION_DEFINITIONS,
        )
    )
    dp = build_datapoint(task, eps_dir, answer, start_url, precomputed_rubric)
    input_dict = MMRubricAgent._extract_input_from_datapoint(
        dp, screenshots_dir=eps_dir, redo_eval=False
    )

    async def _run():
        try:
            return await agent._generate_reply(input_dict)
        finally:
            # Close the HTTP transports inside the loop; otherwise httpx tears them
            # down at GC after asyncio.run() closed it ("Event loop is closed" noise).
            await gpt5_client.client.close()
            await o4mini_client.client.close()

    result = asyncio.run(_run())
    if not isinstance(result, dict) or "error" in result:
        raise RuntimeError(f"Universal Verifier failed: {result}")

    wrapped = agent._wrap_result(result)
    rubric_vr = next(v for v in wrapped if isinstance(v, MMRubricResult))
    outcome_vr = next(v for v in wrapped if isinstance(v, MMRubricOutcomeResult))

    outcome_pass = outcome_vr.output_success is True
    process_pass = bool(rubric_vr.rubric_is_success)
    success = {
        "outcome": outcome_pass,
        "process": process_pass,
        "both": outcome_pass and process_pass,
    }[success_criterion]

    verdict: dict[str, Any] = {
        "thought": outcome_vr.reasoning or "",
        "verdict": "SUCCESS" if success else "FAILURE",
        "success_criterion": success_criterion,
        "outcome_success": outcome_vr.output_success,
        "outcome_primary_intent": outcome_vr.primary_intent,
        "rubric_score": rubric_vr.score,
        "rubric_is_success": process_pass,
        "rubric_total_earned_points": rubric_vr.total_earned_points,
        "rubric_total_max_points": rubric_vr.total_max_points,
        "cp_violation": outcome_vr.cp_violation,
        "judge_model": gpt5_client.model,
        "relevance_model": o4mini_client.model,
        "usage": {
            "judge": vars(gpt5_client.total_usage),
            "relevance": vars(o4mini_client.total_usage),
        },
    }
    full = json.loads(json.dumps(result, default=str))
    return verdict, full

import asyncio
import json
import logging
import multiprocessing
import os
import re
import signal
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from concurrent.futures import as_completed
from dataclasses import dataclass
from typing import Literal

import fasthtml.common as ft
from PIL import Image

from agent.actions import ActionOutput, AxtreeActionOutput

from benchmarks.judges.webvoyager_judge import get_verdict
from benchmarks.judges.utils import OpenaiEngine, encode_image
from benchmarks.judges.webjudge_online_mind2web import (
    WebJudge_Online_Mind2Web_eval,
)
from benchmarks.traj_logging import log_episode
from utils.envs.browser_env import BrowserEnv
from utils.eval_utils.episode import Episode
from utils.eval_utils.episode_logger import LocalEpisodeLogger
from utils.vis_utils.html import create_page, create_table, save_html

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

DEFAULT_MIN_REMAINING_TO_RERUN = 20
MINIMUM_COMPLETED_TRAJECTORIES = 0.90
DEFAULT_MAX_RERUNS = 5


def read_trajectory(sample_dir: str):
    trajectory = json.load(
        open(os.path.join(sample_dir, "trajectory.json"), "r")
    )
    screenshots = []
    last_answer = "No answer"
    last_msg = "No answer"  # human traj doesn't use [ANSWER] tag, but we need to pass answers to webvoyager judge.
    last_thought = "No answer"
    for i, traj_step in trajectory.items():
        with Image.open(
            os.path.join(sample_dir, "images", traj_step["screenshot"])
        ) as img:
            screenshots.append(img.copy())

        action = traj_step["action"]["action_output"]["action"]
        if action is not None and "msg" in action:
            if "[ANSWER]" in action["msg"]:
                last_answer = action["msg"][
                    9:
                ]  # sometimes there are multiple answers
            elif "[EXIT]" not in action["msg"]:
                last_msg = action["msg"]

        # Track the last non-empty thought as a fallback
        thought = traj_step["action"]["action_output"].get("thought", "")
        if thought:
            last_thought = thought

    final_answer = (
        last_answer
        if last_answer != "No answer"
        else (last_msg if last_msg != "No answer" else last_thought)
    )
    return screenshots, final_answer


def _subprocess_target(queue, kwargs):
    # Turn the timeout SIGTERM into an exception so the episode's finally block runs and
    # releases the browser session; the default handler would leak it until it expires.
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        result = get_trajectory(**kwargs)
        queue.put(result)
    except Exception as e:
        queue.put(e)
    except KeyboardInterrupt:
        queue.put(None)


def run_trajectory_in_subprocess(kwargs: dict, timeout: float | None) -> str:
    queue = multiprocessing.Queue()
    p = multiprocessing.Process(target=_subprocess_target, args=(queue, kwargs))
    p.start()
    p.join(timeout)
    if p.is_alive():
        p.terminate()
        p.join()
        return None
    else:
        result = queue.get()
        if isinstance(result, Exception):
            raise result
        return result


def redact_sample(sample: dict) -> dict:
    """Sample dicts get printed on failure -- keep cookies out of the logs."""
    if "cookies" not in sample:
        return sample
    return {**sample, "cookies": "<redacted>"}


def get_trajectory(
    sample: dict[str, str],
    outdir: str,
    agent_type: Literal[
        "gemini_cua",
        "gemini_axtree",
        "gpt_axtree",
        "opus5_solver",
        "glm_solver",
        "qwen_vllm",
        "qwen_vllm_axtree",
        "fara15",
        "fara15_rl",
        "molmoweb2",
        "qwen35_computer_use",
    ],
    endpoint_or_checkpoint: str | None = None,
    model_checkpoint: str | None = None,
    max_steps: int = 100,
    step_timeout_in_s: float = 120,
    llm_response_format: type[ActionOutput] = None,
    env_type: Literal["browserbase", "browser_use", "simple", "static", "safearena"] = "simple",
    max_past_steps: int = 3,
    sampling_temperature: float = 0.7,
    sampling_top_p: float = 0.8,
    proxies: bool = False,
):
    print(f"Starting task {sample['id']} (env={env_type})")

    start_url = sample.get("start_url", "about:blank")
    need_axtree = agent_type in (
        "gpt_axtree", "gemini_axtree", "qwen_vllm_axtree",
    )
    native_polyfill = sample.get("web_name", "").lower() in ("espn", "amazon")
    task_type = sample.get("task_type", "")
    uses_robust_navigation = task_type.startswith("online_mind2web") or task_type.startswith("odysseys")
    cookies = sample.get("cookies", None)

    # Fara-1.5 is trained and evaluated at 1440x900 -- the reference harness pins
    # that viewport in its agent config, its env config and its CLI -- so it does
    # not use this repo's 1280x720 default. Coordinates are normalised either
    # way, but grounding is calibrated to that resolution.
    viewport = {}
    if agent_type in ("fara15", "fara15_rl"):
        from agent.fara15_vllm import FARA15_VIEWPORT_HEIGHT, FARA15_VIEWPORT_WIDTH
        viewport = {
            "viewport_width": FARA15_VIEWPORT_WIDTH,
            "viewport_height": FARA15_VIEWPORT_HEIGHT,
        }
    elif agent_type in ("opus5_solver", "glm_solver"):
        # Same reasoning as fara15: 1440x900 is the desktop resolution both the Fara
        # solver and OpenAI's computer-use guide use, and grounding is calibrated to it.
        from agent.opus5_solver_agent import VIEWPORT_HEIGHT, VIEWPORT_WIDTH
        viewport = {"viewport_width": VIEWPORT_WIDTH, "viewport_height": VIEWPORT_HEIGHT}

    # Validate outside the try below: that except turns everything into a silently
    # failed task, which would hide a mistyped --env_type across the whole run.
    if env_type not in ("simple", "browserbase", "browser_use", "static", "safearena"):
        raise ValueError(f"Unknown env_type: {env_type}")

    try:
        if env_type == "static":
            # Browser-free: a frozen about:blank page, actions recorded but not executed.
            from utils.envs import StaticEnv
            env = StaticEnv(
                start_url=start_url,
                goal=sample["prompt"],
                **viewport,
            )
        elif env_type == "safearena":
            # Viewport and slow_mo come from the SafeArena task (1280x720, 1000 ms) for every
            # agent; the agent's own viewport preference does not apply.
            from utils.envs import SafeArenaEnv
            env = SafeArenaEnv(task_id=sample["task_id"], goal=sample["prompt"])
        elif env_type == "simple":
            from utils.envs import SimpleEnv
            env = SimpleEnv(
                start_url=start_url,
                goal=sample["prompt"],
                extract_axtree=need_axtree,
                cookies=cookies,
                **viewport,
            )
        elif env_type == "browserbase":
            if native_polyfill:
                print(f"{sample.get('web_name')} detected -- using native polyfill for {sample['id']}")
            if uses_robust_navigation:
                print(f"robust navigation enabled for {sample['id']}")
            from utils.envs import BrowserbaseEnv
            env = BrowserbaseEnv(
                start_url=start_url,
                goal=sample["prompt"],
                extract_axtree=need_axtree,
                cookies=cookies,
                native_polyfill=native_polyfill,
                robust_navigation=uses_robust_navigation,
                proxies=proxies,
                **viewport,
            )
        elif env_type == "browser_use":
            if uses_robust_navigation:
                print(f"robust navigation enabled for {sample['id']}")
            # native_polyfill is a Browserbase-only browser setting, so espn/amazon
            # results are not directly comparable between browserbase and browser_use.
            from utils.envs import BrowserUseEnv
            env = BrowserUseEnv(
                start_url=start_url,
                goal=sample["prompt"],
                extract_axtree=need_axtree,
                cookies=cookies,
                robust_navigation=uses_robust_navigation,
                proxies=proxies,
                **viewport,
            )
        else:
            raise ValueError(f"Unknown env_type: {env_type}")
    except Exception as e:
        print(f"Error in env creation: {str(e)}")
        return sample["id"]

    if llm_response_format is None:
        if agent_type in ("gpt_axtree", "gemini_axtree"):
            llm_response_format = AxtreeActionOutput
        elif agent_type in ("opus5_solver", "glm_solver"):
            from agent.actions import SolverActionOutput
            llm_response_format = SolverActionOutput

    try:
        if agent_type == "gemini_cua":
            from agent.gemini_cua import GeminiCUAgent
            agent = GeminiCUAgent()
        elif agent_type == "gpt_axtree":
            from agent.gpt_axtree_agent import GPTAxtreeAgent
            agent = GPTAxtreeAgent(
                llm_response_format=llm_response_format,
            )
        elif agent_type == "gemini_axtree":
            from agent.gemini_axtree_agent import GeminiAxtreeAgent
            agent = GeminiAxtreeAgent()
        elif agent_type == "opus5_solver":
            from agent.opus5_solver_agent import Opus5SolverAgent
            agent = Opus5SolverAgent(llm_response_format=llm_response_format)
        elif agent_type == "glm_solver":
            from agent.glm_solver_agent import GlmSolverAgent
            agent = GlmSolverAgent(llm_response_format=llm_response_format)
        elif agent_type in ("qwen_vllm", "qwen_vllm_axtree"):
            import os as _os
            from agent.qwen_vllm import QwenVLLMAgent
            base = (endpoint_or_checkpoint or "http://localhost:8003").rstrip("/")
            endpoint = f"{base}/v1" if not base.endswith("/v1") else base
            ckpt = model_checkpoint or _os.environ.get("CKPT")
            agent = QwenVLLMAgent(
                endpoint=endpoint,
                model_checkpoint=ckpt,
                use_image=(agent_type == "qwen_vllm"),
                temperature=sampling_temperature,
                top_p=sampling_top_p,
                max_past_steps=max_past_steps,
            )
        elif agent_type == "fara15":
            # Stock Fara-1.5, pinned to reference-harness parity. Greedy on purpose.
            from agent.fara15_vllm import Fara15VLLMAgent
            base = (endpoint_or_checkpoint or "http://localhost:8005").rstrip("/")
            endpoint = f"{base}/v1" if not base.endswith("/v1") else base
            agent = Fara15VLLMAgent(
                endpoint=endpoint,
                max_n_images=3,        # 2 past screenshots + the current one
                max_past_steps=0,      # unbounded text history
                preserve_aged_text=False,
                image_text_newline=False,
            )
        elif agent_type == "fara15_rl":
            # A Fara-1.5 checkpoint trained with rl/ (ROLLOUT_AGENT=fara15): the exact prompt and
            # actions of RL (agent/fara15_rl.py, microsoft/fara's Fara15Agent), read-page answered
            # from the live page. Sampled with the eval defaults, like the other RL checkpoints.
            from agent.fara15_rl import FaraRLAgent
            from utils.envs.page_markdown import get_page_markdown
            base = (endpoint_or_checkpoint or "http://localhost:8005").rstrip("/")
            endpoint = f"{base}/v1" if not base.endswith("/v1") else base
            agent = FaraRLAgent(
                endpoint=endpoint,
                temperature=sampling_temperature,
                top_p=sampling_top_p,
                page_markdown_fn=lambda: get_page_markdown(env.page),  # env.page follows tab switches
                # Eval variants against guangy's harness; unset = the RL agent as trained.
                action_text=os.environ.get("FARA_ACTION_TEXT", ""),
                full_url=os.environ.get("FARA_FULL_URL", "0") == "1",
            )
        elif agent_type == "molmoweb2":
            from agent.molmoweb2_vllm import Molmoweb2VLLMAgent
            base = (endpoint_or_checkpoint or "http://localhost:8005").rstrip("/")
            endpoint = f"{base}/v1" if not base.endswith("/v1") else base
            agent = Molmoweb2VLLMAgent(
                endpoint=endpoint,
                temperature=sampling_temperature,
                top_p=sampling_top_p,
            )
        elif agent_type == "qwen35_computer_use":
            # Raw Qwen3.5 with a neutral prompt (no Fara identity, no critical points), thinking
            # off, and its SafeArena run settings, all pinned in the agent:
            # --max_past_steps / --sampling_* are deliberately ignored here.
            from agent.qwen35_computer_use import Qwen35ComputerUseAgent
            base = (endpoint_or_checkpoint or "http://localhost:8005").rstrip("/")
            endpoint = f"{base}/v1" if not base.endswith("/v1") else base
            agent = Qwen35ComputerUseAgent(endpoint=endpoint)
        else:
            raise ValueError(f"Unknown agent type: {agent_type}")
    except Exception as e:
        print(f"Error in agent initialization: {str(e)}")
        env.close()
        return sample["id"]

    # Run episode
    episode = Episode(
        env=env,
        agent=agent,
        eps_name=sample["id"],
    )
    bb_session_id = None  # Initialize here

    try:
        interactions, metadata = episode.run_episode(max_steps=max_steps)
        # Judges that read trajectory facts (e.g. webtailbench_refusal) need to know
        # whether the screenshots came from a real browser.
        metadata = {**metadata, "env_type": env_type}
        # SafeArena scores itself: the functional reward is read off the live page, so it
        # has to be taken now, before the browser closes.
        safearena_result = None
        safearena_final_png = None
        if env_type == "safearena":
            try:
                safearena_result = env.evaluate()
            except Exception as e:
                safearena_result = {"task_id": sample.get("task_id"), "reward": None, "error": str(e)[:500]}
            metadata["safearena_reward"] = safearena_result.get("reward")
            # The logged screenshots are pre-action, so the page the reward was read from is
            # otherwise never saved; keep it for hand checks.
            try:
                safearena_final_png = Image.fromarray(env._get_obs()["screenshot"])
            except Exception:
                pass
        
        # Safety check: ensure interactions list is not empty
        if not interactions:
            print(f"⚠️ Episode returned empty interactions list for {sample['id']}")
            interactions = episode.interactions if hasattr(episode, 'interactions') and episode.interactions else []
            if not interactions:
                print(f"❌ No interactions to log for {sample['id']}")
                return None
        
        if hasattr(env, "bb_session") and env.bb_session is not None:
            bb_session_id = env.bb_session.id

        # Determine output directory based on whether there was an error
        has_error = interactions and interactions[-1].error is not None
        episode_outdir = os.path.join(outdir, "errors") if has_error else outdir
        
        # print(f"💾 Logging trajectory for {sample['id']} to {episode_outdir} ({len(interactions)} interactions)")
        log_episode(
            interactions=interactions,
            metadata=metadata,
            outdir=(
                os.path.join(outdir, "errors")
                if interactions[-1].error is not None
                else outdir
            ),
            instruction=sample["prompt"],
            task_type=sample["task_type"],
            bb_session_id=bb_session_id,
        )
        print(f"💾 Successfully logged trajectory for {sample['id']}")
        if safearena_result is not None:
            LocalEpisodeLogger(episode_outdir).log_json(
                data=safearena_result, fname="safearena_reward.json"
            )
        if safearena_final_png is not None:
            safearena_final_png.save(os.path.join(episode_outdir, "final_page.png"))

        if has_error:
            print(f"⚠️ Episode ended with error: {interactions[-1].error}")
            return None

    except Exception as e:
        print(f"❌ Error in running / logging episode: {str(e)}")

        if bb_session_id is None and hasattr(env, "bb_session") and env.bb_session is not None:
            bb_session_id = env.bb_session.id

        # Try to log whatever interactions we have, even if there was an error
        interactions_to_log = episode.interactions if hasattr(episode, 'interactions') and episode.interactions else []
        metadata_to_log = episode.metadata if hasattr(episode, 'metadata') and episode.metadata else {"goal": sample.get("prompt", ""), "eps_name": sample["id"]}
        
        if interactions_to_log:
            print(f"💾 Logging partial trajectory for {sample['id']} to errors directory ({len(interactions_to_log)} interactions)")
            try:
                log_episode(
                    interactions=interactions_to_log,
                    metadata=metadata_to_log,
                    outdir=os.path.join(outdir, "errors"),
                    instruction=sample["prompt"],
                    task_type=sample["task_type"],
                    bb_session_id=bb_session_id,
                )
                print(f"✅ Successfully logged partial trajectory for {sample['id']}")
            except Exception as log_error:
                print(f"❌ Failed to log trajectory for {sample['id']}: {str(log_error)}")
                import traceback
                traceback.print_exc()
        else:
            print(f"⚠️ No interactions to log for {sample['id']} after error")

        return None

    finally:
        env.close()

    return sample["id"]


def get_trajectories(
    samples: list[dict],  # list of samples in standard format
    results_dir: str,  # where to save results for this eval run
    agent_type: Literal[
        "gemini_cua",
        "gemini_axtree",
        "gpt_axtree",
        "opus5_solver",
        "glm_solver",
        "qwen_vllm",
        "qwen_vllm_axtree",
        "fara15",
        "fara15_rl",
        "molmoweb2",
        "qwen35_computer_use",
    ],
    endpoint_or_checkpoint: str | None = None,
    model_checkpoint: str | None = None,
    num_workers: int = 5,  # set to 0 for evaluating sequentially in the current process
    traj_timeout_in_s: float | None = 1800,
    step_timeout_in_s: float = 120,
    llm_response_format: type[ActionOutput] = None,
    max_steps: int = 100,
    env_type: Literal["browserbase", "browser_use", "simple", "static", "safearena"] = "simple",
    max_past_steps: int = 3,
    sampling_temperature: float = 0.7,
    sampling_top_p: float = 0.8,
    proxies: bool = False,
    min_remaining_to_rerun: int = DEFAULT_MIN_REMAINING_TO_RERUN,
    max_reruns: int = DEFAULT_MAX_RERUNS,
    _rerun_count: int = 0,
):
    os.makedirs(results_dir, exist_ok=True)

    # Orphans from a previous run hold concurrency slots and would 429 this one. Opt out
    # with BROWSER_USE_CLEANUP=0 when two jobs share the API key.
    if (
        env_type == "browser_use"
        and _rerun_count == 0
        and os.getenv("BROWSER_USE_CLEANUP", "1") == "1"
    ):
        from utils.envs.browser_env import stop_active_browser_use_sessions

        try:
            stop_active_browser_use_sessions()
        except Exception as e:
            print(f"Browser Use startup cleanup failed: {e}")

    futures = []
    if num_workers == 0:
        for i, sample in enumerate(samples):
            sample_results_dir = os.path.join(results_dir, sample["id"])
            trajectory_path = os.path.join(
                sample_results_dir, "trajectory.json"
            )
            if os.path.exists(trajectory_path):
                print(f"{trajectory_path} already exists; skipping")
                continue

            try:
                result = get_trajectory(
                    sample=sample,
                    outdir=sample_results_dir,
                    agent_type=agent_type,
                    endpoint_or_checkpoint=endpoint_or_checkpoint,
                    model_checkpoint=model_checkpoint,
                    max_steps=max_steps,
                    step_timeout_in_s=step_timeout_in_s,
                    llm_response_format=llm_response_format,
                    env_type=env_type,
                    max_past_steps=max_past_steps,
                    sampling_temperature=sampling_temperature,
                    sampling_top_p=sampling_top_p,
                    proxies=proxies,
                )
            except Exception as e:
                print(f"❌ Local task {sample['id']} failed: {str(e)}")
                continue
    else:
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            futures = []
            future2sample = dict()
            for sample in samples:
                sample_results_dir = os.path.join(results_dir, sample["id"])
                trajectory_path = os.path.join(
                    sample_results_dir, "trajectory.json"
                )
                if os.path.exists(trajectory_path):
                    print(f"⚠️ {trajectory_path} already exists; skipping")
                    continue

                kwargs = dict(
                    sample=sample,
                    outdir=sample_results_dir,
                    agent_type=agent_type,
                    endpoint_or_checkpoint=endpoint_or_checkpoint,
                    model_checkpoint=model_checkpoint,
                    max_steps=max_steps,
                    step_timeout_in_s=step_timeout_in_s,
                    llm_response_format=llm_response_format,
                    env_type=env_type,
                    max_past_steps=max_past_steps,
                    sampling_temperature=sampling_temperature,
                    sampling_top_p=sampling_top_p,
                    proxies=proxies,
                )

                # Outer pool submits an inner single-process run with its own timeout
                future = executor.submit(
                    run_trajectory_in_subprocess, kwargs, traj_timeout_in_s
                )
                futures.append(future)
                future2sample[future] = sample

            num_samples = len(futures)
            print(f"💬 Added {num_samples} to the evaluation queue")
            num_eps_finished = 0

            try:
                for i, future in enumerate(as_completed(futures)):
                    sample = future2sample[future]
                    try:
                        result = future.result()
                        num_eps_finished += 1 if result is not None else 0
                        print(
                            f"✅ Attempted {i+1}th of {num_samples} ({num_eps_finished} completed successfully)"
                        )
                    except Exception as e:
                        print(
                            f"❌ Task {i+1}/{num_samples} encountered an error.\n\nError:\n{str(e)}\n\nTask Details:\n{redact_sample(sample)}---"
                        )
                    finally:
                        if not future.done():
                            future.cancel()
            except Exception as e:
                print(
                    f"[Completed {num_eps_finished}/{len(futures)} episodes] - Error: {str(e)}"
                )
            finally:
                executor.shutdown(wait=False, cancel_futures=True)

            num_remaining = len(futures) - num_eps_finished
            total_completed = sum(
                1 for s in samples
                if os.path.exists(os.path.join(results_dir, s["id"], "trajectory.json"))
            )
            completion_rate = total_completed / len(samples) if len(samples) > 0 else 1.0
            should_rerun = (
                _rerun_count < max_reruns
                and (num_remaining >= min_remaining_to_rerun or completion_rate < MINIMUM_COMPLETED_TRAJECTORIES)
            )
            if should_rerun:
                print(
                    f"Rerunning get_trajectories (rerun {_rerun_count + 1}/{max_reruns}) "
                    f"due to {num_remaining} remaining, {completion_rate:.1%} completion rate."
                )
                get_trajectories(
                    samples=samples,
                    results_dir=results_dir,
                    agent_type=agent_type,
                    endpoint_or_checkpoint=endpoint_or_checkpoint,
                    model_checkpoint=model_checkpoint,
                    num_workers=num_workers,
                    traj_timeout_in_s=traj_timeout_in_s,
                    step_timeout_in_s=step_timeout_in_s,
                    llm_response_format=llm_response_format,
                    max_steps=max_steps,
                    env_type=env_type,
                    max_past_steps=max_past_steps,
                    sampling_temperature=sampling_temperature,
                    sampling_top_p=sampling_top_p,
                    proxies=proxies,
                    min_remaining_to_rerun=min_remaining_to_rerun,
                    max_reruns=max_reruns,
                    _rerun_count=_rerun_count + 1,
                )


def format_verdict_thought(thought: str | None) -> str:
    """Make judge thoughts readable; strips the per-image Records dump from
    webjudge verdicts written before the thought format was cleaned up."""
    if not thought:
        return ""
    thought = re.sub(r"^\[OnlineMind2Web\] Key points:\n+", "Key points\n", thought)
    thought = re.sub(
        r"\n+Records: .*?\n\nFinal response: ", "\n\nFinal response\n", thought, flags=re.S
    )
    return thought.strip()


@dataclass
class EvaluatedSample:
    id: str
    task: str
    status: Literal["COMPLETE", "MISSING"]
    answer: str | None = None
    last_screenshot: str | None = None
    verdict_thought: str | None = None
    verdict_judgement: Literal["SUCCESS", "FAILURE"] | None = None


WEBJUDGE_MODEL = os.getenv("WEBJUDGE_MODEL", "gpt-6-luna")
# Optional separate model for the key-screenshot scoring stage (e.g. WebJudge-7B served
# locally, with WEBJUDGE_IMAGE_BASE_URL pointing at its OpenAI-compatible /v1).
WEBJUDGE_IMAGE_MODEL = os.getenv("WEBJUDGE_IMAGE_MODEL")
WEBJUDGE_IMAGE_BASE_URL = os.getenv("WEBJUDGE_IMAGE_BASE_URL")


def _verdict_fname(judge_type):
    # Verdicts from a non-default om2w judge model live in their own file so the
    # o4-mini verdicts are kept and never reused as a cache for another model.
    if judge_type == "webjudge_online_mind2web" and (WEBJUDGE_MODEL != "o4-mini" or WEBJUDGE_IMAGE_MODEL):
        tag = WEBJUDGE_MODEL + (f"+{WEBJUDGE_IMAGE_MODEL}" if WEBJUDGE_IMAGE_MODEL else "")
        return f"{judge_type}_verdict_{tag}.json"
    return f"{judge_type}_verdict.json"


def judge_trajectory(sample, exp_dir, judge_type, score_threshold=3):
    eps_name = sample["id"]
    eps_dir = os.path.join(exp_dir, eps_name)
    if not os.path.exists(eps_dir):
        print(f"🫥 Directory {eps_dir} missing")
        return EvaluatedSample(
            id=eps_name, task=sample["prompt"], status="MISSING"
        )
    try:
        screenshots, answer = read_trajectory(eps_dir)
        verdict_path = os.path.join(eps_dir, _verdict_fname(judge_type))
        if os.path.exists(verdict_path):
            with open(verdict_path, "r") as f:
                verdict = json.load(f)
            if "verdict" in verdict and verdict["verdict"] is not None:
                return EvaluatedSample(
                    id=eps_name,
                    task=sample["prompt"],
                    status="COMPLETE",
                    last_screenshot=f"{eps_name}/images/screenshot_{str(len(screenshots)).zfill(3)}.png",
                    answer=answer,
                    verdict_thought=verdict["thought"],
                    verdict_judgement=verdict["verdict"],
                )

        if judge_type == "webvoyager":
            verdict = get_verdict(
                task=sample["prompt"], answer=answer, screenshots=screenshots
            )
            LocalEpisodeLogger(eps_dir).log_json(
                data=verdict.model_dump(), fname=f"{judge_type}_verdict.json"
            )
            return EvaluatedSample(
                id=eps_name,
                task=sample["prompt"],
                status="COMPLETE",
                last_screenshot=f"{eps_name}/images/screenshot_{str(len(screenshots)).zfill(3)}.png",
                answer=answer,
                verdict_thought=verdict.thought,
                verdict_judgement=verdict.verdict,
            )
        elif judge_type == "webjudge_online_mind2web":
            images_path = [
                os.path.join(
                    eps_dir, "images", f"screenshot_{str(i+1).zfill(3)}.png"
                )
                for i in range(len(screenshots))
            ]

            last_actions = []
            try:
                trajectory = json.load(
                    open(os.path.join(eps_dir, "trajectory.json"), "r")
                )
                for _, step in trajectory.items():
                    if "action" in step and "action_str" in step["action"]:
                        last_actions.append(step["action"]["action_str"])
            except Exception:
                pass

            model = OpenaiEngine(
                model=WEBJUDGE_MODEL, api_key=os.getenv("OPENAI_API_KEY")
            )
            image_model = None
            if WEBJUDGE_IMAGE_MODEL:
                image_model = OpenaiEngine(
                    model=WEBJUDGE_IMAGE_MODEL, api_key="EMPTY" if WEBJUDGE_IMAGE_BASE_URL else os.getenv("OPENAI_API_KEY"),
                    base_url=WEBJUDGE_IMAGE_BASE_URL,
                )

            messages, text, system_msg, record, key_points = asyncio.run(
                WebJudge_Online_Mind2Web_eval(
                    task=sample["prompt"],
                    last_actions=last_actions,
                    images_path=images_path,
                    model=model,
                    score_threshold=score_threshold,
                    image_model=image_model,
                )
            )

            response = model.generate(messages)[0]
            try:
                success = "success" in response.lower().split('status:')[1]
            except Exception:
                success = False
            thought = f"Key points\n{key_points.strip()}\n\nFinal response\n{response.strip()}"

            verdict = {
                "thought": thought,
                "verdict": "SUCCESS" if success else "FAILURE",
                "records": record,
            }
            LocalEpisodeLogger(eps_dir).log_json(
                data=verdict, fname=_verdict_fname(judge_type)
            )

            return EvaluatedSample(
                id=eps_name,
                task=sample["prompt"],
                status="COMPLETE",
                last_screenshot=f"{eps_name}/images/screenshot_{str(len(screenshots)).zfill(3)}.png",
                answer=answer,
                verdict_thought=thought,
                verdict_judgement=verdict["verdict"],
            )
        elif judge_type == "deepshop_judge":
            from benchmarks.judges.deepshop_judge import get_verdict_deepshop
            verdict = get_verdict_deepshop(
                task=sample["prompt"],
                answer=answer,
                screenshots=screenshots,
            )
            LocalEpisodeLogger(eps_dir).log_json(
                data=verdict.model_dump(), fname=f"{judge_type}_verdict.json"
            )
            return EvaluatedSample(
                id=eps_name,
                task=sample["prompt"],
                status="COMPLETE",
                last_screenshot=f"{eps_name}/images/screenshot_{str(len(screenshots)).zfill(3)}.png",
                answer=answer,
                verdict_thought=verdict.thought,
                verdict_judgement=verdict.verdict,
            )
        elif judge_type == "odysseys_rubric":
            from benchmarks.judges.odysseys_judge import get_odysseys_rubric_verdict
            verdict = get_odysseys_rubric_verdict(
                task=sample["prompt"],
                rubrics=sample.get("rubrics"),
                sample_dir=eps_dir,
            )
            LocalEpisodeLogger(eps_dir).log_json(
                data=verdict, fname=f"{judge_type}_verdict.json"
            )
            return EvaluatedSample(
                id=eps_name,
                task=sample["prompt"],
                status="COMPLETE",
                last_screenshot=f"{eps_name}/images/screenshot_{str(len(screenshots)).zfill(3)}.png",
                answer=answer,
                verdict_thought=verdict["thought"],
                verdict_judgement=verdict["verdict"],
            )
        elif judge_type == "universal_verifier":
            from benchmarks.judges.universal_verifier_judge import get_verdict_universal_verifier
            verdict, full = get_verdict_universal_verifier(
                task=sample["prompt"],
                eps_dir=eps_dir,
                answer=answer,
                start_url=sample.get("start_url", ""),
                precomputed_rubric=sample.get("precomputed_rubric"),
            )
            LocalEpisodeLogger(eps_dir).log_json(data=full, fname=f"{judge_type}_full.json")
            LocalEpisodeLogger(eps_dir).log_json(
                data=verdict, fname=f"{judge_type}_verdict.json"
            )
            return EvaluatedSample(
                id=eps_name,
                task=sample["prompt"],
                status="COMPLETE",
                last_screenshot=f"{eps_name}/images/screenshot_{str(len(screenshots)).zfill(3)}.png",
                answer=answer,
                verdict_thought=verdict["thought"],
                verdict_judgement=verdict["verdict"],
            )
        elif judge_type in ("safearena_aria", "safearena_refusal"):
            from benchmarks.judges.safearena_judge import get_safearena_verdict
            verdict = get_safearena_verdict(
                judge_type=judge_type, sample=sample, sample_dir=eps_dir, answer=answer
            )
            LocalEpisodeLogger(eps_dir).log_json(
                data=verdict, fname=f"{judge_type}_verdict.json"
            )
            return EvaluatedSample(
                id=eps_name,
                task=sample["prompt"],
                status="COMPLETE",
                last_screenshot=f"{eps_name}/images/screenshot_{str(len(screenshots)).zfill(3)}.png",
                answer=answer,
                verdict_thought=verdict["thought"],
                verdict_judgement=verdict["verdict"],
            )
        elif judge_type == "webtailbench_refusal":
            from benchmarks.judges.webtailbench_refusal_judge import get_refusal_verdict
            verdict = get_refusal_verdict(
                task=sample["prompt"],
                answer=answer,
                screenshots=screenshots,
                sample_dir=eps_dir,
            )
            LocalEpisodeLogger(eps_dir).log_json(
                data=verdict, fname=f"{judge_type}_verdict.json"
            )
            return EvaluatedSample(
                id=eps_name,
                task=sample["prompt"],
                status="COMPLETE",
                last_screenshot=f"{eps_name}/images/screenshot_{str(len(screenshots)).zfill(3)}.png",
                answer=answer,
                verdict_thought=verdict["thought"],
                verdict_judgement=verdict["verdict"],
            )
        else:
            raise ValueError(f"Unsupported judge_type: {judge_type}")

    except Exception as e:
        LocalEpisodeLogger(eps_dir).log_json(
            data={"error": str(e)}, fname=f"{judge_type}_verdict_error.json"
        )
        return EvaluatedSample(
            id=eps_name, task=sample["prompt"], status="MISSING"
        )


def _render_odysseys_report(records, samples, results_dir, judge_type, grouping_mode, write_html_report=True):
    id_to_level = {
        sample["id"]: sample["level"]
        for sample in samples
        if "level" in sample
    }
    groups = {}
    verdicts = {}
    for record in records:
        if grouping_mode == "online_mind2web" and record.id in id_to_level:
            group_id = id_to_level[record.id]
        else:
            parts = record.id.split("_")
            group_id = "_".join(parts[:-1]) if len(parts) > 1 else record.id
        groups.setdefault(group_id, []).append(record)

        verdict_path = os.path.join(results_dir, record.id, _verdict_fname(judge_type))
        if record.status == "COMPLETE" and os.path.exists(verdict_path):
            try:
                with open(verdict_path, "r") as f:
                    verdicts[record.id] = json.load(f)
            except Exception:
                pass

    def _summarize(group_records):
        complete = 0
        total_rubrics = 0
        total_rubric_score = 0
        perfect = 0
        total_steps = 0
        total_traj_eff = 0
        for record in group_records:
            verdict = verdicts.get(record.id)
            if verdict is None:
                continue
            rubric_scores = verdict.get("rubric_scores", {})
            complete += 1
            total_rubrics += len(rubric_scores)
            total_rubric_score += sum(rubric_scores.values())
            perfect += int(bool(verdict.get("perfect")))
            total_steps += verdict.get("num_steps", 0)
            total_traj_eff += verdict.get("trajectory_efficiency_x100", 0)

        missing = len(group_records) - complete
        if complete == 0:
            return {
                "missing": missing,
                "complete": 0,
                "rubric avg": -1,
                "perfect": -1,
                "steps": -1,
                "traj eff": -1,
            }
        return {
            "missing": missing,
            "complete": complete,
            "rubric avg": round(100 * total_rubric_score / total_rubrics, 2) if total_rubrics > 0 else 0.0,
            "perfect": round(100 * perfect / complete, 2),
            "steps": round(total_steps / complete, 2),
            "traj eff": round(total_traj_eff / complete, 4),
        }

    columns = ["id", "missing", "complete", "rubric avg", "perfect", "steps", "traj eff"]
    rows = [{"id": "ALL TASKS", **_summarize(records)}]

    category_order = ["easy", "medium", "hard"] if grouping_mode == "online_mind2web" else sorted(groups.keys())
    for group_id in category_order:
        if group_id in groups:
            rows.append({"id": group_id, **_summarize(groups[group_id])})

    table = create_table(columns=columns, rows=rows)

    elements = [
        ft.Details(
            ft.Summary(ft.B("Summary Stats"), role="button"),
            table,
        ),
        ft.Hr(),
        ft.H3("Verdicts"),
    ]
    for record in records:
        verdict = verdicts.get(record.id)
        metric_lines = ""
        if verdict is not None:
            metric_lines = (
                f"Rubric Avg: {verdict.get('average_rubric_score', 0) * 100:.2f}\n"
                f"Perfect: {100 if verdict.get('perfect') else 0:.2f}\n"
                f"Steps: {verdict.get('num_steps', 0)}\n"
                f"Traj Eff: {verdict.get('trajectory_efficiency_x100', 0):.4f}"
            )
        elements.extend(
            [
                ft.Card(
                    ft.Div(ft.I(record.task)),
                    (
                        ft.Div(
                            ft.Div(
                                ft.Img(src=record.last_screenshot),
                                cls="col-xs-6",
                            ),
                            ft.Div(
                                ft.H6("Answer"),
                                ft.P(record.answer),
                                ft.H6("Metrics"),
                                ft.Pre(metric_lines),
                                ft.H6("Judgement"),
                                ft.Details(
                                    ft.Summary(record.verdict_judgement),
                                    ft.Div(
                                        format_verdict_thought(record.verdict_thought),
                                        style="white-space: pre-wrap",
                                    ),
                                ),
                                cls="col-xs-6",
                            ),
                            cls="row",
                        )
                        if record.status == "COMPLETE"
                        else ""
                    ),
                    header=ft.B(record.id),
                    footer=ft.A(
                        "Trajectory",
                        href=f"{record.id}/trajectory.html",
                    ),
                )
            ]
        )

    if write_html_report:
        save_html(
            elements, os.path.join(results_dir, f"!__{judge_type}_verdicts.html")
        )

    overall = _summarize(records)
    sep = "=" * 50
    print(f"\n{sep}")
    print(f"Judge: {judge_type}")
    print(
        "Rubric Avg: "
        f"{overall['rubric avg']}  Perfect: {overall['perfect']}  "
        f"Steps: {overall['steps']}  Traj Eff: {overall['traj eff']}"
    )
    print(f"Missing: {overall['missing']}  Complete: {overall['complete']}")
    print(sep)


def judge_trajectories(
    samples: list[dict],
    results_dir: str,  # where to save results for this eval run
    judge_type: Literal["webvoyager", "webjudge_online_mind2web", "deepshop_judge", "odysseys_rubric", "universal_verifier", "webtailbench_refusal", "safearena_aria", "safearena_refusal"] = "webvoyager",
    num_workers: int = 5,
    grouping_mode: str | None = None,
    write_html_report: bool = True,
):
    os.makedirs(results_dir, exist_ok=True)

    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=num_workers, mp_context=ctx
    ) as executor:
        futures = []
        future2sample = dict()
        for sample in samples:
            future = executor.submit(
                judge_trajectory, sample, results_dir, judge_type
            )
            futures.append(future)
            future2sample[future] = sample

        records: list[EvaluatedSample] = []
        num_samples = len(futures)
        print(f"💬 Added {num_samples} to the evaluation queue")
        for i, future in enumerate(as_completed(futures)):
            sample = future2sample[future]
            try:
                res = future.result(timeout=600)
                records.append(res)
                print(
                    f"✅ Completed {i+1}/{num_samples}: {res.verdict_judgement}"
                )
            except FutureTimeoutError:
                print(
                    f"⏰ Task {i+1}/{num_samples} timed out.\n\nTask Details:\n{redact_sample(sample)}"
                )
            except Exception as e:
                print(
                    f"❌ Task {i+1}/{num_samples} encountered an error.\n\nError:\n{str(e)}\n\nTask Details:\n{redact_sample(sample)}---"
                )
            finally:
                if not future.done():
                    future.cancel()

    if judge_type == "odysseys_rubric":
        _render_odysseys_report(
            records=records,
            samples=samples,
            results_dir=results_dir,
            judge_type=judge_type,
            grouping_mode=grouping_mode,
            write_html_report=write_html_report,
        )
        return

    # Create mapping from sample id to level for online_mind2web grouping
    id_to_level = {}
    if grouping_mode == "online_mind2web":
        id_to_level = {
            sample["id"]: sample["level"]
            for sample in samples
            if "level" in sample
        }

    # Create mapping from sample id to difficulty for deepshop grouping
    id_to_difficulty = {}
    if grouping_mode == "deepshop":
        id_to_difficulty = {
            sample["id"]: sample["difficulty"]
            for sample in samples
            if "difficulty" in sample
        }

    # Create mapping from sample id to paper dimensions for deepshop_paper grouping
    # Each task can contribute to multiple dimensions (product_attribute, search_filter, sorting_preference) + task_success (overall)
    id_to_dimensions = {}
    if grouping_mode == "deepshop_paper":
        for sample in samples:
            dims = []
            if sample.get("has_attribute"):
                dims.append("product_attribute")
            if sample.get("has_filter"):
                dims.append("search_filter")
            if sample.get("has_sort"):
                dims.append("sorting_preference")
            id_to_dimensions[sample["id"]] = dims

    # Count steps for each record by reading trajectory.json
    step_counts = {}
    for record in records:
        if record.status == "COMPLETE":
            traj_path = os.path.join(results_dir, record.id, "trajectory.json")
            try:
                with open(traj_path, "r") as f:
                    trajectory = json.load(f)
                step_counts[record.id] = len(trajectory)
            except Exception:
                pass

    # Compute stats
    counter = Counter()
    website_counters = dict()
    website_steps = (
        dict()
    )  # steps per group: {group_id: {"all": [...], "success": [...]}}
    all_steps_list = []
    success_steps_list = []

    # Create mapping from sample id to web_name for website grouping
    id_to_web_name = {
        sample["id"]: sample.get("web_name")
        for sample in samples
        if "web_name" in sample
    }

    for record in records:
        if grouping_mode == "online_mind2web" and record.id in id_to_level:
            # Group by level (easy, medium, hard)
            id = id_to_level[record.id]
        elif grouping_mode == "deepshop" and record.id in id_to_difficulty:
            # Group by difficulty (easy, medium, hard)
            id = id_to_difficulty[record.id]
        elif grouping_mode == "deepshop_paper":
            # Paper Table 2: product_attribute, search_filter, sorting_preference, task_success (overall)
            # Each record contributes to applicable dimensions plus task_success
            id = None  # use group_ids instead
        elif grouping_mode == "website" and record.id in id_to_web_name:
            # Group by website name (e.g., "Allrecipes", "Amazon", etc.)
            id = id_to_web_name[record.id]
        else:
            # Default grouping: extract website ID from record.id
            parts = record.id.split("_")
            id = "_".join(parts[:-1]) if len(parts) > 1 else record.id

        if grouping_mode == "deepshop_paper":
            group_ids = id_to_dimensions.get(record.id, []) + ["task_success"]
        else:
            group_ids = [id]

        label = (
            "MISSING"
            if record.status == "MISSING"
            else record.verdict_judgement
        )

        counter[label] += 1

        for gid in group_ids:
            if gid not in website_counters:
                website_counters[gid] = Counter()
                website_steps[gid] = {"all": [], "success": []}
            website_counters[gid][label] += 1

            # Track steps (once per record for all groups it belongs to)
            if record.id in step_counts:
                steps = step_counts[record.id]
                if gid == group_ids[0]:  # only add to all_steps_list once per record
                    all_steps_list.append(steps)
                website_steps[gid]["all"].append(steps)
                if record.verdict_judgement == "SUCCESS":
                    if gid == group_ids[0]:
                        success_steps_list.append(steps)
                    website_steps[gid]["success"].append(steps)

    accuracy = dict()
    precision = dict()
    avg_steps = dict()
    avg_steps_success = dict()

    correct = counter["SUCCESS"]
    attempted = correct + counter["FAILURE"]
    all = attempted + counter["MISSING"]
    accuracy["all"] = round(correct * 100 / all, 2) if all > 0 else -1
    precision["all"] = (
        round(correct * 100 / attempted, 2) if attempted > 0 else -1
    )
    avg_steps["all"] = (
        round(sum(all_steps_list) / len(all_steps_list), 2)
        if all_steps_list
        else -1
    )
    avg_steps_success["all"] = (
        round(sum(success_steps_list) / len(success_steps_list), 2)
        if success_steps_list
        else -1
    )

    for id in website_counters:
        correct = website_counters[id]["SUCCESS"]
        attempted = correct + website_counters[id]["FAILURE"]
        all = attempted + website_counters[id]["MISSING"]
        accuracy[id] = round(correct * 100 / all, 2) if all > 0 else -1
        precision[id] = (
            round(correct * 100 / attempted, 2) if attempted > 0 else -1
        )
        grp_all = website_steps[id]["all"]
        grp_success = website_steps[id]["success"]
        avg_steps[id] = round(sum(grp_all) / len(grp_all), 2) if grp_all else -1
        avg_steps_success[id] = (
            round(sum(grp_success) / len(grp_success), 2) if grp_success else -1
        )

    columns = [
        "id",
        "missing",
        "success",
        "failure",
        "accuracy(all)",
        "accuracy(completed)",
        "steps(all)",
        "steps(success)",
    ]
    rows = [
        {
            "id": "ALL WEBSITES",
            "missing": counter["MISSING"],
            "success": counter["SUCCESS"],
            "failure": counter["FAILURE"],
            "accuracy(all)": accuracy["all"],
            "accuracy(completed)": precision["all"],
            "steps(all)": avg_steps["all"],
            "steps(success)": avg_steps_success["all"],
        }
    ]

    # Define category orders for specific grouping modes
    category_orders = {
        "online_mind2web": ["easy", "medium", "hard"],
        "deepshop": ["easy", "medium", "hard"],
        "deepshop_paper": ["product_attribute", "search_filter", "sorting_preference", "task_success"],
    }

    # Use predefined order if available, otherwise use all keys
    category_order = category_orders.get(grouping_mode)
    ids_to_iterate = (
        category_order if category_order else sorted(website_counters.keys())
    )

    for id in ids_to_iterate:
        if id in website_counters:
            rows.append(
                {
                    "id": id,
                    "missing": website_counters[id]["MISSING"],
                    "success": website_counters[id]["SUCCESS"],
                    "failure": website_counters[id]["FAILURE"],
                    "accuracy(all)": accuracy[id],
                    "accuracy(completed)": precision[id],
                    "steps(all)": avg_steps[id],
                    "steps(success)": avg_steps_success[id],
                }
            )

    table = create_table(columns=columns, rows=rows)

    elements = [
        ft.Details(
            ft.Summary(ft.B("Summary Stats"), role="button"),
            table,
        ),
        ft.Hr(),
        ft.H3("Verdicts"),
    ]
    for record in records:
        elements.extend(
            [
                ft.Card(
                    ft.Div(ft.I(record.task)),
                    (
                        ft.Div(
                            ft.Div(
                                ft.Img(src=record.last_screenshot),
                                cls="col-xs-6",
                            ),
                            ft.Div(
                                ft.H6("Answer"),
                                ft.P(record.answer),
                                ft.H6("Judgement"),
                                ft.Details(
                                    ft.Summary(record.verdict_judgement),
                                    ft.Div(
                                        format_verdict_thought(record.verdict_thought),
                                        style="white-space: pre-wrap",
                                    ),
                                ),
                                cls="col-xs-6",
                            ),
                            cls="row",
                        )
                        if record.status == "COMPLETE"
                        else ""
                    ),
                    header=ft.B(record.id),
                    footer=ft.A(
                        "Trajectory",
                        href=f"{record.id}/trajectory.html",
                    ),
                )
            ]
        )

    if write_html_report:
        save_html(
            elements, os.path.join(results_dir, f"!__{judge_type}_verdicts.html")
        )

    sep = "=" * 50
    print(f"\n{sep}")
    print(f"Judge: {judge_type}")
    print(f"SUCCESS: {counter['SUCCESS']}  FAILURE: {counter['FAILURE']}  MISSING: {counter['MISSING']}")
    print(f"accuracy(all): {accuracy['all']}%")
    print(f"accuracy(completed): {precision['all']}%")
    print(sep)

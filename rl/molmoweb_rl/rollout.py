"""slime custom generate function: one molmoweb episode -> one training Sample per turn.

The episode is molmoweb's own eval loop (Episode + BrowserUseEnv + Molmoweb2VLLMAgent), so the
policy sees exactly the eval prompt. Only the agent's predictor is replaced: each model call
becomes a slime Sample generated through SGLang, which records the tokens and log-probs the
trainer needs. Every turn gets the episode's reward (molmoweb_rl/judge.py).

    --custom-generate-function-path molmoweb_rl.rollout.generate
"""

import asyncio
import base64
import copy
import io
import logging
import os
import sys
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

from slime.rollout.sglang_rollout import GenerateState
from slime.rollout.sglang_rollout import generate as sglang_generate
from slime.rollout.streaming_rollout import current_weight_version
from slime.utils.processing_utils import LAZY_IMAGES_KEY
from slime.utils.types import Sample

from molmoweb_rl.judge import judge

MOLMOWEB_ROOT = os.environ.get("MOLMOWEB_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
sys.path.insert(0, MOLMOWEB_ROOT)
# molmoweb's top-level `agent` and `utils` are namespace packages (no __init__.py), so a regular
# package of the same name anywhere on sys.path wins over them; the training image has a `utils`.
# Bind both names to molmoweb's directories before importing from them.
for _name in ("agent", "utils"):
    for _key in [k for k in sys.modules if k == _name or k.startswith(_name + ".")]:
        del sys.modules[_key]
    sys.modules[_name] = types.ModuleType(_name)
    sys.modules[_name].__path__ = [os.path.join(MOLMOWEB_ROOT, _name)]
from agent.molmoweb2_vllm import Molmoweb2VLLMAgent, parse_output  # noqa: E402
from utils.envs import BrowserUseEnv  # noqa: E402
from utils.eval_utils.episode import Episode  # noqa: E402
from utils.envs import browser_env  # noqa: E402

# Episodes run in threads, and starting Playwright from many threads at once races in asyncio's
# subprocess spawn ("Racing with another loop to spawn a process"). Start one at a time.
_PLAYWRIGHT_START_LOCK = threading.Lock()
_start_playwright = browser_env._start_playwright


def _start_playwright_serialized():
    with _PLAYWRIGHT_START_LOCK:
        return _start_playwright()


browser_env._start_playwright = _start_playwright_serialized

logger = logging.getLogger(__name__)

TASK_TIMEOUT_SECS = float(os.environ.get("ROLLOUT_TASK_TIMEOUT", "540"))
MAX_PARSE_FAILURES = 3  # consecutive turns without a tool call end the episode with reward -1
LAZY_PIXELS = os.environ.get("SLIME_LAZY_PIXELS", "1") == "1"  # trainer rebuilds pixels from the URLs

# Sync Playwright needs a thread with no running event loop; one thread per live episode.
_EPISODE_THREADS = ThreadPoolExecutor(max_workers=int(os.environ.get("ROLLOUT_EPISODE_THREADS", "512")))


class EpisodeAborted(Exception):
    pass


class SGLangPredictor:
    """Molmoweb2VLLMAgent.predictor that samples through slime and keeps one Sample per call.
    predict() runs on the episode thread; generation runs on the rollout event loop."""

    def __init__(self, args, parent: Sample, sampling_params: dict, loop, deadline: float):
        self.args, self.parent, self.sampling_params = args, parent, sampling_params
        self.loop, self.deadline = loop, deadline
        self.tokenizer = GenerateState(args).tokenizer
        self.turns: list[Sample] = []
        self.parse_failures = 0
        self.format_failed = False

    def predict(self, messages: list[dict]) -> str:
        if time.monotonic() > self.deadline:
            raise EpisodeAborted("rollout_task_timeout")
        future = asyncio.run_coroutine_threadsafe(self._generate(messages), self.loop)
        sample = future.result(timeout=max(1.0, self.deadline - time.monotonic()))
        if sample.status == Sample.Status.ABORTED:
            raise EpisodeAborted("sglang aborted")
        self.turns.append(sample)
        _, args = parse_output(sample.response)
        self.parse_failures = 0 if args else self.parse_failures + 1
        if self.parse_failures >= MAX_PARSE_FAILURES:
            self.format_failed = True
            raise EpisodeAborted("format_error_failed")
        return sample.response

    async def _generate(self, messages: list[dict]) -> Sample:
        # OpenAI-style messages (as the agent sends to vLLM) -> chat-template text + PIL images.
        images, chat = [], []
        for m in messages:
            content = m["content"]
            if isinstance(content, list):
                parts = []
                for p in content:
                    if p["type"] == "image_url":
                        b64 = p["image_url"]["url"].split(",", 1)[1]
                        images.append(Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB"))
                        parts.append({"type": "image"})
                    else:
                        parts.append({"type": "text", "text": p["text"]})
                content = parts
            chat.append({"role": m["role"], "content": content})
        prompt = self.tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True,
                                                    enable_thinking=False)

        turn = len(self.turns)
        sample = Sample(
            group_index=self.parent.group_index,
            index=(self.parent.index << 16) | turn,
            prompt=prompt,
            label=self.parent.label,
            metadata={**copy.deepcopy(self.parent.metadata), "trajectory_id": self.parent.index,
                      "turn_index": turn, "is_last_turn": False},
            multimodal_inputs={"images": images},
        )
        sample = await sglang_generate(self.args, sample, dict(self.sampling_params))
        sample.metadata["weight_version"] = current_weight_version()
        if LAZY_PIXELS:
            urls = [p["image_url"]["url"] for m in messages if isinstance(m["content"], list)
                    for p in m["content"] if p["type"] == "image_url"]
            sample.multimodal_train_inputs = {LAZY_IMAGES_KEY: urls}
        return sample


def _run_episode(args, sample: Sample, predictor: SGLangPredictor):
    md = sample.metadata
    env = BrowserUseEnv(start_url=md["start_url"], goal=md["task"], viewport_width=1280, viewport_height=720,
                        session_timeout_minutes=int(os.environ.get("BROWSER_USE_SESSION_TIMEOUT_MIN", "20")),
                        robust_navigation=True)
    agent = Molmoweb2VLLMAgent()
    agent.predictor = predictor
    try:
        interactions, _ = Episode(env, agent, eps_name=md["task_id"]).run_episode(max_steps=args.max_steps)
    finally:
        env.close()
    return interactions


async def generate(args, sample: Sample, sampling_params: dict) -> list[Sample]:
    loop = asyncio.get_running_loop()
    predictor = SGLangPredictor(args, sample, sampling_params, loop, time.monotonic() + TASK_TIMEOUT_SECS)
    t0 = time.time()
    try:
        # The grace period covers a browser call that hangs after the deadline (the predictor
        # stops the episode at its next model call; a hung page never gets there).
        interactions = await asyncio.wait_for(
            loop.run_in_executor(_EPISODE_THREADS, _run_episode, args, sample, predictor), TASK_TIMEOUT_SECS + 120)
        errors = [str(i.error) for i in interactions if i.error]
    except Exception as e:  # browser provisioning failed, or the episode hung
        interactions, errors = [], [f"env_error: {e!r}"]

    turns = predictor.turns
    if not turns:
        logger.warning("task %s: no model turns (%s)", sample.metadata.get("task_id"), errors)
        sample.status = Sample.Status.ABORTED
        sample.remove_sample = True
        return [sample]

    # Reward: -1 for a format failure, else the judge's verdict. An episode cut short by the
    # environment, a timeout or an unreachable judge says nothing about the policy: removed.
    reason = errors[-1] if errors else "completed"
    remove = False
    if predictor.format_failed:
        reward, reason = -1.0, "format_error_failed"
    elif errors:
        reward, remove = 0.0, True
    else:
        task = sample.metadata["task"]
        actions = [i.action["action_str"] for i in interactions]
        shots = [i.state["obs"]["screenshot"] for i in interactions]
        reward, judge_text = await judge(task, actions, shots)
        if reward is None:
            reward, remove, reason = 0.0, True, "judge_unavailable"
        turns[-1].metadata["judge_text"] = judge_text

    for t in turns:
        t.reward = reward
        t.remove_sample = remove
        t.metadata["num_turns_in_trajectory"] = len(turns)
    last = turns[-1].metadata
    last.update(is_last_turn=True, terminate_reason=reason, traj_start_ts=t0, traj_end_ts=time.time())
    return turns

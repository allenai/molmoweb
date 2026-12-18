"""Prompt/parse parity between agent/openwebrl_vllm.py and OpenWebRL's own eval rollout.

Drives OpenWebRL's real `_generate_turn_sample_impl` (openwebrl/generate_browser.py, the
loop run_evaluate.py --turn-level uses) and the molmoweb `OpenWebRLAgent` through the same
synthetic 6-turn trajectory -- fake screenshots / tabs / tool feedback, scripted model
outputs including multi-call responses, a response with no tool call, malformed JSON, an
unknown tool, a non-object block that trips the regex fallback, a re-emitted <think>, a
long tab title and over-long / multi-space feedback -- and asserts that every rendered
prompt string, every image sent with it, every executed action list and the final answer
are identical.

Only the browser and the inference server are faked on the OpenWebRL side: the env
factory (`_create_env`) and `_run_inference_step`. Prompt building, screenshot windowing,
chat templating, history restoration, thinking prefill and tool parsing all run
OpenWebRL's code -- with the real sglang 0.5.6.post2 qwen25 FunctionCallParser that its
eval image imports.

Run (the molmoweb eval venv has transformers 5.x and torch; no pytest in it):
  python tests/test_openwebrl_parity.py
Rendered prompts were also checked identical under transformers 4.57.1 (the version in
OpenWebRL's eval image).

Env overrides: OPENWEBRL_ROOT, OPENWEBRL_CKPT, OPENWEBRL_PARITY_DEPS (a dir holding
loguru/orjson/partial_json_parser and `sglang_src/sglang/srt/{function_call,environ.py,
entrypoints/openai/protocol.py}` extracted from the sglang==0.5.6.post2 wheel).
"""
from __future__ import annotations

import asyncio
import base64
import dataclasses
import hashlib
import io
import json
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
OPENWEBRL_ROOT = os.environ.get("OPENWEBRL_ROOT", "/weka/oe-training-default/new_peters/OpenWebRL")
CKPT = os.environ.get("OPENWEBRL_CKPT", "/weka/oe-training-default/new_peters/models/OpenWebRL/OpenWebRL-4B")
DEPS = os.environ.get("OPENWEBRL_PARITY_DEPS", "/weka/oe-training-default/new_peters/cache/openwebrl_parity_deps")

if __name__ != "__main__":
    import importlib.util

    import pytest

    if not (Path(OPENWEBRL_ROOT) / "openwebrl").is_dir() or importlib.util.find_spec("torch") is None:
        pytest.skip("needs an OpenWebRL checkout (OPENWEBRL_ROOT) and torch", allow_module_level=True)

GOAL = "Find a compact digital camera on Amazon with at least 10x zoom, rated 4+ stars, priced $100-$300."
START_URL = "https://www.amazon.com/?language=en_US&currency=USD"
W, H = 1280, 1000

# Raw model outputs as SGLang returns them (special tokens skipped, prompt ended in "<think>\n").
RESPONSES = [
    # 0: three calls in one response
    "The Amazon homepage is loaded. I will search for the camera.\n</think>\n"
    "<tool_call>\n{\"name\": \"click\", \"arguments\": {\"point_2d\": [500, 62]}}\n</tool_call>\n"
    "<tool_call>\n{\"name\": \"write\", \"arguments\": {\"message\": \"compact digital camera 10x zoom\"}}\n</tool_call>\n"
    "<tool_call>\n{\"name\": \"press_keys\", \"arguments\": {\"keys\": [\"Enter\"]}}\n</tool_call>",
    # 1: no tool call at all -> parse failure, same observation re-sent
    "Results are showing. I should scroll to see more.\n</think>\nI will scroll down now.",
    # 2: re-emitted <think>, malformed JSON block, a valid call, an unknown tool, trailing ws
    "<think>\nLet me scroll.\n</think>\n"
    "<tool_call>\n{\"name\": \"scroll\", \"arguments\": {\"direction\": \"down\" \"amount\": 0.5}}\n</tool_call>\n"
    "<tool_call>\n{\"name\": \"scroll\", \"arguments\": {\"direction\": \"down\", \"amount\": 0.5, \"point_2d\": [640, 500]}}\n</tool_call>\n"
    "<tool_call>\n{\"name\": \"teleport\", \"arguments\": {}}\n</tool_call>  \n\n",
    # 3: a non-object block makes sglang raise -> ToolParser's regex fallback
    "Opening the product.\n</think>\n<tool_call>\n\"oops\"\n</tool_call>\n"
    "<tool_call>{\"name\": \"click\", \"arguments\": {\"point_2d\": [233, 410], \"clicks\": 1}}</tool_call>",
    # 4: tab switch
    "A new tab opened with the product page.\n</think>\n"
    "<tool_call>\n{\"name\": \"switch_tab\", \"arguments\": {\"tab_index\": 1}}\n</tool_call>",
    # 5: answer
    "The camera matches every requirement.\n</think>\n"
    "<tool_call>\n{\"name\": \"done\", \"arguments\": {\"response\": \"Sony DSC-W800: 5x... no, Canon PowerShot SX620 HS, 25x zoom, 4.4 stars, $279.\"}}\n</tool_call>",
]


def _screenshot(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.zeros((H, W, 3), dtype=np.uint8)
    for _ in range(12):  # blocky, so the PNG stays small
        x0, y0 = rng.integers(0, W - 100), rng.integers(0, H - 100)
        img[y0:y0 + rng.integers(20, 300), x0:x0 + rng.integers(20, 400)] = rng.integers(0, 255, 3)
    return img


LONG_TITLE = "Amazon.com : Canon PowerShot SX620 HS Digital Camera - Black : Electronics & Photo"
# molmoweb observations after each env step (index 0 = after reset). One per executed step.
STATES = [
    dict(urls=[START_URL], titles=["Amazon.com. Spend less. Smile more."], active=0, seed=1),
    dict(urls=["https://www.amazon.com/s?k=compact+digital+camera+10x+zoom"], titles=["Amazon.com : compact digital camera 10x zoom"], active=0, seed=2),
    dict(urls=["https://www.amazon.com/s?k=compact+digital+camera+10x+zoom"], titles=["Amazon.com : compact digital camera 10x zoom"], active=0, seed=3),
    dict(urls=["https://www.amazon.com/s?k=compact+digital+camera+10x+zoom", "https://www.amazon.com/dp/B01BRIJ3FM"],
         titles=["Amazon.com : compact digital camera 10x zoom", LONG_TITLE], active=0, seed=4),
    dict(urls=["https://www.amazon.com/s?k=compact+digital+camera+10x+zoom", "https://www.amazon.com/dp/B01BRIJ3FM"],
         titles=["Amazon.com : compact digital camera 10x zoom", LONG_TITLE], active=1, seed=5),
    dict(urls=["https://www.amazon.com/dp/B01BRIJ3FM"], titles=["done"], active=0, seed=6),
]


def fake_feedback(actions: list[dict]) -> list[dict]:
    """Deterministic env feedback; includes runs of whitespace and one >512-char string."""
    out = []
    for a in actions:
        text = f"Succeed: `{a['name']}`   executed with {json.dumps(a['args'])}.\n Note:  ok."
        if a["name"] == "press_keys":
            text += " Page navigated to https://www.amazon.com/s?k=x " + "filler " * 120
        out.append({"tool_name": a["name"], "tool_response": text})
    return out


def _png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _pixels(data_url: str) -> bytes:
    raw = base64.b64decode(data_url.split(",", 1)[1])
    return hashlib.sha256(np.asarray(Image.open(io.BytesIO(raw)).convert("RGB")).tobytes()).hexdigest()


# ---------------------------------------------------------------------------
# OpenWebRL side
# ---------------------------------------------------------------------------

def _import_openwebrl():
    for k in [k for k in os.environ if k.startswith("SLIME_BROWSER_")]:
        os.environ.pop(k)  # run_evaluation.sh assigns these without exporting them
    sys.path[:0] = [OPENWEBRL_ROOT, os.path.join(DEPS, "sglang_src"), DEPS]

    def stub(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        sys.modules[name] = m

    _cache = {}

    class GenerateState:  # slime.rollout.sglang_rollout.GenerateState: tokenizer + processor
        def __init__(self, args):
            if "t" not in _cache:
                from transformers import AutoProcessor, AutoTokenizer
                _cache["t"] = AutoTokenizer.from_pretrained(args.hf_checkpoint, trust_remote_code=True)
                _cache["p"] = AutoProcessor.from_pretrained(args.hf_checkpoint, trust_remote_code=True)
            self.tokenizer, self.processor = _cache["t"], _cache["p"]

    # Heavy runtime-only modules (Ray / sglang server) that the rollout loop does not use here.
    stub("slime.rollout.sglang_rollout", GenerateState=GenerateState)
    stub("slime.rollout.streaming_rollout", current_weight_version=lambda: 0)
    stub("sglang.utils", convert_json_schema_to_str=lambda x: x)
    stub("sglang.srt.parser.harmony_parser", HarmonyParser=object)

    @dataclasses.dataclass
    class Function:  # sglang/srt/managers/io_struct.py (verbatim fields)
        description: str | None = None
        name: str | None = None
        parameters: object | None = None

    @dataclasses.dataclass
    class Tool:
        function: Function
        type: str | None = "function"

    stub("sglang.srt.managers.io_struct", Function=Function, Tool=Tool)
    import openwebrl.generate_browser as gb
    from sglang.srt.function_call.function_call_parser import FunctionCallParser  # noqa: F401 (must import)
    return gb


class FakeWebEnv:
    """Stands in for WebEnv: same reset/step return shapes."""

    def __init__(self, policy, tool_list, log):
        self.policy, self.tool_list, self.log, self.i = policy, tool_list, log, 0

    def _obs(self):
        s = STATES[self.i]
        tabs = [{"index": j, "url": u, "title": t[:50], "active": j == s["active"]}
                for j, (u, t) in enumerate(zip(s["urls"], s["titles"]))]
        return {"screenshot": _png(_screenshot(s["seed"])), "a11ytree": [], "screen_size": (W, H),
                "all_tab_url": tabs, "active_tab_url": s["urls"][s["active"]]}

    async def reset(self):
        return self._obs(), {"tool_list": self.tool_list, "policy": self.policy, "tool_response": []}

    async def step(self, actions):
        self.log.append(json.loads(json.dumps(actions)))
        self.i += 1
        info = {"tool_list": self.tool_list, "policy": self.policy, "tool_responses": fake_feedback(actions)}
        terminated = bool(actions) and actions[-1]["name"] == "done"
        return self._obs(), 0.0, terminated, False, info

    async def exit(self):
        pass


def run_openwebrl():
    gb = _import_openwebrl()
    prompts, images, actions, responses = [], [], [], iter(RESPONSES)

    async def fake_create_env(task_id, env_config, task_metadata=None, response_format_mode_name=None):
        task_data, tool_list, policy = gb._load_local_resources(task_id, env_config, task_metadata, response_format_mode_name)
        return FakeWebEnv(policy, tool_list, actions), task_data

    async def fake_inference(url, text, sampling_params, image_data, timeout_secs=None):
        prompts.append(text)
        images.append(list(image_data))
        raw = next(responses)
        toks, lps = [1, 2, 3], [0.0, 0.0, 0.0]
        return gb._ensure_im_end_w_new_line(raw, toks, lps), toks, lps, "stop"

    gb._create_env = fake_create_env
    gb._run_inference_step = fake_inference
    gb._ensure_correct_sample = lambda *a, **k: None

    from slime.utils.types import Sample
    args = SimpleNamespace(
        hf_checkpoint=CKPT, sglang_router_ip="x", sglang_router_port=0, partial_rollout=False,
        max_steps=30, context_num_screenshots=1, turn_history_reasoning_mode="full",
        browser_response_format_mode="browser_env", browser_include_tool_response=1,
        rollout_max_context_len=32768, max_consecutive_parse_failures=3,
        inference_step_timeout_secs=120.0, path_to_save_generated_samples="", save="",
        log_llm_output_prob=0.0,
    )
    sample = Sample(index=0, prompt=GOAL, metadata={"task_id": "Amazon--31", "start_url": START_URL, "intent": GOAL, "task": GOAL})
    samples = asyncio.run(gb._generate_turn_sample_impl(args, sample, {"max_new_tokens": 4096}))
    last = samples[-1]
    answer = None
    if last.metadata.get("terminate_reason") == "task_completed":
        answer = actions[-1][-1]["args"]["response"]
    return dict(prompts=prompts, images=images, actions=actions, answer=answer,
                terminate_reason=last.metadata.get("terminate_reason"), gb=gb)


# ---------------------------------------------------------------------------
# molmoweb side
# ---------------------------------------------------------------------------

def run_molmoweb():
    sys.path.insert(0, str(REPO))
    from transformers import AutoTokenizer

    from agent.actions import OpenWebRLToolCalls, SendMsgToUser
    from agent.openwebrl_vllm import OpenWebRLAgent

    prompts, images, responses = [], [], iter(RESPONSES)

    class FakePredictor:
        def generate(self, text, image_data):
            prompts.append(text)
            images.append(list(image_data))
            return {"text": next(responses), "finish_reason": {"type": "stop"}}

    agent = OpenWebRLAgent(endpoint="unused", model_checkpoint=CKPT, predictor=FakePredictor(),
                           tokenizer=AutoTokenizer.from_pretrained(CKPT, trust_remote_code=True))
    agent.reset()

    def obs_for(i, decoy=False):
        s = STATES[i]
        return {"screenshot": _screenshot(1000 + i if decoy else s["seed"]), "url": s["urls"][s["active"]],
                "goal": GOAL, "open_pages_titles": list(s["titles"]), "open_pages_urls": list(s["urls"]),
                "active_page_index": [s["active"]]}

    executed, answer, i, obs = [], None, 0, obs_for(0)
    for _ in range(40):
        _, step = agent.predict_action(obs)
        act = step["action_output"].action
        if isinstance(act, SendMsgToUser) and act.msg.startswith("[EXIT]"):
            break
        assert isinstance(act, OpenWebRLToolCalls)
        if not act.calls:  # parse failure: the env re-observes; the agent must ignore it
            obs = obs_for(i, decoy=True)
            continue
        executed.append(json.loads(json.dumps(act.calls)))
        # what utils/envs/openwebrl_executor.py writes back after running the calls
        act.tool_responses = fake_feedback(act.calls)
        act.terminated = act.calls[-1]["name"] == "done"
        if act.terminated:
            act.msg = f"[ANSWER] {act.calls[-1]['args'].get('response', '')}"
            answer = act.calls[-1]["args"]["response"]
            assert step["action_output"].model_dump()["action"]["msg"].startswith("[ANSWER] ")
        i += 1
        obs = obs_for(i)
    return dict(prompts=prompts, images=images, actions=executed, answer=answer)


def test_prompt_files_match_openwebrl():
    for name in ("system_prompt_browser_env.md", "tool_list.json"):
        ours = (REPO / "agent" / "openwebrl_prompts" / name).read_bytes()
        theirs = (Path(OPENWEBRL_ROOT) / "openwebrl" / "env" / "prompts" / name).read_bytes()
        assert ours == theirs, name


def test_trajectory_parity():
    ref = run_openwebrl()
    ours = run_molmoweb()
    assert ref["terminate_reason"] == "task_completed"
    assert len(ref["prompts"]) == len(RESPONSES) == len(ours["prompts"])
    for t, (a, b) in enumerate(zip(ref["prompts"], ours["prompts"])):
        assert a == b, f"turn {t} prompt differs"
    for t, (a, b) in enumerate(zip(ref["images"], ours["images"])):
        assert [_pixels(u) for u in a] == [_pixels(u) for u in b], f"turn {t} images differ"
        assert len(a) == 1
    assert ref["actions"] == ours["actions"]
    assert ref["answer"] == ours["answer"]
    # spot checks that the scenario exercised what it claims to
    assert ref["actions"][1] == [{"name": "scroll", "args": {"direction": "down", "amount": 0.5, "point_2d": [640, 500]}}]
    assert ref["actions"][2] == [{"name": "click", "args": {"point_2d": [233, 410], "clicks": 1}}]
    assert "Failed to parse tool calls" in ref["prompts"][2]
    assert "[truncated" in ref["prompts"][1]
    print(f"parity OK: {len(ref['prompts'])} turns, prompt lengths "
          f"{[len(p) for p in ref['prompts']]}, final prompt sha256 "
          f"{hashlib.sha256(ref['prompts'][-1].encode()).hexdigest()[:16]}")


def test_parser_parity():
    """Edge cases straight through openwebrl.base.utils.ToolParser vs parse_tool_calls."""
    gb = _import_openwebrl() if "openwebrl.generate_browser" not in sys.modules else sys.modules["openwebrl.generate_browser"]
    sys.path.insert(0, str(REPO))
    from openwebrl.adapters.browser_adapter import BrowserAdapter, BrowserEnvConfig
    from openwebrl.base.utils import ToolParser

    from agent.openwebrl_vllm import TOOL_LIST, normalize_response_text, parse_tool_calls

    adapter = BrowserAdapter(BrowserEnvConfig(), SimpleNamespace())
    parser = ToolParser(TOOL_LIST)
    cases = RESPONSES + [
        "",
        "no calls",
        "<tool_call>\n{\"name\": \"done\", \"arguments\": null}\n</tool_call>",
        "<tool_call>\n[{\"name\": \"wait\", \"arguments\": {}}, {\"name\": \"go_back\"}]\n</tool_call>",
        "<tool_call>{\"name\": \"wait\"}</tool_call>",
        "<tool_call>\n{\"name\": \"wait\", \"arguments\": {\"seconds\": 2}}</tool_call>",
        "<tool_call>\n{\"name\": \"wait\", \"parameters\": {\"seconds\": 2}, \"arguments\": {\"seconds\": 9}}\n</tool_call>",
        "<tool_call>\n42\n</tool_call>\n<tool_call>\n{bad}\n</tool_call>",
        "x\n<tool_call>\n{\"name\": \"goto_url\", \"arguments\": {\"url\": \"https://ü.example\"}}\n</tool_call><|im_end|>",
    ]
    for raw in cases:
        resp = normalize_response_text(raw)
        ref_resp = adapter.preprocess_response(gb._ensure_im_end_w_new_line(raw, [1], [0.0]))
        assert resp == ref_resp
        parsed = parser.parse(ref_resp)
        ref = adapter.actions_from_parsed(parsed.calls) if (parsed.success and parsed.calls) else None
        assert parse_tool_calls(resp) == ref, raw


if __name__ == "__main__":
    test_prompt_files_match_openwebrl()
    test_parser_parity()
    test_trajectory_parity()
    print("all parity tests passed")

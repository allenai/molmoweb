"""Agent registry, per-agent eval defaults, and the vLLM launcher presets. No server or browser."""

import pytest

from agent import vllm_server
from benchmarks.evaluate import AGENTS, agent_class

# Agents whose SDK is part of the base install.
LOCAL = ["fara15", "molmoweb2", "qwen35", "glm53_flash"]


def test_every_vllm_agent_has_a_server_preset():
    assert set(LOCAL) <= set(vllm_server.PRESETS) <= set(AGENTS)


def test_unknown_agent_type():
    with pytest.raises(ValueError):
        agent_class("nope")


@pytest.mark.parametrize("agent_type,viewport,axtree", [
    ("fara15", (1440, 900), False),
    ("qwen35", None, False),
    ("molmoweb2", None, False),
    ("molmoweb1", None, False),
    ("openwebrl", (1280, 1000), False),
    ("glm53_flash", (1280, 720), False),
    ("gemini_axtree", None, True),
    ("gemini_cua", (1280, 720), False),
    ("claude_cua", (1280, 720), False),
])
def test_env_requirements(agent_type, viewport, axtree):
    cls = agent_class(agent_type)
    assert cls.VIEWPORT == viewport
    assert cls.NEEDS_AXTREE is axtree


def test_fara15_eval_defaults_are_reference_parity():
    # CLI sampling/history arguments must not leak into stock Fara.
    agent = agent_class("fara15").from_eval_args(
        endpoint="http://h:1", max_past_steps=10, temperature=0.7, top_p=0.8)
    assert agent.predictor.client.base_url.host == "h"
    assert str(agent.predictor.client.base_url).rstrip("/").endswith("/v1")
    assert (agent.predictor.temperature, agent.predictor.top_p) == (0.0, 1.0)
    assert agent.predictor.chat_template_kwargs is None
    assert (agent.max_n_images, agent.max_past_steps) == (3, 0)
    assert not agent.preserve_aged_text and not agent.image_text_newline


def test_molmoweb2_eval_defaults():
    agent = agent_class("molmoweb2").from_eval_args()
    assert str(agent.predictor.client.base_url) == "http://localhost:8005/v1/"
    assert (agent.predictor.temperature, agent.predictor.top_p) == (0.7, 0.8)
    assert agent_class("molmoweb2")().predictor.temperature == 0.7


@pytest.mark.parametrize("agent_type,port,ckpt", [
    ("fara15", "8005", "microsoft/Fara1.5-9B"),
    ("molmoweb2", "8005", "allenai/molmoweb2_9B"),
    ("qwen35", "8005", "Qwen/Qwen3.5-9B"),
])
def test_server_presets(monkeypatch, agent_type, port, ckpt):
    for var in ("CKPT", "PORT", "LIMIT_MM_IMAGES", "GDN_PREFILL_BACKEND"):
        monkeypatch.delenv(var, raising=False)
    cmd = vllm_server.build_command(agent_type, "api_server.py")
    flags = dict(zip(cmd[2::2], cmd[3::2]))
    assert flags["--model"] == ckpt and flags["--port"] == port
    assert "--chat-template" not in cmd and "--reasoning-parser" not in cmd
    assert "--limit-mm-per-prompt" in cmd
    assert flags["--max-model-len"] == "65536"


def test_molmoweb1_is_pinned():
    agent = agent_class("molmoweb1").from_eval_args(max_past_steps=3, temperature=0.0, top_p=1.0)
    assert agent.predictor.endpoint == "http://localhost:8001"
    assert (agent.predictor.temperature, agent.predictor.top_p) == (0.7, 0.8)
    assert (agent.system_message, agent.max_past_steps) == ("molmo_web_think", 10)


def test_glm_is_pinned():
    agent = agent_class("glm53_flash").from_eval_args(endpoint="http://h:9", max_past_steps=3)
    assert str(agent.backend.client.base_url) == "http://h:9/v1/"
    assert (agent.model, agent.effort, agent.n_past_images, agent.max_past_steps) == ("glm-5.3-flash", "high", 3, 25)
    flags = vllm_server.build_command("glm53_flash", "x")
    assert flags[flags.index("--served-model-name") + 1] == agent.model
    assert flags[flags.index("--tensor-parallel-size") + 1] == "8"
    assert "glm45" in flags and "glm47" in flags and "--gdn-prefill-backend" not in flags


def test_openwebrl_defaults():
    from agent import openwebrl_vllm

    agent = openwebrl_vllm.OpenWebRLAgent(tokenizer=object())
    assert agent.predictor.url == "http://localhost:8006/generate"
    assert agent.predictor.sampling_params == openwebrl_vllm.OFFICIAL_SAMPLING


def test_openwebrl_retry_does_not_rerun_executed_calls(monkeypatch):
    """Episode._env_step retries a failed env.step with the same action object."""
    from types import SimpleNamespace

    from agent.actions import OpenWebRLToolCalls
    from utils.envs.openwebrl_executor import OpenWebRLExecutor

    ran = []
    monkeypatch.setattr(OpenWebRLExecutor, "execute_single_action",
                        lambda self, call: ran.append(call["name"]) or (True, f"ok {call['name']}"))
    env = SimpleNamespace(context=SimpleNamespace(pages=[]), page=object(), viewport_width=1280, viewport_height=1000)
    action = OpenWebRLToolCalls(calls=[{"name": "click", "args": {}}, {"name": "done", "args": {"response": "42"}}])
    action.tool_responses.append({"tool_name": "click", "tool_response": "ok click"})  # ran before a failure

    OpenWebRLExecutor(env).run(action)
    OpenWebRLExecutor(env).run(action)  # a second retry
    assert ran == ["done"]
    assert [r["tool_name"] for r in action.tool_responses] == ["click", "done"]
    assert action.terminated and action.msg == "[ANSWER] 42"


def test_eval_kwargs_drops_and_warns_about_pinned_settings(capsys):
    from benchmarks.evaluate import eval_kwargs

    args = dict(endpoint="http://h:1", max_past_steps=3, temperature=0.0, top_p=None)
    assert eval_kwargs(agent_class("molmoweb2"), warn=True, **args) == {"endpoint": "http://h:1", "temperature": 0.0}
    assert "ignoring: max_past_steps" in capsys.readouterr().out
    assert eval_kwargs(agent_class("fara15"), warn=True, **args) == {"endpoint": "http://h:1"}
    assert "ignoring: max_past_steps, temperature" in capsys.readouterr().out


@pytest.mark.parametrize("module,sha", [
    # The prompts of our Online-Mind2Web CUA runs (agent/claude_cua.py, agent/gemini_cua.py).
    ("claude_cua", "0751da466d2fbea2"),
    ("gemini_cua", "e07a265567d49aa8"),
])
def test_cua_prompts_are_pinned(module, sha):
    import hashlib
    import importlib

    prompt = importlib.import_module(f"agent.{module}").SYSTEM_MESSAGE
    assert hashlib.sha256(prompt.encode()).hexdigest()[:16] == sha


def test_cua_model_comes_from_model_checkpoint(monkeypatch):
    from benchmarks.evaluate import eval_kwargs

    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    monkeypatch.setenv("GOOGLE_API_KEY", "x")
    for agent_type, default in (("claude_cua", "claude-opus-5-5"), ("gemini_cua", "gemini-4-neon")):
        cls = agent_class(agent_type)
        assert cls.from_eval_args().model == default
        assert cls.from_eval_args(**eval_kwargs(cls, model_checkpoint="m", temperature=0.5)).model == "m"
        assert cls.from_eval_args().effort == "high"


def test_claude_cua_action_mapping():
    from agent.actions import BrowserNav, KeyboardPress, MouseClick, ScrollAt
    from agent.claude_cua import to_env_action

    assert to_env_action("double_click", {"coordinate": [10, 20]}) == MouseClick(x=10, y=20, button="left", click_type="double")
    assert to_env_action("key", {"text": "ctrl+Return"}) == KeyboardPress(key="Control+Enter")
    assert to_env_action("scroll", {"coordinate": [5, 6], "scroll_direction": "down", "scroll_amount": 2}) == \
        ScrollAt(x=5, y=6, delta_x=0, delta_y=200)
    assert to_env_action("tab_focus", {"index": 1}) == BrowserNav(nav_type="tab_focus", index=1)
    with pytest.raises(ValueError):
        to_env_action("left_click", {"coordinate": [1, 2], "text": "shift"})


def test_gemini_cua_action_mapping():
    from agent.actions import BrowserNav, Goto, KeyboardPress, KeyboardType, MouseButton, MouseClick
    from agent.gemini_cua import to_env_actions

    # 0-999 grid -> pixels, clamped inside the viewport.
    assert to_env_actions("click", {"x": 500, "y": 999}, 1280, 720) == [MouseClick(x=640.0, y=718.0, button="left", click_type="single")]
    assert to_env_actions("type", {"text": "hi", "press_enter": True}, 1280, 720) == [KeyboardType(text="hi"), KeyboardPress(key="Enter")]
    assert to_env_actions("hotkey", {"keys": ["ctrl", "a"]}, 1280, 720) == [KeyboardPress(key="Control+a")]
    assert to_env_actions("navigate", {"url": "example.com"}, 1280, 720) == [Goto(url="https://example.com")]
    assert to_env_actions("go_forward", {}, 1280, 720) == [BrowserNav(nav_type="go_forward", index=-1)]
    assert to_env_actions("mouse_down", {"x": 0, "y": 0}, 1280, 720) == [MouseButton(x=1.0, y=1.0, event="down")]

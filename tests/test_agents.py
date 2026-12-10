"""Agent registry, per-agent eval defaults, and the vLLM launcher presets. No server or browser."""

import pytest

from agent import vllm_server
from benchmarks.evaluate import AGENTS, agent_class

# Agents whose SDK is part of the base install.
LOCAL = ["fara15", "molmoweb2", "qwen35_computer_use", "qwen_vllm", "qwen_vllm_axtree"]


def test_every_vllm_agent_has_a_server_preset():
    assert set(LOCAL) <= set(vllm_server.PRESETS) <= set(AGENTS)


def test_unknown_agent_type():
    with pytest.raises(ValueError):
        agent_class("nope")


@pytest.mark.parametrize("agent_type,viewport,axtree", [
    ("fara15", (1440, 900), False),
    ("qwen35_computer_use", None, False),
    ("molmoweb2", None, False),
    ("qwen_vllm", None, False),
    ("qwen_vllm_axtree", None, True),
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


def test_qwen_vllm_axtree_uses_axtree():
    assert agent_class("qwen_vllm").from_eval_args().use_image
    assert not agent_class("qwen_vllm_axtree").from_eval_args().use_image


@pytest.mark.parametrize("agent_type,port,ckpt", [
    ("fara15", "8005", "microsoft/Fara1.5-9B"),
    ("molmoweb2", "8005", "allenai/molmoweb2_9B"),
    ("qwen_vllm", "8003", "Qwen/Qwen3.5-9B"),
])
def test_server_presets(monkeypatch, agent_type, port, ckpt):
    for var in ("CKPT", "PORT", "ENABLE_THINKING", "LIMIT_MM_IMAGES", "GDN_PREFILL_BACKEND"):
        monkeypatch.delenv(var, raising=False)
    cmd = vllm_server.build_command(agent_type, "api_server.py")
    flags = dict(zip(cmd[2::2], cmd[3::2]))
    assert flags["--model"] == ckpt and flags["--port"] == port
    assert "--chat-template" not in cmd and "--reasoning-parser" not in cmd
    tool_call = agent_type != "qwen_vllm"
    assert ('--limit-mm-per-prompt' in cmd) is tool_call
    assert flags["--max-model-len"] == ("65536" if tool_call else "32768")


def test_qwen_thinking_adds_reasoning_parser_only_for_qwen(monkeypatch):
    monkeypatch.setenv("ENABLE_THINKING", "1")
    assert "--reasoning-parser" in vllm_server.build_command("qwen_vllm", "x")
    assert "--reasoning-parser" not in vllm_server.build_command("fara15", "x")

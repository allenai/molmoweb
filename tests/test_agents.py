"""Agent registry, per-agent eval defaults, and the vLLM launcher presets. No server or browser."""

import pytest

from agent import vllm_server
from benchmarks.evaluate import AGENTS, agent_class

# Agents whose SDK is part of the base install.
LOCAL = ["fara15", "molmoweb2", "qwen35", "glm_5.3_flash_agent"]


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
    ("glm_5.3_flash_agent", (1280, 720), False),
    ("gemini_axtree", None, True),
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
    agent = agent_class("glm_5.3_flash_agent").from_eval_args(endpoint="http://h:9", max_past_steps=3)
    assert str(agent.backend.client.base_url) == "http://h:9/v1/"
    assert (agent.model, agent.effort, agent.n_past_images, agent.max_past_steps) == ("glm-5.3-flash", "high", 3, 25)
    flags = vllm_server.build_command("glm_5.3_flash_agent", "x")
    assert flags[flags.index("--served-model-name") + 1] == agent.model
    assert flags[flags.index("--tensor-parallel-size") + 1] == "8"
    assert "glm45" in flags and "glm47" in flags and "--gdn-prefill-backend" not in flags


def test_openwebrl_defaults():
    from agent import openwebrl_vllm

    agent = openwebrl_vllm.OpenWebRLAgent(tokenizer=object())
    assert agent.predictor.url == "http://localhost:8006/generate"
    assert agent.predictor.sampling_params == openwebrl_vllm.OFFICIAL_SAMPLING

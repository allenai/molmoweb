"""Tests for the RL glue. Run from the repo root inside the training image:

    PYTHONPATH=rl python -m pytest -q rl/tests

The rollout tests drive a whole episode through molmoweb's Episode loop with a fake browser,
a fake model and a fake judge; no GPU, browser or API key is needed.
"""
import asyncio
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

RL_ROOT = Path(__file__).resolve().parents[1]


def test_run_sh_parses():
    subprocess.run(["bash", "-n", str(RL_ROOT / "run.sh")], check=True)


def test_judge_prompt():
    from molmoweb_rl import judge

    shots = [np.zeros((720, 1280, 3), np.uint8)] * 10
    messages = judge.build_messages("Find X", [f"a{i}" for i in range(10)], shots)
    content = messages[1]["content"]
    text = "".join(p["text"] for p in content if p["type"] == "text")
    assert "User Task: Find X" in text and "10. a9" in text
    assert "(8 of 10 shown)" in text and "Screenshot 3 of 10" in text and "Screenshot 2 of 10" not in text
    assert sum(p["type"] == "image_url" for p in content) == 8
    assert "Screenshot notes" in messages[0]["content"]
    assert judge.parse_verdict("Thoughts: ...\nStatus: success") == 1.0
    assert judge.parse_verdict("Status: failure") == 0.0
    assert judge.parse_verdict("no verdict") == 0.0


# ---------------------------------------------------------------- rollout


def fake_env_class():
    from utils.envs.browser_env import BrowserEnv  # molmoweb; on sys.path once molmoweb_rl.rollout is imported

    class FakeEnv(BrowserEnv):
        """A BrowserEnv (Episode treats other envs differently) with no browser behind it."""

        def __init__(self, start_url="", goal="", **kwargs):
            self.goal, self.steps = goal, 0

        def _launch(self):
            pass

        def _get_info(self):
            return {}

        def _obs(self):
            return {"screenshot": np.full((720, 1280, 3), self.steps, np.uint8), "url": f"https://x.com/{self.steps}",
                    "goal": self.goal, "active_page_index": np.array([0]), "open_pages_titles": [],
                    "open_pages_urls": []}

        def reset(self):
            return self._obs(), {}

        def step(self, action):
            self.steps += 1
            return self._obs()

        def close(self):
            pass

    return FakeEnv


def _call(action, **kw):
    return '<tool_call>\n{"name": "computer_use", "arguments": %s}\n</tool_call>' % (
        __import__("json").dumps({"action": action, **kw}))


@pytest.fixture
def rollout(monkeypatch):
    pytest.importorskip("ray")
    from molmoweb_rl import rollout
    from slime.utils.types import Sample

    calls = {"prompts": [], "judge": None}
    script = []

    async def fake_generate(args, sample, sampling_params):
        calls["prompts"].append(sample.prompt)
        assert len(sample.multimodal_inputs["images"]) == 1
        sample.response = script.pop(0)
        sample.tokens = [1, 2, 3, 4]
        sample.response_length = 2
        sample.rollout_log_probs = [-0.1, -0.2]
        return sample

    async def fake_judge(task, actions, shots):
        calls["judge"] = (task, actions, len(shots))
        return 1.0, "Status: success"

    tokenizer = SimpleNamespace(apply_chat_template=lambda chat, **kw: repr(chat))
    monkeypatch.setattr(rollout, "sglang_generate", fake_generate)
    monkeypatch.setattr(rollout, "judge", fake_judge)
    monkeypatch.setattr(rollout, "BrowserUseEnv", fake_env_class())
    monkeypatch.setattr(rollout, "GenerateState", lambda args: SimpleNamespace(tokenizer=tokenizer))

    def run(responses):
        script[:] = responses
        parent = Sample(index=7, group_index=3, prompt=[{"role": "user", "content": "Find X"}],
                        metadata={"task_id": "t/1", "task": "Find X", "start_url": "https://x.com"})
        return asyncio.run(rollout.generate(SimpleNamespace(max_steps=10), parent, {"max_new_tokens": 8}))

    return SimpleNamespace(run=run, calls=calls, Sample=Sample)


def test_episode_to_turn_samples(rollout):
    turns = rollout.run(["I will click.\n" + _call("left_click", coordinate=[500, 500]),
                         "Done.\n" + _call("terminate", answer="X is 4")])
    assert len(turns) == 2
    assert [t.metadata["turn_index"] for t in turns] == [0, 1]
    assert [t.index for t in turns] == [(7 << 16), (7 << 16) | 1]
    assert all(t.group_index == 3 and t.metadata["trajectory_id"] == 7 for t in turns)
    assert all(t.reward == 1.0 and not t.remove_sample for t in turns)
    assert [t.metadata["is_last_turn"] for t in turns] == [False, True]
    assert all(t.metadata["num_turns_in_trajectory"] == 2 for t in turns)
    assert all(len(t.multimodal_train_inputs["lazy_image_data"]) == 1 for t in turns)
    # the model sees molmoweb's eval prompt: system "molmoweb", task first, then the step observations
    assert "'molmoweb'" in rollout.calls["prompts"][0] and "Find X" in rollout.calls["prompts"][0]
    assert "Current URL: https://x.com/1" in rollout.calls["prompts"][1]
    # the judge sees every step, including molmoweb's closing [EXIT] step, and one screenshot per step
    task, actions, n_shots = rollout.calls["judge"]
    assert task == "Find X" and len(actions) == 3 and "[ANSWER] X is 4" in actions[1] and "[EXIT]" in actions[2]
    assert n_shots == 3


def test_format_failure_scores_minus_one(rollout):
    turns = rollout.run(["no tool call"] * 3)
    assert len(turns) == 3 and all(t.reward == -1.0 for t in turns)
    assert turns[-1].metadata["terminate_reason"] == "format_error_failed"
    assert rollout.calls["judge"] is None


def test_browser_failure_is_dropped(rollout, monkeypatch):
    from molmoweb_rl import rollout as mod

    class BrokenEnv(fake_env_class()):
        def reset(self):
            raise RuntimeError("no browser")

    monkeypatch.setattr(mod, "BrowserUseEnv", BrokenEnv)
    turns = rollout.run([])
    assert len(turns) == 1 and turns[0].remove_sample and turns[0].status == rollout.Sample.Status.ABORTED


def test_molmoweb_wins_over_another_utils_package(tmp_path):
    """The training image has its own top-level `utils`; molmoweb's must still be the one imported."""
    pytest.importorskip("ray")
    (tmp_path / "utils").mkdir()
    (tmp_path / "utils" / "__init__.py").write_text("")
    code = "import utils, molmoweb_rl.rollout as r; print(r.BrowserUseEnv.__module__)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                         env={**os.environ, "PYTHONPATH": f"{tmp_path}:{RL_ROOT}:{os.environ.get('PYTHONPATH', '')}"})
    assert out.stdout.strip().endswith("utils.envs.browser_env")


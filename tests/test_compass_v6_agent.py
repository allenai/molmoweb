"""Offline unit tests for CompassV6NativeAgent and CompassV6VisionAgent."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np

from agent.actions import Click, MouseClick, Scroll, SendMsgToUser
from agent.compass_v6_agent import (
    CompassV6NativeAgent,
    CompassV6VisionAgent,
    _format_webbrain_axtree,
    _parse_fallback_tool_call,
)


def _fake_obs() -> dict:
    return {
        "goal": "Click the Submit button",
        "url": "https://example.com/form",
        "open_pages_urls": ["https://example.com/form"],
        "open_pages_titles": ["Example Form"],
        "active_page_index": [0],
        "screenshot": np.zeros((720, 1280, 3), dtype=np.uint8),
        "extra_element_properties": {
            "42": {"visibility": 1.0, "clickable": True, "bbox": [100, 200, 80, 32]},
            "43": {"visibility": 1.0, "clickable": True, "bbox": [100, 260, 40, 20]},
        },
        "axtree_object": {
            "nodes": [
                {
                    "nodeId": "1",
                    "role": {"value": "RootWebArea"},
                    "name": {"value": "Example Form"},
                    "childIds": ["2", "3"],
                },
                {
                    "nodeId": "2",
                    "role": {"value": "button"},
                    "name": {"value": "Submit"},
                    "molmoweb_id": "42",
                    "childIds": [],
                },
                {
                    "nodeId": "3",
                    "role": {"value": "link"},
                    "name": {"value": "Help"},
                    "molmoweb_id": "43",
                    "childIds": [],
                },
            ]
        },
    }


def _fake_completion(name: str | None, args: dict | None, content: str = "", tc_id: str = "tc_1"):
    tool_calls = []
    if name is not None:
        tool_calls.append(
            SimpleNamespace(
                id=tc_id,
                function=SimpleNamespace(name=name, arguments=json.dumps(args or {})),
            )
        )
    msg = SimpleNamespace(content=content, tool_calls=tool_calls, reasoning_content="")
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


class _SeqClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def create(self, messages, tools):
        self.calls.append((messages, tools))
        return self.responses.pop(0)


def test_parse_fallback_tool_call_variants():
    assert _parse_fallback_tool_call('<tool_call>{"name": "click_ax", "arguments": {"ax_id": "42"}}</tool_call>') == (
        "click_ax",
        {"ax_id": "42"},
    )
    assert _parse_fallback_tool_call("<function=goto><parameter=url>https://example.com</parameter></function>") == (
        "goto",
        {"url": "https://example.com"},
    )


def test_format_webbrain_axtree_handles_cycles():
    obs = {
        "extra_element_properties": {"7": {"visibility": 1.0, "clickable": True}},
        "axtree_object": {
            "nodes": [
                {"nodeId": "1", "role": {"value": "RootWebArea"}, "name": {"value": "Root"}, "childIds": ["2"]},
                {"nodeId": "2", "role": {"value": "button"}, "name": {"value": "LoopBtn"}, "molmoweb_id": "7", "childIds": ["1"]},
            ]
        },
    }
    formatted = _format_webbrain_axtree(obs, filter_mode="visible", page=1)
    assert '[ref_7]' in formatted.text
    assert "LoopBtn" in formatted.text


def test_native_agent_maps_click_ax():
    agent = CompassV6NativeAgent(endpoint="http://127.0.0.1:8093/v1")
    agent.predictor = _SeqClient([_fake_completion("click_ax", {"ref_id": "ref_42"})])

    _, step = agent.predict_action(_fake_obs())
    action = step["action_output"].action
    assert isinstance(action, Click)
    assert action.bid == "42"


def test_native_agent_rejects_step0_done_then_accepts_followup():
    agent = CompassV6NativeAgent(endpoint="http://127.0.0.1:8093/v1")
    agent.predictor = _SeqClient(
        [
            _fake_completion("done", {"summary": "Cannot help", "outcome": "partial"}, tc_id="tc_0"),
            _fake_completion("scroll", {"direction": "down", "amount": 400}, tc_id="tc_1"),
        ]
    )

    _, step = agent.predict_action(_fake_obs())
    action = step["action_output"].action
    assert isinstance(action, Scroll)
    assert action.delta_y > 0


def test_vision_agent_maps_pixel_coordinates_and_done_exit():
    agent = CompassV6VisionAgent(endpoint="http://127.0.0.1:8093/v1")
    agent.predictor = _SeqClient(
        [
            _fake_completion("click", {"x": 640, "y": 360}, tc_id="tc_1"),
            _fake_completion("done", {"summary": "Submitted the form", "outcome": "success"}, tc_id="tc_2"),
        ]
    )

    obs = _fake_obs()
    _, step1 = agent.predict_action(obs)
    act1 = step1["action_output"].action
    assert isinstance(act1, MouseClick)
    assert act1.x == 640.0
    assert act1.y == 360.0

    _, step2 = agent.predict_action(obs)
    act2 = step2["action_output"].action
    assert isinstance(act2, SendMsgToUser)
    assert "[ANSWER]" in act2.msg

    _, step3 = agent.predict_action(obs)
    act3 = step3["action_output"].action
    assert isinstance(act3, SendMsgToUser)
    assert act3.msg == "[EXIT]"

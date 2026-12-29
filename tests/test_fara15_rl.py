"""FaraRLAgent (agent/fara15_rl.py): a tool call it cannot run is handled like a reply with
no tool call. Nothing runs, the model is told why in the next turn, and the episode goes on.
No GPU, no browser, no microsoft/fara checkout needed."""

import json

import numpy as np
import pytest

from agent.actions import MouseClick, ReportInfeasible, SendMsgToUser
from agent.fara15_rl import USER_MESSAGE, FaraRLAgent, invalid_action_reason

TASK = "Find the cheapest red shoes."


def _reply(action, **kw):
    call = {"name": "computer_use", "arguments": {"action": action, **kw}}
    return f"Thinking.\n</think>\n\n<tool_call>\n{json.dumps(call)}\n</tool_call>"


def _play(replies):
    sent = []
    it = iter(replies)
    agent = FaraRLAgent()
    agent.predictor = type("P", (), {"predict": lambda self, m: (sent.append(m), next(it))[1]})()
    outs = []
    for step in range(len(replies)):
        shot = np.full((900, 1440, 3), step, dtype=np.uint8)
        _, out = agent.predict_action({"screenshot": shot, "url": "https://a.com/x?q=1", "goal": TASK,
                                       "active_page_index": [0]})
        outs.append(out)
    return sent, outs


@pytest.mark.parametrize("args, reason", [
    ({"action": "fly"}, "unknown action 'fly'"),
    ({"action": "left_click"}, "left_click needs 'coordinate' as [x, y], got None"),
    ({"action": "left_click", "coordinate": [1, "a"]}, "left_click needs 'coordinate' as [x, y], got [1, 'a']"),
    ({"action": "key", "keys": []}, "key needs a non-empty 'keys' list, got []"),
    ({"action": "visit_url"}, "visit_url needs a 'url'"),
    ({"action": "terminate"}, "terminate needs an 'answer'"),
    ({"action": "left_click", "coordinate": [500, 100]}, ""),
    ({"action": "terminate", "answer": ""}, ""),
])
def test_invalid_action_reason(args, reason):
    assert invalid_action_reason(args) == reason


def test_invalid_call_is_reported_and_episode_continues():
    sent, outs = _play([_reply("terminate"), _reply("left_click", coordinate=[500, 100])])
    # terminate without an answer must not end the episode
    assert isinstance(outs[0]["action_output"].action, ReportInfeasible)
    assert not isinstance(outs[1]["action_output"].action, SendMsgToUser)
    assert isinstance(outs[1]["action_output"].action, MouseClick)
    assert sent[1][-1]["content"][1]["text"] == (
        f"Current URL: https://a.com/x\nMy last tool call was invalid: terminate needs an 'answer'.\n{USER_MESSAGE}"
    )


def test_read_page_step_shows_question_and_answer_to_the_judge():
    """read_page is logged as its own action, in Fara15Agent's words, so the judges see what the
    page said; the browser does nothing for it."""
    answers = iter(["Prices listed.\n</think>\n\nThe cheapest is $0.99."])
    replies = iter([_reply("read_page_answer_question", question="Cheapest price?"),
                    _reply("left_click", coordinate=[1, 1])])
    agent = FaraRLAgent(page_markdown_fn=lambda: "# Shoes\n- $0.99")
    agent.predictor = type("P", (), {"predict": lambda self, m: next(replies),
                                     "extract": lambda self, m: next(answers)})()
    obs = {"screenshot": np.zeros((900, 1440, 3), dtype=np.uint8), "url": "https://a.com", "goal": TASK,
           "active_page_index": [0]}
    _, out = agent.predict_action(obs)
    assert out["action_str"] == (
        "I read the page to answer: Cheapest price?\nAnswer: Prices listed.\n</think>\n\nThe cheapest is $0.99.")


@pytest.mark.parametrize("action_text, full_url, expected", [
    ("", False, "Current URL: https://a.com/x\n"),
    ("pixel", False, "Current URL: https://a.com/x\nI clicked at coordinates (720.0, 90.0).\n"),
    ("display", False, "Current URL: https://a.com/x\nI clicked at coordinates (500, 100).\n"),
    ("pixel", True, "Current URL: https://a.com/x?q=1\nI clicked at coordinates (720.0, 90.0).\n"),
])
def test_eval_variants_show_guangys_action_text_and_url(action_text, full_url, expected):
    """Eval-only variants (FARA_ACTION_TEXT / FARA_FULL_URL in benchmarks/evaluate.py)."""
    sent = []
    it = iter([_reply("left_click", coordinate=[500, 100]), _reply("terminate", answer="done")])
    agent = FaraRLAgent(action_text=action_text, full_url=full_url)
    agent.predictor = type("P", (), {"predict": lambda self, m: (sent.append(m), next(it))[1]})()
    for step in range(2):
        shot = np.full((900, 1440, 3), step, dtype=np.uint8)
        agent.predict_action({"screenshot": shot, "url": "https://a.com/x?q=1", "goal": TASK,
                              "active_page_index": [0]})
    assert sent[1][-1]["content"][1]["text"] == expected + USER_MESSAGE

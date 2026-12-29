"""FaraRLAgent (agent/fara15_rl.py) against microsoft/fara's Fara15Agent.

Both agents play the same scripted episode (same screenshots, URLs, page text and model
replies) and every request each sends to the model is compared in OpenAI chat format,
screenshots included. The script covers every turn type: task, plain step, read-page,
failed visit_url, ask_user (auto reply), memorized fact, wait, key chords, screenshots
aging out, and terminate. Each agent's browser actions are compared too.

A reply with no tool call is left out: Fara15Agent raises on it and the run ends, while we keep
our RL harness's retry line (tested separately, against our agent only).

Needs a checkout of microsoft/fara at a675d6d and its dependencies:

    FARA_REPO=/path/to/fara python -m pytest -q tests/test_fara15_reference_parity.py
"""

import asyncio
import base64
import io
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

FARA_REPO = os.environ.get("FARA_REPO")
pytestmark = pytest.mark.skipif(not FARA_REPO, reason="set FARA_REPO to a microsoft/fara checkout")

TASK = "Find the cheapest red shoes on example.com and tell me the price."
MARKDOWN = "# Shoes\n\n" + "\n".join(f"- Shoe {i}: ${i}.99" for i in range(3000))  # > 20,000 chars
LONG_URL = "https://www.example.com/" + "a" * 120 + "?q=red+shoes&page=2"


def _call(action, **kw):
    return {"name": "computer_use", "arguments": {"action": action, **kw}}


def _reply(thought, action, **kw):
    # Fara's output: reasoning (its <think> was opened by the prompt), then the tool call.
    return f"{thought}\n</think>\n\n<tool_call>\n{json.dumps(_call(action, **kw))}\n</tool_call>"


# (model reply, URL the page shows after the action, goto fails?)
SCRIPT = [
    (_reply("Click the search box.", "left_click", coordinate=[500, 100]), "https://www.example.com/?ref=home", False),
    (_reply("Type the query.", "type", text="red shoes"), "https://www.example.com/?ref=home", False),
    (_reply("Submit.", "key", keys=["Enter"]), "https://www.example.com/s?k=red+shoes", False),
    (_reply("Go to a page that is down.", "visit_url", url="down.example.com"), "https://www.example.com/s?k=red+shoes", True),
    (_reply("Read prices.", "read_page_answer_question", question="What is the cheapest price?"), LONG_URL, False),
    (_reply("Remember it.", "pause_and_memorize_fact", fact="Shoe 0 costs $0.99"), LONG_URL, False),
    (_reply("Which size?", "ask_user_question", question="Which size do you want?"), LONG_URL, False),
    (_reply("Wait for the page.", "wait", time=2), LONG_URL, False),
    (_reply("Scroll down.", "scroll", pixels=-500), LONG_URL, False),
    (_reply("Go back.", "key", keys=["Alt", "ArrowLeft"]), "https://www.example.com/s?k=red+shoes", False),
    (_reply("Go forward.", "key", keys=["Alt", "ArrowRight"]), LONG_URL, False),
    (_reply("Drag the slider.", "left_click_drag", coordinate=[300, 600]), LONG_URL, False),
    (_reply("Done.", "terminate", answer="The cheapest red shoe costs $0.99."), LONG_URL, False),
]
EXTRACT_ANSWER = "Thinking about prices.\n</think>\n\nThe cheapest is $0.99."


def _screenshot(step: int) -> np.ndarray:
    rng = np.random.default_rng(step)
    return rng.integers(0, 255, (900, 1440, 3), dtype=np.uint8)


def _png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _normalize(messages: list[dict]) -> list:
    """OpenAI messages -> comparable form; an image becomes (size, sha of its pixels)."""
    import hashlib

    out = []
    for m in messages:
        content = m["content"]
        if isinstance(content, list):
            parts = []
            for p in content:
                if p["type"] == "image_url":
                    img = Image.open(io.BytesIO(base64.b64decode(p["image_url"]["url"].split(",", 1)[1]))).convert("RGB")
                    parts.append(("image", img.size, hashlib.sha256(img.tobytes()).hexdigest()[:12]))
                else:
                    parts.append(("text", p["text"]))
            content = parts
        out.append((m["role"], content))
    return out


# ------------------------------------------------------------- Microsoft's agent


def _failure(flag):
    """A script step's goto failure: False, True (a Playwright timeout) or an exception."""
    if flag is True:
        return TimeoutError("Page.goto: Timeout 60000ms exceeded.")
    return flag or None


def run_reference(script=SCRIPT, markdown=MARKDOWN, shot=None):
    shot = shot or _screenshot
    if os.path.join(FARA_REPO, "src") not in sys.path:
        sys.path.insert(0, os.path.join(FARA_REPO, "src"))
    from fara.agents.fara.fara15_agent import Fara15Agent, Fara15AgentConfig, Fara15AgentState
    from fara.clients.messages import ImageObj, UserMessage, message_to_openai_format
    from fara.environments.computer import PageContext

    requests, actions = [], []
    replies = iter([s[0] for s in script])

    class Client:
        async def create(self, messages, extra_create_args=None):
            requests.append([message_to_openai_format(m) for m in messages])
            text = EXTRACT_ANSWER if messages[0].content.startswith("You are given the markdown") else next(replies)
            return SimpleNamespace(content=SimpleNamespace(content=text))

    class Env:
        def __init__(self):
            self.step, self.shot, self.url = 0, 0, "https://www.example.com/"

        async def get_observation(self):
            return _png(shot(self.shot))

        async def get_page_context(self):
            return PageContext(url=self.url, page_info="")

        async def get_page_markdown(self):
            return markdown

        async def goto_url(self, url):
            actions.append(("goto", url))
            error = _failure(script[self.step - 1][2])
            if error is not None:
                raise error

        def __getattr__(self, name):  # every other browser action
            async def act(*args):
                actions.append((name, *args))
            return act

    agent = Fara15Agent(Fara15AgentConfig(auto_user_reply=True, captcha_timeout_limit=0))
    agent._state = Fara15AgentState(mlm_width=1440, mlm_height=900)
    agent._client = Client()
    env = Env()

    async def play():
        # Fara15Agent.run(), without its logging, captcha gate and checkpointing.
        scaled = await agent._get_scaled_screenshot(env)
        agent._state.chat_history.append(
            UserMessage(content=[ImageObj.from_pil(scaled), TASK], metadata={"is_original": True}))
        pending = ""
        for step in range(1, len(script) + 1):
            env.step, env.shot = step, step - 1  # the page as the previous action left it
            fc, _ = await agent._generate_model_call(env, step == 1, scaled if step == 1 else None,
                                                     user_response=pending)
            pending = ""
            name = fc[0].arguments.get("action")
            stop, _ = await agent._execute_action(env, fc)
            env.url = script[step - 1][1]
            if name == "ask_user_question":
                pending = "keep going so far as you don't make up information, you have my approval"
                continue
            if stop:
                break

    asyncio.run(play())
    return requests, actions


# ------------------------------------------------------------- ours


def run_ours(script=SCRIPT, markdown=MARKDOWN, shot=None):
    shot = shot or _screenshot
    from agent.actions import BrowserNav, Goto, KeyboardPress, KeyboardType, MouseClick, MouseDragAndDrop, Noop, Scroll
    from agent.fara15_rl import FaraRLAgent

    requests, actions = [], []
    replies = iter([s[0] for s in script])

    class Predictor:
        def predict(self, messages):
            requests.append(messages)
            return next(replies)

        def extract(self, messages):
            requests.append(messages)
            return EXTRACT_ANSWER

    agent = FaraRLAgent(page_markdown_fn=lambda: markdown)
    agent.predictor = Predictor()
    url, error = "https://www.example.com/", ""
    for step in range(0, len(script) + 1):
        obs = {"screenshot": shot(step), "url": url, "goal": TASK, "last_action_error": error,
               "active_page_index": [0]}
        _, out = agent.predict_action(obs)
        a = out["action_output"].action
        if isinstance(a, MouseClick):
            name = {"double": "double_click", "triple": "triple_click"}.get(a.click_type, f"{a.button}_click")
            actions.append((name, a.x, a.y))
        elif isinstance(a, Goto):
            actions.append(("goto", a.url))
        elif isinstance(a, KeyboardType):
            actions.append(("type", a.text))
        elif isinstance(a, KeyboardPress):
            actions.append(("key", a.key))
        elif isinstance(a, Scroll):
            actions.append(("scroll", -a.delta_y))
        elif isinstance(a, BrowserNav):
            actions.append((a.nav_type,))
        elif isinstance(a, MouseDragAndDrop):
            actions.append(("left_click_drag", a.to_x, a.to_y))
        elif isinstance(a, Noop):
            actions.append(("noop", a.wait_s))
        if out["action"].get("action") in ("terminate", "exit"):
            break
        failure = _failure(script[step][2])
        error = "" if failure is None else str(failure)
        url = script[step][1]
    return requests, actions


def test_requests_match_reference():
    ref, _ = run_reference()
    ours, _ = run_ours()
    assert len(ours) == len(ref)
    for i, (r, o) in enumerate(zip(ref, ours)):
        assert _normalize(o) == _normalize(r), f"request {i} differs"


def test_actions_match_reference():
    _, ref = run_reference()
    _, ours = run_ours()
    # Microsoft's env receives viewport pixels from 0-1000 model coordinates; ours rounds to the
    # nearest pixel of the 1440x900 screenshot.
    expected = {
        "left_click": [("left_click", 720.0, 90.0)],
        "type": [("type", "red shoes")],
        "goto": [("goto", "https://down.example.com")],
        "go_back": [("go_back",)],
        "go_forward": [("go_forward",)],
        "left_click_drag": [("left_click_drag", 432.0, 540.0)],
        "wait": [("noop", 2.0)],
        "scroll": [("scroll", -450)],
    }
    for name, want in expected.items():
        got = [a for a in ours if a[0] == name or (name == "wait" and a == ("noop", 2.0))]
        assert got == want, (name, got)
    # Microsoft: the same actions, in its env's terms.
    assert ("left_click", 720.0, 90.0) in ref and ("type", "red shoes") in ref
    assert ("goto", "https://down.example.com") in ref and ("wait", 2) in ref
    assert ("scroll", -450) in ref and ("left_click_drag", 432.0, 540.0) in ref
    # PlaywrightEnvironment.key() turns these chords into go_back() / forward() (_BROWSER_CHROME_DISPATCH).
    assert ("key", ["Alt", "ArrowLeft"]) in ref and ("key", ["Alt", "ArrowRight"]) in ref


def test_no_tool_call_gets_retry_line():
    """Our deliberate deviation: the reference raises; we tell the model and carry on."""
    from agent.fara15_rl import USER_MESSAGE, FaraRLAgent

    sent = []
    replies = iter(["I could not decide.", _reply("Click.", "left_click", coordinate=[1, 1])])
    agent = FaraRLAgent()
    agent.predictor = SimpleNamespace(predict=lambda m: (sent.append(m), next(replies))[1])
    for step in range(2):
        agent.predict_action({"screenshot": _screenshot(step), "url": "https://a.com/?x=1", "goal": TASK,
                              "last_action_error": "", "active_page_index": [0]})
    assert sent[1][-1]["content"][1]["text"] == (
        f"Current URL: https://a.com/\nMy last response did not contain a valid tool call.\n{USER_MESSAGE}")


# ------------------------------------------------------------- randomized episodes


class Error(Exception):
    """Stands in for playwright's Error, whose class name Fara15Agent reports."""


URLS = [
    "https://www.example.com/",
    "https://www.example.com/s?k=red+shoes&page=2",
    "https://shop.example.org/item/42#reviews",
    LONG_URL,
    "https://www.example.com/" + "b" * 98,  # just under the 100-char cut
    "about:blank",
]
KEYS = [["Enter"], ["Tab"], ["PageDown"], ["Control", "a"], ["ctrl", "c"], ["Alt", "ArrowLeft"],
        ["Alt", "ArrowRight"], ["Control", "f"], ["F5"], ["Control", "r"], ["esc"], ["space"]]
TEXTS = ["red shoes", "café ✓ 東京", 'say "hi"\nnext line', ""]
QUESTIONS = ["What is the cheapest price?", "List every shoe under $5.", "Is there a 'size 10' option?",
             "¿Cuál es el precio más bajo?", "Summarize the page.\nThen list prices."]
FAILURES = [True, Error("net::ERR_NAME_NOT_RESOLVED at https://down.example.com/"),
            TimeoutError("Timeout 60000ms exceeded.\n=== logs ===\nnavigating to ...")]


def _random_script(rng: np.random.Generator) -> list:
    """A random episode of valid tool calls ending in terminate. Every action Fara has, any order."""
    def xy():
        return [int(rng.integers(0, 1001)), int(rng.integers(0, 1001))]

    makers = {
        "left_click": lambda: {"coordinate": xy()},
        "right_click": lambda: {"coordinate": xy()},
        "double_click": lambda: {"coordinate": xy()},
        "triple_click": lambda: {"coordinate": xy()},
        "mouse_move": lambda: {"coordinate": xy()},
        "left_click_drag": lambda: {"coordinate": xy()},
        "key": lambda: {"keys": KEYS[rng.integers(len(KEYS))]},
        "type": lambda: {"text": TEXTS[rng.integers(len(TEXTS))]},
        "scroll": lambda: {"pixels": int(rng.choice([-700, -300, 250, 500]))},
        "hscroll": lambda: {"pixels": int(rng.choice([-400, 300]))},
        "visit_url": lambda: {"url": str(rng.choice(["down.example.com", "https://a.example.com/x?y=1",
                                                    "cheap red shoes"]))},
        "web_search": lambda: {"query": "red shoes near me"},
        "history_back": lambda: {},
        "read_page_answer_question": lambda: {"question": str(rng.choice(QUESTIONS))},
        "pause_and_memorize_fact": lambda: {"fact": f"fact {int(rng.integers(100))}"},
        "ask_user_question": lambda: {"question": "Which size?"},
        "wait": lambda: {"time": float(rng.choice([0.5, 1, 2]))} if rng.random() < 0.7 else {},
    }
    names = list(makers)
    script = []
    for i in range(int(rng.integers(1, 25))):
        name = names[rng.integers(len(names))]
        fail = FAILURES[rng.integers(len(FAILURES))] if name == "visit_url" and rng.random() < 0.5 else False
        script.append((_reply(f"Step {i}.", name, **makers[name]()), URLS[rng.integers(len(URLS))], fail))
    script.append((_reply("Done.", "terminate", answer="The answer."), URLS[rng.integers(len(URLS))], False))
    return script


def _fast_screenshot(step: int) -> np.ndarray:
    """Distinct per step but cheap to PNG-encode (random noise makes the test slow)."""
    img = np.full((900, 1440, 3), (step * 37) % 256, dtype=np.uint8)
    img[step % 800: step % 800 + 50, :200] = 255 - (step * 37) % 256
    return img


@pytest.mark.parametrize("seed", range(40))
def test_random_episodes_match_reference(seed):
    """Random sequences of every action: both agents must send identical requests."""
    rng = np.random.default_rng(seed)
    script = _random_script(rng)
    markdown = MARKDOWN if rng.random() < 0.5 else "# Short page\n\nPrice: $3.50"
    ref, _ = run_reference(script, markdown, _fast_screenshot)
    ours, _ = run_ours(script, markdown, _fast_screenshot)
    assert len(ours) == len(ref), [a[0][0] for a in script]
    for i, (r, o) in enumerate(zip(ref, ours)):
        assert _normalize(o) == _normalize(r), f"seed {seed}: request {i} differs"

"""MolmoWeb2 web agent served by vLLM (Qwen3.5 architecture).

The prompt is built exactly like MolmoWeb2's SFT data and RL rollouts (rl/ trains through this
agent):

  - system message "molmoweb"
  - user/assistant chat; the task goal is the first user turn
  - only the newest user turn carries a screenshot, written "<image>\\n" + text;
    every older user turn is plain text
  - goal pair + the last 30 steps
  - user turn text: "Current URL: <url, cut at 100 chars>\\n<observation>\\n" + USER_MESSAGE
  - assistant turn: thoughts, then one <tool_call> to `computer_use`, coordinates in 0-1000
  - generation prompt ends "<think>\n\n</think>\n\n" (enable_thinking=false)
  - responses capped at 4096 tokens
  - sampled at temperature 0.7, top_p 0.8

Serve with `python -m agent.vllm_server molmoweb2` (or `vllm serve allenai/molmoweb2_9B
--max-model-len 65536`).
"""

from __future__ import annotations

import json
import re
from typing import Any
from urllib.parse import quote_plus

import numpy as np
from tenacity import retry, stop_after_attempt, wait_exponential

from agent.actions import (
    ALL_ACTIONS,
    ActionOutput,
    BrowserNav,
    Goto,
    KeyboardPress,
    KeyboardType,
    MouseClick,
    Noop,
    ReportInfeasible,
    Scroll,
    SendMsgToUser,
)
from agent.utils import AgentBase, openai_base_url
from agent.vllm_base import _encode_image

SYSTEM_MESSAGE = "molmoweb"
MAX_PAST_STEPS = 30
MAX_TOKENS = 4096
DISPLAY_SIZE = 1000  # the model's coordinate space
USER_MESSAGE = "Here is the next screenshot. Think about what to do next."
MAX_URL_LENGTH = 100

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)


def _utf8_safe(text: str) -> str:
    return text.encode("utf-8", "replace").decode("utf-8")


def _trimmed_url(url: str) -> str:
    return url if len(url) <= MAX_URL_LENGTH else url[:MAX_URL_LENGTH] + "..."


def _normalize_url(url: str) -> str:
    if url.startswith(("https://", "http://", "file://", "about:")):
        return url
    if " " in url:
        return f"https://www.bing.com/search?q={quote_plus(url)}&FORM=QBLH"
    return "https://" + url


def parse_output(raw: str) -> tuple[str, dict]:
    """Split a response into (thoughts, computer_use arguments); {} if no tool call."""
    match = _TOOL_CALL_RE.search(raw)
    thoughts = raw[: match.start()] if match else raw
    thoughts = thoughts.replace("<think>", "").replace("</think>", "").strip()
    if match is None:
        return thoughts, {}
    try:
        call = json.loads(match.group(1))
    except json.JSONDecodeError:
        return thoughts, {}
    args = call.get("arguments") if isinstance(call, dict) else None
    return thoughts, args if isinstance(args, dict) else {}


def build_action(args: dict, img_w: int, img_h: int) -> tuple[ALL_ACTIONS, str]:
    """(action, observation text) for one computer_use call. Observation strings are
    the ones in the training rows."""
    action = args.get("action", "")

    if action in ("left_click", "right_click", "double_click", "triple_click"):
        c = args.get("coordinate")
        try:
            x, y = float(c[0]), float(c[1])
        except (TypeError, ValueError, IndexError, KeyError):
            return _invalid(f"{action} requires a 2-element 'coordinate', got {c!r}")
        x = float(max(0, min(round(x / DISPLAY_SIZE * img_w), img_w)))
        y = float(max(0, min(round(y / DISPLAY_SIZE * img_h), img_h)))
        button = "right" if action == "right_click" else "left"
        click_type = {"double_click": "double", "triple_click": "triple"}.get(action, "single")
        verb = {"left_click": "clicked", "right_click": "right-clicked",
                "double_click": "double-clicked", "triple_click": "triple-clicked"}[action]
        return (MouseClick(x=x, y=y, button=button, click_type=click_type),
                f"I {verb} at coordinates ({x}, {y}).")

    if action == "key":
        keys = args.get("keys")
        keys = [keys] if isinstance(keys, str) else keys
        if not isinstance(keys, (list, tuple)) or not keys:
            return _invalid(f"key requires a non-empty 'keys' list, got {keys!r}")
        chord = "+".join(str(k) for k in keys)
        return KeyboardPress(key=chord), f"I pressed the following keys: {chord}"

    if action == "type":
        text = str(args.get("text", ""))
        return KeyboardType(text=text), f"I typed '{text}'."

    if action == "scroll":
        try:
            pixels = float(args.get("pixels", 0))
        except (TypeError, ValueError):
            pixels = 0.0
        # pixels is positive-up in display space; Scroll is positive-down in screen pixels.
        delta_y = -int(pixels * img_h / DISPLAY_SIZE)
        return Scroll(delta_x=0, delta_y=delta_y), f"I scrolled {'up' if pixels > 0 else 'down'}."

    if action == "visit_url":
        url = str(args.get("url", ""))
        if not url:
            return _invalid("visit_url requires a 'url'")
        return Goto(url=_normalize_url(url)), f"I navigated to {url}."

    if action == "history_back":
        return BrowserNav(nav_type="go_back", index=-1), "I clicked the browser back button."

    if action == "wait":
        return Noop(noop_reason="loading"), "I waited for the page to change."

    if action == "terminate":
        answer = str(args.get("answer", ""))
        return SendMsgToUser(msg=f"[ANSWER] {answer}"), answer

    return _invalid(f"Unknown action: {action!r}")


def _invalid(reason: str) -> tuple[ALL_ACTIONS, str]:
    return ReportInfeasible(infeasibility_reason=reason), reason


class Molmoweb2VLLMPredictor:
    def __init__(self, endpoint: str, model_name: str | None = None,
                 temperature: float = 0.0, top_p: float = 1.0, max_tokens: int = MAX_TOKENS):
        from openai import OpenAI
        self.client = OpenAI(base_url=endpoint.rstrip("/"), api_key="dummy")
        self.model_name = model_name
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens

    @retry(stop=stop_after_attempt(5), wait=wait_exponential(multiplier=5.0, min=5.0, max=60.0),
           reraise=True)
    def predict(self, messages: list[dict]) -> str:
        if self.model_name is None:
            # Whatever name the server serves (e.g. "allenai/molmoweb2_9B" from `vllm serve allenai/molmoweb2_9B`),
            # looked up on the first request so constructing the agent needs no server.
            self.model_name = self.client.models.list().data[0].id
        response = self.client.chat.completions.create(
            model=self.model_name, messages=messages, temperature=self.temperature,
            top_p=self.top_p, max_tokens=self.max_tokens,
            # Trained with enable_thinking=false: the prompt ends in an empty think block.
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        return response.choices[0].message.content or ""


class Molmoweb2VLLMAgent(AgentBase):
    def __init__(self, endpoint: str = "http://localhost:8005/v1", model_name: str | None = None,
                 temperature: float = 0.7, top_p: float = 0.8):
        self.predictor = Molmoweb2VLLMPredictor(endpoint, model_name, temperature, top_p)
        self.reset()

    @classmethod
    def from_eval_args(cls, endpoint=None, temperature=0.7, top_p=0.8, **_):
        return cls(endpoint=openai_base_url(endpoint, "http://localhost:8005"),
                   temperature=temperature, top_p=top_p)

    def reset(self):
        # Turns as {"role", "text"}; the screenshot is kept only for the newest user turn.
        self.history: list[dict] = []
        self.screenshot_b64: str = ""
        self.pending_observation: str = ""
        self.pending_exit: bool = False
        self.step_index: int = 0
        self.last_model_inputs: dict[str, Any] | None = None

    def get_last_model_inputs(self) -> dict[str, Any] | None:
        return self.last_model_inputs

    def _build_request(self) -> list[dict]:
        # Goal pair + the last MAX_PAST_STEPS completed steps + the current turn.
        # history ends on the current user turn, so it has 2*step_index + 1 entries.
        history = self.history
        keep_from = len(history) + 1 - 2 * (MAX_PAST_STEPS + 1)
        if keep_from > 2:
            history = history[:2] + history[keep_from:]
        messages = [{"role": "system", "content": SYSTEM_MESSAGE}]
        messages += [{"role": m["role"], "content": m["text"]} for m in history[:-1]]
        messages.append({"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{self.screenshot_b64}"}},
            {"type": "text", "text": "\n" + history[-1]["text"]},
        ]})
        return messages

    def _user_text(self, obs: dict[str, Any]) -> str:
        if self.step_index == 0:
            return obs["goal"]
        url = obs.get("url") or ""
        prefix = f"Current URL: {_trimmed_url(url)}\n" if url else ""
        if self.pending_observation:
            return f"{prefix}{self.pending_observation}\n{USER_MESSAGE}"
        return f"{prefix}{USER_MESSAGE}"

    def _step_dict(self, thought: str, action_obj: ALL_ACTIONS, args: dict,
                   raw_output: str) -> dict[str, Any]:
        action_output = ActionOutput(thought=thought, action=action_obj)
        self.step_index += 1
        return {
            "action_output": action_output,
            "thought": thought,
            "action_str": action_output.to_str(),
            "action": args,
            "action_json_str": json.dumps({"thought": thought, "action": args}),
            "action_description": action_output.describe(),
            "raw_output": raw_output,
            "index": self.step_index,
        }

    def predict_action(self, obs: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        # terminate is reported as [ANSWER] then [EXIT], how the Episode loop detects completion.
        if self.pending_exit:
            self.pending_exit = False
            return "", self._step_dict("", SendMsgToUser(msg="[EXIT]"), {"action": "exit"}, "")

        image_np = obs.get("screenshot")
        if image_np is None:
            raise ValueError("Molmoweb2VLLMAgent requires a screenshot in the observation")
        img_h, img_w = image_np.shape[:2]

        user_text = _utf8_safe(self._user_text(obs))
        self.history.append({"role": "user", "text": user_text})
        # Sent at native resolution: the server's processor resizes it as in training.
        self.screenshot_b64 = _encode_image(image_np)

        request = self._build_request()
        raw_output = _utf8_safe(self.predictor.predict(request))
        self.history.append({"role": "assistant", "text": raw_output})

        thought, args = parse_output(raw_output)
        if args:
            action_obj, observation = build_action(args, img_w, img_h)
        else:
            action_obj = ReportInfeasible(infeasibility_reason=f"Unparseable output: {raw_output[:300]}")
            observation = "My last response did not contain a valid tool call."
        self.pending_observation = observation
        if args.get("action") == "terminate":
            self.pending_exit = True

        rendered = "\n".join(
            f"<|im_start|>{m['role']}\n"
            + (m["content"] if isinstance(m["content"], str) else "<image>" + m["content"][1]["text"])
            + "<|im_end|>"
            for m in request
        )
        self.last_model_inputs = {
            "system_message": SYSTEM_MESSAGE,
            "user_message": rendered,
            "current_turn_text": user_text,
            "n_history_turns": len(request) - 1,
            "url": obs.get("url", ""),
            "page_index": int(obs["active_page_index"][0]),
            "open_pages_titles": obs.get("open_pages_titles", []),
            "open_pages_urls": obs.get("open_pages_urls", []),
            "observation": observation,
        }
        return raw_output, self._step_dict(thought, action_obj, args, raw_output)

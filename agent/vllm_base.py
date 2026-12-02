"""Shared utilities and base classes for vLLM-backed web agents."""

from __future__ import annotations

import base64
import json
import os
import re
from io import BytesIO
from typing import Any

import numpy as np
from PIL import Image

from agent.actions import (
    ALL_ACTIONS,
    ActionOutput,
    BrowserNav,
    Click,
    Goto,
    KeyboardPress,
    KeyboardType,
    MouseClick,
    Noop,
    ReportInfeasible,
    Scroll,
    SendMsgToUser,
)
from agent.utils import AgentBase

ALLOWED_KEYS: dict[str, str] = {k.lower(): k for k in [
    "Enter", "Escape", "Backspace", "Tab",
    "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight",
    "ControlOrMeta+a", "ControlOrMeta+c", "ControlOrMeta+v", "F5",
]}

NOOP_REASONS = {"loading", "captcha", "unsupported_keypress", "retrying_after_api_error"}

ACTION_ALIASES = {
    "left_click": "click", "mouse_click": "click", "single_click": "click",
    "double_click": "dblclick",
    "keyboard_type": "type", "input_text": "type", "fill": "type", "type_text": "type",
    "keyboard_press": "keypress", "press_key": "keypress", "key_press": "keypress",
    "navigate": "goto", "go_to": "goto", "open_url": "goto",
    "send_message": "send_msg_to_user", "answer": "send_msg_to_user",
    "report": "report_infeasible",
    "wait": "noop", "wait_for_load": "noop",
    "go_back": "browser_nav", "new_tab": "browser_nav", "tab_focus": "browser_nav",
}

NAV_TYPES = ("go_back", "new_tab", "tab_focus")


def _resolve_browser_nav(action_json: dict) -> tuple[str, int]:
    """Derive (nav_type, index) for a browser_nav action.

    Handles both the nested form ({"name": "browser_nav", "nav_type": ..., "index": ...})
    and the flat form ({"name": "new_tab"} / {"name": "tab_focus", "index": N}), where the
    model's raw action name IS the nav_type.
    """
    raw_name = action_json.get("name", "")
    nav_type = action_json.get("nav_type") or (raw_name if raw_name in NAV_TYPES else "go_back")
    index = int(action_json.get("index", -1))
    return nav_type, index


# ---------------------------------------------------------------------------
# JSON extraction
# ---------------------------------------------------------------------------

def _try_json(text: str) -> dict | None:
    try:
        return json.loads(text)
    except Exception:
        return None


def _extract_json(text: str, preprocess=None) -> dict | None:
    raw = (preprocess(text) if preprocess else text).strip()
    parsed = _try_json(raw)
    if parsed:
        return parsed
    m = re.search(r"```(?:json)?\s*([\s\S]+?)\s*```", raw)
    if m:
        parsed = _try_json(m.group(1).strip())
        if parsed:
            return parsed
    depth, start = 0, None
    for i, ch in enumerate(raw):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start is not None:
                parsed = _try_json(raw[start: i + 1])
                if parsed:
                    return parsed
                start = None
    return None


def _parse_output(raw: str, preprocess=None) -> tuple[dict, str]:
    parsed = _extract_json(raw, preprocess=preprocess)
    if parsed is None:
        return (
            {"name": "report_infeasible",
             "infeasibility_reason": f"Unparseable output: {raw[:300]}"},
            "",
        )
    if "action" in parsed and isinstance(parsed["action"], dict):
        action = parsed["action"]
        if "name" not in action and "action_name" in action:
            action = dict(action)
            action["name"] = action.pop("action_name")
        return action, parsed.get("thought", "")
    if "name" in parsed or "action_name" in parsed:
        thought = parsed.pop("thought", "")
        if "action_name" in parsed and "name" not in parsed:
            parsed["name"] = parsed.pop("action_name")
        return parsed, thought
    return (
        {"name": "report_infeasible",
         "infeasibility_reason": f"No action key in: {parsed}"},
        parsed.get("thought", ""),
    )


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------

IMAGE_PLACEHOLDER = "<image>"


def _encode_image(image_np: np.ndarray) -> str:
    img = Image.fromarray(image_np.astype("uint8")).convert("RGB")
    buf = BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _image_part(image_np: np.ndarray) -> dict:
    b64 = _encode_image(image_np)
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}


def _build_content(user_message: str, images: list[np.ndarray]) -> list[dict]:
    """Build the OpenAI content list for a user turn carrying `images`.

    If the message contains <image> placeholders, images are spliced in at those exact
    positions -- required whenever the training prompt puts images anywhere other than
    the very start (screenshot history labels each image in place). Otherwise every image
    goes first, which is the single-screenshot layout the training rows use ("<image>\\n"
    prepended to the prompt).
    """
    if IMAGE_PLACEHOLDER not in user_message:
        return [_image_part(im) for im in images] + [{"type": "text", "text": user_message}]

    chunks = user_message.split(IMAGE_PLACEHOLDER)
    if len(chunks) - 1 != len(images):
        raise ValueError(
            f"{len(chunks) - 1} {IMAGE_PLACEHOLDER} placeholders but {len(images)} images"
        )
    parts: list[dict] = []
    for i, chunk in enumerate(chunks):
        if chunk:
            parts.append({"type": "text", "text": chunk})
        if i < len(images):
            parts.append(_image_part(images[i]))
    return parts


def _bbox_to_centre_px(
    coords: list, img_h: int, img_w: int, yxyx: bool = False
) -> tuple[int, int]:
    """Convert a bbox in 0-1000 space to pixel (x, y) centre.

    yxyx=False (default): coords are [x1, y1, x2, y2]
    yxyx=True (Gemma):    coords are [y1, x1, y2, x2]
    """
    if yxyx:
        y1, x1, y2, x2 = [float(v) for v in coords]
    else:
        x1, y1, x2, y2 = [float(v) for v in coords]
    cx = round((x1 + x2) / 2.0 / 1000.0 * img_w)
    cy = round((y1 + y2) / 2.0 / 1000.0 * img_h)
    cx = max(1, min(cx, img_w - 2))
    cy = max(1, min(cy, img_h - 2))
    return cx, cy


# ---------------------------------------------------------------------------
# Shared axtree action builder
# ---------------------------------------------------------------------------

def build_axtree_action(action_json: dict) -> ALL_ACTIONS:
    if "name" not in action_json and "action_name" in action_json:
        action_json = dict(action_json)
        action_json["name"] = action_json.pop("action_name")
    name = ACTION_ALIASES.get(action_json.get("name", ""), action_json.get("name", ""))
    bid = str(action_json.get("bid", ""))

    if name in ("click", "dblclick"):
        if not bid:
            return ReportInfeasible(infeasibility_reason=f"click requires bid, got: {action_json}")
        return Click(bid=bid, button=action_json.get("button", "left"),
                     click_type="double" if name == "dblclick" else "single")
    if name == "type":
        return KeyboardType(text=action_json.get("text", ""))
    if name == "keypress":
        canonical = ALLOWED_KEYS.get(action_json.get("key", "").lower())
        if canonical is None:
            return ReportInfeasible(infeasibility_reason=f"Unsupported key: {action_json.get('key')!r}")
        return KeyboardPress(key=canonical)
    if name == "scroll":
        return Scroll(delta_x=float(action_json.get("delta_x", 0)),
                      delta_y=float(action_json.get("delta_y", 0)))
    if name == "goto":
        return Goto(url=action_json.get("url", ""))
    if name == "browser_nav":
        nav_type, index = _resolve_browser_nav(action_json)
        return BrowserNav(nav_type=nav_type, index=index)
    if name == "noop":
        reason = action_json.get("noop_reason", action_json.get("reason", "loading"))
        return Noop(noop_reason=reason if reason in NOOP_REASONS else "loading")
    if name == "send_msg_to_user":
        return SendMsgToUser(msg=action_json.get("msg", ""))
    if name == "exit":
        return SendMsgToUser(msg="[EXIT]")
    if name == "report_infeasible":
        return ReportInfeasible(
            infeasibility_reason=action_json.get("infeasibility_reason",
                                                  action_json.get("reason", "Infeasible")))
    return ReportInfeasible(infeasibility_reason=f"Unknown action: {name!r}")


# ---------------------------------------------------------------------------
# Base predictor
# ---------------------------------------------------------------------------

class VLLMPredictorBase:
    """HTTP client for a vLLM OpenAI-compatible server. Client is created once at init."""

    def __init__(
        self,
        endpoint: str,
        model_name: str,
        model_checkpoint: str | None,
        temperature: float,
        top_p: float,
        max_tokens: int,
    ):
        from openai import OpenAI
        self.client = OpenAI(base_url=endpoint.rstrip("/"), api_key="dummy")
        self.model_name = model_name
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens

        checkpoint = model_checkpoint or os.environ.get("CKPT", "")
        if checkpoint:
            from transformers import AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True)
        else:
            self.tokenizer = None

    def _apply_chat_template(self, messages: list[dict]) -> str:
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    def _extra_chat_kwargs(self) -> dict:
        """Extra kwargs forwarded to chat.completions.create. Override per model."""
        return {}

    def predict(
        self,
        system_message: str,
        user_message: str,
        image_np: np.ndarray | list[np.ndarray] | None = None,
    ) -> str:
        # An empty system_message means "no system turn at all" (molmoweb format), which is
        # not the same as a system turn whose content is "" -- the latter still emits an
        # empty <|im_start|>system block and would not match training.
        messages = [{"role": "user", "content": user_message}]
        if system_message:
            messages.insert(0, {"role": "system", "content": system_message})

        images = image_np if isinstance(image_np, list) else [image_np]
        images = [im for im in images if im is not None]

        if images:
            messages[-1]["content"] = _build_content(user_message, images)
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=self.temperature,
                top_p=self.top_p,
                max_tokens=self.max_tokens,
                **self._extra_chat_kwargs(),
            )
            return response.choices[0].message.content or ""

        if self.tokenizer is not None:
            prompt = self._apply_chat_template(messages)
            response = self.client.completions.create(
                model=self.model_name,
                prompt=prompt,
                temperature=self.temperature,
                top_p=self.top_p,
                max_tokens=self.max_tokens,
            )
            return response.choices[0].text or ""

        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=self.temperature,
            top_p=self.top_p,
            max_tokens=self.max_tokens,
            **self._extra_chat_kwargs(),
        )
        return response.choices[0].message.content or ""


# ---------------------------------------------------------------------------
# Base agent
# ---------------------------------------------------------------------------

class VLLMAgentBase(AgentBase):
    """Base agent for vLLM-backed models. Subclasses supply image action builder and prompts."""

    def __init__(
        self,
        predictor: VLLMPredictorBase,
        use_image: bool,
        system_message: str,
        max_past_steps: int,
    ):
        self.predictor = predictor
        self.use_image = use_image
        self.system_message = system_message
        self.max_past_steps = max_past_steps
        self.past_actions: list[dict[str, Any]] = []
        self.last_model_inputs: dict[str, Any] | None = None

    def reset(self):
        self.past_actions = []
        self.last_model_inputs = None

    def _preprocess_output(self, raw: str) -> str:
        """Pre-process raw model output before JSON extraction. Override for model quirks."""
        return raw

    def _get_axtree_str(self, obs: dict[str, Any]) -> str:
        from utils.axtree import flatten_axtree_to_str
        return flatten_axtree_to_str(
            obs["axtree_object"],
            extra_properties=obs.get("extra_element_properties"),
            with_visible=False,
            filter_visible_only=True,
            filter_with_bid_only=True,
            with_clickable=True,
            skip_generic=True,
        )

    def _build_image_action(self, action_json: dict, img_h: int, img_w: int) -> ALL_ACTIONS:
        raise NotImplementedError

    def _build_user_message_image(self, obs: dict[str, Any]) -> str:
        raise NotImplementedError

    def _build_user_message_axtree(self, obs: dict[str, Any], axtree_str: str) -> str:
        raise NotImplementedError

    def _images_for_predict(self, obs: dict[str, Any], image_np) -> Any:
        """Images to send, in the order their <image> placeholders appear in the prompt.

        Default is the current screenshot alone. Override to prepend history.
        """
        return image_np

    def predict_action(self, obs: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        if self.use_image:
            image_np = obs.get("screenshot")
            # Action coordinates are always resolved against the CURRENT screenshot, never
            # a history frame, so img_h/img_w stay tied to image_np.
            img_h, img_w = (image_np.shape[:2] if image_np is not None else (0, 0))
            user_message = self._build_user_message_image(obs)
            raw_text = self.predictor.predict(
                self.system_message, user_message, self._images_for_predict(obs, image_np)
            )
            action_json, thought = _parse_output(raw_text, self._preprocess_output)
            action_obj = self._build_image_action(action_json, img_h, img_w)
            self.last_model_inputs = {
                "system_message": self.system_message,
                "user_message": user_message,
                "page_index": int(obs["active_page_index"][0]),
                "url": obs["url"],
                "open_pages_titles": obs["open_pages_titles"],
                "open_pages_urls": obs["open_pages_urls"],
            }
        else:
            axtree_str = self._get_axtree_str(obs)
            user_message = self._build_user_message_axtree(obs, axtree_str)
            raw_text = self.predictor.predict(self.system_message, user_message, None)
            action_json, thought = _parse_output(raw_text, self._preprocess_output)
            action_obj = build_axtree_action(action_json)
            self.last_model_inputs = {
                "system_message": self.system_message,
                "user_message": user_message,
                "axtree_str": axtree_str,
                "page_index": int(obs["active_page_index"][0]),
                "url": obs["url"],
                "open_pages_titles": obs["open_pages_titles"],
                "open_pages_urls": obs["open_pages_urls"],
            }

        action_output = ActionOutput(thought=thought, action=action_obj)
        step = {
            "action_output": action_output,
            "thought": thought,
            "action_str": action_output.to_str(),
            "action": action_json,
            "action_json_str": json.dumps({"thought": thought, "action": action_json}),
            "action_description": action_output.describe(
                axtree=obs.get("axtree_object"),
                extra_element_properties=obs.get("extra_element_properties"),
            ) if not self.use_image else action_output.describe(),
            "raw_output": raw_text,
            "index": len(self.past_actions) + 1,
        }
        self.past_actions.append(step)
        return raw_text, step

    def get_last_model_inputs(self) -> dict[str, Any] | None:
        return self.last_model_inputs

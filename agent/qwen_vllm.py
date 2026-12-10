"""Qwen vLLM web agent. use_image=True for vision (bbox [x1,y1,x2,y2]), False for axtree (bid).
Requires a running `python -m agent.vllm_server qwen_vllm`."""

import json
import re
from typing import Any

from jinja2 import Template

from agent.actions import (
    ALL_ACTIONS,
    KeyboardPress,
    MouseClick,
    Noop,
    Goto,
    BrowserNav,
    KeyboardType,
    ReportInfeasible,
    Scroll,
    SendMsgToUser,
)
from agent.vllm_base import (
    ACTION_ALIASES,
    ALLOWED_KEYS,
    NOOP_REASONS,
    VLLMAgentBase,
    VLLMPredictorBase,
    _bbox_to_centre_px,
    _parse_output,
    build_axtree_action,
)
from agent.actions import ActionOutput
from agent.utils import openai_base_url

# ---------------------------------------------------------------------------
# System messages
# ---------------------------------------------------------------------------

IMAGE_SYSTEM_MESSAGE = """You are an intelligent web browsing assistant. You are given a screenshot of the current web page. Your job is to predict the next browser action to accomplish the user's GOAL.

# Response format
Output ONLY valid JSON — no prose before or after. Schema:
{
  "thought": "<brief reasoning>",
  "action": {"name": "<action_name>", ...fields...}
}

# Available actions

## click — left-click at a point
{"name": "click", "x": <x>, "y": <y>, "button": "left", "click_type": "single"}
  x and y are in 0–100 space (percentage of image width/height).
## dblclick — double-click at a point
{"name": "dblclick", "x": <x>, "y": <y>, "button": "left", "click_type": "double"}
## type — keyboard input at currently focused element
{"name": "type", "text": "<text>"}
## keypress
{"name": "keypress", "key": "<key>"}
  Allowed keys: Enter, Escape, Backspace, Tab, ArrowUp, ArrowDown, ArrowLeft, ArrowRight, ControlOrMeta+a, ControlOrMeta+c, ControlOrMeta+v, F5
## scroll — scroll the page (% of image dimensions, positive = down/right)
{"name": "scroll", "delta_x": 0, "delta_y": 100.0}
## goto — navigate to a URL
{"name": "goto", "url": "<url>"}
## go_back
{"name": "browser_nav", "nav_type": "go_back", "index": -1}
## new_tab — open a new blank browser tab
{"name": "browser_nav", "nav_type": "new_tab", "index": -1}
## tab_focus — switch focus to a different open tab
{"name": "browser_nav", "nav_type": "tab_focus", "index": <tab index>}
## noop — wait for page to load
{"name": "noop", "noop_reason": "loading"}
## send answer to user
{"name": "send_msg_to_user", "msg": "<message>"}

# CRITICAL RULES

## Input fields — always 3 separate steps:
1. {"name": "click", "x": <x>, "y": <y>, "button": "left", "click_type": "single"}  ← click to focus input
2. {"name": "type", "text": "<your text>"}  ← type (only after focus)
3. {"name": "keypress", "key": "Enter"}     ← or click submit button

NEVER issue a type action without first clicking the input field in the previous step.

## First action
Unless you are already on the target website, your very first action must be `goto` to navigate directly to the relevant URL.

## Navigation
- Use goto only for URLs visible on the page, given in the task, or well-known homepages.
- Never construct or guess URLs with paths or query parameters.

## Scrolling
- Default scroll amount: one viewport down. {"name": "scroll", "delta_x": 0, "delta_y": 100.0}

## Popups and overlays
- If a popup, cookie banner, or advertisement iframe blocks the page, close or dismiss it before proceeding.

## Finishing
When you have the answer, send it ONCE then immediately exit:
1. {"name": "send_msg_to_user", "msg": "[ANSWER] <single concise answer>"}
2. {"name": "send_msg_to_user", "msg": "[EXIT]"}
Send [ANSWER] EXACTLY ONCE. The very next action after answering must be [EXIT]. Do not browse further.

## Thought
- Concise — state what the page shows, what was done, what to do next.
"""

IMAGE_USER_MSG_TEMPLATE = Template(
    """
# GOAL
{{ task_description }}

# PREVIOUS STEPS
{% for action in past_actions -%}
Step {{ action['index'] }}: {{ action['action_json_str'] }}
{% endfor %}
# CURRENTLY ACTIVE PAGE
Page {{ page_index }}: {{ page_title }} | {{ page_url }}

# NEXT STEP

"""
)

AXTREE_SYSTEM_MESSAGE = "molmoweb_think"

# ---------------------------------------------------------------------------
# molmoweb-format vision prompt (agent_type=qwen_vllm_mw)
#
# Byte-for-byte MOLMOWEB_THINK_TEMPLATE from
# MolmoWeb 1 (tag v1.0) train/olmo/models/molmo/data_formatter.py:152. molmoweb has no system role: with
# system_prompt="demo_or_style" it prepends "<style>: " to the first user message
# (data_formatter.py:2216-2223), and molmo_web_think is not in DEMO_STYLES so the
# prefix always fires. Keep this in sync with data/make_screenshot_mwtraj.py.
# ---------------------------------------------------------------------------

MOLMOWEB_STYLE_TAG = "molmo_web_think"
MOLMOWEB_GROUND_STYLE_TAG = "web_grounding"

# WEBOLMO_UBER_SIMPLE_TEMPLATE_MINI from data_formatter.py:93 -- the grounding / screenshot-QA
# prompt. Render it (never hand-format the source): Jinja drops one trailing newline, so the
# rendered result ends "# ACTION\n" while the source literal ends "# ACTION\n\n".
MOLMOWEB_UBER_SIMPLE_TEMPLATE_MINI = Template(
    "\n# GOAL\n{{ task_description }}\n\n# ACTION\n\n"
)

MOLMOWEB_THINK_TEMPLATE = Template(
    "\n# GOAL\n{{ task_description }}\n\n# PREVIOUS STEPS\n"
    "{% for action in past_actions: -%}\n"
    "## Step {{ action['index'] }}\n"
    "THOUGHT: {{ action['thought'] }}\n"
    "ACTION: {{ action['action'] }}\n"
    "{% endfor %}\n"
    "# CURRENTLY ACTIVE PAGE\nPage {{ page_index }}: {{ page_title }} | {{ page_url }}\n"
    "\n# NEXT STEP\n\n"
)

# Screenshot-history variant of MOLMOWEB_THINK_TEMPLATE, for checkpoints trained on
# data/steps_screenshot_mwtraj_hist.jsonl. Keep in sync with data/mwtemplates.py
# (THINK_HISTORY_SRC) -- that file is the source of truth and the training build renders
# from it. Images are labelled by the step they were observed at and appear inline,
# oldest first, current last, so textual order == the order images are sent in.
MOLMOWEB_THINK_HISTORY_TEMPLATE = Template(
    "\n# GOAL\n{{ task_description }}\n"
    "\n# PREVIOUS STEPS\n"
    "{% for action in past_actions: -%}\n"
    "## Step {{ action['index'] }}\n"
    "{% if action['screenshot'] is not none %}SCREENSHOT AT STEP {{ action['index'] }}: <image>\n{% endif %}"
    "THOUGHT: {{ action['thought'] }}\n"
    "ACTION: {{ action['action'] }}\n"
    "{% endfor %}\n"
    "# CURRENTLY ACTIVE PAGE\nPage {{ page_index }}: {{ page_title }} | {{ page_url }}\n"
    "\n# CURRENT SCREENSHOT, AT STEP {{ current_index }}\n<image>\n"
    "\n# NEXT STEP\n\n"
)

AXTREE_USER_MSG_TEMPLATE = Template(
    """# GOAL
{{ task_description }}

# PREVIOUS ACTIONS
{% for action in past_actions %}## Step {{ action['index'] }}
URL: {{ action['url'] }}
THOUGHT: {{ action['thought'] }}
ACTION: {{ action['action_str'] }}
ACTION DESCRIPTION: {{ action['action_description'] }}
{% endfor %}

# CURRENT OBSERVATION

## ALL PAGES / TABS OPEN IN THE BROWSER
{% for i in range(open_pages_titles | length) %}Page {{ i }}: {{ open_pages_titles[i] }} | {{ open_pages_urls[i] }}
{% endfor %}

## CURRENTLY ACTIVE PAGE
Page {{ page_index }}: {{ page_title }} | {{ page_url }}

## AXTREE OF THE CURRENTLY ACTIVE PAGE
{{ axtree_str }}

## ERRORS FROM THE LAST ACTION (IF ANY)
{{ last_action_error }}
"""
)

# ---------------------------------------------------------------------------
# Combined (image + axtree) system message and template
# ---------------------------------------------------------------------------

COMBINED_SYSTEM_MESSAGE = """You are an intelligent web browsing assistant. You will be given BOTH a screenshot of the current web page AND its accessibility tree representation with unique element ids (bid). Use the screenshot for visual context and the accessibility tree for precise element targeting via bid.

# Page representation
Each element in the accessibility tree is shown as:
[bid] element_type 'label text'

where [bid] is the unique id used to reference elements in actions.

# IMPORTANT CONSTRAINT ON THOUGHT
The `thought` field MUST be concise and high-level.
It MUST NOT reference implementation details such as:
- bids, element ids, or DOM structure
- HTML tags, fields, attributes, or page representation mechanics
- trees, axtrees, accessibility trees, or similar internal structures

# Response format
Output ONLY valid JSON — no prose before or after. Schema:
{"thought": "<brief reasoning>", "action": {"name": "<action_name>", ...fields...}}

# Available actions

## click — click an element by its bid
{"name": "click", "bid": "<bid>"}
## dblclick — double-click an element by its bid
{"name": "dblclick", "bid": "<bid>"}
## type — type text into the currently focused element
{"name": "type", "text": "<text>"}
## keypress
{"name": "keypress", "key": "<key>"}
  Allowed keys: Enter, Escape, Backspace, Tab, ArrowUp, ArrowDown, ArrowLeft, ArrowRight, ControlOrMeta+a, ControlOrMeta+c, ControlOrMeta+v, F5
## scroll — scroll the page (pixels, positive = down/right)
{"name": "scroll", "delta_x": 0, "delta_y": 720}
## goto — navigate to a URL
{"name": "goto", "url": "<url>"}
## go_back
{"name": "go_back"}
## new_tab — open a new blank browser tab
{"name": "new_tab"}
## tab_focus — switch focus to a different open tab
{"name": "tab_focus", "index": <tab index>}
## noop — wait
{"name": "noop", "noop_reason": "loading"}
## send answer to user
{"name": "send_msg_to_user", "msg": "<message>"}

# Navigation Guidelines

1. **First Action**: Unless you are already on the target website, your very first action must be `goto` to navigate directly to the relevant URL.
2. **Direct URL Navigation**: Only use URLs that are explicitly visible on the page, provided in the task, or are well-known standard URLs. NEVER fabricate, guess, or construct URLs with paths, parameters, or search terms.
3. **Text Input**: Always click on an input field before typing. Ensure the element is focused before sending keystrokes.
4. **Scrolling**: When content is not visible, scroll to reveal it. Default: 720px.
5. **Popups and overlays**: Close or dismiss popups, cookie banners, or advertisement iframes before proceeding.

# Termination Protocol
When you have the answer, send it ONCE then immediately exit:
1. {"name": "send_msg_to_user", "msg": "[ANSWER] <your single answer here>"}
2. {"name": "send_msg_to_user", "msg": "[EXIT]"}

Send `[ANSWER]` EXACTLY ONCE. `[EXIT]` must be the very next action after the answer.
"""


# ---------------------------------------------------------------------------
# Qwen-specific: strip <think> blocks from output
# ---------------------------------------------------------------------------

def _strip_thinking(text: str) -> str:
    return re.sub(r"<think>[\s\S]*?</think>", "", text, flags=re.DOTALL).strip()


# ---------------------------------------------------------------------------
# Qwen image action builder (bbox format: [x1, y1, x2, y2])
# ---------------------------------------------------------------------------

def _build_image_action(action_json: dict, img_h: int, img_w: int,
                        click_upper_bound: float = 100.0) -> ALL_ACTIONS:
    """click_upper_bound: the space x/y are predicted in. 100 for the original
    IMAGE_SYSTEM_MESSAGE models, 1000 for molmoweb-format models (Qwen native).
    Scroll deltas are viewport percentages in both cases, so they stay on 100."""
    name = ACTION_ALIASES.get(action_json.get("name", ""), action_json.get("name", ""))

    if name in ("click", "dblclick"):
        bbox = action_json.get("bbox")
        if bbox and len(bbox) == 4:
            cx, cy = _bbox_to_centre_px(bbox, img_h, img_w, yxyx=False)
        else:
            cx = round(float(action_json.get("x", 0)) / click_upper_bound * img_w)
            cy = round(float(action_json.get("y", 0)) / click_upper_bound * img_h)
        return MouseClick(x=cx, y=cy, button=action_json.get("button", "left"),
                          click_type="double" if name == "dblclick" else "single")
    if name == "type":
        return KeyboardType(text=action_json.get("text", ""))
    if name == "keypress":
        canonical = ALLOWED_KEYS.get(action_json.get("key", "").lower())
        if canonical is None:
            return ReportInfeasible(infeasibility_reason=f"Unsupported key: {action_json.get('key')!r}")
        return KeyboardPress(key=canonical)
    if name == "scroll":
        return Scroll(delta_x=float(action_json.get("delta_x", 0)) / 100.0 * img_w,
                      delta_y=float(action_json.get("delta_y", 0)) / 100.0 * img_h)
    if name == "goto":
        return Goto(url=action_json.get("url", ""))
    if name == "browser_nav":
        return BrowserNav(nav_type=action_json.get("nav_type", "go_back"),
                          index=int(action_json.get("index", -1)))
    if name == "noop":
        reason = action_json.get("noop_reason", action_json.get("reason", "loading"))
        return Noop(noop_reason=reason if reason in NOOP_REASONS else "loading")
    if name == "send_msg_to_user":
        return SendMsgToUser(msg=action_json.get("msg", ""))
    if name == "exit":
        return SendMsgToUser(msg="[EXIT]")
    if name == "report_infeasible":
        return ReportInfeasible(infeasibility_reason=action_json.get("infeasibility_reason", "Infeasible"))
    return ReportInfeasible(infeasibility_reason=f"Unknown action: {name!r}")


# ---------------------------------------------------------------------------
# Predictor
# ---------------------------------------------------------------------------

class QwenVLLMPredictor(VLLMPredictorBase):
    def __init__(self, endpoint, model_name, model_checkpoint, temperature, top_p,
                 max_tokens, enable_thinking=False):
        super().__init__(endpoint, model_name, model_checkpoint, temperature, top_p, max_tokens)
        self.enable_thinking = enable_thinking

    def _apply_chat_template(self, messages: list[dict]) -> str:
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=self.enable_thinking,
        )

    def _extra_chat_kwargs(self) -> dict:
        return {"extra_body": {"chat_template_kwargs": {"enable_thinking": self.enable_thinking}}}


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

class QwenVLLMAgent(VLLMAgentBase):
    def __init__(
        self,
        endpoint: str = "http://localhost:8003/v1",
        model_name: str = "model",
        model_checkpoint: str | None = None,
        use_image: bool = True,
        use_combined: bool = False,
        molmoweb_format: bool = False,
        temperature: float = 0.7,
        top_p: float = 0.8,
        max_tokens: int = 1024,
        enable_thinking: bool = False,
        system_message: str | None = None,
        max_past_steps: int = 10,
        n_past_screenshots: int = 0,
    ):
        self.use_combined = use_combined
        # molmoweb format: no system role, "molmo_web_think: " prefixed onto the user
        # message, click coords in 0-1000. See MOLMOWEB_THINK_TEMPLATE above.
        self.molmoweb_format = molmoweb_format
        self.click_upper_bound = 1000.0 if molmoweb_format else 100.0
        # >0 selects the screenshot-history prompt. Must equal the N_PAST_SCREENSHOTS the
        # checkpoint was built with (data/make_screenshot_mwtraj_hist.py), otherwise the
        # prompt no longer matches training.
        self.n_past_screenshots = n_past_screenshots
        if n_past_screenshots and not molmoweb_format:
            raise ValueError("n_past_screenshots requires molmoweb_format=True")
        self.past_screenshots: list[Any] = []
        if use_combined:
            effective_use_image = False  # base class routing; we override predict_action
            default_sys = COMBINED_SYSTEM_MESSAGE
        elif molmoweb_format:
            effective_use_image = use_image
            default_sys = ""  # no system block at all
        else:
            effective_use_image = use_image
            default_sys = IMAGE_SYSTEM_MESSAGE if use_image else AXTREE_SYSTEM_MESSAGE
        predictor = QwenVLLMPredictor(
            endpoint=endpoint,
            model_name=model_name,
            model_checkpoint=model_checkpoint,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            enable_thinking=enable_thinking,
        )
        super().__init__(
            predictor=predictor,
            use_image=effective_use_image,
            system_message=system_message or default_sys,
            max_past_steps=max_past_steps,
        )

    @classmethod
    def from_eval_args(cls, endpoint=None, model_checkpoint=None, max_past_steps=3,
                       temperature=0.7, top_p=0.8, **_):
        import os
        return cls(
            endpoint=openai_base_url(endpoint, "http://localhost:8003"),
            model_checkpoint=model_checkpoint or os.environ.get("CKPT"),
            use_image=not cls.NEEDS_AXTREE,
            temperature=temperature,
            top_p=top_p,
            max_past_steps=max_past_steps,
        )

    def _preprocess_output(self, raw: str) -> str:
        return _strip_thinking(raw)

    def _build_image_action(self, action_json: dict, img_h: int, img_w: int) -> ALL_ACTIONS:
        return _build_image_action(action_json, img_h, img_w,
                                   click_upper_bound=self.click_upper_bound)

    def reset(self):
        super().reset()
        self.past_screenshots = []

    def _history_window(self) -> list[dict[str, Any]]:
        """past_actions trimmed to the prompt window, with a screenshot on the last few.

        past_screenshots only ever holds the n most recent frames (a full episode of
        1280x720 arrays would be hundreds of MB per worker), so they attach to the tail of
        the window. Copies are returned so a step's marker never leaks into a later render.
        """
        window = self.past_actions[-self.max_past_steps:]
        shots = self.past_screenshots[-self.n_past_screenshots:]
        offset = max(0, len(window) - len(shots))
        return [
            {**action, "screenshot": shots[i - offset] if i >= offset else None}
            for i, action in enumerate(window)
        ]

    def _images_for_predict(self, obs: dict[str, Any], image_np) -> Any:
        if not self.n_past_screenshots:
            return image_np
        history = [a["screenshot"] for a in self._history_window() if a["screenshot"] is not None]
        return history + [image_np]

    def _build_user_message_image(self, obs: dict[str, Any]) -> str:
        page_index = int(obs["active_page_index"][0])
        if self.n_past_screenshots:
            rendered = MOLMOWEB_THINK_HISTORY_TEMPLATE.render(
                task_description=obs["goal"],
                past_actions=self._history_window(),
                page_index=page_index,
                page_title=obs["open_pages_titles"][page_index],
                page_url=obs["open_pages_urls"][page_index],
                current_index=len(self.past_actions) + 1,
            )
            return f"{MOLMOWEB_STYLE_TAG}: {rendered}"
        if self.molmoweb_format:
            rendered = MOLMOWEB_THINK_TEMPLATE.render(
                task_description=obs["goal"],
                past_actions=self.past_actions[-self.max_past_steps:],
                page_index=page_index,
                page_title=obs["open_pages_titles"][page_index],
                page_url=obs["open_pages_urls"][page_index],
            )
            return f"{MOLMOWEB_STYLE_TAG}: {rendered}"
        return IMAGE_USER_MSG_TEMPLATE.render(
            task_description=obs["goal"],
            past_actions=self.past_actions[-self.max_past_steps:],
            page_index=page_index,
            page_title=obs["open_pages_titles"][page_index],
            page_url=obs["open_pages_urls"][page_index],
        )

    def _build_user_message_axtree(self, obs: dict[str, Any], axtree_str: str) -> str:
        page_index = int(obs["active_page_index"][0])
        err = obs.get("last_action_error", "") or ""
        last_action_error = "The action was successful with no error." if not err or "TimeoutError" in err else err
        return AXTREE_USER_MSG_TEMPLATE.render(
            task_description=obs["goal"],
            past_actions=self.past_actions[-self.max_past_steps:],
            page_index=page_index,
            page_title=obs["open_pages_titles"][page_index],
            page_url=obs["open_pages_urls"][page_index],
            open_pages_titles=obs["open_pages_titles"],
            open_pages_urls=obs["open_pages_urls"],
            last_action_error=last_action_error,
            axtree_str=axtree_str,
        )

    def predict_action(self, obs: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        if not self.use_combined:
            result = super().predict_action(obs)
            if self.n_past_screenshots:
                # Appended after the call so this step's own screenshot is history for the
                # next step, not the current one. super() appends to past_actions on every
                # call, so the two lists stay index-aligned.
                self.past_screenshots.append(obs.get("screenshot"))
                del self.past_screenshots[: -self.n_past_screenshots]
            return result

        # Combined mode: send screenshot image + axtree text, use bid-based actions
        image_np = obs.get("screenshot")
        page_index = int(obs["active_page_index"][0])
        axtree_str = self._get_axtree_str(obs)
        user_message = self._build_user_message_axtree(obs, axtree_str)

        raw_text = self.predictor.predict(self.system_message, user_message, image_np)
        action_json, thought = _parse_output(raw_text, self._preprocess_output)
        action_obj = build_axtree_action(action_json)

        self.last_model_inputs = {
            "system_message": self.system_message,
            "user_message": user_message,
            "axtree_str": axtree_str,
            "page_index": page_index,
            "url": obs["open_pages_urls"][page_index],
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
            ),
            "raw_output": raw_text,
            "index": len(self.past_actions) + 1,
            "url": obs["open_pages_urls"][page_index],
        }
        self.past_actions.append(step)
        return raw_text, step


class QwenVLLMAxtreeAgent(QwenVLLMAgent):
    """agent_type=qwen_vllm_axtree: QwenVLLMAgent on the accessibility tree instead of the screenshot."""

    NEEDS_AXTREE = True

"""Fara-1.5 agent for RL (microsoft/Fara1.5-9B, SFT'd from Qwen3.5-9B).

A copy of agent/fara15_vllm.py (the eval agent) changed to prompt and act exactly as
microsoft/fara's Fara15Agent (src/fara/agents/fara/fara15_agent.py @ a675d6d), the harness
Fara-1.5 was SFT'd against. rl/molmoweb_rl/rollout.py plays it when ROLLOUT_AGENT=fara15.
`diff agent/fara15_vllm.py agent/fara15_rl.py` shows every change; in short:
  - user turns carry no action sentence ("I clicked at ..."); text appears only after
    read_page_answer_question, a failed visit_url, or a reply that had no tool call (that
    retry line is ours, not the reference's: Fara15Agent ends the run instead);
  - Current URL drops the query string and is cut at 100 chars with " ...";
  - an aged-out ask_user turn keeps only the reply text; a memorized-fact turn is dropped
    like any other;
  - read_page_answer_question answers from the page's markdown (page_markdown_fn), `wait`
    waits the requested time, Alt+ArrowRight goes forward.
tests/test_fara15_reference_parity.py runs this agent and Fara15Agent on the same episode
and compares every request.

Vision-only computer-use agent: it sees the page through screenshots only (no
axtree / DOM) and emits `<tool_call>` blocks calling a single `computer_use`
function. Requires a running `fara15_vllm_server.py`.

Unlike the other vLLM agents in this repo, Fara is *conversational*: the model
was trained on a multi-turn chat where each assistant turn is its raw
thoughts + tool call and each user turn is the next screenshot plus a short
text observation. Past steps are therefore kept as real chat turns rather than
re-serialised into a single user message, which is why this agent does not
build on `VLLMAgentBase`.

Coordinates are emitted in a fixed 1000x1000 display space (independent of the
screenshot size) and are rescaled to screenshot pixels here.

The reference harness is https://github.com/microsoft/fara
(`src/fara/agents/fara/`); the system prompt below is byte-identical to the one
that repo builds for `computer_use_mode="fara_next_browser"`,
`identity="fara_qwen35"`, `critical_points="fara-1.5"`, `display_size=1000`.

"""

from __future__ import annotations

import ast
import json
import math
import re
from typing import Any, Callable
from urllib.parse import quote_plus

import numpy as np
from PIL import Image
from tenacity import retry, stop_after_attempt, wait_exponential

from agent.actions import (
    ALL_ACTIONS,
    ActionOutput,
    AskUserQuestion,
    BrowserNav,
    FindInPage,
    Goto,
    KeyboardPress,
    KeyboardType,
    MemorizeFact,
    ReadPageAnswerQuestion,
    MouseClick,
    MouseDragAndDrop,
    MouseMove,
    Noop,
    ReportInfeasible,
    Scroll,
    SendMsgToUser,
)
from agent.utils import AgentBase
from agent.vllm_base import _encode_image

# ---------------------------------------------------------------------------
# Model constants (see module docstring for provenance)
# ---------------------------------------------------------------------------

# Coordinate space the model emits click/drag/scroll magnitudes in.
FARA15_DISPLAY_SIZE = 1000

# Resolution Fara is most commonly trained with; best grounding at this size.
FARA15_VIEWPORT_WIDTH = 1440
FARA15_VIEWPORT_HEIGHT = 900

# Screenshot preprocessing: patch_size(16) * merge_size(2), and the image
# processor's shortest/longest edge from the checkpoint's processor_config.json.
IMAGE_FACTOR = 32
MIN_PIXELS = 3136
MAX_PIXELS = 12845056

USER_MESSAGE = "Here is the next screenshot. Think about what to do next."
MAX_URL_LENGTH = 100

# read_page_answer_question (Fara15Agent / extract_from_page).
MAX_OBSERVATION_CHARS = 1000
READ_PAGE_MAX_CHARS = 20000
READ_PAGE_SYSTEM = (
    "You are given the markdown content of a web page. "
    "Answer the user's question based solely on this content. "
    "Be concise and extract only the relevant information."
)

# Injected as the next user turn after `ask_user_question` when running without
# a real user in the loop (benchmarks). Matches the reference harness's
# `auto_user_reply`.
AUTO_USER_REPLY = (
    "keep going so far as you don't make up information, you have my approval"
)

# sha256 of FARA15_SYSTEM_MESSAGE, as produced by the reference harness's
# get_computer_use_system_prompt(mode="fara_next_browser", identity="fara_qwen35",
# critical_points="fara-1.5", display_size=1000). Fara-1.5 was SFT'd against this exact
# string, so any edit below is a silent quality regression rather than a cosmetic diff:
#   74c9b10b72cc7aba1ff989cdf7bd039abddedc926d34216151426b1de1497751
FARA15_SYSTEM_MESSAGE = """You are Fara, a computer use agent (CUA) specialized for web browsers. You are developed by Microsoft AI Frontiers. You assist users with completing and automating tasks that require the use of a web browser.

The model was trained in the timeframe of January - April 2026. You can effectively perform tasks even beyond this range by accessing the web browser and using the latest information on the live web. But your knowledge cutoff is limited to early 2026, so you may not be aware of events or developments that occurred after that time, without explicitly browsing and searching for latest information on the web.

This edition of the model was trained using SFT on top of Qwen3.5-9B, using a synthetic data mixture generated and developed by Microsoft AI Frontiers.

A critical point is a situation where we must pause and request information or confirmation from the user before proceeding. There are three types:

Case 1: Missing User Information — The task requires personal information that the user has not provided (e.g., email, phone number, address, payment details). Never fabricate or assume personal information. Fill in only what the user has explicitly provided, then pause and ask for any missing required fields. (e.g., form requires phone number but user only gave name and email -> fill name and email, then ask for phone number.) If the user has provided all required information, proceed without stopping.

Case 2: Underspecified Task — The task description is ambiguous or missing details needed to make a decision at the current step. Pause and ask for clarification. (e.g., user asks to book a flight but doesn't specify destination -> ask for destination.) If the user's instructions contain all information needed for the current decision, proceed without stopping.

Case 3: Irreversible Action — We are about to perform an action that cannot be undone (e.g., submitting a form, completing a purchase, sending a message, deleting data). If the user explicitly authorized the action (e.g., "submit the form", "complete the purchase", "you have my permission to submit") -> proceed without stopping. If the user did NOT explicitly authorize the action -> stop and ask for confirmation. (e.g., "fill out a form" with no mention of submitting -> fill the form, then ask before submitting; "fill out and submit a form" -> fill and submit without stopping.)

Only stop at a critical point if (1) required information is missing, (2) the task is ambiguous, OR (3) an irreversible action lacks explicit user authorization. If the user has provided all necessary information AND explicitly authorized the action, proceed without interruption.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "computer_use", "description": "Use a mouse and keyboard to interact with a computer, and take screenshots.\\n* This is an interface to a desktop GUI. You do not have access to a terminal or applications menu. You must click on desktop icons to start applications.\\n* Some applications may take time to start or process actions, so you may need to wait and take successive screenshots to see the results of your actions. E.g. if you click on Firefox and a window doesn't open, try wait and taking another screenshot.\\n* The screen's resolution is 1000x1000.\\n* Whenever you intend to move the cursor to click on an element like an icon, you should consult a screenshot to determine the coordinates of the element before moving the cursor.\\n* If you tried clicking on a program or link but it failed to load, even after waiting, try adjusting your cursor position so that the tip of the cursor visually falls on the element that you want to click.\\n* Make sure to click any buttons, links, icons, etc with the cursor tip in the center of the element. Don't click boxes on their edges.", "parameters": {"properties": {"action": {"description": "The action to perform. The available actions are:\\n* `key`: Performs key down presses on the arguments passed in order, then performs key releases in reverse order. Includes \\"Enter\\", \\"Alt\\", \\"Shift\\", \\"Tab\\", \\"Control\\", \\"Backspace\\", \\"Delete\\", \\"Escape\\", \\"ArrowUp\\", \\"ArrowDown\\", \\"ArrowLeft\\", \\"ArrowRight\\", \\"PageDown\\", \\"PageUp\\", \\"Shift\\", etc.\\n* `type`: Type a string of text on the keyboard.\\n* `mouse_move`: Move the cursor to a specified (x, y) pixel coordinate on the screen.\\n* `left_click`: Click the left mouse button.\\n* `double_click`: Double-click the left mouse button.\\n* `right_click`: Click the right mouse button.\\n* `triple_click`: Triple-click the left mouse button (e.g. to select a line of text).\\n* `left_click_drag`: Click and drag the cursor to a specified (x, y) pixel coordinate on the screen.\\n* `scroll`: Performs a scroll of the mouse scroll wheel.\\n* `hscroll`: Performs a horizontal scroll (mapped to regular scroll).\\n* `visit_url`: Visit a specified URL.\\n* `history_back`: Go back to the previous page in the browser history.\\n* `web_search`: Perform a web search with a specified query.\\n* `read_page_answer_question`: Read the current page content and answer a question about it.\\n* `pause_and_memorize_fact`: Pause and memorize a fact for future reference.\\n* `ask_user_question`: Ask the user a clarifying question and wait for a response.\\n* `wait`: Wait specified seconds for the change to happen.\\n* `terminate`: Terminate the current task and provide the final answer.", "enum": ["key", "type", "mouse_move", "left_click", "left_click_drag", "right_click", "double_click", "triple_click", "scroll", "hscroll", "visit_url", "history_back", "web_search", "read_page_answer_question", "pause_and_memorize_fact", "ask_user_question", "wait", "terminate"], "type": "string"}, "keys": {"description": "Required only by `action=key`.", "type": "array"}, "text": {"description": "Required only by `action=type`.", "type": "string"}, "coordinate": {"description": "(x, y): The x (pixels from the left edge) and y (pixels from the top edge) coordinates to move the mouse to. Required by `action=left_click`, `action=double_click`, `action=right_click`, `action=triple_click`, `action=left_click_drag`, and `action=mouse_move`.", "type": "array"}, "pixels": {"description": "The amount of scrolling to perform. Positive values scroll up, negative values scroll down. Required only by `action=scroll` and `action=hscroll`.", "type": "number"}, "url": {"description": "The URL to visit. Required only by `action=visit_url`.", "type": "string"}, "query": {"description": "The query to search for. Required only by `action=web_search`.", "type": "string"}, "fact": {"description": "The fact to remember for the future. Required only by `action=pause_and_memorize_fact`.", "type": "string"}, "question": {"description": "The question to ask. Required by `action=read_page_answer_question` and `action=ask_user_question`.", "type": "string"}, "time": {"description": "The seconds to wait. Required only by `action=wait`.", "type": "number"}, "answer": {"description": "The final answer for the task. Required only by `action=terminate`.", "type": "string"}}, "required": ["action"], "type": "object"}}}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>"""

# The `computer_use` tool block on its own: FARA15_SYSTEM_MESSAGE from the function-signature
# preamble to the end, i.e. without the identity, training-provenance and critical-points
# sections. Sliced rather than retyped so it stays byte-identical to the block Fara-1.5 and our
# tool-call SFTs see. Used by agent/qwen35_computer_use.py.
COMPUTER_USE_TOOL_BLOCK = FARA15_SYSTEM_MESSAGE[
    FARA15_SYSTEM_MESSAGE.index("You are provided with function signatures"):
]

# CUA key names -> Playwright key names, from the reference harness's
# agents/key_mapping.py. Unmapped keys are passed through as-is.
CUA_KEY_TO_PLAYWRIGHT_KEY = {
    "/": "Divide",
    "\\": "Backslash",
    "alt": "Alt",
    "arrowdown": "ArrowDown",
    "arrowleft": "ArrowLeft",
    "arrowright": "ArrowRight",
    "arrowup": "ArrowUp",
    "down": "ArrowDown",
    "left": "ArrowLeft",
    "right": "ArrowRight",
    "up": "ArrowUp",
    "backspace": "Backspace",
    "capslock": "CapsLock",
    "cmd": "Meta",
    "ctrl": "Control",
    "delete": "Delete",
    "end": "End",
    "enter": "Enter",
    "esc": "Escape",
    "escape": "Escape",
    "home": "Home",
    "insert": "Insert",
    "option": "Alt",
    "pagedown": "PageDown",
    "pageup": "PageUp",
    "shift": "Shift",
    "space": " ",
    "super": "Meta",
    "tab": "Tab",
    "win": "Meta",
}

STOP_ACTIONS = ("terminate", "ask_user_question")


# ---------------------------------------------------------------------------
# Screenshot preprocessing
# ---------------------------------------------------------------------------

def smart_resize(
    height: int, width: int, factor: int = IMAGE_FACTOR,
    min_pixels: int = MIN_PIXELS, max_pixels: int = MAX_PIXELS,
) -> tuple[int, int]:
    """Qwen-VL smart resize: keep the aspect ratio, make both sides divisible by
    `factor`, and keep the pixel count within [min_pixels, max_pixels]."""
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = math.floor(height / beta / factor) * factor
        w_bar = math.floor(width / beta / factor) * factor
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def _resize_screenshot(image_np: np.ndarray) -> np.ndarray:
    h, w = image_np.shape[:2]
    new_h, new_w = smart_resize(h, w)
    if (new_h, new_w) == (h, w):
        return image_np
    img = Image.fromarray(image_np.astype("uint8")).convert("RGB")
    return np.array(img.resize((new_w, new_h)))


def _trimmed_url(url: str, max_length: int = MAX_URL_LENGTH) -> str:
    """Fara15Agent's get_trimmed_url: drop the query string, then cut with " ..."."""
    url = url.split("?", 1)[0]
    return url if len(url) <= max_length else url[:max_length] + " ..."


def _truncate_observation(text: str, max_chars: int = MAX_OBSERVATION_CHARS) -> str:
    """Fara15Agent's truncate_observation: keep the first and last halves."""
    if len(text) <= max_chars:
        return text
    half = max_chars // 2
    return text[:half] + f"\n... [truncated {len(text) - max_chars} chars] ...\n" + text[-half:]


def _visit_url_failure(url: str, error: str) -> str:
    """Fara15Agent's message for a visit_url that raised: f"... {type(e).__name__}: {e}".
    The env hands back only str(e); Playwright raises TimeoutError for timeouts and
    Error for everything else."""
    kind = "TimeoutError" if "Timeout" in error.split("\n", 1)[0] else "Error"
    return f"visit_url to {url} failed: {kind}: {error}"


def _utf8_safe(text: str) -> str:
    """Drop lone surrogates so the request can be serialised.

    Page titles and URLs come back from Playwright as raw JS strings, and the
    model can emit a half-formed surrogate pair of its own. Either puts an
    unencodable character into the chat history, and the openai client then dies
    on `utf-8 codec can't encode character` while serialising -- which kills the
    whole trajectory, not just the step. Seen once in 300 Online-Mind2Web tasks.
    """
    return text.encode("utf-8", "replace").decode("utf-8")


# ---------------------------------------------------------------------------
# Output parsing
# ---------------------------------------------------------------------------

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)


def _clean_thoughts(text: str) -> str:
    """The checkpoint's chat template opens a <think> block in the generation
    prompt, so reasoning comes back with only its closing tag. Keep the text,
    drop the markers -- the raw response is what goes back into the history, so
    this only affects what gets logged."""
    return text.replace("<think>", "").replace("</think>", "").strip()


def render_request(messages: list[dict]) -> str:
    """Flatten a chat request into readable text for the trajectory log.

    Images become a <image> marker: the base64 payload is megabytes and the screenshots
    are already saved alongside as screenshot_NNN.png.
    """
    out = []
    for m in messages:
        content = m["content"]
        if isinstance(content, list):
            parts = [
                "<image>" if c.get("type") == "image_url" else c.get("text", "")
                for c in content
            ]
            body = "\n".join(p for p in parts if p)
        else:
            body = content
        out.append(f"<|im_start|>{m['role']}\n{body}<|im_end|>")
    return "\n".join(out)


def parse_fara15_output(raw: str) -> tuple[str, dict]:
    """Split a raw response into (thoughts, computer_use arguments).

    Returns an empty dict of arguments when no parseable tool call is present.
    """
    match = _TOOL_CALL_RE.search(raw)
    if match is None:
        return _clean_thoughts(raw), {}

    thoughts = _clean_thoughts(raw[: match.start()])
    body = match.group(1)
    try:
        call = json.loads(body)
    except json.JSONDecodeError:
        try:
            call = ast.literal_eval(body)
        except Exception:
            return thoughts, {}
    if not isinstance(call, dict):
        return thoughts, {}
    args = call.get("arguments", {})
    return thoughts, args if isinstance(args, dict) else {}


# The 18 actions in Fara15Agent's schema; it raises on any other name.
FARA_ACTIONS = frozenset({
    "left_click", "right_click", "double_click", "triple_click", "mouse_move", "left_click_drag",
    "key", "type", "scroll", "hscroll", "visit_url", "web_search", "history_back",
    "read_page_answer_question", "pause_and_memorize_fact", "ask_user_question", "wait", "terminate",
})
COORDINATE_ACTIONS = frozenset({
    "left_click", "right_click", "double_click", "triple_click", "mouse_move", "left_click_drag",
})


def invalid_action_reason(args: dict) -> str:
    """Why a parsed tool call cannot be run ("" if it can). Fara15Agent's run ends on these
    (unknown action, missing coordinate, terminate without an answer); the RL agent treats
    them like a reply with no tool call: it tells the model and the turn counts as a format
    failure (rl/molmoweb_rl/rollout.py)."""
    action = args.get("action")
    if action not in FARA_ACTIONS:
        return f"unknown action {action!r}"
    if action in COORDINATE_ACTIONS:
        coordinate = args.get("coordinate")
        try:
            ok = isinstance(coordinate, (list, tuple)) and len(coordinate) == 2 and all(
                math.isfinite(float(c)) for c in coordinate)
        except (TypeError, ValueError):
            ok = False
        if not ok:
            return f"{action} needs 'coordinate' as [x, y], got {coordinate!r}"
    if action == "key" and not _map_keys(args.get("keys")):
        return f"key needs a non-empty 'keys' list, got {args.get('keys')!r}"
    if action == "visit_url" and not str(args.get("url", "")):
        return "visit_url needs a 'url'"
    if action == "terminate" and args.get("answer") is None:
        return "terminate needs an 'answer'"
    return ""


# ---------------------------------------------------------------------------
# Action mapping
# ---------------------------------------------------------------------------

def _normalize_url(url: str) -> str:
    """Mirror the reference harness's visit_url handling: bare queries become a
    web search, everything else gets an https:// prefix if it has no scheme."""
    if url.startswith(("https://", "http://", "file://", "about:")):
        return url
    if " " in url:
        return f"https://www.bing.com/search?q={quote_plus(url)}&FORM=QBLH"
    return "https://" + url


def _map_keys(keys: Any) -> list[str]:
    if isinstance(keys, str):
        keys = [keys]
    if not isinstance(keys, (list, tuple)):
        return []
    return [CUA_KEY_TO_PLAYWRIGHT_KEY.get(str(k).lower(), str(k)) for k in keys]


def _chord_set(mapped: list[str]) -> frozenset[str]:
    """Normalise a mapped chord for lookup: single letters are case-insensitive."""
    return frozenset(k if len(k) > 1 else k.lower() for k in mapped)


# Chords that address browser chrome rather than the page. Playwright delivers
# key events to the page only, so these do nothing if sent as keystrokes -- the
# reference harness intercepts the same set (its _BROWSER_CHROME_DISPATCH) and
# calls the equivalent browser action instead.
GO_BACK_CHORDS = (frozenset({"Alt", "ArrowLeft"}),)
REFRESH_CHORDS = (
    frozenset({"Control", "r"}),
    frozenset({"Control", "Shift", "r"}),
    frozenset({"F5"}),
)
# Headless Chrome has no find bar, so Control+F injects the reference harness's
# find overlay instead (utils/envs/find_overlay.js).
FIND_CHORD = frozenset({"Control", "f"})
# Browser forward (Fara15Agent maps it; the eval agent sends it as a key press).
GO_FORWARD_CHORDS = (frozenset({"Alt", "ArrowRight"}),)


class Fara15ActionMapper:
    """Maps `computer_use` arguments onto this repo's browser actions.

    Stateful: `left_click_drag` drags from wherever the cursor was last put,
    reload chords need the current URL, and memorized facts accumulate over a
    trajectory.
    """

    def __init__(self, img_w: int, img_h: int):
        self.img_w = img_w
        self.img_h = img_h
        self.cursor: tuple[float, float] = (0.0, 0.0)
        self.facts: list[str] = []
        self.current_url: str = ""

    def _to_px(self, coordinate: Any) -> tuple[float, float] | None:
        """Convert a coordinate from the model's 1000x1000 display space to
        screenshot pixels."""
        if not isinstance(coordinate, (list, tuple)) or len(coordinate) != 2:
            return None
        try:
            x, y = float(coordinate[0]), float(coordinate[1])
        except (TypeError, ValueError):
            return None
        px = round(x / FARA15_DISPLAY_SIZE * self.img_w)
        py = round(y / FARA15_DISPLAY_SIZE * self.img_h)
        px = max(0, min(px, self.img_w - 1))
        py = max(0, min(py, self.img_h - 1))
        return float(px), float(py)

    def build(self, args: dict) -> tuple[ALL_ACTIONS, str]:
        """Return (action, observation) for one `computer_use` call.

        The observation is the text fed back to the model as part of the next
        user turn, phrased first-person like the reference harness.
        """
        action = args.get("action", "")

        if action in ("left_click", "right_click", "double_click", "triple_click",
                      "mouse_move", "left_click_drag"):
            coords = self._to_px(args.get("coordinate"))
            if coords is None:
                return self._invalid(f"{action} requires a 2-element 'coordinate', got {args.get('coordinate')!r}")
            x, y = coords

            if action == "mouse_move":
                self.cursor = (x, y)
                return MouseMove(x=x, y=y), f"I moved the cursor to ({x}, {y})."
            if action == "left_click_drag":
                from_x, from_y = self.cursor
                self.cursor = (x, y)
                return (
                    MouseDragAndDrop(from_x=from_x, from_y=from_y, to_x=x, to_y=y),
                    f"I dragged to ({x}, {y}).",
                )

            self.cursor = (x, y)
            button = "right" if action == "right_click" else "left"
            click_type = {"double_click": "double", "triple_click": "triple"}.get(action, "single")
            verb = {"left_click": "clicked", "right_click": "right-clicked",
                    "double_click": "double-clicked", "triple_click": "triple-clicked"}[action]
            return (
                MouseClick(x=x, y=y, button=button, click_type=click_type),
                f"I {verb} at coordinates ({x}, {y}).",
            )

        if action == "key":
            mapped = _map_keys(args.get("keys"))
            if not mapped:
                return self._invalid(f"key requires a non-empty 'keys' list, got {args.get('keys')!r}")
            chord = "+".join(mapped)
            keyset = _chord_set(mapped)

            if keyset in GO_BACK_CHORDS:
                return BrowserNav(nav_type="go_back", index=-1), "I clicked the browser back button."
            if keyset in REFRESH_CHORDS:
                if not self.current_url:
                    return self._invalid("cannot reload: the current URL is unknown")
                return Goto(url=self.current_url), "I reloaded the page."
            if keyset == FIND_CHORD:
                return FindInPage(), f"I pressed the following keys: {chord}"

            return KeyboardPress(key=chord), f"I pressed the following keys: {chord}"

        if action == "type":
            text = str(args.get("text", args.get("text_value", "")))
            return KeyboardType(text=text), f"I typed '{text}'."

        if action in ("scroll", "hscroll"):
            try:
                pixels = float(args.get("pixels", 0))
            except (TypeError, ValueError):
                pixels = 0.0
            if action == "scroll":
                # The model's `pixels` is positive-up in display space; this
                # repo's Scroll is positive-down in screenshot pixels.
                delta_y = -int(pixels * self.img_h / FARA15_DISPLAY_SIZE)
                direction = "up" if pixels > 0 else "down"
                return Scroll(delta_x=0, delta_y=delta_y), f"I scrolled {direction}."
            delta_x = int(pixels * self.img_w / FARA15_DISPLAY_SIZE)
            return (
                Scroll(delta_x=delta_x, delta_y=0),
                f"I scrolled horizontally by {delta_x} pixels.",
            )

        if action == "visit_url":
            url = str(args.get("url", ""))
            if not url:
                return self._invalid("visit_url requires a 'url'")
            return Goto(url=_normalize_url(url)), f"I navigated to {url}."

        if action == "history_back":
            return BrowserNav(nav_type="go_back", index=-1), "I clicked the browser back button."

        if action == "web_search":
            query = str(args.get("query", ""))
            url = f"https://www.bing.com/search?q={quote_plus(query)}&FORM=QBLH"
            return Goto(url=url), f"I searched for '{query}'."

        if action == "pause_and_memorize_fact":
            fact = str(args.get("fact", ""))
            self.facts.append(fact)
            return MemorizeFact(fact=fact), f"I memorized the following fact: {fact}"

        if action == "ask_user_question":
            question = str(args.get("question", ""))
            return AskUserQuestion(question=question), f"I asked the user: {question}"

        if action == "wait":
            return Noop(noop_reason="loading"), "I waited for the page to change."

        if action == "read_page_answer_question":
            # Not supported: this repo's observations carry a screenshot only.
            question = str(args.get("question", ""))
            return (
                Noop(noop_reason="loading"),
                f"I could not read the page text to answer '{question}' -- reading the "
                f"page as text is unavailable here. Answer from the screenshot instead.",
            )

        if action == "terminate":
            answer = str(args.get("answer", ""))
            return SendMsgToUser(msg=f"[ANSWER] {answer}"), answer

        return self._invalid(f"Unknown action: {action!r}")

    @staticmethod
    def _invalid(reason: str) -> tuple[ALL_ACTIONS, str]:
        return ReportInfeasible(infeasibility_reason=reason), reason


# ---------------------------------------------------------------------------
# Predictor
# ---------------------------------------------------------------------------

class Fara15VLLMPredictor:
    """HTTP client for a vLLM OpenAI-compatible server serving Fara1.5.

    Decoding defaults match the reference harness, which sends `temperature: 0`
    and nothing else. `top_p=1.0` is vLLM's own default, so passing it changes
    nothing. `max_tokens` the reference leaves unset; 4096 is ~10x the longest
    response seen over 242 live steps (max 380 tokens, p95 127), so it never
    binds in practice while still bounding a degenerate repeat loop.

    `chat_template_kwargs` (None = send nothing, as before) goes to vLLM's chat
    template, e.g. {"enable_thinking": False} for a raw Qwen3.5 checkpoint.
    """

    def __init__(
        self,
        endpoint: str,
        model_name: str = "model",
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_tokens: int = 4096,
        chat_template_kwargs: dict | None = None,
    ):
        from openai import OpenAI
        self.client = OpenAI(base_url=endpoint.rstrip("/"), api_key="dummy")
        self.model_name = model_name
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.chat_template_kwargs = chat_template_kwargs

    @retry(
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=5.0, min=5.0, max=60.0),
        reraise=True,
    )
    def predict(self, messages: list[dict]) -> str:
        extra = {}
        if self.chat_template_kwargs:
            extra["extra_body"] = {"chat_template_kwargs": self.chat_template_kwargs}
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=self.temperature,
            top_p=self.top_p,
            max_tokens=self.max_tokens,
            **extra,
        )
        return response.choices[0].message.content or ""


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

class FaraRLAgent(AgentBase):
    """Fara-1.5 browser agent, prompting and acting as microsoft/fara's Fara15Agent."""

    # (raw response) -> (thoughts, computer_use arguments); a subclass may accept more formats.
    parse_output = staticmethod(parse_fara15_output)

    def __init__(
        self,
        endpoint: str = "http://localhost:8005/v1",
        model_name: str = "model",
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_tokens: int = 4096,
        max_n_images: int = 3,
        auto_user_reply: bool = True,
        system_message: str | None = None,
        preserve_aged_text: bool = False,
        max_past_steps: int = 0,
        image_text_newline: bool = False,
        chat_template_kwargs: dict | None = None,
        page_markdown_fn: Callable[[], str] | None = None,
        action_text: str = "",
        full_url: bool = False,
    ):
        # Variants of what the model sees, for evals against guangy's harness
        # (molmoweb_train_peters_copy/agent/fara15_vllm.py). Defaults keep Fara15Agent's behavior.
        #   action_text: "" = no sentence about the last action (Fara15Agent);
        #     "pixel" = guangy's "I clicked at coordinates (1133.0, 89.0)." in screenshot pixels;
        #     "display" = the same sentences with the model's own 0-1000 coordinates.
        #   full_url: Current URL keeps its query string, cut at 100 chars with "..." (guangy's).
        if action_text not in ("", "pixel", "display"):
            raise ValueError(f"action_text must be '', 'pixel' or 'display', got {action_text!r}")
        self.action_text = action_text
        self.full_url = full_url
        self.predictor = Fara15VLLMPredictor(
            endpoint=endpoint,
            model_name=model_name,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            chat_template_kwargs=chat_template_kwargs,
        )
        self.system_message = system_message or FARA15_SYSTEM_MESSAGE
        self.max_n_images = max_n_images
        self.auto_user_reply = auto_user_reply
        # Stock Fara-1.5 drops a user turn once its screenshot ages out, which makes the
        # request contain consecutive assistant turns. A sharegpt training file cannot
        # express that (LlamaFactory requires strict user/assistant alternation), so the
        # Fara-schema build keeps every aged-out turn as text and a checkpoint trained on
        # it must be served the same way. See data/make_screenshot_fara_mwtraj.py.
        self.preserve_aged_text = preserve_aged_text
        # 0 == unbounded, which is what stock Fara-1.5 does: its chat history is
        # append-only and only screenshots are ever dropped. Set this to match the
        # MAX_PAST_STEPS a checkpoint was BUILT with, otherwise long episodes are
        # prompted with a history depth the model never saw in training
        # (data/make_screenshot_fara_mwtraj.py caps its window at 10).
        self.max_past_steps = max_past_steps
        # The Fara-schema training rows write the user turn as "<image>\n" + text, so the
        # rendered prompt has a newline between the vision tokens and the text. An OpenAI
        # content list renders the parts with NO separator, which drops it. Stock Fara-1.5
        # matches the reference harness (no newline); our build needs it.
        self.image_text_newline = image_text_newline
        # () -> markdown of the current page; read on the episode thread at action time.
        self.page_markdown_fn = page_markdown_fn
        self.reset()

    def reset(self):
        self.chat_history: list[dict] = []
        self.mapper = Fara15ActionMapper(img_w=0, img_h=0)
        self.pending_observation: str = ""
        self.pending_user_response: str = ""
        self.pending_exit: bool = False
        self.pending_visit_url: str = ""  # URL of the last visit_url, to report a failure
        self.step_index: int = 0
        self.last_model_inputs: dict[str, Any] | None = None

    def get_last_model_inputs(self) -> dict[str, Any] | None:
        return self.last_model_inputs

    # -- chat history -------------------------------------------------------

    def _build_request(self) -> list[dict]:
        """System prompt + chat history with only the newest `max_n_images`
        screenshots.

        A user turn whose screenshot has aged out is dropped entirely, unless it
        is one that has to outlive its screenshot. This is deliberately what the
        reference harness's `maybe_remove_old_screenshots` does -- it means the
        request can contain consecutive assistant turns. Keeping every aged-out
        observation as text would preserve more context but would no longer
        match the prompt structure the model was trained and benchmarked
        against.
        """
        messages = [{"role": "system", "content": self.system_message}]

        # Step window, applied BEFORE the image budget so the newest kept screenshots are
        # chosen from the same turns the training row would have carried. Mirrors
        # _materialise() in data/make_screenshot_fara_mwtraj.py exactly: keep the last
        # max_past_steps completed steps plus the current one, and always keep the step-1
        # pair for the goal. chat_history here ends on a user turn (the assistant reply
        # does not exist yet), so +1 accounts for the target turn the training row had.
        history = self.chat_history
        if self.max_past_steps > 0:
            keep_from = max(0, (len(history) + 1) - 2 * (self.max_past_steps + 1))
            if keep_from > 0:
                history = history[0:2] + history[keep_from:]

        kept: list[dict] = []
        n_images = 0
        for msg in reversed(history):
            content = msg["content"]
            has_image = isinstance(content, list) and any(
                c["type"] == "image_url" for c in content
            )
            if not has_image:
                kept.append({"role": msg["role"], "content": content})
                continue
            if self.max_n_images <= 0 or n_images < self.max_n_images:
                kept.append({"role": msg["role"], "content": content})
            elif self.preserve_aged_text or msg.get("preserve_text"):
                aged_text = msg.get("aged_text")
                kept.append({
                    "role": msg["role"],
                    "content": (
                        [{"type": "text", "text": aged_text}] if aged_text is not None
                        else [c for c in content if c["type"] != "image_url"]
                    ),
                })
            n_images += 1
        messages.extend(reversed(kept))
        return messages

    def _user_turn(self, image_np: np.ndarray, text: str, preserve_text: bool,
                   aged_text: str | None = None) -> dict:
        text = _utf8_safe(text)
        b64 = _encode_image(_resize_screenshot(image_np))
        return {
            "role": "user",
            "preserve_text": preserve_text,
            # Text kept once the screenshot ages out, if not the turn's own text.
            "aged_text": None if aged_text is None else _utf8_safe(aged_text),
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                {"type": "text", "text": ("\n" + text) if self.image_text_newline else text},
            ],
        }

    def _next_user_text(self, obs: dict[str, Any]) -> str:
        """Text half of the next user turn: task instruction on step 1, then the
        current URL plus the previous action's observation."""
        if self.step_index == 0:
            return obs["goal"]

        url = obs.get("url") or ""
        if self.full_url:
            shown = url if len(url) <= MAX_URL_LENGTH else url[:MAX_URL_LENGTH] + "..."
        else:
            shown = _trimmed_url(url)
        prefix = f"Current URL: {shown}\n" if url else ""
        if self.pending_user_response:
            return f"{prefix}{self.pending_user_response}"
        # An env that refused to run the last action (SafeArenaEnv blocks off-site
        # navigation) says why; that replaces the mapper's "I navigated to ..." line.
        # No other env sets this key, so their prompts are unchanged.
        if obs.get("env_message"):
            return f"{prefix}{obs['env_message']}\n{USER_MESSAGE}"
        if self.pending_observation:
            return f"{prefix}{self.pending_observation}\n{USER_MESSAGE}"
        return f"{prefix}{USER_MESSAGE}"

    # -- stepping -----------------------------------------------------------

    def _step_dict(
        self, thought: str, action_obj: ALL_ACTIONS, args: dict, raw_output: str
    ) -> dict[str, Any]:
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

    def _build_reference_action(self, args: dict) -> tuple[ALL_ACTIONS, str]:
        """Fara15Agent's handling where it differs from the default mapper."""
        action = args.get("action", "")
        if action == "read_page_answer_question":
            question = str(args.get("question", ""))
            answer = self._read_page_answer(question)
            text = f"I read the page to answer: {question}\nAnswer: {answer}"
            # The model sees `text` cut to 1,000 chars; the action logs it whole, as Fara15Agent does.
            return ReadPageAnswerQuestion(question=question, answer=answer), _truncate_observation(text)
        if action == "wait":
            duration = args.get("time", args.get("duration", 3.0))
            try:
                wait_s = max(0.0, float(duration))
            except (TypeError, ValueError):
                wait_s = 3.0
            return Noop(noop_reason="loading", wait_s=wait_s), f"I waited {duration}s."
        if action == "key" and _chord_set(_map_keys(args.get("keys"))) in GO_FORWARD_CHORDS:
            return BrowserNav(nav_type="go_forward", index=-1), "I pressed the following keys: Alt+ArrowRight"
        return self.mapper.build(args)

    def _read_page_answer(self, question: str) -> str:
        """Fara15Agent's extract_from_page: the page as markdown (cut at 20,000 chars) and
        the question go to the same model in a text-only chat; its reply is the answer."""
        if self.page_markdown_fn is None:
            return "Error: Extraction failed."
        try:
            markdown = self.page_markdown_fn()
        except Exception as e:  # noqa: BLE001 - a page that cannot be read gives an empty page
            markdown = f"Error extracting page content: {e}"
        if len(markdown) > READ_PAGE_MAX_CHARS:
            markdown = markdown[:READ_PAGE_MAX_CHARS] + "\n... [truncated]"
        messages = [
            {"role": "system", "content": READ_PAGE_SYSTEM},
            {"role": "user", "content": f"Page content:\n{markdown}\n\nQuestion: {question}"},
        ]
        # A predictor may keep this call out of training data (rl/molmoweb_rl/rollout.py).
        extract = getattr(self.predictor, "extract", self.predictor.predict)
        return _utf8_safe(extract(messages)) or "Error: Extraction failed."

    def predict_action(self, obs: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        # `terminate` is reported as two steps -- an [ANSWER] then an [EXIT] --
        # because that is how this repo's Episode loop detects completion.
        if self.pending_exit:
            self.pending_exit = False
            action_obj = SendMsgToUser(msg="[EXIT]")
            return "", self._step_dict("", action_obj, {"action": "exit"}, "")

        image_np = obs.get("screenshot")
        if image_np is None:
            raise ValueError("FaraRLAgent requires a screenshot in the observation")
        img_h, img_w = image_np.shape[:2]

        if self.pending_visit_url and obs.get("last_action_error"):
            # Fara15Agent catches the failed navigation and tells the model why.
            self.pending_observation = _visit_url_failure(
                self.pending_visit_url, obs["last_action_error"])
        self.pending_visit_url = ""

        user_text = self._next_user_text(obs)
        # Only the task instruction and user replies outlive their screenshot
        # (Fara15Agent's is_original / is_user_response), and a reply keeps only its
        # own text.
        preserve_text = self.step_index == 0 or bool(self.pending_user_response)
        aged_text = self.pending_user_response or None
        self.chat_history.append(self._user_turn(image_np, user_text, preserve_text, aged_text))
        self.pending_observation = ""
        self.pending_user_response = ""

        request = self._build_request()
        raw_output = _utf8_safe(self.predictor.predict(request))
        self.chat_history.append({"role": "assistant", "content": raw_output})

        thought, args = self.parse_output(raw_output)
        invalid = invalid_action_reason(args) if args else ""
        if not args:
            action_obj: ALL_ACTIONS = ReportInfeasible(
                infeasibility_reason=f"Unparseable output: {raw_output[:300]}"
            )
            observation = "My last response did not contain a valid tool call."
        elif invalid:
            # Treated like a reply with no tool call: nothing runs, the model is told why.
            action_obj = ReportInfeasible(infeasibility_reason=f"Invalid tool call: {invalid}")
            observation = f"My last tool call was invalid: {invalid}."
        else:
            self.mapper.img_w, self.mapper.img_h = img_w, img_h
            self.mapper.current_url = obs.get("url") or ""
            action_obj, observation = self._build_reference_action(args)

        action_name = "" if invalid else args.get("action", "")
        if args and not invalid:
            # Fara15Agent shows the model only text observations (read_page_answer_question);
            # every other action's description goes to the log, not the next user turn.
            # action_text (eval variants) shows every action's description, as guangy's harness does.
            if action_name == "read_page_answer_question" or self.action_text:
                if self.action_text == "display" and "coordinate" in args:
                    px = self.mapper._to_px(args["coordinate"])
                    c = args["coordinate"]
                    observation = observation.replace(f"({px[0]}, {px[1]})", f"({c[0]}, {c[1]})")
                self.pending_observation = observation
            else:
                self.pending_observation = ""
            if action_name == "visit_url" and isinstance(action_obj, Goto):
                self.pending_visit_url = str(args.get("url", ""))
        else:
            self.pending_observation = observation
        if action_name == "terminate":
            self.pending_exit = True
        elif action_name == "ask_user_question":
            if self.auto_user_reply:
                self.pending_user_response = AUTO_USER_REPLY
            else:
                # No user in the loop: end the trajectory on the question.
                self.pending_exit = True

        self.last_model_inputs = {
            "system_message": self.system_message,
            # The whole conversation, not just this turn. For every other agent in this
            # repo "user_message" IS the entire prompt, so logging only the newest turn
            # here made user_message_NNN.txt hide the history the model actually saw --
            # including how deep that history had grown.
            "user_message": render_request(request),
            "current_turn_text": user_text,
            "n_history_turns": len(request) - 1,
            "url": obs.get("url", ""),
            "page_index": int(obs["active_page_index"][0]),
            "open_pages_titles": obs.get("open_pages_titles", []),
            "open_pages_urls": obs.get("open_pages_urls", []),
            "facts": list(self.mapper.facts),
            "observation": observation,
        }

        return raw_output, self._step_dict(thought, action_obj, args, raw_output)

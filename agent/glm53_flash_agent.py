"""GLM-5.3-Flash screenshot agent (agent_type `glm_5.3_flash_agent`).

Observation is a screenshot plus the URL; actions are pixel coordinates; history follows
molmoweb's `# PREVIOUS STEPS` rendering. The model is a self-hosted GLM-5.3-Flash behind a
vLLM OpenAI-compatible server. Actions are
requested through native function calling (one tool per action) rather than a JSON-schema
grammar, the prompt adds loop/budget rules, and the model's key names and empty values are
repaired before execution.

Serve with `python -m agent.vllm_server glm_5.3_flash_agent` (needs a vLLM build that has GLM-5.3-Flash,
e.g. the vllm/vllm-openai:glm53-flash image). All settings are pinned below: the run that
scored 73.3% on Online-Mind2Web used exactly these.
"""
import base64
import json
import random
import re
import time
from io import BytesIO
from typing import Any

import numpy as np
from PIL import Image

from agent.actions import (
    ALL_ACTIONS, ActionOutput, BrowserNav, Goto, KeyboardPress, KeyboardType, MemorizeFact,
    MouseClick, Noop, ReportInfeasible, Scroll, SendMsgToUser, SolverAction,
    SolverActionOutput,
)
from agent.utils import AgentBase, openai_base_url

MAX_TOKENS = 16000
THOUGHT_MAX_CHARS = 600
TIMEOUT_S = 900.0
MAX_API_ATTEMPTS = 5
TEMPERATURE = 1.0
TOP_P = 0.95
MODEL = "glm-5.3-flash"          # the server's --served-model-name
EFFORT = "high"                  # chat_template_kwargs reasoning_effort: low | high | max
N_PAST_IMAGES = 3
MAX_PAST_STEPS = 25
# Must match the real browser or every click lands off-target. Browserbase's
# advanced_stealth pins this to 1280x720 and ignores the session viewport setting.
VIEWPORT_WIDTH, VIEWPORT_HEIGHT = 1280, 720
DEFAULT_ENDPOINT = "http://localhost:8000/v1"


def to_action(a: SolverAction) -> ALL_ACTIONS:
    """Map a flat action onto an executable action.

    Unmappable output becomes ReportInfeasible, as in the other agents.
    """
    t, v = a.action_type, (a.value or "").strip()

    if t in ("click", "double_click", "right_click"):
        if a.x is None or a.y is None:
            return ReportInfeasible(infeasibility_reason=f'{t} needs both `x` and `y` pixel coordinates.')
        return MouseClick(
            x=a.x, y=a.y,
            button="right" if t == "right_click" else "left",
            click_type="double" if t == "double_click" else "single",
        )
    if t == "scroll":
        # `amount` is a percent of viewport height; omitting it means one full viewport.
        # The clamp is a backstop, not pixel detection: a value that slipped back into
        # pixels still scrolls the full 5 viewports, it just cannot scroll 50.
        pct = 100 if a.amount is None else max(-500, min(500, a.amount))
        return Scroll(delta_x=0, delta_y=pct / 100.0 * VIEWPORT_HEIGHT)
    if t in ("go_back", "new_tab"):
        return BrowserNav(nav_type=t, index=-1)
    if t == "tab_focus":
        if a.index is None:
            return ReportInfeasible(infeasibility_reason="tab_focus needs `index`.")
        return BrowserNav(nav_type="tab_focus", index=a.index)
    if t == "wait":
        return Noop(noop_reason="loading")

    if not v:
        return ReportInfeasible(infeasibility_reason=f'{t} needs `value`.')
    if t == "type":
        return KeyboardType(text=v)
    if t == "key":
        return KeyboardPress(key=v)
    if t == "goto":
        return Goto(url=v)
    if t == "memorize_fact":
        return MemorizeFact(fact=v)
    return SendMsgToUser(msg=f"[ANSWER] {v}")


# The other agents never need this: their model writes the action dict as free text,
# so they parse it out and store it verbatim (the step dict keeps it as `action`).
# Opus returns a flat SolverAction through structured output, so no such dict exists
# and the history line has to be built. Checked against steps_screenshot_mwtraj.jsonl:
# every name molmoweb records is already ours (keyboard_type, keyboard_press, goto,
# noop, browser_nav, send_msg_to_user, scroll) except the click pair -- 8,869 `click`,
# zero `mouse_click`.
MOLMOWEB_ACTION_NAMES = {"mouse_click": "click", "mouse_dblclick": "dblclick"}


def history_action(action_obj: ALL_ACTIONS) -> dict:
    """The action as molmoweb renders it in `# PREVIOUS STEPS`: a plain dict whose repr
    goes straight into the prompt."""
    d = {"name": MOLMOWEB_ACTION_NAMES.get(action_obj.name, action_obj.name),
         **action_obj.model_dump()}
    if isinstance(action_obj, Scroll):
        # molmoweb's normalize_scroll_deltas: percent of the image dimension, one
        # decimal (SCROLL_UPPER_BOUND=100), which is also the unit the model emits.
        d["delta_x"] = round(d["delta_x"] / VIEWPORT_WIDTH * 100, 1)
        d["delta_y"] = round(d["delta_y"] / VIEWPORT_HEIGHT * 100, 1)
    return d


def to_png(screenshot: np.ndarray) -> bytes:
    buf = BytesIO()
    Image.fromarray(screenshot).save(buf, format="PNG")
    return buf.getvalue()


SYSTEM_MESSAGE = """You are a web-browsing agent. You control a real Chrome browser on the live internet and complete tasks for a user.

# What you see
Each turn you receive a screenshot of the browser viewport and the URL of the active page. The screenshot is {width}x{height} pixels. You do NOT get the HTML or an accessibility tree -- the screenshot is your only view of the page, so look at it carefully before acting.

# How you act
Every turn has two parts and both are required: first a thought, one or two plain-text sentences saying what you see on the screen and what you are about to do, then exactly one tool call -- never zero, never more than one, and never a description of the action in place of calling it. Never reply with a tool call alone. Past turns come back under `# PREVIOUS STEPS` as your `THOUGHT` and `ACTION`, so write each thought as the note your next turn will need.

Coordinates are **pixels in the screenshot**, with (0, 0) at the top-left and ({width_max}, {height_max}) at the bottom-right. When you click, aim for the visual centre of the target, not its edge.

- `type` types into whatever currently has focus. Click the field first.
- `key` presses a key by its exact name: `Enter`, `Escape`, `Backspace`, `Tab`, `ArrowDown`, `PageDown`, `End`, or a chord such as `ControlOrMeta+a`.
- `scroll` moves the viewport. `amount` is a percent of viewport height, positive for down; use 100 -- one full viewport -- unless you have a specific reason to move less or more. Content below the fold is invisible to you until you scroll.
- `memorize_fact` carries a value into later turns but burns a whole step, so it is rarely worth it. Use it only while collecting values you still need many steps from now -- comparing several products is the case it exists for. Never for a fact you will use on your next step, and never once you have enough to answer.

# Handling the real web
- You start on the website the task is about. Work inside that site -- use its own search box, filters, categories and A-Z listings.
- `goto` takes a homepage and nothing more -- `https://www.amazon.com`, never a path or query string you built yourself. Reach every other page through the UI: search boxes, filters, menus, pagination, links.
- When the answer is text on a page (a price, a rating, a table row), read it off the page itself. If it is too small or below the fold, scroll until you can read it rather than guessing.
- Cookie banners, newsletter modals and app-install interstitials will cover the page. Dismiss them before trying to interact with what is behind them.
- If a click seems to do nothing, the page may still be loading, or you may have hit an overlay. Take one `wait`, look again, and adjust your target rather than repeating the identical click.
- Pages can open new tabs, and you land in the new one. If the screenshot changes to something unexpected, check the URL.

# Budget and loops
You have at most 100 steps. Repeating an action that did not change the page is the most common way to fail.
- If the screenshot after an action looks the same as before, do NOT repeat it. Pick a different target, scroll to reveal the element, use the site's search box, press Escape or dismiss an overlay, or `go_back`.
- Never `wait` twice in a row.
- If after about 60 steps you are not close, stop exploring and give the best answer you can with `answer`. A partial answer with what you found beats hitting the step limit.

# Constraints go through the site's filters and sort controls
Every constraint in the task -- price range, year, mileage, size, rating, brand, colour, number of beds, "in stock", "full-time", and so on -- must be applied with the site's own filter or facet control, not by typing it into the search box and not by eyeballing results for one that happens to match. Superlatives ("cheapest", "newest", "highest-rated", "closest", "most recent") must be applied with the site's sort control. Finding an item that satisfies the constraints is not enough; the constraints have to be visibly applied.
- Search for the plain subject first (e.g. "used Toyota Camry"), then apply each constraint as a filter. Search boxes are not filters: a query like "laptop 16GB under $800" does not guarantee the results meet those requirements.
- Set ranges exactly as the task states them. If the task says $1,500-$2,500, the filter must read 1500 to 2500 -- not $2,000-$2,500, not $0-$2,500. If the site only offers preset buckets that cannot match exactly, type the values into the filter's min/max fields when it has them; otherwise pick the closest preset and say so in your answer.
- Confirm each filter took effect: a filter chip, a checked box, a changed result count or a changed result list. If you selected a filter but see no effect, look for an "Apply"/"Show results"/"Done" button and click it. After typing into a field, press Enter.
- Filters are often hidden behind "Filters", "Refine", "All filters", "More", a funnel icon, or sit in a left sidebar or below the fold. Look and scroll for them before deciding a filter does not exist. If a filter really does not exist on the page, say so explicitly in your answer.
- Do not clear or navigate away from the filtered results before answering. Your final screenshots should show the applied filters and the filtered results together.

# Finishing
Before you finish, check that you actually did what was asked. A common and costly failure is stopping early with a partial or unverified answer -- confirm the result is visible on screen before you report it. Check that every constraint in the task is currently applied as a filter or sort on the page you are looking at; if one is not, apply it before answering.

When the task is complete, call `answer` with your final answer.
- If the task asked a question, the answer must contain the actual requested information -- a specific price, name, date or list. "I found the page" is not an answer.
- If the task asked you to perform an action, state what you did and what confirmed it.
- If the task genuinely cannot be done, `answer` is still how you finish. Say what you tried and what blocked you -- this is the one case worth a few extra sentences. There is no separate action for this.
Do not call `answer` for progress updates; it ends the episode.

When you do have an answer, keep it compact: plain prose, two sentences at most, 60 words at most. First the requested facts, then one clause naming the filters and sort you applied. No markdown, no lists, no emoji. Do not restate the task, justify the result criterion by criterion, or mention candidates you rejected. Several items go inline, comma-separated.

For a task asking for a stainless steel air fryer, 5+ qt, 4+ stars, $50-$100, the entire answer is:
Chefman TurboFry 4-in-1 Air Fryer, 8 qt stainless steel, $79.94, 4.4 stars. Filters applied: stainless steel, 5+ quarts, 4 stars & up, $50-$100."""


def _tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": required,
                       "additionalProperties": False}}}


_XY = {
    "x": {"type": "number", "description": "X pixel in the screenshot; aim for the visual centre of the target."},
    "y": {"type": "number", "description": "Y pixel in the screenshot; aim for the visual centre of the target."},
}
TOOLS = [
    _tool("click", "Left-click at a pixel coordinate of the screenshot.", _XY, ["x", "y"]),
    _tool("double_click", "Double-click at a pixel coordinate of the screenshot.", _XY, ["x", "y"]),
    _tool("right_click", "Right-click at a pixel coordinate of the screenshot.", _XY, ["x", "y"]),
    _tool("type", "Type text into whatever currently has focus. Click the field first.",
          {"text": {"type": "string", "description": "The text to type."}}, ["text"]),
    _tool("key", "Press a key or key chord.",
          {"key": {"type": "string", "description": "Exact Playwright key name, e.g. 'Enter', 'Escape', "
                                                    "'ArrowDown', 'ControlOrMeta+a'."}}, ["key"]),
    _tool("scroll", "Scroll the viewport. Content below the fold is invisible to you until you scroll.",
          {"amount": {"type": "integer", "default": 100,
                      "description": "Percent of viewport height; 100 = one full viewport. Positive scrolls down."}},
          []),
    _tool("goto", "Navigate to a website's homepage. Reach every other page through the UI.",
          {"url": {"type": "string", "description": "A homepage URL such as 'https://www.amazon.com'."}}, ["url"]),
    _tool("go_back", "Go back to the previous page.", {}, []),
    _tool("wait", "Wait for the page to load, then look again.", {}, []),
    _tool("memorize_fact", "Carry a value into later turns. Rare; burns a whole step.",
          {"fact": {"type": "string", "description": "The fact to remember."}}, ["fact"]),
    _tool("answer", "Finish the episode with your final answer. Do not call it for progress updates.",
          {"text": {"type": "string", "description": "Your final answer: plain prose, two sentences at most."}},
          ["text"]),
]

# Playwright key names are case-sensitive; the model writes "enter", "Return", "ctrl+a", "down".
_KEY_ALIASES = {
    "enter": "Enter", "return": "Enter", "esc": "Escape", "escape": "Escape",
    "backspace": "Backspace", "delete": "Delete", "del": "Delete", "tab": "Tab",
    "space": "Space", "spacebar": "Space", "home": "Home", "end": "End",
    "pageup": "PageUp", "pagedown": "PageDown", "page_up": "PageUp", "page_down": "PageDown",
    "up": "ArrowUp", "down": "ArrowDown", "left": "ArrowLeft", "right": "ArrowRight",
    "arrowup": "ArrowUp", "arrowdown": "ArrowDown", "arrowleft": "ArrowLeft", "arrowright": "ArrowRight",
    "ctrl": "Control", "control": "Control", "cmd": "Meta", "command": "Meta", "meta": "Meta",
    "alt": "Alt", "option": "Alt", "shift": "Shift", "controlormeta": "ControlOrMeta",
}
_KEY_NAMES = re.compile(
    r"\b((?:Control|Ctrl|Alt|Shift|Meta|ControlOrMeta)\+\w+|Enter|Return|Escape|Esc|Tab|Backspace|Delete|"
    r"End|Home|PageDown|PageUp|ArrowDown|ArrowUp|ArrowLeft|ArrowRight|Space)\b", re.I)


def normalize_key(key: str) -> str:
    """'ctrl+a' -> 'Control+a', 'Return' -> 'Enter', 'Up, Enter' -> 'ArrowUp' (first key only)."""
    parts = [p.strip() for p in key.strip().split(",")[0].split("+") if p.strip()]
    normalized = []
    for i, part in enumerate(parts):
        alias = _KEY_ALIASES.get(part.lower())
        if alias is None:
            is_last_of_chord = len(parts) > 1 and i == len(parts) - 1
            alias = part.lower() if len(part) == 1 and is_last_of_chord else part
        normalized.append(alias)
    return "+".join(normalized) or key


def repair_action(parsed: SolverActionOutput) -> SolverActionOutput:
    """Fix the three ways the model's call is right in intent but wrong in form."""
    action, value = parsed.action, parsed.action.value or ""
    if action.action_type == "type" and not value.strip() and "\n" in value:
        action.action_type, action.value = "key", "Enter"  # a bare newline means "submit"
    elif action.action_type == "answer" and not value.strip():
        action.value = parsed.thought.strip()  # the answer was written in the thought
    if action.action_type == "key":
        if not (action.value or "").strip():  # the key was named in the thought
            names = _KEY_NAMES.findall(parsed.thought)
            action.value = names[-1] if names else "Enter"
        action.value = normalize_key(action.value)
    return parsed


def describe_action(action: SolverAction) -> str:
    """Plain-language statement of intent, used when the model calls a tool silently."""
    point = f"({action.x:.0f}, {action.y:.0f})" if action.x is not None and action.y is not None else "the target"
    value = (action.value or "").strip()
    return {
        "click": f"Clicking {point}." if point == "the target" else f"Clicking the element at {point}.",
        "double_click": f"Double-clicking the element at {point}.",
        "right_click": f"Right-clicking the element at {point}.",
        "type": f"Typing {value!r} into the focused field.",
        "key": f"Pressing {value}.",
        "scroll": f"Scrolling {'down' if (action.amount or 100) >= 0 else 'up'} to see more of the page.",
        "goto": f"Navigating to {value}.",
        "go_back": "Going back to the previous page.",
        "wait": "Waiting for the page to finish loading.",
        "memorize_fact": f"Noting for later: {value}",
        "answer": "Reporting the final answer.",
    }.get(action.action_type, f"Taking action {action.action_type}.")


def tail_sentences(text: str, max_chars: int = THOUGHT_MAX_CHARS) -> str:
    """Last whole sentences of the reasoning block -- that is where the decision is, and it
    ends cleanly rather than mid-word the way a head truncation does."""
    text = " ".join(text.split())
    if len(text) <= max_chars:
        return text
    tail = text[-max_chars:]
    boundary = max(tail.find(". "), tail.find("? "), tail.find("! "))
    return tail[boundary + 2:] if boundary != -1 else tail


def parse_tool_call(message) -> SolverActionOutput:
    """First tool call -> SolverAction. Every step gets a thought: the model's own text, else
    the tail of its reasoning, else a description of the action it just asked for -- an empty
    thought would land in `# PREVIOUS STEPS` and in any trajectory distilled from this run."""
    calls = getattr(message, "tool_calls", None) or []
    if not calls:
        raise ValueError(f"no tool call (content={str(getattr(message, 'content', ''))[:200]!r})")
    fn = calls[0].function
    args = fn.arguments if isinstance(fn.arguments, dict) else json.loads(fn.arguments or "{}")
    value = next((args[k] for k in ("text", "key", "url", "fact") if args.get(k) is not None), None)
    action = SolverAction(
        action_type=fn.name, x=args.get("x"), y=args.get("y"),
        value=None if value is None else str(value),
        amount=None if args.get("amount") is None else int(args["amount"]),
    )
    reasoning = getattr(message, "reasoning_content", None) or getattr(message, "reasoning", None) or ""
    thought = ((getattr(message, "content", None) or "").strip()
               or tail_sentences(reasoning.strip())
               or describe_action(action))
    return SolverActionOutput(thought=thought, action=action)


class NativeToolsBackend:
    """OpenAI-compatible client for a vLLM server, requesting actions as tool calls.

    Reasoning effort is passed in chat_template_kwargs, where GLM-5.3-Flash's chat template
    reads it. Thinking is always on, so the server needs --reasoning-parser glm45, and tools
    need --tool-call-parser glm47 --enable-auto-tool-choice.
    """

    def __init__(self, model: str, effort: str, endpoint: str = DEFAULT_ENDPOINT):
        from openai import OpenAI

        self.model, self.effort = model, effort
        self.client = OpenAI(base_url=endpoint, api_key="EMPTY", timeout=TIMEOUT_S)
        self.tool_choice = "required"

    def _complete(self, messages: list[dict]):
        request = dict(model=self.model, messages=messages, tools=TOOLS, max_tokens=MAX_TOKENS,
                       temperature=TEMPERATURE, top_p=TOP_P,
                       extra_body={"chat_template_kwargs": {"reasoning_effort": self.effort}})
        try:
            return self.client.chat.completions.create(tool_choice=self.tool_choice, **request)
        except Exception as e:
            if self.tool_choice == "required" and getattr(e, "status_code", None) == 400:
                print(f"⚠️ tool_choice=required rejected ({str(e)[:120]}); using auto")
                self.tool_choice = "auto"
                return self.client.chat.completions.create(tool_choice=self.tool_choice, **request)
            raise

    def predict(self, system_message: str, blocks: list[tuple[str, Any]]):
        content = [
            {"type": "text", "text": v} if kind == "text" else
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(v).decode()}}
            for kind, v in blocks
        ]
        messages = [{"role": "system", "content": system_message},
                    {"role": "user", "content": content}]
        last_error = None
        for attempt in range(MAX_API_ATTEMPTS):
            try:
                response = self._complete(messages)
                message = response.choices[0].message
                parsed = repair_action(parse_tool_call(message))
                usage = {"input_tokens": response.usage.prompt_tokens,
                         "output_tokens": response.usage.completion_tokens}
                return parsed, message.model_dump_json(), usage
            except Exception as e:
                last_error = e
                if attempt == MAX_API_ATTEMPTS - 1:
                    break
                delay = min(30.0, 2.0 * 2**attempt) * (0.5 + random.random())
                print(f"⚠️ vllm attempt {attempt + 1} failed ({str(e)[:200]}); retry in {delay:.0f}s")
                time.sleep(delay)
        raise last_error


class Glm53FlashAgent(AgentBase):

    VIEWPORT = (VIEWPORT_WIDTH, VIEWPORT_HEIGHT)

    @classmethod
    def from_eval_args(cls, endpoint=None, llm_response_format=None, **_):
        return cls(endpoint=openai_base_url(endpoint, "http://localhost:8000"),
                   llm_response_format=llm_response_format or SolverActionOutput)

    def __init__(self, llm_response_format: type = SolverActionOutput, endpoint: str = DEFAULT_ENDPOINT):
        self.model = MODEL
        self.effort = EFFORT
        self.n_past_images = N_PAST_IMAGES
        self.max_past_steps = MAX_PAST_STEPS
        self.backend = NativeToolsBackend(self.model, self.effort, endpoint)
        self.system_message = SYSTEM_MESSAGE.format(
            width=VIEWPORT_WIDTH, height=VIEWPORT_HEIGHT,
            width_max=VIEWPORT_WIDTH - 1, height_max=VIEWPORT_HEIGHT - 1,
        )
        print(f"🤖 glm_5.3_flash_agent: {self.model}/effort={self.effort}")
        self.reset()

    def reset(self):
        self.past_actions: list[dict[str, Any]] = []
        self.action_names: list[str] = []
        self.facts: list[str] = []
        self.past_images: list[bytes] = []
        self.pending_exit = False
        self._last_inputs: dict[str, Any] | None = None

    def get_last_model_inputs(self) -> dict[str, Any] | None:
        return self._last_inputs

    def _user_text(self, obs: dict) -> str:
        # Section names, ordering and per-step rendering follow molmoweb's own
        # MOLMOWEB_THINK_TEMPLATE (MolmoWeb 1, tag v1.0: train/olmo/models/molmo/data_formatter.py), so
        # trajectories generated here match the context the student is trained on.
        # Truncation is molmoweb's plain tail slice: dropped steps leave no marker, and
        # the absolute `Step N` index is the only signal that history was cut.
        parts = [f"\n# GOAL\n{obs.get('goal', '')}", "\n# PREVIOUS STEPS"]
        # `lst[-0:]` is the whole list, so 0 past steps needs an explicit empty case.
        shown = self.past_actions[-self.max_past_steps:] if self.max_past_steps else []
        parts += [f"## Step {a['index']}\nTHOUGHT: {a['thought']}\nACTION: {a['action']}"
                  for a in shown]

        titles, urls = obs.get("open_pages_titles") or [], obs.get("open_pages_urls") or []
        page = (obs.get("active_page_index") or [0])[0]
        title = titles[page] if page < len(titles) else ""
        url = urls[page] if page < len(urls) else obs.get("url", "")
        parts.append(f"\n# CURRENTLY ACTIVE PAGE\nPage {page}: {title} | {url}")
        if len(urls) > 1:
            parts.append("\n# OPEN PAGES\n" + "\n".join(
                f"Page {i}: {(titles[i] if i < len(titles) else '')} | {u}" for i, u in enumerate(urls)))

        # molmoweb has no slot for either, so they sit between the last two sections.
        if self.facts:
            parts.append("\n# FACTS YOU MEMORIZED\n" + "\n".join(f"- {f}" for f in self.facts))
        if obs.get("last_action_error"):
            parts.append(f"\n# YOUR LAST ACTION FAILED\n{obs['last_action_error']}")

        parts.append("\n# NEXT STEP\n")
        return "\n".join(parts)

    def predict_action(self, obs: dict[str, Any]):
        # Two steps -- [ANSWER] then [EXIT] -- so the judge can read the answer off the
        # trajectory and the episode loop still stops.
        if self.pending_exit:
            action_obj = SendMsgToUser(msg="[EXIT]")
            output = ActionOutput(thought="Ending the episode.", action=action_obj)
            return "[EXIT]", {"action_str": str(action_obj), "action_output": output}

        user_text = self._user_text(obs)
        blocks: list[tuple[str, Any]] = [("text", user_text)]
        # `lst[-0:]` is the whole list, so 0 past images needs an explicit empty case.
        recent = self.past_images[-self.n_past_images:] if self.n_past_images else []
        for i, png in enumerate(recent):
            blocks.append(("text", f"\nScreenshot from {len(recent) - i} step(s) ago, for reference:"))
            blocks.append(("image", png))
        blocks.append(("text", "\nCurrent screenshot of the browser viewport:"))
        blocks.append(("image", to_png(obs["screenshot"])))

        parsed, raw, usage = self.backend.predict(self.system_message, blocks)
        action_obj = to_action(parsed.action)
        parsed = ActionOutput(thought=parsed.thought, action=action_obj)

        if action_obj.name == "memorize_fact":
            self.facts.append(action_obj.fact)

        if isinstance(action_obj, SendMsgToUser):
            self.pending_exit = True

        self.past_actions.append({"index": len(self.past_actions) + 1,
                                  "thought": parsed.thought,
                                  "action": history_action(action_obj)})
        self.action_names.append(action_obj.name)
        # Only the tail is ever sent; keeping every screenshot leaks memory over 100 steps.
        self.past_images = (self.past_images + [to_png(obs["screenshot"])])[-(self.n_past_images + 1):]

        self._last_inputs = {
            "system_message": self.system_message,
            "user_message": user_text,
            # log_episode strips `user_message` out of `other_obs`, so the page fields
            # are the only record of the active tab in trajectory.json. Rebuilding the
            # molmoweb prompt (data/make_screenshot_mwtraj.py reads exactly these keys
            # off `other_obs`) renders "Page 0:  | " without them.
            "page_index": (obs.get("active_page_index") or [0])[0],
            "url": obs.get("url", ""),
            "open_pages_titles": obs.get("open_pages_titles") or [],
            "open_pages_urls": obs.get("open_pages_urls") or [],
            "solver_config": f"vllm/{self.model}/effort={self.effort}",
            "usage": usage,
            "screenshot_size": [obs["screenshot"].shape[1], obs["screenshot"].shape[0]],
        }
        return raw, {"action_str": str(action_obj), "action_output": parsed}

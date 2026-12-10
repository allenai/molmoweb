"""GLM-5.3-Flash screenshot agent (agent_type `glm_solver`).

Runs the opus5_solver harness -- same observation rendering, history and action mapping --
against a self-hosted GLM-5.3-Flash behind a vLLM OpenAI-compatible server. Actions are
requested through native function calling (one tool per action) rather than a JSON-schema
grammar, the prompt adds loop/budget rules, and the model's key names and empty values are
repaired before execution.

Serve with `python -m agent.vllm_server glm_solver` (needs a vLLM build that has GLM-5.3-Flash,
e.g. the vllm/vllm-openai:glm53-flash image). All settings are pinned below: the run that
scored 73.3% on Online-Mind2Web used exactly these.
"""
import base64
import json
import random
import re
import time
from typing import Any

from agent.actions import SolverAction, SolverActionOutput
from agent.opus5_solver_agent import MAX_API_ATTEMPTS, Opus5SolverAgent
from agent.utils import openai_base_url

MAX_TOKENS = 16000
THOUGHT_MAX_CHARS = 600
TIMEOUT_S = 900.0
TEMPERATURE = 1.0
TOP_P = 0.95
MODEL = "glm-5.3-flash"          # the server's --served-model-name
EFFORT = "high"                  # chat_template_kwargs reasoning_effort: low | high | max
N_PAST_IMAGES = 3
MAX_PAST_STEPS = 25
VIEWPORT_WIDTH, VIEWPORT_HEIGHT = 1280, 720
DEFAULT_ENDPOINT = "http://localhost:8000/v1"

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


class GlmSolverAgent(Opus5SolverAgent):
    """opus5_solver's loop with the GLM backend and prompt. Skips the parent __init__,
    which would build an Anthropic client."""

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
        print(f"🤖 glm_solver: {self.model}/effort={self.effort}")
        self.reset()

    def predict_action(self, obs: dict[str, Any]):
        result = super().predict_action(obs)
        if self._last_inputs is not None:
            self._last_inputs["solver_config"] = f"vllm/{self.model}/effort={self.effort}"
        return result

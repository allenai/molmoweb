"""Claude through Anthropic's computer use toolset (agent_type `claude_cua`).

Actions come from `computer_toolset_20260801` member tool calls plus four custom tools
(goto, go_back, tab_focus, answer) in one native multi-turn conversation: thinking blocks
and every screenshot are kept. Batch actions run one per env step; `screenshot`, `zoom`
and `cursor_position` are answered from the latest observation without spending a step.

Pinned to the settings of our Online-Mind2Web runs (Browser-Use, proxies on): 1280x720,
effort high, the prompt below. The model is `--model_checkpoint` (default claude-opus-5-5;
those runs used claude-opus-5-5 and claude-fable-5-2). Needs ANTHROPIC_API_KEY.
"""
import base64
import random
import time
from io import BytesIO
from typing import Any

import numpy as np
from PIL import Image

from agent.actions import (
    ActionOutput, BrowserNav, Goto, KeyboardPress, KeyboardType, MouseClick,
    MouseDragAndDrop, MouseMove, Noop, Scroll, ScrollAt, SendMsgToUser,
)
from agent.utils import AgentBase

MODEL = "claude-opus-5-5"
EFFORT = "high"
VIEWPORT_WIDTH, VIEWPORT_HEIGHT = 1280, 720
# Adaptive thinking is billed against max_tokens, so leave room for a hard step.
MAX_TOKENS = 24000
TIMEOUT_S = 900.0
MAX_API_ATTEMPTS = 5
SCROLL_PX_PER_CLICK = 100
MAX_CALLS_PER_STEP = 8  # API calls inside one env step (screenshot/zoom-only turns)
NOT_EXECUTED = "Not executed: an earlier computer action in this turn failed."

TOOLS = [
    # The browser can't hold a button or key across steps through this executor.
    {"type": "computer_toolset_20260801",
     "configs": {"left_mouse_down": {"enabled": False}, "left_mouse_up": {"enabled": False},
                 "hold_key": {"enabled": False}}},
    {"name": "goto", "strict": True,
     "description": "Load a URL in the current tab. Homepages only, as the system prompt says.",
     "input_schema": {"type": "object", "properties": {"url": {"type": "string"}},
                      "required": ["url"], "additionalProperties": False}},
    {"name": "go_back", "strict": True, "description": "Go back one page in the current tab.",
     "input_schema": {"type": "object", "properties": {}, "additionalProperties": False}},
    {"name": "tab_focus", "strict": True,
     "description": "Switch to the open tab with this index (see OPEN PAGES).",
     "input_schema": {"type": "object", "properties": {"index": {"type": "integer"}},
                      "required": ["index"], "additionalProperties": False}},
    {"name": "answer", "strict": True,
     "description": "Give the final answer to the user. Ends the episode.",
     "input_schema": {"type": "object", "properties": {"answer": {"type": "string"}},
                      "required": ["answer"], "additionalProperties": False}},
]

SYSTEM_MESSAGE = """You are a web-browsing agent. You control a real Chrome browser on the live internet and complete tasks for a user.

# What you see
You see screenshots of the browser viewport and the URL of the active page. The screenshot is 1280x720 pixels. You do NOT get the HTML or an accessibility tree -- the screenshot is your only view of the page, so look at it carefully before acting.

# How you act
You act through the computer tools (`left_click`, `type`, `key`, `scroll`, `zoom`, ...) plus `goto`, `go_back`, `tab_focus` and `answer`. The display is the browser viewport only -- there is no address bar or tab strip, so use `goto` and `go_back` for navigation and `tab_focus` to switch tabs. After your actions you get a fresh screenshot together with the active page's URL and the list of open pages.

Coordinates are **pixels in the screenshot**, with (0, 0) at the top-left and (1279, 719) at the bottom-right. When you click, aim for the visual centre of the target, not its edge.

- `type` types into whatever currently has focus. Click the field first.
- Use `zoom` when text or a target is too small to read reliably.
- Every action that touches the browser, `wait` included, uses one of your 100 steps; `screenshot`, `zoom` and `cursor_position` are free. The screenshot you get after your actions is taken once the page has settled, so do not add `wait` after routine clicks -- only when the page is visibly still loading.

# Handling the real web
- You start on the website the task is about. Work inside that site -- use its own search box, filters, categories and A-Z listings.
- `goto` takes a homepage and nothing more -- `https://www.amazon.com`, never a path or query string you built yourself. Reach every other page through the UI: search boxes, filters, menus, pagination, links.
- When the answer is text on a page (a price, a rating, a table row), read it off the page itself. If it is too small or below the fold, scroll until you can read it rather than guessing.
- Cookie banners, newsletter modals and app-install interstitials will cover the page. Dismiss them before trying to interact with what is behind them.
- If a click seems to do nothing, the page may still be loading, or you may have hit an overlay. Take one `wait` action, look again, and adjust your target rather than repeating the identical click.
- Pages can open new tabs, and you land in the new one. `# OPEN PAGES` lists every tab with its index; `tab_focus` with `index` switches back.

# Constraints go through the site's filters and sort controls
Every constraint in the task -- price range, year, mileage, size, rating, brand, colour, number of beds, "in stock", "full-time", and so on -- must be applied with the site's own filter or facet control, not by typing it into the search box and not by eyeballing results for one that happens to match. Superlatives ("cheapest", "newest", "highest-rated", "closest", "most recent") must be applied with the site's sort control. Finding an item that satisfies the constraints is not enough; the constraints have to be visibly applied.
- Search for the plain subject first (e.g. "used Toyota Camry"), then apply each constraint as a filter. Search boxes are not filters: a query like "laptop 16GB under $800" does not guarantee the results meet those requirements.
- Set ranges exactly as the task states them. If the task says $1,500-$2,500, the filter must read 1500 to 2500 -- not $2,000-$2,500, not $0-$2,500. If the site only offers preset buckets that cannot match exactly, type the values into the filter's min/max fields when it has them; otherwise pick the closest preset and say so in your answer.
- Confirm each filter took effect: a filter chip, a checked box, a changed result count or a changed result list. If you selected a filter but see no effect, look for an "Apply"/"Show results"/"Done" button and click it.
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


# xdotool-style key names Claude uses -> Playwright names.
_KEYS = {"return": "Enter", "enter": "Enter", "kp_enter": "Enter", "escape": "Escape", "esc": "Escape",
         "backspace": "Backspace", "tab": "Tab", "delete": "Delete", "space": "Space",
         "page_down": "PageDown", "pagedown": "PageDown", "next": "PageDown",
         "page_up": "PageUp", "pageup": "PageUp", "prior": "PageUp", "home": "Home", "end": "End",
         "up": "ArrowUp", "down": "ArrowDown", "left": "ArrowLeft", "right": "ArrowRight",
         "ctrl": "Control", "control": "Control", "alt": "Alt", "shift": "Shift",
         "super": "Meta", "cmd": "Meta", "meta": "Meta", "win": "Meta"}


def pw_key(combo: str) -> str:
    out = []
    for k in combo.split("+"):
        kl = k.strip().lower()
        if kl in _KEYS:
            out.append(_KEYS[kl])
        elif len(kl) > 1 and kl.startswith("f") and kl[1:].isdigit():
            out.append(kl.upper())
        else:
            out.append(k.strip())
    return "+".join(out)


def _xy(inp: dict, key: str = "coordinate"):
    c = inp.get(key)
    if not c or len(c) != 2:
        raise ValueError(f"`{key}` must be [x, y]")
    return float(c[0]), float(c[1])


def to_env_action(name: str, inp: dict):
    """Member/custom tool call -> executable action. Raises ValueError for bad input."""
    clicks = {"left_click": ("left", "single"), "right_click": ("right", "single"),
              "middle_click": ("middle", "single"), "double_click": ("left", "double"),
              "triple_click": ("left", "triple")}
    if name in clicks:
        if inp.get("text"):
            raise ValueError("modifier-key clicks are not supported; click without `text`")
        x, y = _xy(inp)
        return MouseClick(x=x, y=y, button=clicks[name][0], click_type=clicks[name][1])
    if name == "left_click_drag":
        fx, fy = _xy(inp, "start_coordinate")
        tx, ty = _xy(inp)
        return MouseDragAndDrop(from_x=fx, from_y=fy, to_x=tx, to_y=ty)
    if name == "mouse_move":
        x, y = _xy(inp)
        return MouseMove(x=x, y=y)
    if name == "scroll":
        n = int(inp.get("scroll_amount") or 3) * SCROLL_PX_PER_CLICK
        dx, dy = {"up": (0, -n), "down": (0, n), "left": (-n, 0), "right": (n, 0)}[inp["scroll_direction"]]
        if inp.get("coordinate"):
            x, y = _xy(inp)
            return ScrollAt(x=x, y=y, delta_x=dx, delta_y=dy)
        return Scroll(delta_x=dx, delta_y=dy)
    if name == "type":
        return KeyboardType(text=inp["text"])
    if name == "key":
        return KeyboardPress(key=pw_key(inp["text"]))
    if name == "wait":
        return Noop(noop_reason="loading")
    if name == "goto":
        return Goto(url=inp["url"])
    if name == "go_back":
        return BrowserNav(nav_type="go_back", index=-1)
    if name == "tab_focus":
        return BrowserNav(nav_type="tab_focus", index=int(inp["index"]))
    raise ValueError(f"unsupported tool `{name}`")


def to_png(screenshot: np.ndarray) -> bytes:
    buf = BytesIO()
    Image.fromarray(screenshot).save(buf, format="PNG")
    return buf.getvalue()


def _img(png: bytes) -> dict:
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                        "data": base64.b64encode(png).decode()}}


def zoom_png(screenshot, region) -> bytes:
    x0, y0, x1, y1 = (int(round(v)) for v in region)
    im = Image.fromarray(screenshot)
    x0, x1 = sorted((max(0, min(im.width, x0)), max(0, min(im.width, x1))))
    y0, y1 = sorted((max(0, min(im.height, y0)), max(0, min(im.height, y1))))
    if x1 - x0 < 2 or y1 - y0 < 2:
        raise ValueError("zoom region is empty")
    crop = im.crop((x0, y0, x1, y1))
    s = min(VIEWPORT_WIDTH / crop.width, VIEWPORT_HEIGHT / crop.height)
    crop = crop.resize((max(1, round(crop.width * s)), max(1, round(crop.height * s))), Image.LANCZOS)
    buf = BytesIO()
    crop.save(buf, format="PNG")
    return buf.getvalue()


class ClaudeCUAAgent(AgentBase):
    VIEWPORT = (VIEWPORT_WIDTH, VIEWPORT_HEIGHT)

    @classmethod
    def from_eval_args(cls, model_checkpoint=None, **_):
        return cls(model=model_checkpoint or MODEL)

    def __init__(self, model: str = MODEL):
        import anthropic

        self.model = model
        self.effort = EFFORT
        self.client = anthropic.Anthropic().with_options(timeout=TIMEOUT_S)
        self.system_message = SYSTEM_MESSAGE
        print(f"🤖 claude_cua: {self.model}/effort={self.effort}")
        self.reset()

    def reset(self):
        self.messages: list[dict] = []
        self.queue: list[Any] = []       # unanswered tool_use blocks of the current turn
        self.results: list[dict] = []    # answered tool_results of the current turn
        self.inflight = None             # tool_use block whose env action just ran
        self.repeats_left = 0            # extra presses still owed for `key` with `repeat`
        self.failed = False
        self.thought = ""
        self.cursor = (VIEWPORT_WIDTH // 2, VIEWPORT_HEIGHT // 2)
        self.pending_exit = False
        self.usage = {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0}
        self._last_inputs: dict[str, Any] | None = None

    def get_last_model_inputs(self) -> dict[str, Any] | None:
        return self._last_inputs

    # --- conversation helpers -------------------------------------------------------
    @staticmethod
    def _page_text(obs: dict) -> str:
        titles, urls = obs.get("open_pages_titles") or [], obs.get("open_pages_urls") or []
        page = (obs.get("active_page_index") or [0])[0]
        title = titles[page] if page < len(titles) else ""
        url = urls[page] if page < len(urls) else obs.get("url", "")
        s = f"# CURRENTLY ACTIVE PAGE\nPage {page}: {title} | {url}"
        if len(urls) > 1:
            s += "\n# OPEN PAGES\n" + "\n".join(
                f"Page {i}: {(titles[i] if i < len(titles) else '')} | {u}" for i, u in enumerate(urls))
        return s

    def _result(self, block, content, is_error=False) -> None:
        r = {"type": "tool_result", "tool_use_id": block.id, "content": content}
        if getattr(block, "toolset_name", None):
            r["toolset_name"] = block.toolset_name
        if is_error:
            r["is_error"] = True
        self.results.append(r)

    def _call(self):
        last = None
        for attempt in range(MAX_API_ATTEMPTS):
            try:
                resp = self.client.messages.create(
                    model=self.model, max_tokens=MAX_TOKENS, system=self.system_message,
                    tools=TOOLS, messages=self.messages,
                    thinking={"type": "adaptive", "display": "summarized"},
                    output_config={"effort": self.effort},
                    cache_control={"type": "ephemeral"},
                )
                u = resp.usage
                self.usage["input_tokens"] += (u.input_tokens or 0) + (u.cache_read_input_tokens or 0) + (u.cache_creation_input_tokens or 0)
                self.usage["output_tokens"] += u.output_tokens or 0
                self.usage["cache_read_input_tokens"] += u.cache_read_input_tokens or 0
                return resp
            except Exception as e:
                last = e
                if attempt == MAX_API_ATTEMPTS - 1:
                    break
                sleep = min(30.0, 2.0 * 2**attempt) * (0.5 + random.random())
                print(f"⚠️ anthropic attempt {attempt + 1} failed ({str(e)[:200]}); retry in {sleep:.0f}s")
                time.sleep(sleep)
        raise last

    def _finish(self, answer: str):
        self.pending_exit = True
        return SendMsgToUser(msg=f"[ANSWER] {answer.strip()}")

    # --- main step ----------------------------------------------------------------------
    def predict_action(self, obs: dict[str, Any]):
        if self.pending_exit:
            action_obj = SendMsgToUser(msg="[EXIT]")
            return "[EXIT]", {"action_str": str(action_obj),
                              "action_output": ActionOutput(thought="Ending the episode.", action=action_obj)}

        shot = to_png(obs["screenshot"])
        if not self.messages:
            self.messages.append({"role": "user", "content": [
                {"type": "text", "text": f"# GOAL\n{obs.get('goal', '')}\n\n{self._page_text(obs)}\n\nCurrent screenshot of the browser viewport:"},
                _img(shot)]})

        # The env action from the previous step has run; report its outcome.
        if self.inflight is not None and self.repeats_left > 0 and not obs.get("last_action_error"):
            self.repeats_left -= 1
            return self._emit("", to_env_action(self.inflight.name, dict(self.inflight.input)), obs)
        if self.inflight is not None:
            err = obs.get("last_action_error") or ""
            self._result(self.inflight, f"Error: {err}" if err else "OK", is_error=bool(err))
            self.failed = bool(err)
            self.inflight = None

        raw = ""
        for _ in range(MAX_CALLS_PER_STEP):
            # Work through the rest of the current turn's tool calls.
            while self.queue:
                block = self.queue.pop(0)
                if self.failed:
                    self._result(block, NOT_EXECUTED, is_error=True)
                    continue
                name, inp = block.name, dict(block.input or {})
                try:
                    if name == "screenshot":
                        self._result(block, [_img(shot)])
                    elif name == "zoom":
                        self._result(block, [_img(zoom_png(obs["screenshot"], inp["region"]))])
                    elif name == "cursor_position":
                        self._result(block, f"[{self.cursor[0]}, {self.cursor[1]}]")
                    elif name == "answer":
                        self._result(block, "OK")
                        return self._emit(raw, self._finish(inp.get("answer", "")), obs)
                    else:
                        action = to_env_action(name, inp)
                        if "coordinate" in inp and inp["coordinate"]:
                            self.cursor = tuple(int(v) for v in inp["coordinate"])
                        self.inflight = block
                        if name == "key":
                            self.repeats_left = max(1, min(int(inp.get("repeat") or 1), 20)) - 1
                        return self._emit(raw, action, obs)
                except Exception as e:
                    self._result(block, f"Error: {e}", is_error=True)
                    self.failed = True

            # Turn finished: send results with a fresh view, then ask for the next turn.
            if self.results:
                view = [{"type": "text", "text": self._page_text(obs) + "\nCurrent screenshot:"}, _img(shot)]
                last = self.results[-1]
                extra = []
                if last.get("is_error"):
                    # Error results may hold only text; the view goes after the results.
                    extra = view
                else:
                    last["content"] = ([{"type": "text", "text": last["content"]}]
                                       if isinstance(last["content"], str) else last["content"]) + view
                self.messages.append({"role": "user", "content": self.results + extra})
                self.results, self.failed = [], False

            resp = self._call()
            self.messages.append({"role": "assistant", "content": resp.content})
            texts = [b.text for b in resp.content if b.type == "text"]
            thinks = [b.thinking for b in resp.content if b.type == "thinking" and b.thinking]
            self.thought = " ".join(thinks + texts).strip()
            raw = "\n".join(texts)
            if resp.stop_reason == "refusal":
                return self._emit(raw, self._finish(f"Refused: {getattr(resp.stop_details, 'category', None)}"), obs)
            self.queue = [b for b in resp.content if b.type == "tool_use"]
            if not self.queue:
                # Ended the turn without a tool call: its text is the answer.
                return self._emit(raw, self._finish(" ".join(texts) or "No answer."), obs)
        # Only observation-only calls for too long: spend a step so the episode advances.
        return self._emit(raw, Noop(noop_reason="loading"), obs)

    def _emit(self, raw: str, action_obj, obs: dict):
        output = ActionOutput(thought=self.thought or "(no thought)", action=action_obj)
        self._last_inputs = {
            "system_message": self.system_message,
            "user_message": self._page_text(obs),
            "page_index": (obs.get("active_page_index") or [0])[0],
            "url": obs.get("url", ""),
            "open_pages_titles": obs.get("open_pages_titles") or [],
            "open_pages_urls": obs.get("open_pages_urls") or [],
            "solver_config": f"anthropic-cua/{self.model}/effort={self.effort}",
            "usage": dict(self.usage),  # API usage since the previous step
            "screenshot_size": [obs["screenshot"].shape[1], obs["screenshot"].shape[0]],
        }
        self.usage = {k: 0 for k in self.usage}
        return raw, {"action_str": str(action_obj), "action_output": output}

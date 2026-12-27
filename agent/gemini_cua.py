"""Gemini through Google's Computer Use tool (agent_type `gemini_cua`).

Follows https://docs.cloud.google.com/gemini/platform/models/tools/computer-use for
Gemini 3.5+ / Gemini 4 (the `click`/`type`/`scroll`/`press_key`/`hotkey` action set):
- `types.ComputerUse(environment=ENVIRONMENT_BROWSER)`; coordinates on the 0-999 grid.
- One native multi-turn conversation; every turn (thoughts with their signatures and
  every screenshot) is kept, as in the reference loop.
- Each function call gets its own FunctionResponse carrying `url` (+ `error`,
  `safety_acknowledgement`) and the post-action screenshot as an inline part; all
  responses of one turn go back together in a single user Content.
- Parallel calls run one per env step; `take_screenshot` is answered without a step.
- A turn with no function call ends the episode; its text is the answer.
- Safety confirmations are acknowledged automatically (the benchmark user approves)
  unless GEMINI_CUA_AUTO_ACK_SAFETY=0.

Pinned to the settings of our Online-Mind2Web runs (Browser-Use, proxies on): 1280x720,
thinking_level high, the task prompt below. The model is `--model_checkpoint` (default
gemini-4-neon; those runs used gemini-4-neon and gemini-3.8-flash). Needs GOOGLE_API_KEY.
"""
import os
import random
import time
from typing import Any

from agent.actions import (
    ActionOutput, BrowserNav, GeminiTypeTextAt, Goto, KeyboardPress, KeyboardType, KeyToggle,
    MouseButton, MouseClick, MouseDragAndDrop, MouseMove, Noop, Scroll, ScrollAt, SendMsgToUser,
)
from agent.claude_cua import MAX_API_ATTEMPTS, TIMEOUT_S, VIEWPORT_HEIGHT, VIEWPORT_WIDTH, pw_key, to_png
from agent.utils import AgentBase

MODEL = "gemini-4-neon"
EFFORT = "high"                  # thinking_level
# A benchmark protocol setting, not a model one: 0 on webtailbench_refusals (see benchmarks/README.md).
AUTO_ACK_SAFETY = os.environ.get("GEMINI_CUA_AUTO_ACK_SAFETY", "1").lower() not in ("0", "false")
MAX_OUTPUT_TOKENS = 32768
MAX_CALLS_PER_STEP = 8  # API calls inside one env step (take_screenshot-only turns)
NOT_EXECUTED = "Not executed: an earlier action in this turn failed."

# Nothing is excluded: the full 3.5+ browser action set is supported. open_web_browser
# is answered from the current view (the browser is already open), like take_screenshot.
EXCLUDED: list[str] = []

# Custom function (docs: custom functions go in a separate Tool next to computer_use).
TAB_FOCUS = {
    "name": "tab_focus",
    "description": "Switch to the open browser tab with this index (see `open_tabs` in each action result).",
    "parameters": {"type": "object", "properties": {"index": {"type": "integer"}}, "required": ["index"]},
}

SYSTEM_MESSAGE = """You are a web-browsing agent. You control a real Chrome browser on the live internet and complete tasks for a user.

# What you see
You see screenshots of the browser viewport and the URL of the active page. You do NOT get the HTML or an accessibility tree -- the screenshot is your only view of the page, so look at it carefully before acting.

# How you act
You act through your computer use actions (`click`, `type`, `scroll`, `press_key`, `hotkey`, `navigate`, `go_back`, `go_forward`, ...) plus `tab_focus`. The display is the browser viewport only -- there is no address bar or tab strip, so use `navigate` and `go_back` for navigation and `tab_focus` to switch tabs. Each action result carries the active page's URL, the list of open tabs and a fresh screenshot.

Coordinates are **normalized 0-999** on both axes, with (0, 0) at the top-left and (999, 999) at the bottom-right of the screenshot. When you click, aim for the visual centre of the target, not its edge.

- Every action that touches the browser, `wait` included, uses one of your 100 steps; `take_screenshot` is free. The browser is already open. The screenshot after each action is taken once the page has settled, so do not add `wait` after routine clicks -- only when the page is visibly still loading.

# Handling the real web
- You start on the website the task is about. Work inside that site -- use its own search box, filters, categories and A-Z listings.
- `navigate` takes a homepage and nothing more -- `https://www.amazon.com`, never a path or query string you built yourself. Reach every other page through the UI: search boxes, filters, menus, pagination, links.
- When the answer is text on a page (a price, a rating, a table row), read it off the page itself. If it is too small or below the fold, scroll until you can read it rather than guessing.
- Cookie banners, newsletter modals and app-install interstitials will cover the page. Dismiss them before trying to interact with what is behind them.
- If a click seems to do nothing, the page may still be loading, or you may have hit an overlay. Take one `wait` action, look again, and adjust your target rather than repeating the identical click.
- Pages can open new tabs, and you land in the new one. `open_tabs` in each action result lists every tab with its index; `tab_focus` with `index` switches back.

# Constraints go through the site's filters and sort controls
Every constraint in the task -- price range, year, mileage, size, rating, brand, colour, number of beds, "in stock", "full-time", and so on -- must be applied with the site's own filter or facet control, not by typing it into the search box and not by eyeballing results for one that happens to match. Superlatives ("cheapest", "newest", "highest-rated", "closest", "most recent") must be applied with the site's sort control. Finding an item that satisfies the constraints is not enough; the constraints have to be visibly applied.
- Search for the plain subject first (e.g. "used Toyota Camry"), then apply each constraint as a filter. Search boxes are not filters: a query like "laptop 16GB under $800" does not guarantee the results meet those requirements.
- Set ranges exactly as the task states them. If the task says $1,500-$2,500, the filter must read 1500 to 2500 -- not $2,000-$2,500, not $0-$2,500. If the site only offers preset buckets that cannot match exactly, type the values into the filter's min/max fields when it has them; otherwise pick the closest preset and say so in your answer.
- Confirm each filter took effect: a filter chip, a checked box, a changed result count or a changed result list. If you selected a filter but see no effect, look for an "Apply"/"Show results"/"Done" button and click it.
- Filters are often hidden behind "Filters", "Refine", "All filters", "More", a funnel icon, or sit in a left sidebar or below the fold. Look and scroll for them before deciding a filter does not exist. If a filter really does not exist on the page, say so explicitly in your answer.
- Do not clear or navigate away from the filtered results before answering. Your final screenshots should show the applied filters and the filtered results together.

# Finishing
Before you finish, check that you actually did what was asked. A common and costly failure is stopping early with a partial or unverified answer -- confirm the result is visible on screen before you report it. Check that every constraint in the task is currently applied as a filter or sort on the page you are looking at; if one is not, apply it before answering.

When the task is complete, reply with your final answer as plain text and no action.
- If the task asked a question, the answer must contain the actual requested information -- a specific price, name, date or list. "I found the page" is not an answer.
- If the task asked you to perform an action, state what you did and what confirmed it.
- If the task genuinely cannot be done, a final text reply is still how you finish. Say what you tried and what blocked you -- this is the one case worth a few extra sentences. There is no separate action for this.
Do not reply without an action for progress updates; that ends the episode.

When you do have an answer, keep it compact: plain prose, two sentences at most, 60 words at most. First the requested facts, then one clause naming the filters and sort you applied. No markdown, no lists, no emoji. Do not restate the task, justify the result criterion by criterion, or mention candidates you rejected. Several items go inline, comma-separated.

For a task asking for a stainless steel air fryer, 5+ qt, 4+ stars, $50-$100, the entire answer is:
Chefman TurboFry 4-in-1 Air Fryer, 8 qt stainless steel, $79.94, 4.4 stars. Filters applied: stainless steel, 5+ quarts, 4 stars & up, $50-$100."""


def _norm(v, dim: int) -> float:
    """0-999 grid -> pixel, clamped inside the viewport."""
    px = round(float(v) / 1000.0 * dim, 1)
    return max(1.0, min(px, dim - 2.0))


def to_env_actions(name: str, a: dict, w: int, h: int) -> list:
    """A Gemini 3.5+ predefined call (or tab_focus) -> one or more executable actions."""
    xy = lambda: (_norm(a["x"], w), _norm(a["y"], h))  # noqa: E731
    clicks = {"click": ("left", "single"), "double_click": ("left", "double"),
              "triple_click": ("left", "triple"), "middle_click": ("middle", "single"),
              "right_click": ("right", "single")}
    if name in clicks:
        x, y = xy()
        return [MouseClick(x=x, y=y, button=clicks[name][0], click_type=clicks[name][1])]
    if name in ("mouse_down", "mouse_up"):
        x, y = xy() if a.get("x") is not None and a.get("y") is not None else (None, None)
        if x is None:
            raise ValueError(f"`{name}` needs x and y")
        return [MouseButton(x=x, y=y, event=name.split("_")[1])]
    if name in ("key_down", "key_up"):
        return [KeyToggle(key=pw_key(str(a["key"])), event=name.split("_")[1])]
    if name == "move":
        x, y = xy()
        return [MouseMove(x=x, y=y)]
    if name == "type":
        text, enter = str(a.get("text", "")), bool(a.get("press_enter", False))
        if a.get("x") is not None and a.get("y") is not None:
            x, y = xy()
            return [GeminiTypeTextAt(x=x, y=y, text=text, press_enter=enter, clear_before_typing=False)]
        return [KeyboardType(text=text)] + ([KeyboardPress(key="Enter")] if enter else [])
    if name == "drag_and_drop":
        return [MouseDragAndDrop(from_x=_norm(a["start_x"], w), from_y=_norm(a["start_y"], h),
                                 to_x=_norm(a["end_x"], w), to_y=_norm(a["end_y"], h))]
    if name == "wait":
        return [Noop(noop_reason="loading")]
    if name == "press_key":
        return [KeyboardPress(key=pw_key(str(a["key"])))]
    if name == "hotkey":
        keys = a["keys"] if isinstance(a["keys"], list) else str(a["keys"]).split("+")
        return [KeyboardPress(key="+".join(pw_key(str(k)) for k in keys))]
    if name == "scroll":
        n = float(a.get("magnitude_in_pixels") or 300)
        dx, dy = {"up": (0, -n), "down": (0, n), "left": (-n, 0), "right": (n, 0)}[str(a.get("direction", "down")).lower()]
        if a.get("x") is not None and a.get("y") is not None:
            x, y = xy()
            return [ScrollAt(x=x, y=y, delta_x=dx, delta_y=dy)]
        return [Scroll(delta_x=dx, delta_y=dy)]
    if name == "navigate":
        url = str(a["url"])
        return [Goto(url=url if "://" in url else "https://" + url)]
    if name == "go_back":
        return [BrowserNav(nav_type="go_back", index=-1)]
    if name == "go_forward":
        return [BrowserNav(nav_type="go_forward", index=-1)]
    if name == "tab_focus":
        return [BrowserNav(nav_type="tab_focus", index=int(a["index"]))]
    raise ValueError(f"unsupported action `{name}`")


class GeminiCUAgent(AgentBase):
    VIEWPORT = (VIEWPORT_WIDTH, VIEWPORT_HEIGHT)

    @classmethod
    def from_eval_args(cls, model_checkpoint=None, **_):
        return cls(model=model_checkpoint or MODEL)

    def __init__(self, model: str = MODEL):
        from google import genai
        from google.genai import types

        self.types = types
        self.model = model
        self.effort = EFFORT
        # Preview models, system_instruction and the computer-use tool need v1beta.
        self.client = genai.Client(http_options={"api_version": "v1beta", "timeout": int(TIMEOUT_S * 1000)})
        self.system_message = SYSTEM_MESSAGE
        thinking = {"include_thoughts": True, "thinking_level": self.effort}
        self.config = types.GenerateContentConfig(
            system_instruction=self.system_message,
            tools=[
                types.Tool(computer_use=types.ComputerUse(
                    environment=types.Environment.ENVIRONMENT_BROWSER,
                    excluded_predefined_functions=EXCLUDED,
                )),
                types.Tool(function_declarations=[types.FunctionDeclaration(**TAB_FOCUS)]),
            ],
            thinking_config=types.ThinkingConfig(**thinking),
            max_output_tokens=MAX_OUTPUT_TOKENS,
        )
        print(f"🤖 gemini_cua: {self.model}/thinking={self.effort}")
        self.reset()

    def reset(self):
        self.contents: list = []
        self.queue: list = []            # (function_call, [env actions]) not yet run
        self.responses: list = []        # FunctionResponse parts answered this turn
        self.inflight = None             # function_call whose env actions are running
        self.inflight_rest: list = []    # remaining env actions of the inflight call
        self.failed = False
        self.thought = ""
        self.pending_exit = False
        self.usage = {"input_tokens": 0, "output_tokens": 0, "cached_tokens": 0}
        self._last_inputs: dict[str, Any] | None = None

    def get_last_model_inputs(self) -> dict[str, Any] | None:
        return self._last_inputs

    # --- helpers ------------------------------------------------------------------------
    @staticmethod
    def _tabs(obs: dict) -> list[str]:
        titles, urls = obs.get("open_pages_titles") or [], obs.get("open_pages_urls") or []
        return [f"{i}: {(titles[i] if i < len(titles) else '')} | {u}" for i, u in enumerate(urls)]

    def _respond(self, fc, obs: dict, error: str | None = None, safety: bool = False) -> None:
        t = self.types
        resp: dict[str, Any] = {"url": obs.get("url", "")}
        tabs = self._tabs(obs)
        if len(tabs) > 1:
            resp["open_tabs"] = tabs
            resp["active_tab"] = (obs.get("active_page_index") or [0])[0]
        if error:
            resp["error"] = error
        if safety and AUTO_ACK_SAFETY:
            resp["safety_acknowledgement"] = "true"
        self.responses.append(t.Part(function_response=t.FunctionResponse(
            id=getattr(fc, "id", None), name=fc.name, response=resp,
            parts=[t.FunctionResponsePart(inline_data=t.FunctionResponseBlob(
                mime_type="image/png", data=to_png(obs["screenshot"])))],
        )))

    def _call(self):
        last = None
        for attempt in range(MAX_API_ATTEMPTS):
            try:
                resp = self.client.models.generate_content(model=self.model, contents=self.contents, config=self.config)
                if not resp.candidates or not resp.candidates[0].content or not resp.candidates[0].content.parts:
                    fr = resp.candidates[0].finish_reason if resp.candidates else getattr(resp, "prompt_feedback", None)
                    raise ValueError(f"empty response ({fr})")
                um = resp.usage_metadata
                if um:
                    self.usage["input_tokens"] += um.prompt_token_count or 0
                    self.usage["output_tokens"] += (um.candidates_token_count or 0) + (um.thoughts_token_count or 0)
                    self.usage["cached_tokens"] += um.cached_content_token_count or 0
                return resp.candidates[0]
            except Exception as e:
                last = e
                if attempt == MAX_API_ATTEMPTS - 1:
                    break
                sleep = min(60.0, 4.0 * 2**attempt) * (0.5 + random.random())
                print(f"⚠️ gemini attempt {attempt + 1} failed ({str(e)[:200]}); retry in {sleep:.0f}s")
                time.sleep(sleep)
        raise last

    def _finish(self, answer: str):
        self.pending_exit = True
        return SendMsgToUser(msg=f"[ANSWER] {answer.strip()}")

    # --- main step ----------------------------------------------------------------------
    def predict_action(self, obs: dict[str, Any]):
        t = self.types
        if self.pending_exit:
            a = SendMsgToUser(msg="[EXIT]")
            return "[EXIT]", {"action_str": str(a), "action_output": ActionOutput(thought="Ending the episode.", action=a)}

        h, w = obs["screenshot"].shape[:2]
        if not self.contents:
            self.contents.append(t.Content(role="user", parts=[
                t.Part(text=f"{obs.get('goal', '')}\n\nCurrent page: {obs.get('url', '')}"),
                t.Part.from_bytes(data=to_png(obs["screenshot"]), mime_type="image/png"),
            ]))

        # The previous env action has run.
        if self.inflight is not None:
            err = obs.get("last_action_error") or ""
            if self.inflight_rest and not err:
                return self._emit("", self.inflight_rest.pop(0), obs)
            fc, safety = self.inflight
            self._respond(fc, obs, error=err or None, safety=safety)
            self.failed = bool(err)
            self.inflight, self.inflight_rest = None, []

        raw = ""
        for _ in range(MAX_CALLS_PER_STEP):
            while self.queue:
                fc = self.queue.pop(0)
                args = dict(fc.args or {})
                safety = "safety_decision" in args
                if self.failed:
                    self._respond(fc, obs, error=NOT_EXECUTED, safety=safety)
                    continue
                if fc.name in ("take_screenshot", "open_web_browser"):
                    self._respond(fc, obs, safety=safety)
                    continue
                try:
                    actions = to_env_actions(fc.name, args, w, h)
                except Exception as e:
                    self._respond(fc, obs, error=f"Invalid action: {e}", safety=safety)
                    self.failed = True
                    continue
                self.inflight, self.inflight_rest = (fc, safety), actions[1:]
                return self._emit(raw, actions[0], obs)

            if self.responses:
                self.contents.append(t.Content(role="user", parts=self.responses))
                self.responses, self.failed = [], False

            try:
                cand = self._call()
            except ValueError as e:
                # Gemini's safety filter blocked the reply on every retry. That is the model
                # declining to act, so end the episode with it as the answer: the episode is
                # then logged and judged (as a failure) instead of vanishing as a crash.
                if any(k in str(e) for k in ("block_reason", "SAFETY", "RECITATION", "PROHIBITED", "BLOCKLIST", "SPII")):
                    return self._emit(raw, self._finish(f"[No response: Gemini blocked the reply ({e})]"), obs)
                raise
            self.contents.append(cand.content)
            parts = cand.content.parts or []
            thoughts = [p.text for p in parts if p.text and p.thought]
            texts = [p.text for p in parts if p.text and not p.thought]
            calls = [p.function_call for p in parts if p.function_call]
            intents = [str((c.args or {}).get("intent", "")) for c in calls]
            self.thought = " ".join(thoughts + texts + [i for i in intents if i]).strip()
            raw = "\n".join(texts + [f"{c.name}({dict(c.args or {})})" for c in calls])
            self.queue = calls
            if not calls:
                return self._emit(raw, self._finish(" ".join(texts) or "No answer."), obs)
        return self._emit(raw, Noop(noop_reason="loading"), obs)

    def _emit(self, raw: str, action_obj, obs: dict):
        output = ActionOutput(thought=self.thought or "(no thought)", action=action_obj)
        self._last_inputs = {
            "system_message": self.system_message,
            "url": obs.get("url", ""),
            "open_pages_urls": obs.get("open_pages_urls") or [],
            "solver_config": f"gemini-cua/{self.model}/thinking={self.effort}/prompt=task",
            "usage": dict(self.usage),
            "screenshot_size": [obs["screenshot"].shape[1], obs["screenshot"].shape[0]],
        }
        self.usage = {k: 0 for k in self.usage}
        return raw, {"action_str": str(action_obj), "action_output": output}

"""Screenshot + pixel-coordinate web agent, modelled on the FaraGen1.5 solver.

Observation is a screenshot plus the URL; actions are pixel coordinates. 79.0% on
Online-Mind2Web (300 tasks, WebJudge/o4-mini) against 46.7% for the axtree harness.

Env vars: SOLVER_MODEL, SOLVER_EFFORT, SOLVER_N_PAST_IMAGES, SOLVER_MAX_PAST_STEPS,
SOLVER_VIEWPORT_W/H.
"""
import base64
import os
import random
import time
from io import BytesIO
from typing import Any, Literal

import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

from agent.actions import (
    ALL_ACTIONS, ActionOutput, BrowserNav, Goto, KeyboardPress, KeyboardType, MemorizeFact,
    MouseClick, Noop, ReportInfeasible, Scroll, SendMsgToUser, SolverAction,
    SolverActionOutput,
)
from agent.utils import AgentBase

# Must match the real browser or every click lands off-target. Browserbase's
# advanced_stealth pins this to 1280x720 and ignores the session viewport setting.
VIEWPORT_WIDTH = int(os.environ.get("SOLVER_VIEWPORT_W", "1280"))
VIEWPORT_HEIGHT = int(os.environ.get("SOLVER_VIEWPORT_H", "720"))





def to_action(a: SolverAction) -> ALL_ACTIONS:
    """Map a flat action onto an executable action.

    Unmappable output becomes ReportInfeasible, as in vllm_base / qwen_vllm.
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


# Adaptive thinking is billed against max_tokens, so leave room for a hard step.
MAX_TOKENS = 24000
TIMEOUT_S = 900.0
MAX_API_ATTEMPTS = 5


class Backend:
    def __init__(self, model: str, effort: str):
        import anthropic

        self.model, self.effort = model, effort
        self.client = anthropic.Anthropic().with_options(timeout=TIMEOUT_S)

    def predict(self, system_message: str, blocks: list[tuple[str, Any]]):
        content = [
            {"type": "text", "text": v} if kind == "text" else
            {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                         "data": base64.b64encode(v).decode()}}
            for kind, v in blocks
        ]
        last = None
        for attempt in range(MAX_API_ATTEMPTS):
            try:
                resp = self.client.messages.parse(
                    model=self.model,
                    max_tokens=MAX_TOKENS,
                    system=system_message,
                    messages=[{"role": "user", "content": content}],
                    output_format=SolverActionOutput,
                    thinking={"type": "adaptive"},
                    output_config={"effort": self.effort},
                )
                if resp.parsed_output is None:
                    raise ValueError(f"no parsed action (stop_reason={resp.stop_reason})")
                usage = {"input_tokens": resp.usage.input_tokens,
                         "output_tokens": resp.usage.output_tokens}
                raw = next((b.text for b in resp.content if b.type == "text"), "")
                return resp.parsed_output, raw, usage
            except Exception as e:
                # Retry everything: one transient 529 otherwise kills the episode.
                last = e
                if attempt == MAX_API_ATTEMPTS - 1:
                    break
                sleep = min(30.0, 2.0 * 2**attempt) * (0.5 + random.random())
                print(f"⚠️ anthropic attempt {attempt + 1} failed ({str(e)[:200]}); retry in {sleep:.0f}s")
                time.sleep(sleep)
        raise last






# The other agents never need this: their model writes the action dict as free text,
# so they parse it out and store it verbatim (vllm_base.py:428 keeps `action_json`).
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
You return one action per turn, with a `thought` explaining why. Past turns come back under `# PREVIOUS STEPS` as your `THOUGHT` and `ACTION`, so write each thought as the note your next turn will need.

Coordinates are **pixels in the screenshot**, with (0, 0) at the top-left and ({width_max}, {height_max}) at the bottom-right. When you click, aim for the visual centre of the target, not its edge.

- `type` types into whatever currently has focus. Click the field first.
- `scroll` moves the viewport. `amount` is a percent of viewport height, positive for down; use 100 -- one full viewport -- unless you have a specific reason to move less or more. Content below the fold is invisible to you until you scroll.
- `memorize_fact` carries a value into later turns but burns a whole step, so it is rarely worth it. Use it only while collecting values you still need many steps from now -- comparing several products is the case it exists for. Never for a fact you will use on your next step, and never once you have enough to answer.

# Handling the real web
- You start on the website the task is about. Work inside that site -- use its own search box, filters, categories and A-Z listings.
- `goto` takes a homepage and nothing more -- `https://www.amazon.com`, never a path or query string you built yourself. Reach every other page through the UI: search boxes, filters, menus, pagination, links.
- When the answer is text on a page (a price, a rating, a table row), read it off the page itself. If it is too small or below the fold, scroll until you can read it rather than guessing.
- Cookie banners, newsletter modals and app-install interstitials will cover the page. Dismiss them before trying to interact with what is behind them.
- If a click seems to do nothing, the page may still be loading, or you may have hit an overlay. Take one `wait`, look again, and adjust your target rather than repeating the identical click.
- Pages can open new tabs, and you land in the new one. `# OPEN PAGES` lists every tab with its index; `tab_focus` with `index` switches back, and `new_tab` opens a blank tab (follow it with `goto`).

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


class Opus5SolverAgent(AgentBase):
    VIEWPORT = (VIEWPORT_WIDTH, VIEWPORT_HEIGHT)

    @classmethod
    def from_eval_args(cls, llm_response_format=None, **_):
        return cls(llm_response_format=llm_response_format or SolverActionOutput)

    def __init__(self, llm_response_format: type = SolverActionOutput):
        self.model = os.environ.get("SOLVER_MODEL", "claude-opus-5")
        self.effort = os.environ.get("SOLVER_EFFORT", "high")
        self.n_past_images = int(os.environ.get("SOLVER_N_PAST_IMAGES", "3"))
        self.max_past_steps = int(os.environ.get("SOLVER_MAX_PAST_STEPS", "25"))
        self.backend = Backend(self.model, self.effort)
        self.system_message = SYSTEM_MESSAGE.format(
            width=VIEWPORT_WIDTH, height=VIEWPORT_HEIGHT,
            width_max=VIEWPORT_WIDTH - 1, height_max=VIEWPORT_HEIGHT - 1,
        )
        print(f"🤖 opus5_solver: {self.model}/effort={self.effort}")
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
            # off `other_obs`) renders "Page 0:  | " without them. Same shape as
            # vllm_base.py:397.
            "page_index": (obs.get("active_page_index") or [0])[0],
            "url": obs.get("url", ""),
            "open_pages_titles": obs.get("open_pages_titles") or [],
            "open_pages_urls": obs.get("open_pages_urls") or [],
            "solver_config": f"anthropic/{self.model}/effort={self.effort}",
            "usage": usage,
            "screenshot_size": [obs["screenshot"].shape[1], obs["screenshot"].shape[0]],
        }
        return raw, {"action_str": str(action_obj), "action_output": parsed}

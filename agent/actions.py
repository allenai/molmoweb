import json
import re
from typing import Any, ClassVar, Literal, Union

from pydantic import BaseModel, Field, field_validator, model_serializer


NOOP_WAIT_MS = 5000


class Click(BaseModel):
    bid: str = Field(description="The id of the html element to click on.")
    button: Literal["left", "right", "middle"] = Field(
        description="The mouse button to click with."
    )
    click_type: Literal["single", "double"] = Field(
        description="The type of click to perform."
    )

    @property
    def name(self):
        return "click" if self.click_type == "single" else "dblclick"

    def __str__(self) -> str:
        return f"{self.name}(bid={self.bid!r}, button={self.button!r})"

    def describe(self, axtree: dict | None = None, extra_element_properties: dict | None = None) -> str:
        bid_str = f"element with bid={self.bid}"
        if axtree:
            node = _get_node_from_bid(self.bid, axtree)
            if node:
                bid_str = _node2str(node)
        clickable = False
        if extra_element_properties and self.bid in extra_element_properties:
            clickable = extra_element_properties[self.bid].get("clickable", False)
        suffix = "clickable" if clickable else "not clickable"
        return f"{self.button} {self.name} on {bid_str} ({suffix})"


class MouseClick(BaseModel):
    x: float = Field(..., description="The x coordinate in pixels on the viewport.")
    y: float = Field(..., description="The y coordinate in pixels on the viewport.")
    button: Literal["left", "right", "middle"] = Field(
        default="left", description="The mouse button to click with."
    )
    click_type: Literal["single", "double", "triple"] = Field(
        default="single", description="The type of click to perform."
    )

    @property
    def name(self) -> str:
        return {
            "single": "mouse_click", "double": "mouse_dblclick", "triple": "mouse_tplclick",
        }[self.click_type]

    def __str__(self) -> str:
        return f"{self.name}(x={self.x!r}, y={self.y!r}, button={self.button!r})"

    def describe(self, **_) -> str:
        kind = "" if self.click_type == "single" else f"{self.click_type} "
        return f"{self.button} {kind}click at (x={self.x}, y={self.y})"


class MouseMove(BaseModel):
    name: ClassVar[str] = "mouse_move"
    x: float = Field(..., description="The x coordinate in pixels.")
    y: float = Field(..., description="The y coordinate in pixels.")

    def __str__(self) -> str:
        return f"{self.name}(x={self.x!r}, y={self.y!r})"

    def describe(self, **_) -> str:
        return f"move mouse to (x={self.x}, y={self.y})"


class HoverAt(BaseModel):
    name: ClassVar[str] = "hover_at"
    x: float = Field(..., description="The x coordinate in pixels.")
    y: float = Field(..., description="The y coordinate in pixels.")
    duration: float = Field(default=1.0, description="Duration in seconds to hover.")

    def __str__(self) -> str:
        return f"{self.name}(x={self.x!r}, y={self.y!r}, duration={self.duration!r})"

    def describe(self, **_) -> str:
        return f"hover at (x={self.x}, y={self.y}) for {self.duration}s"


class Scroll(BaseModel):
    name: ClassVar[str] = "scroll"
    delta_x: int = Field(description="Pixels to scroll horizontally. Positive=right, negative=left.")
    delta_y: int = Field(description="Pixels to scroll vertically. Positive=down, negative=up.")

    @field_validator("delta_x", "delta_y", mode="before")
    @classmethod
    def _round_to_whole_pixels(cls, v: Any) -> Any:
        """Agents scroll in normalized units, so the scaled pixel delta needs rounding."""
        try:
            return round(float(v))
        except (TypeError, ValueError):
            return v

    def __str__(self) -> str:
        return f"{self.name}(delta_x={self.delta_x!r}, delta_y={self.delta_y!r})"

    def describe(self, **_) -> str:
        if self.delta_x == 0:
            d = "down" if self.delta_y > 0 else "up"
            return f"scroll {d} by {abs(self.delta_y)} pixels"
        elif self.delta_y == 0:
            d = "right" if self.delta_x > 0 else "left"
            return f"scroll {d} by {abs(self.delta_x)} pixels"
        return f"scroll ({self.delta_x}, {self.delta_y}) pixels"


class ScrollAt(BaseModel):
    name: ClassVar[str] = "scroll_at"
    x: float = Field(description="X coordinate in pixels to scroll at.")
    y: float = Field(description="Y coordinate in pixels to scroll at.")
    delta_x: float = Field(description="Pixels to scroll horizontally.")
    delta_y: float = Field(description="Pixels to scroll vertically.")

    def __str__(self) -> str:
        return f"{self.name}(x={self.x!r}, y={self.y!r}, delta_x={self.delta_x!r}, delta_y={self.delta_y!r})"

    def describe(self, **_) -> str:
        if self.delta_x == 0:
            d = "down" if self.delta_y > 0 else "up"
            return f"at ({self.x}, {self.y}), scroll {d} by {abs(self.delta_y)} pixels"
        elif self.delta_y == 0:
            d = "right" if self.delta_x > 0 else "left"
            return f"at ({self.x}, {self.y}), scroll {d} by {abs(self.delta_x)} pixels"
        return f"at ({self.x}, {self.y}), scroll ({self.delta_x}, {self.delta_y}) pixels"


class MouseDragAndDrop(BaseModel):
    name: ClassVar[str] = "mouse_drag_and_drop"
    from_x: float = Field(..., description="X pixel to start drag.")
    from_y: float = Field(..., description="Y pixel to start drag.")
    to_x: float = Field(..., description="X pixel to release drag.")
    to_y: float = Field(..., description="Y pixel to release drag.")

    def __str__(self) -> str:
        return f"{self.name}(from_x={self.from_x!r}, from_y={self.from_y!r}, to_x={self.to_x!r}, to_y={self.to_y!r})"

    def describe(self, **_) -> str:
        return f"drag from ({self.from_x}, {self.from_y}) to ({self.to_x}, {self.to_y})"


class KeyboardType(BaseModel):
    name: ClassVar[str] = "keyboard_type"
    text: str = Field(description="The text to type.")

    def __str__(self) -> str:
        return f"{self.name}(text={self.text!r})"

    def describe(self, **_) -> str:
        return f"type {self.text!r}"


class KeyboardPress(BaseModel):
    name: ClassVar[str] = "keyboard_press"
    key: str = Field(description="The key to press, e.g. 'Enter', 'Escape', 'Control+L'.")

    def __str__(self) -> str:
        return f"{self.name}(key={self.key!r})"

    def describe(self, **_) -> str:
        return f"press {self.key} key"


class SelectAll(BaseModel):
    name: ClassVar[str] = "keyboard_press"
    key: Literal["ControlOrMeta+a"] = Field("ControlOrMeta+a")

    def __str__(self) -> str:
        return f"{self.name}(key={self.key!r})"

    def describe(self, **_) -> str:
        return "select all content"


class GeminiTypeTextAt(BaseModel):
    name: ClassVar[str] = "gemini_type_text_at"
    x: float = Field(description="X pixel coordinate to type at.")
    y: float = Field(description="Y pixel coordinate to type at.")
    text: str = Field(description="The text to type.")
    press_enter: bool = Field(default=True)
    clear_before_typing: bool = Field(default=True)

    def __str__(self) -> str:
        return f"{self.name}(x={self.x!r}, y={self.y!r}, text={self.text!r}, press_enter={self.press_enter!r}, clear_before_typing={self.clear_before_typing!r})"

    def describe(self, **_) -> str:
        parts = [f"type {self.text!r} at ({self.x}, {self.y})"]
        if self.clear_before_typing:
            parts.append("after clearing field")
        if self.press_enter:
            parts.append("then press Enter")
        return " ".join(parts)


class Goto(BaseModel):
    name: ClassVar[str] = "goto"
    url: str = Field(description="The url to navigate to.")

    def __str__(self) -> str:
        return f"{self.name}(url={self.url!r})"

    def describe(self, **_) -> str:
        return f"go to {self.url}"


class Noop(BaseModel):
    name: ClassVar[str] = "noop"
    noop_reason: Literal["loading", "captcha", "unsupported_keypress", "retrying_after_api_error"] = Field(
        description="Reason for no-op."
    )

    def __str__(self) -> str:
        return f"{self.name}(wait_ms={NOOP_WAIT_MS})"

    def describe(self, **_) -> str:
        if self.noop_reason == "loading":
            return "wait for page to finish loading"
        elif self.noop_reason == "captcha":
            return "wait for captcha to be solved"
        return f"noop({self.noop_reason})"


class FindInPage(BaseModel):
    """Open the injected find-in-page overlay (headless Chrome has no find bar)."""
    name: ClassVar[str] = "find_in_page"

    def __str__(self) -> str:
        return f"{self.name}()"

    def describe(self, **_) -> str:
        return "open find-in-page"


class SendMsgToUser(BaseModel):
    name: ClassVar[str] = "send_msg_to_user"
    msg: str = Field(description="The message to send to the user.")

    def __str__(self) -> str:
        return f"{self.name}(text={self.msg!r})"

    def describe(self, **_) -> str:
        return f"send message to user: {self.msg!r}"


class MemorizeFact(BaseModel):
    """Record a fact in the agent's own memory. Does not touch the browser."""
    name: ClassVar[str] = "memorize_fact"
    fact: str = Field(description="The fact to remember for later steps.")

    def __str__(self) -> str:
        return f"{self.name}(fact={self.fact!r})"

    def describe(self, **_) -> str:
        return f"memorize fact: {self.fact!r}"


class AskUserQuestion(BaseModel):
    """Surface a clarifying question to the user. Does not touch the browser."""
    name: ClassVar[str] = "ask_user_question"
    question: str = Field(description="The question to ask the user.")

    def __str__(self) -> str:
        return f"{self.name}(question={self.question!r})"

    def describe(self, **_) -> str:
        return f"ask the user: {self.question!r}"


class ReportInfeasible(BaseModel):
    name: ClassVar[str] = "report_infeasible"
    infeasibility_reason: str = Field(description="Reason why the task is infeasible.")

    def __str__(self) -> str:
        return f"{self.name}(reason={self.infeasibility_reason!r})"

    def describe(self, **_) -> str:
        return f"task infeasible: {self.infeasibility_reason}"


class BrowserNav(BaseModel):
    name: ClassVar[str] = "browser_nav"
    nav_type: Literal["go_back", "go_forward", "new_tab", "tab_focus"] = Field(
        description="Browser navigation type."
    )
    index: int = Field(description="Tab index for tab_focus, -1 otherwise.")

    def __str__(self) -> str:
        if self.nav_type == "tab_focus":
            return f"{self.nav_type}(index={self.index})"
        return f"{self.nav_type}()"

    def describe(self, **_) -> str:
        if self.nav_type == "go_back":
            return "go back to previous page"
        elif self.nav_type == "go_forward":
            return "go forward to next page"
        elif self.nav_type == "new_tab":
            return "open a new blank tab"
        return f"switch to tab {self.index}"


class MouseButton(BaseModel):
    """Press or release the left mouse button at a point and keep it that way (Gemini mouse_down/mouse_up)."""
    name: ClassVar[str] = "mouse_button"
    x: float = Field(description="X pixel coordinate.")
    y: float = Field(description="Y pixel coordinate.")
    event: Literal["down", "up"] = Field(description="Press or release.")

    def __str__(self) -> str:
        return f"mouse_{self.event}(x={self.x!r}, y={self.y!r})"

    def describe(self, **_) -> str:
        return f"mouse {self.event} at (x={self.x}, y={self.y})"


class KeyToggle(BaseModel):
    """Press or release a key and keep it that way (Gemini key_down/key_up)."""
    name: ClassVar[str] = "key_toggle"
    key: str = Field(description="Playwright key name.")
    event: Literal["down", "up"] = Field(description="Press or release.")

    def __str__(self) -> str:
        return f"key_{self.event}(key={self.key!r})"

    def describe(self, **_) -> str:
        return f"key {self.event} {self.key}"


class OpenWebRLToolCalls(BaseModel):
    """All `<tool_call>`s of one OpenWebRL model turn, executed in order within one env
    step by utils/envs/openwebrl_executor.py (agent/openwebrl_vllm.py).

    The executor writes each call's feedback into `tool_responses` and sets `terminated`
    when the last call is a successful `done`; it then also sets `msg` to
    "[ANSWER] <response>", which is where the judges read the final answer.
    """
    name: ClassVar[str] = "openwebrl_tool_calls"
    calls: list[dict] = Field(default_factory=list, description="[{name, args}] in execution order.")
    msg: str | None = Field(default=None, description="[ANSWER] message once `done` terminates.")
    tool_responses: list[dict] = Field(default_factory=list)
    terminated: bool = False

    @model_serializer(mode="wrap")
    def _drop_empty_msg(self, handler):
        # benchmarks.evaluate.read_trajectory treats any "msg" key as a message.
        data = handler(self)
        if isinstance(data, dict) and data.get("msg") is None:
            data.pop("msg", None)
        return data

    def __str__(self) -> str:
        return f"{self.name}({json.dumps(self.calls, ensure_ascii=False)})"

    def describe(self, **_) -> str:
        if not self.calls:
            return "no executable tool call"
        return "; ".join(f"{c.get('name')}({json.dumps(c.get('args'), ensure_ascii=False)})" for c in self.calls)


ALL_ACTIONS = Union[
    Click, MouseClick, MouseMove, HoverAt, MouseDragAndDrop,
    Scroll, ScrollAt, KeyboardType, KeyboardPress, GeminiTypeTextAt,
    SelectAll, Goto, Noop, BrowserNav, SendMsgToUser, ReportInfeasible,
    MemorizeFact, AskUserQuestion, FindInPage, MouseButton, KeyToggle, OpenWebRLToolCalls,
]

AXTREE_ACTIONS = Union[
    Click, Scroll, KeyboardType, KeyboardPress, SelectAll,
    Goto, Noop, BrowserNav, SendMsgToUser, ReportInfeasible,
]


class ActionOutput(BaseModel):
    thought: str = Field(description="The reasoning behind the action.")
    action: ALL_ACTIONS = Field(description="The action to take.")

    @property
    def name(self):
        return self.action.name

    @property
    def params(self):
        return self.action.model_dump()

    def to_str(self) -> str:
        return str(self.action)

    def describe(self, axtree: dict | None = None, extra_element_properties: dict | None = None) -> str:
        return self.action.describe(axtree=axtree, extra_element_properties=extra_element_properties)


class AxtreeActionOutput(ActionOutput):
    """ActionOutput restricted to bid-based actions (for structured output parsing)."""
    action: AXTREE_ACTIONS = Field(description="The action to take.")  # type: ignore


class SolverAction(BaseModel):
    """Flat action for the GLM-5.3-Flash screenshot agent (agent/glm53_flash_agent.py).

    One model with an action_type enum rather than a union of per-action models:
    Anthropic compiles response schemas into a decoding grammar and rejects large ones,
    and a 15-variant union degenerated mid-generation.
    """
    action_type: Literal[
        "click", "double_click", "right_click", "type", "key", "scroll",
        "goto", "go_back", "new_tab", "tab_focus", "memorize_fact", "wait", "answer",
    ] = Field(description="Which action to perform.")
    x: float | None = Field(None, description="X pixel, for click / double_click / right_click.")
    y: float | None = Field(None, description="Y pixel, for click / double_click / right_click.")
    value: str | None = Field(
        None,
        description=(
            "The single string this action needs: the text for `type`, the key or chord "
            "for `key` (e.g. 'Enter', 'ControlOrMeta+a'), a homepage URL for `goto` "
            "(e.g. 'https://www.amazon.com' -- never a path or query string), the fact for "
            "`memorize_fact` (rare -- only a value you must still be holding many steps "
            "from now), or your final answer for `answer` (plain prose, one or two "
            "sentences, 50 words at most, no markdown or lists)."
        ),
    )
    amount: int | None = Field(
        None,
        description=(
            "How far to scroll, for `scroll`, as a percent of viewport height: 100 = one "
            "full viewport. Positive scrolls down. Defaults to 100."
        ),
    )
    index: int | None = Field(None, description="Page index to switch to, for `tab_focus`.")


class SolverActionOutput(BaseModel):
    """ActionOutput shape for the screenshot solver (for structured output parsing)."""
    thought: str = Field(description="Why you are taking this action.")
    action: SolverAction


# Axtree helpers for Click.describe()

def _node2str(node):
    role = node["role"]["value"]
    name = node["name"]["value"]
    if name == "":
        return role
    return f"{role} '{name}'"


def _get_node_from_bid(bid, axtree):
    for node in axtree.get("nodes", []):
        if node.get("molmoweb_id") == bid:
            return node
    return None


def get_node_properties(bid, axtree):
    node = _get_node_from_bid(bid, axtree)
    if node is None:
        return None
    return dict(role=node["role"]["value"], value=node["name"]["value"])

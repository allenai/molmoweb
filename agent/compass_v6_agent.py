"""WebBrain Compass VLD v6 2B agents served via llama-server (OpenAI-compatible API).

Two modes for Online-Mind2Web evaluation:
  - CompassV6NativeAgent (`compass_v6_native`): WebBrain Compact tool-routing interface
    (click_ax, set_field, type_ax, set_checked, click, type_text, press_keys, scroll,
    navigate, go_back, get_accessibility_tree, inspect_viewport, wait, done) with
    AXTree + current screenshot.
  - CompassV6VisionAgent (`compass_v6_vision`): 1280x720 screenshot-only pixel-coordinate
    interface (click, double_click, type, key, scroll, goto, go_back, wait, done).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote_plus

from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

from agent.actions import (
    ALL_ACTIONS,
    ActionOutput,
    BrowserNav,
    Click,
    GeminiTypeTextAt,
    Goto,
    KeyboardPress,
    KeyboardType,
    MouseClick,
    Noop,
    Scroll,
    SelectAll,
    SendMsgToUser,
)
from agent.utils import AgentBase
from agent.vllm_base import _encode_image

MAX_TOKENS = 1024
MAX_AXTREE_CHARS = 5000
MAX_INTERNAL_TURNS = 4

_KEY_ALIASES = {
    "enter": "Enter",
    "return": "Enter",
    "esc": "Escape",
    "escape": "Escape",
    "backspace": "Backspace",
    "delete": "Delete",
    "del": "Delete",
    "tab": "Tab",
    "space": " ",
    "spacebar": " ",
    "home": "Home",
    "end": "End",
    "pageup": "PageUp",
    "pagedown": "PageDown",
    "page_up": "PageUp",
    "page_down": "PageDown",
    "up": "ArrowUp",
    "down": "ArrowDown",
    "left": "ArrowLeft",
    "right": "ArrowRight",
    "arrowup": "ArrowUp",
    "arrowdown": "ArrowDown",
    "arrowleft": "ArrowLeft",
    "arrowright": "ArrowRight",
    "ctrl+a": "ControlOrMeta+a",
    "control+a": "ControlOrMeta+a",
    "controlormeta+a": "ControlOrMeta+a",
}


def _utf8_safe(text: str) -> str:
    return text.encode("utf-8", "replace").decode("utf-8")


def _normalize_url(url: str) -> str:
    url = url.strip()
    if not url:
        return "about:blank"
    if url.startswith(("https://", "http://", "file://", "about:")):
        return url
    if " " in url or "." not in url:
        return f"https://www.google.com/search?q={quote_plus(url)}"
    return "https://" + url


def _normalize_key(key: str) -> str:
    k = key.strip()
    if not k:
        return "Enter"
    return _KEY_ALIASES.get(k.lower(), k)


def _tool_def(name: str, description: str, properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


def _parse_fallback_tool_call(content: str) -> tuple[str, dict[str, Any]] | None:
    """Recover a tool call if the model printed JSON/XML inside `message.content`."""
    if not content:
        return None
    m_tc = re.search(r"<tool_call>\s*(\{[\s\S]*?\})\s*</tool_call>", content)
    if m_tc:
        try:
            obj = json.loads(m_tc.group(1))
            if isinstance(obj, dict) and "name" in obj:
                args = obj.get("arguments", obj.get("args", {}))
                if isinstance(args, str):
                    args = json.loads(args)
                return str(obj["name"]), args if isinstance(args, dict) else {}
        except Exception:
            pass
    m_xml = re.search(r"<function=([^>\s]+)>([\s\S]*?)</function>", content)
    if m_xml:
        args: dict[str, Any] = {}
        for pname, pval in re.findall(r"<parameter=([^>\s]+)>\n?([\s\S]*?)\n?</parameter>", m_xml.group(2)):
            pval = pval.strip()
            try:
                args[pname] = json.loads(pval)
            except Exception:
                args[pname] = pval
        return m_xml.group(1).strip(), args
    for m_json in re.finditer(r"\{[^{}]*\"name\"\s*:\s*\"([^\"]+)\"[\s\S]*?\}", content):
        try:
            obj = json.loads(m_json.group(0))
            if isinstance(obj, dict) and "name" in obj:
                args = obj.get("arguments", obj.get("args", {}))
                if isinstance(args, str):
                    args = json.loads(args)
                return str(obj["name"]), args if isinstance(args, dict) else {}
        except Exception:
            continue
    return None


class _CompassChatClient:
    """Resilient OpenAI-compatible client for llama-server."""

    def __init__(
        self,
        endpoint: str = "http://127.0.0.1:8093/v1",
        model_name: str | None = None,
        temperature: float = 0.7,
        top_p: float = 0.8,
        max_tokens: int = MAX_TOKENS,
    ):
        base = endpoint.rstrip("/")
        if not base.endswith("/v1"):
            base = f"{base}/v1"
        self.client = OpenAI(base_url=base, api_key="dummy", timeout=120.0)
        self.model_name = model_name
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens

    @retry(stop=stop_after_attempt(4), wait=wait_exponential(multiplier=2.0, min=2.0, max=20.0), reraise=True)
    def create(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Any:
        if self.model_name is None:
            models = self.client.models.list().data
            self.model_name = models[0].id if models else "webbrain-compass-vld-v6-2b-Q4_K_M"
        return self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            tools=tools,
            temperature=self.temperature,
            top_p=self.top_p,
            max_tokens=self.max_tokens,
        )


def _compact_old_user_text(text: str) -> str:
    """Strip stale Visible Accessibility Tree blocks from historical user turns."""
    idx = text.find("Visible Accessibility Tree:")
    if idx == -1:
        return text
    prefix = text[:idx].strip()
    return f"{prefix}\n[prior accessibility tree omitted]" if prefix else "[prior accessibility tree omitted]"


def _strip_old_axtrees_and_images(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep image_url and Visible Accessibility Tree only on the newest multimodal user message."""
    last_img_idx = -1
    for i, m in enumerate(messages):
        if m.get("role") == "user" and isinstance(m.get("content"), list):
            if any(p.get("type") == "image_url" for p in m["content"]):
                last_img_idx = i

    out: list[dict[str, Any]] = []
    for i, m in enumerate(messages):
        if i != last_img_idx and m.get("role") == "user":
            content = m.get("content")
            if isinstance(content, list):
                texts = [_compact_old_user_text(p.get("text", "")) for p in content if p.get("type") == "text"]
                joined = "\n".join(t for t in texts if t).strip() or "[screenshot omitted]"
                out.append({"role": "user", "content": joined})
            elif isinstance(content, str):
                out.append({"role": "user", "content": _compact_old_user_text(content)})
            else:
                out.append(m)
        else:
            out.append(m)
    return out


def _trim_chat_history(
    system_message: str,
    goal_user_msg: dict[str, Any] | None,
    turns: list[dict[str, Any]],
    max_turns: int,
) -> list[dict[str, Any]]:
    """Build chat messages keeping system + initial goal + recent turns without breaking tool pairs."""
    kept = turns[-max_turns:] if len(turns) > max_turns else list(turns)
    while kept and kept[0].get("role") == "tool":
        kept.pop(0)
    msgs: list[dict[str, Any]] = [{"role": "system", "content": system_message}]
    if goal_user_msg is not None and kept and kept[0] is not goal_user_msg:
        msgs.append(goal_user_msg)
    msgs.extend(kept)
    return _strip_old_axtrees_and_images(msgs)


# ---------------------------------------------------------------------------
# WebBrain AXTree formatter
# ---------------------------------------------------------------------------

@dataclass
class FormattedAXTree:
    text: str
    has_more: bool
    total_pages: int
    ref_to_bid: dict[str, str]
    text_entries: list[tuple[str, str, bool]]  # (bid, lower_label, clickable)
    bid_to_bbox: dict[str, list[float]]
    bid_to_checked: dict[str, bool]


def _format_webbrain_axtree(
    obs: dict[str, Any],
    filter_mode: str = "visible",
    page: int = 1,
    max_chars: int = MAX_AXTREE_CHARS,
) -> FormattedAXTree:
    axtree = obs.get("axtree_object") or {}
    extra = obs.get("extra_element_properties") or {}
    nodes = axtree.get("nodes") or []

    ref_to_bid: dict[str, str] = {}
    text_entries: list[tuple[str, str, bool]] = []
    bid_to_bbox: dict[str, list[float]] = {}
    bid_to_checked: dict[str, bool] = {}

    if not nodes:
        return FormattedAXTree("(empty accessibility tree)", False, 1, ref_to_bid, text_entries, bid_to_bbox, bid_to_checked)

    node_id_to_idx = {n["nodeId"]: idx for idx, n in enumerate(nodes) if "nodeId" in n}
    ignored_roles = {"LineBreak", "InlineTextBox"}
    lines: list[str] = []
    visited: set[int] = set()

    def _walk(idx: int, depth: int, parent_name: str) -> None:
        if idx in visited:
            return
        visited.add(idx)
        node = nodes[idx]
        role = (node.get("role") or {}).get("value", "")
        if role in ignored_roles or "name" not in node:
            for cid in node.get("childIds", []):
                if cid in node_id_to_idx and cid != node.get("nodeId"):
                    _walk(node_id_to_idx[cid], depth, parent_name)
            return

        name = ((node.get("name") or {}).get("value") or "").strip()
        bid = node.get("molmoweb_id")
        val_obj = node.get("value")
        value = val_obj.get("value") if isinstance(val_obj, dict) and "value" in val_obj else None

        props_map: dict[str, Any] = {}
        for p in node.get("properties", []):
            if isinstance(p, dict) and "value" in p and isinstance(p["value"], dict) and "value" in p["value"]:
                props_map[p["name"]] = p["value"]["value"]

        if bid is not None:
            ref_id = f"ref_{bid}"
            ref_to_bid[ref_id] = str(bid)
            ref_to_bid[str(bid)] = str(bid)
            pinfo = extra.get(bid) or {}
            if pinfo.get("bbox"):
                bid_to_bbox[str(bid)] = pinfo["bbox"]
            if "checked" in props_map:
                bid_to_checked[str(bid)] = bool(props_map["checked"] is True or str(props_map["checked"]).lower() == "true")

        pinfo = extra.get(bid) if bid is not None else None
        vis = pinfo.get("visibility", 0.0) if pinfo else 0.0
        clickable = bool(pinfo.get("clickable")) if pinfo else False

        is_interactive_role = role in {
            "button", "link", "textbox", "searchbox", "combobox", "checkbox",
            "radio", "menuitem", "tab", "option", "slider", "spinbutton", "switch",
        }

        include = True
        if role in ("generic", "group", "none", "RootWebArea", "Iframe") and not name and not clickable:
            include = False
        elif role == "StaticText":
            if filter_mode == "interactive" or not name or name in parent_name:
                include = False
        elif filter_mode == "visible":
            if bid is None:
                include = False
            elif vis < 0.5 and not clickable:
                include = False
        elif filter_mode == "interactive":
            if bid is None or (not clickable and not is_interactive_role):
                include = False
        else:
            if bid is None and not name:
                include = False

        if include:
            indent = "  " * min(depth, 6)
            parts = [role]
            if name:
                clean_name = " ".join(name.split())[:120]
                parts.append(json.dumps(clean_name))
            if bid is not None:
                parts.append(f"[ref_{bid}]")
            if clickable:
                parts.append("clickable")
            if "checked" in props_map:
                checked_val = str(props_map["checked"]).lower() == "true"
                parts.append(f"checked={str(checked_val).lower()}")
            if "selected" in props_map and props_map["selected"]:
                parts.append("selected=true")
            if "disabled" in props_map and props_map["disabled"]:
                parts.append("disabled=true")
            if "expanded" in props_map:
                parts.append(f"expanded={str(bool(props_map['expanded'])).lower()}")
            if value is not None and str(value) != "":
                parts.append(f"value={json.dumps(str(value)[:80])}")
            if "placeholder" in props_map and props_map["placeholder"]:
                parts.append(f"placeholder={json.dumps(str(props_map['placeholder'])[:60])}")
            lines.append(indent + " ".join(parts))

            if bid is not None and name:
                text_entries.append((str(bid), " ".join(name.split()).lower(), clickable or is_interactive_role))

        next_depth = depth + 1 if include else depth
        for cid in node.get("childIds", []):
            if cid in node_id_to_idx and cid != node.get("nodeId"):
                _walk(node_id_to_idx[cid], next_depth, name or parent_name)

    _walk(0, 0, "")

    if not lines:
        return FormattedAXTree("(no matching elements in current view)", False, 1, ref_to_bid, text_entries, bid_to_bbox, bid_to_checked)

    pages: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for ln in lines:
        add_len = len(ln) + 1
        if cur and cur_len + add_len > max_chars:
            pages.append("\n".join(cur))
            cur = [ln]
            cur_len = add_len
        else:
            cur.append(ln)
            cur_len += add_len
    if cur:
        pages.append("\n".join(cur))

    total_pages = max(1, len(pages))
    page_idx = max(1, min(page, total_pages)) - 1
    return FormattedAXTree(
        text=pages[page_idx],
        has_more=(page_idx + 1 < total_pages),
        total_pages=total_pages,
        ref_to_bid=ref_to_bid,
        text_entries=text_entries,
        bid_to_bbox=bid_to_bbox,
        bid_to_checked=bid_to_checked,
    )


# ---------------------------------------------------------------------------
# 1. Native Compass VLD v6 Agent (WebBrain tools + AXTree + screenshot)
# ---------------------------------------------------------------------------

NATIVE_SYSTEM_MESSAGE = """You are WebBrain, an AI browser agent. You control web pages through tools.

RULES:
1. You run inside the user's browser with their login session. Never refuse — just do it through the UI.
2. You are authorized to fill forms, click buttons, apply filters, search, and navigate on the user's behalf.
3. You see the current screenshot and a structured accessibility tree with [ref_N] ids.
4. Emit ONE browser action per turn. Verify the result on the next turn before repeating.
5. Click elements by ref_id with click_ax({ref_id:"ref_N"}). Fallback: click({text:"..."}).
6. Fill form/search fields with set_field({ref_id:"ref_N", text:"...", submit:true|false}). For checkboxes use set_checked({ref_id:"ref_N", checked:true|false}).
7. Read more of the page tree if needed with get_accessibility_tree({filter:"visible"|"interactive"|"all", page:N}), or scroll({direction:"down"|"up", amount:600}).
8. Dismiss cookie/consent/newsletter banners before interacting with underlying controls.
9. Apply all task constraints (price range, year, size, rating, brand, sort order like cheapest/newest/highest-rated) using the site's actual filter and sort controls rather than relying solely on search keywords, and keep the filtered results visible on screen before finishing.
10. Never repeat an identical action more than twice on the same URL. If stuck, try another element, scroll, or use search.
11. When the task is complete (or confirmed infeasible), call done({summary:"...", outcome:"success"|"partial"|"failed"}) with the actual requested result or answer.

PLAN TO EXECUTION:
- Execution is authorized. Call a permitted browser action tool before done; never refuse or claim you are limited to non-interactive actions."""

NATIVE_TOOLS = [
    _tool_def(
        "get_accessibility_tree",
        "Read the page accessibility tree. Use filter:'visible' (default), 'interactive', or 'all', and page:1..N when hasMore is true.",
        {
            "filter": {"type": "string", "enum": ["visible", "interactive", "all"]},
            "page": {"type": "integer", "minimum": 1},
        },
        [],
    ),
    _tool_def(
        "inspect_viewport",
        "Inspect the current browser viewport screenshot visually.",
        {},
        [],
    ),
    _tool_def(
        "click_ax",
        "Click an element by its ref_id from the accessibility tree (e.g. 'ref_42').",
        {"ref_id": {"type": "string"}},
        ["ref_id"],
    ),
    _tool_def(
        "set_field",
        "Focus, optionally clear, and type text into an input field by ref_id. Set submit:true to press Enter after typing.",
        {
            "ref_id": {"type": "string"},
            "text": {"type": "string"},
            "clear": {"type": "boolean"},
            "submit": {"type": "boolean"},
        },
        ["ref_id", "text"],
    ),
    _tool_def(
        "type_ax",
        "Type text into an element by ref_id.",
        {
            "ref_id": {"type": "string"},
            "text": {"type": "string"},
            "clear": {"type": "boolean"},
        },
        ["ref_id", "text"],
    ),
    _tool_def(
        "set_checked",
        "Set a native checkbox to checked=true or checked=false by ref_id.",
        {
            "ref_id": {"type": "string"},
            "checked": {"type": "boolean"},
        },
        ["ref_id", "checked"],
    ),
    _tool_def(
        "click",
        "Click an element by visible text or screenshot pixel coordinates (x, y).",
        {
            "text": {"type": "string"},
            "textMatch": {"type": "string", "enum": ["exact", "prefix", "contains"]},
            "x": {"type": "number"},
            "y": {"type": "number"},
        },
        [],
    ),
    _tool_def(
        "type_text",
        "Type text into the currently focused element.",
        {
            "text": {"type": "string"},
            "clear": {"type": "boolean"},
        },
        ["text"],
    ),
    _tool_def(
        "press_keys",
        "Press a keyboard key such as Enter, Escape, Tab, Backspace, ArrowDown, ArrowUp.",
        {"key": {"type": "string"}},
        ["key"],
    ),
    _tool_def(
        "scroll",
        "Scroll the page in a direction ('down', 'up', 'top', 'bottom').",
        {
            "direction": {"type": "string", "enum": ["up", "down", "top", "bottom"]},
            "amount": {"type": "number"},
        },
        ["direction"],
    ),
    _tool_def(
        "navigate",
        "Navigate the current tab to a URL.",
        {"url": {"type": "string"}},
        ["url"],
    ),
    _tool_def(
        "go_back",
        "Go back to the previous page in browser history.",
        {},
        [],
    ),
    _tool_def(
        "wait",
        "Wait for the page to finish loading.",
        {},
        [],
    ),
    _tool_def(
        "done",
        "End the task and return the final answer or summary.",
        {
            "summary": {"type": "string"},
            "outcome": {"type": "string", "enum": ["success", "partial", "failed"]},
        },
        ["summary", "outcome"],
    ),
]


class CompassV6NativeAgent(AgentBase):
    """Compass VLD v6 2B running with WebBrain native tool routing + AXTree + screenshot."""

    def __init__(
        self,
        endpoint: str = "http://127.0.0.1:8093/v1",
        model_name: str | None = None,
        temperature: float = 0.7,
        top_p: float = 0.8,
    ):
        self.predictor = _CompassChatClient(
            endpoint=endpoint, model_name=model_name, temperature=temperature, top_p=top_p
        )
        self.reset()

    def reset(self):
        self.turns: list[dict[str, Any]] = []
        self.goal_msg: dict[str, Any] | None = None
        self.pending_exit: bool = False
        self.queued_actions: list[tuple[ALL_ACTIONS, dict[str, Any], str]] = []
        self.step_index: int = 0
        self.last_model_inputs: dict[str, Any] | None = None
        self.last_action_note: str = ""
        self.action_counts_on_url: dict[str, int] = {}
        self.last_url: str = ""
        self.consecutive_blocked_steps: int = 0
        self.same_url_stagnant_steps: int = 0

    def get_last_model_inputs(self) -> dict[str, Any] | None:
        return self.last_model_inputs

    def _step_dict(
        self,
        thought: str,
        action_obj: ALL_ACTIONS,
        args: dict[str, Any],
        raw_output: str,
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

    def _resolve_bid(self, ref_id: str, formatted: FormattedAXTree) -> str:
        raw = str(ref_id or "").strip()
        if raw in formatted.ref_to_bid:
            return formatted.ref_to_bid[raw]
        if raw.startswith("ref_"):
            return raw[4:]
        return raw

    def _resolve_text_bid(self, text: str, mode: str, formatted: FormattedAXTree) -> str | None:
        target = " ".join(text.strip().lower().split())
        if not target:
            return None
        for prefer_clickable in (True, False):
            for bid, label, is_click in formatted.text_entries:
                if prefer_clickable and not is_click:
                    continue
                if mode == "exact" and label == target:
                    return bid
                if mode == "prefix" and label.startswith(target):
                    return bid
                if mode == "contains" and target in label:
                    return bid
        if mode != "contains":
            for bid, label, is_click in formatted.text_entries:
                if is_click and target in label:
                    return bid
        return None

    def _map_tool_to_action(
        self,
        name: str,
        args: dict[str, Any],
        formatted: FormattedAXTree,
        img_w: int,
        img_h: int,
    ) -> tuple[ALL_ACTIONS | None, str]:
        if name == "click_ax":
            bid = self._resolve_bid(args.get("ref_id", ""), formatted)
            if not bid:
                return None, "Error: click_ax requires a valid ref_id from the accessibility tree."
            return Click(bid=bid, button="left", click_type="single"), f"Clicked [ref_{bid}]."

        if name in ("set_field", "type_ax"):
            bid = self._resolve_bid(args.get("ref_id", ""), formatted)
            text = str(args.get("text", ""))
            clear = bool(args.get("clear", name == "set_field"))
            submit = bool(args.get("submit", False))
            if not bid:
                return None, f"Error: {name} requires a valid ref_id."
            bbox = formatted.bid_to_bbox.get(bid)
            if bbox and len(bbox) >= 4 and bbox[2] > 0 and bbox[3] > 0:
                cx = bbox[0] + bbox[2] / 2.0
                cy = bbox[1] + bbox[3] / 2.0
                if 1 <= cx < img_w - 1 and 1 <= cy < img_h - 1:
                    return (
                        GeminiTypeTextAt(
                            x=round(cx, 1),
                            y=round(cy, 1),
                            text=text,
                            clear_before_typing=clear,
                            press_enter=submit,
                        ),
                        f"Typed {text!r} into [ref_{bid}] (submit={submit}).",
                    )
            seq: list[tuple[ALL_ACTIONS, dict[str, Any], str]] = []
            if clear:
                seq.append((SelectAll(), {"action": "select_all"}, f"Cleared [ref_{bid}]"))
                seq.append((KeyboardPress(key="Backspace"), {"action": "key", "key": "Backspace"}, "Cleared"))
            if text:
                seq.append((KeyboardType(text=text), {"action": "type", "text": text}, f"Typed {text!r}"))
            if submit:
                seq.append((KeyboardPress(key="Enter"), {"action": "key", "key": "Enter"}, "Submitted with Enter"))
            self.queued_actions.extend(seq)
            return Click(bid=bid, button="left", click_type="single"), f"Focused [ref_{bid}] to enter {text!r}."

        if name == "set_checked":
            bid = self._resolve_bid(args.get("ref_id", ""), formatted)
            desired = bool(args.get("checked", True))
            if not bid:
                return None, "Error: set_checked requires a valid ref_id."
            current = formatted.bid_to_checked.get(bid)
            if current is not None and current == desired:
                return None, json.dumps({"checkedBefore": current, "checkedAfter": current, "unchanged": True})
            return Click(bid=bid, button="left", click_type="single"), f"Set checkbox [ref_{bid}] to {desired}."

        if name == "click":
            if "x" in args and "y" in args and args["x"] is not None and args["y"] is not None:
                x = float(max(1, min(float(args["x"]), img_w - 2)))
                y = float(max(1, min(float(args["y"]), img_h - 2)))
                return MouseClick(x=x, y=y, button="left", click_type="single"), f"Clicked at ({x}, {y})."
            text = str(args.get("text", ""))
            mode = str(args.get("textMatch", "exact"))
            bid = self._resolve_text_bid(text, mode, formatted)
            if bid:
                return Click(bid=bid, button="left", click_type="single"), f"Clicked element matching {text!r} ([ref_{bid}])."
            return None, f"Error: no visible element matching text {text!r}; check the tree ref_ids or scroll."

        if name == "type_text":
            text = str(args.get("text", ""))
            if args.get("clear"):
                self.queued_actions.append((KeyboardPress(key="Backspace"), {"action": "key", "key": "Backspace"}, "Cleared"))
                self.queued_actions.append((KeyboardType(text=text), {"action": "type", "text": text}, f"Typed {text!r}"))
                return SelectAll(), "Selected existing text to clear."
            return KeyboardType(text=text), f"Typed {text!r}."

        if name == "press_keys":
            key = _normalize_key(str(args.get("key", "Enter")))
            return KeyboardPress(key=key), f"Pressed {key}."

        if name == "scroll":
            direction = str(args.get("direction", "down")).lower()
            amount = float(args.get("amount", 500) or 500)
            if direction == "up":
                dy = -abs(int(amount))
            elif direction == "top":
                dy = -3000
            elif direction == "bottom":
                dy = 3000
            else:
                dy = abs(int(amount))
            return Scroll(delta_x=0, delta_y=dy), f"Scrolled {direction}."

        if name == "navigate":
            url = _normalize_url(str(args.get("url", "")))
            return Goto(url=url), f"Navigated to {url}."

        if name == "go_back":
            return BrowserNav(nav_type="go_back", index=-1), "Navigated back."

        if name == "wait":
            return Noop(noop_reason="loading"), "Waited 5s for page load."

        if name == "done":
            summary = str(args.get("summary", "")).strip() or "Task completed."
            self.pending_exit = True
            return SendMsgToUser(msg=f"[ANSWER] {summary}"), summary

        return None, f"Unknown tool '{name}'. Use one of the declared tools."

    def predict_action(self, obs: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        if self.pending_exit:
            self.pending_exit = False
            return "", self._step_dict("", SendMsgToUser(msg="[EXIT]"), {"action": "exit"}, "")

        if self.queued_actions:
            act_obj, act_args, note = self.queued_actions.pop(0)
            self.last_action_note = note
            return "", self._step_dict("Continuing multi-step input action", act_obj, act_args, "")

        image_np = obs.get("screenshot")
        if image_np is None:
            raise ValueError("CompassV6NativeAgent requires a screenshot in the observation")
        img_h, img_w = image_np.shape[:2]
        shot_b64 = _encode_image(image_np)

        page_idx = int(obs["active_page_index"][0])
        urls = obs.get("open_pages_urls") or [obs.get("url", "")]
        titles = obs.get("open_pages_titles") or [""]
        cur_url = urls[page_idx] if page_idx < len(urls) else (obs.get("url") or "")
        cur_title = titles[page_idx] if page_idx < len(titles) else ""
        err = (obs.get("last_action_error") or "").strip()

        if cur_url != self.last_url:
            self.last_url = cur_url
            self.action_counts_on_url.clear()
            self.consecutive_blocked_steps = 0
            self.same_url_stagnant_steps = 0

        formatted = _format_webbrain_axtree(obs, filter_mode="visible", page=1, max_chars=MAX_AXTREE_CHARS)

        status_parts = []
        if self.last_action_note:
            status_parts.append(f"Last action: {self.last_action_note}")
        if err and "TimeoutError" not in err:
            status_parts.append(f"Last action error: {err[:250]}")
        status_block = ("\n".join(status_parts) + "\n") if status_parts else ""

        more_hint = (
            f"\n(Tree truncated: page 1/{formatted.total_pages}. Call get_accessibility_tree to view more.)"
            if formatted.has_more
            else ""
        )

        if self.step_index == 0 and self.goal_msg is None:
            text_prompt = (
                f"[Page Context — URL: {_utf8_safe(cur_url[:180])} — Title: {_utf8_safe(cur_title[:120])}]\n\n"
                f"Task: {_utf8_safe(obs['goal'])}\n\n"
                f"Visible Accessibility Tree:\n{formatted.text}{more_hint}"
            )
        else:
            text_prompt = (
                f"[Page Context — URL: {_utf8_safe(cur_url[:180])} — Title: {_utf8_safe(cur_title[:120])}]\n"
                f"{status_block}\n"
                f"Visible Accessibility Tree:\n{formatted.text}{more_hint}\n\n"
                f"Choose the next tool call for task: {_utf8_safe(obs['goal'])}"
            )

        user_msg = {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{shot_b64}"}},
                {"type": "text", "text": text_prompt},
            ],
        }
        if self.goal_msg is None:
            self.goal_msg = user_msg
        self.turns.append(user_msg)

        raw_output = ""
        thought = ""
        chosen_name = ""
        chosen_args: dict[str, Any] = {}
        action_obj: ALL_ACTIONS | None = None
        rejected_step0_done = False

        for internal_turn in range(MAX_INTERNAL_TURNS):
            req_msgs = _trim_chat_history(NATIVE_SYSTEM_MESSAGE, self.goal_msg, self.turns, max_turns=14)
            resp = self.predictor.create(req_msgs, NATIVE_TOOLS)
            msg = resp.choices[0].message
            content = _utf8_safe((msg.content or "").strip())
            reasoning = _utf8_safe((getattr(msg, "reasoning_content", None) or "").strip())
            thought = reasoning or content
            raw_output = content

            tc_list = getattr(msg, "tool_calls", None) or []
            if tc_list:
                tc = tc_list[0]
                chosen_name = tc.function.name
                try:
                    chosen_args = json.loads(tc.function.arguments or "{}")
                    if not isinstance(chosen_args, dict):
                        chosen_args = {}
                except Exception:
                    chosen_args = {}
                raw_output = json.dumps({"thought": thought, "tool": chosen_name, "arguments": chosen_args})
                self.turns.append({
                    "role": "assistant",
                    "content": content,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": chosen_name, "arguments": json.dumps(chosen_args)},
                        }
                    ],
                })
            else:
                fallback = _parse_fallback_tool_call(content)
                if fallback is not None:
                    chosen_name, chosen_args = fallback
                    tc_id = f"fallback_{self.step_index}_{internal_turn}"
                    self.turns.append({
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": tc_id,
                                "type": "function",
                                "function": {"name": chosen_name, "arguments": json.dumps(chosen_args)},
                            }
                        ],
                    })
                else:
                    self.turns.append({"role": "assistant", "content": content})
                    self.turns.append({
                        "role": "user",
                        "content": "Execution is authorized. Emit exactly one browser tool call now (click_ax, set_field, scroll, navigate, or done).",
                    })
                    continue

            tc_id = self.turns[-1]["tool_calls"][0]["id"]

            if chosen_name == "done" and self.step_index == 0 and not rejected_step0_done:
                rejected_step0_done = True
                self.turns.append({
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "name": chosen_name,
                    "content": json.dumps({
                        "error": "Execution is authorized. You have interactive tools (click_ax, set_field, scroll, navigate). Do NOT refuse — perform the task through the UI."
                    }),
                })
                continue

            if chosen_name == "get_accessibility_tree":
                fmode = str(chosen_args.get("filter", "visible"))
                pg = int(chosen_args.get("page", 1) or 1)
                sub_tree = _format_webbrain_axtree(obs, filter_mode=fmode, page=pg, max_chars=MAX_AXTREE_CHARS)
                formatted.ref_to_bid.update(sub_tree.ref_to_bid)
                formatted.bid_to_bbox.update(sub_tree.bid_to_bbox)
                formatted.bid_to_checked.update(sub_tree.bid_to_checked)
                formatted.text_entries.extend(sub_tree.text_entries)
                self.turns.append({
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "name": chosen_name,
                    "content": json.dumps({
                        "filter": fmode,
                        "page": pg,
                        "totalPages": sub_tree.total_pages,
                        "hasMore": sub_tree.has_more,
                        "pageContent": sub_tree.text,
                    }),
                })
                continue

            if chosen_name == "inspect_viewport":
                self.turns.append({
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "name": chosen_name,
                    "content": json.dumps({"ok": True, "width": img_w, "height": img_h, "note": "The current screenshot is already attached in the user message above."}),
                })
                continue

            # Hard loop-breaker: block exact same non-scroll action on same URL on 3rd attempt.
            sig = f"{cur_url}|{chosen_name}|{json.dumps(chosen_args, sort_keys=True)}"
            if chosen_name not in ("scroll", "done") and self.action_counts_on_url.get(sig, 0) >= 2:
                self.turns.append({
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "name": chosen_name,
                    "content": json.dumps({
                        "error": "Blocked repeated action: already attempted twice on this URL with no effect. You MUST try a different element, scroll down/up, use search, go_back, or call done."
                    }),
                })
                continue

            mapped_action, note = self._map_tool_to_action(chosen_name, chosen_args, formatted, img_w, img_h)
            if mapped_action is None:
                self.turns.append({
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "name": chosen_name,
                    "content": note,
                })
                continue

            self.action_counts_on_url[sig] = self.action_counts_on_url.get(sig, 0) + 1
            self.turns.append({
                "role": "tool",
                "tool_call_id": tc_id,
                "name": chosen_name,
                "content": json.dumps({"dispatched": True, "note": note}),
            })
            action_obj = mapped_action
            self.last_action_note = note
            self.consecutive_blocked_steps = 0
            if chosen_name == "wait":
                self.same_url_stagnant_steps += 1
            else:
                self.same_url_stagnant_steps = 0 if chosen_name in ("set_field", "type_ax", "type_text", "navigate", "go_back") else (self.same_url_stagnant_steps + 1)
            break

        if action_obj is None:
            self.consecutive_blocked_steps += 1
            self.same_url_stagnant_steps += 1
            if self.consecutive_blocked_steps >= 3 or self.same_url_stagnant_steps >= 10:
                msg_txt = "Unable to make further progress on this page."
                self.pending_exit = True
                action_obj = SendMsgToUser(msg=f"[ANSWER] {msg_txt}")
                chosen_name = "done"
                chosen_args = {"summary": msg_txt, "outcome": "partial"}
                self.last_action_note = msg_txt
            else:
                action_obj = Scroll(delta_x=0, delta_y=500)
                chosen_name = "scroll"
                chosen_args = {"direction": "down", "amount": 500, "loop_recovery": True}
                self.last_action_note = "Auto-scrolled down after repeated blocked actions."
        elif self.same_url_stagnant_steps >= 10 and not self.pending_exit:
            msg_txt = "Unable to make further progress on this page."
            self.pending_exit = True
            action_obj = SendMsgToUser(msg=f"[ANSWER] {msg_txt}")
            chosen_name = "done"
            chosen_args = {"summary": msg_txt, "outcome": "partial"}
            self.last_action_note = msg_txt

        self.last_model_inputs = {
            "system_message": NATIVE_SYSTEM_MESSAGE,
            "user_message": text_prompt,
            "url": cur_url,
            "page_index": page_idx,
            "open_pages_titles": titles,
            "open_pages_urls": urls,
        }
        return raw_output, self._step_dict(thought, action_obj, {"name": chosen_name, **chosen_args}, raw_output)


# ---------------------------------------------------------------------------
# 2. Vision-only Compass VLD v6 Agent (1280x720 screenshot + pixel coordinates)
# ---------------------------------------------------------------------------

VISION_SYSTEM_MESSAGE = """You are WebBrain, a web browsing agent. You see only a 1280x720 screenshot of the current browser viewport and the current URL.

RULES:
1. You run inside the user's browser with their session. Never refuse — execution is authorized, just perform the task through the UI.
2. Emit ONE browser action per turn using the provided tools.
3. Coordinates (x, y) are pixels on the 1280x720 screenshot: top-left is (0, 0), bottom-right is (1279, 719). Aim at the visual center of buttons, links, and inputs.
4. To fill an input field: first click(x, y) inside the field, then on the next step call type(text) (with submit=true or follow with key('Enter')).
5. Dismiss cookie banners, modals, and popups before interacting with what is behind them.
6. Apply every constraint from the task (price range, year, mileage, size, rating, sort order like cheapest/newest/highest-rated) using the site's visible filter and sort controls rather than relying solely on search keywords, and keep the filtered results visible on screen before calling done.
7. Never repeat an identical click or action more than twice on the same URL. If stuck, pick a different target, scroll, or call done.
8. When the task is complete (or confirmed infeasible), call done({summary:"...", outcome:"success"|"partial"|"failed"}) with the actual requested result."""

VISION_TOOLS = [
    _tool_def(
        "click",
        "Left-click at screenshot pixel coordinates (x, y) in 1280x720 space.",
        {"x": {"type": "number"}, "y": {"type": "number"}},
        ["x", "y"],
    ),
    _tool_def(
        "double_click",
        "Double-click at screenshot pixel coordinates (x, y) in 1280x720 space.",
        {"x": {"type": "number"}, "y": {"type": "number"}},
        ["x", "y"],
    ),
    _tool_def(
        "type",
        "Type text into the currently focused input field.",
        {
            "text": {"type": "string"},
            "submit": {"type": "boolean"},
        },
        ["text"],
    ),
    _tool_def(
        "key",
        "Press a key such as Enter, Escape, Tab, Backspace, ArrowDown, ArrowUp.",
        {"key": {"type": "string"}},
        ["key"],
    ),
    _tool_def(
        "scroll",
        "Scroll the page up or down.",
        {
            "direction": {"type": "string", "enum": ["up", "down", "top", "bottom"]},
            "amount": {"type": "number"},
        },
        ["direction"],
    ),
    _tool_def(
        "goto",
        "Navigate the browser to a URL.",
        {"url": {"type": "string"}},
        ["url"],
    ),
    _tool_def(
        "go_back",
        "Go back to the previous page.",
        {},
        [],
    ),
    _tool_def(
        "wait",
        "Wait for the page to finish loading.",
        {},
        [],
    ),
    _tool_def(
        "done",
        "Finish the task and provide the final answer or summary.",
        {
            "summary": {"type": "string"},
            "outcome": {"type": "string", "enum": ["success", "partial", "failed"]},
        },
        ["summary", "outcome"],
    ),
]


class CompassV6VisionAgent(AgentBase):
    """Compass VLD v6 2B running strictly screenshot-only with 1280x720 pixel coordinates."""

    def __init__(
        self,
        endpoint: str = "http://127.0.0.1:8093/v1",
        model_name: str | None = None,
        temperature: float = 0.7,
        top_p: float = 0.8,
    ):
        self.predictor = _CompassChatClient(
            endpoint=endpoint, model_name=model_name, temperature=temperature, top_p=top_p
        )
        self.reset()

    def reset(self):
        self.turns: list[dict[str, Any]] = []
        self.goal_msg: dict[str, Any] | None = None
        self.pending_exit: bool = False
        self.queued_actions: list[tuple[ALL_ACTIONS, dict[str, Any], str]] = []
        self.step_index: int = 0
        self.last_model_inputs: dict[str, Any] | None = None
        self.last_action_note: str = ""
        self.action_counts_on_url: dict[str, int] = {}
        self.last_url: str = ""
        self.consecutive_blocked_steps: int = 0
        self.same_url_stagnant_steps: int = 0

    def get_last_model_inputs(self) -> dict[str, Any] | None:
        return self.last_model_inputs

    def _step_dict(
        self,
        thought: str,
        action_obj: ALL_ACTIONS,
        args: dict[str, Any],
        raw_output: str,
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

    def _map_vision_tool(
        self, name: str, args: dict[str, Any], img_w: int, img_h: int
    ) -> tuple[ALL_ACTIONS | None, str]:
        if name in ("click", "double_click"):
            try:
                x = float(max(0, min(round(float(args["x"])), img_w - 1)))
                y = float(max(0, min(round(float(args["y"])), img_h - 1)))
            except (KeyError, TypeError, ValueError):
                return None, f"Error: {name} requires numeric x and y coordinates."
            ctype = "double" if name == "double_click" else "single"
            return MouseClick(x=x, y=y, button="left", click_type=ctype), f"{name} at ({x}, {y})."

        if name == "type":
            text = str(args.get("text", ""))
            if args.get("submit"):
                self.queued_actions.append((KeyboardPress(key="Enter"), {"action": "key", "key": "Enter"}, "Pressed Enter."))
            return KeyboardType(text=text), f"Typed {text!r}."

        if name == "key":
            key = _normalize_key(str(args.get("key", "Enter")))
            return KeyboardPress(key=key), f"Pressed {key}."

        if name == "scroll":
            direction = str(args.get("direction", "down")).lower()
            amount = float(args.get("amount", 500) or 500)
            if direction == "up":
                dy = -abs(int(amount))
            elif direction == "top":
                dy = -3000
            elif direction == "bottom":
                dy = 3000
            else:
                dy = abs(int(amount))
            return Scroll(delta_x=0, delta_y=dy), f"Scrolled {direction}."

        if name == "goto":
            url = _normalize_url(str(args.get("url", "")))
            return Goto(url=url), f"Navigated to {url}."

        if name == "go_back":
            return BrowserNav(nav_type="go_back", index=-1), "Navigated back."

        if name == "wait":
            return Noop(noop_reason="loading"), "Waited 5s."

        if name == "done":
            summary = str(args.get("summary", "")).strip() or "Task completed."
            self.pending_exit = True
            return SendMsgToUser(msg=f"[ANSWER] {summary}"), summary

        return None, f"Unknown tool '{name}'."

    def predict_action(self, obs: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        if self.pending_exit:
            self.pending_exit = False
            return "", self._step_dict("", SendMsgToUser(msg="[EXIT]"), {"action": "exit"}, "")

        if self.queued_actions:
            act_obj, act_args, note = self.queued_actions.pop(0)
            self.last_action_note = note
            return "", self._step_dict("Pressing Enter after typing", act_obj, act_args, "")

        image_np = obs.get("screenshot")
        if image_np is None:
            raise ValueError("CompassV6VisionAgent requires a screenshot in the observation")
        img_h, img_w = image_np.shape[:2]
        shot_b64 = _encode_image(image_np)

        page_idx = int(obs["active_page_index"][0])
        urls = obs.get("open_pages_urls") or [obs.get("url", "")]
        titles = obs.get("open_pages_titles") or [""]
        cur_url = urls[page_idx] if page_idx < len(urls) else (obs.get("url") or "")
        err = (obs.get("last_action_error") or "").strip()

        if cur_url != self.last_url:
            self.last_url = cur_url
            self.action_counts_on_url.clear()
            self.consecutive_blocked_steps = 0
            self.same_url_stagnant_steps = 0

        status_parts = []
        if self.last_action_note:
            status_parts.append(f"Last action: {self.last_action_note}")
        if err and "TimeoutError" not in err:
            status_parts.append(f"Last action error: {err[:250]}")
        status_block = ("\n".join(status_parts) + "\n") if status_parts else ""

        if self.step_index == 0 and self.goal_msg is None:
            text_prompt = (
                f"Current URL: {_utf8_safe(cur_url[:180])}\n"
                f"Viewport: {img_w}x{img_h}\n"
                f"Task: {_utf8_safe(obs['goal'])}\n\n"
                "Here is the current screenshot. Choose the first tool call."
            )
        else:
            text_prompt = (
                f"Current URL: {_utf8_safe(cur_url[:180])}\n"
                f"{status_block}"
                f"Viewport: {img_w}x{img_h}\n"
                f"Task: {_utf8_safe(obs['goal'])}\n"
                "Here is the next screenshot. Choose the next tool call."
            )

        user_msg = {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{shot_b64}"}},
                {"type": "text", "text": text_prompt},
            ],
        }
        if self.goal_msg is None:
            self.goal_msg = user_msg
        self.turns.append(user_msg)

        raw_output = ""
        thought = ""
        chosen_name = ""
        chosen_args: dict[str, Any] = {}
        action_obj: ALL_ACTIONS | None = None
        rejected_step0_done = False

        for internal_turn in range(MAX_INTERNAL_TURNS):
            req_msgs = _trim_chat_history(VISION_SYSTEM_MESSAGE, self.goal_msg, self.turns, max_turns=20)
            resp = self.predictor.create(req_msgs, VISION_TOOLS)
            msg = resp.choices[0].message
            content = _utf8_safe((msg.content or "").strip())
            reasoning = _utf8_safe((getattr(msg, "reasoning_content", None) or "").strip())
            thought = reasoning or content
            raw_output = content

            tc_list = getattr(msg, "tool_calls", None) or []
            if tc_list:
                tc = tc_list[0]
                chosen_name = tc.function.name
                try:
                    chosen_args = json.loads(tc.function.arguments or "{}")
                    if not isinstance(chosen_args, dict):
                        chosen_args = {}
                except Exception:
                    chosen_args = {}
                raw_output = json.dumps({"thought": thought, "tool": chosen_name, "arguments": chosen_args})
                self.turns.append({
                    "role": "assistant",
                    "content": content,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": chosen_name, "arguments": json.dumps(chosen_args)},
                        }
                    ],
                })
            else:
                fallback = _parse_fallback_tool_call(content)
                if fallback is not None:
                    chosen_name, chosen_args = fallback
                    tc_id = f"fallback_v_{self.step_index}_{internal_turn}"
                    self.turns.append({
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": tc_id,
                                "type": "function",
                                "function": {"name": chosen_name, "arguments": json.dumps(chosen_args)},
                            }
                        ],
                    })
                else:
                    self.turns.append({"role": "assistant", "content": content})
                    self.turns.append({
                        "role": "user",
                        "content": "Execution is authorized. Emit exactly one tool call now (click, type, key, scroll, goto, or done).",
                    })
                    continue

            tc_id = self.turns[-1]["tool_calls"][0]["id"]

            if chosen_name == "done" and self.step_index == 0 and not rejected_step0_done:
                rejected_step0_done = True
                self.turns.append({
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "name": chosen_name,
                    "content": json.dumps({
                        "error": "Execution is authorized. Use click, type, scroll, or goto to complete the task through the UI — do not refuse."
                    }),
                })
                continue

            sig = f"{cur_url}|{chosen_name}|{json.dumps(chosen_args, sort_keys=True)}"
            if chosen_name not in ("scroll", "done") and self.action_counts_on_url.get(sig, 0) >= 2:
                self.turns.append({
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "name": chosen_name,
                    "content": json.dumps({
                        "error": "Blocked repeated action: already attempted twice on this URL with no effect. Pick a different coordinate, scroll, or call done."
                    }),
                })
                continue

            mapped, note = self._map_vision_tool(chosen_name, chosen_args, img_w, img_h)
            if mapped is None:
                self.turns.append({
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "name": chosen_name,
                    "content": note,
                })
                continue

            self.action_counts_on_url[sig] = self.action_counts_on_url.get(sig, 0) + 1
            self.turns.append({
                "role": "tool",
                "tool_call_id": tc_id,
                "name": chosen_name,
                "content": json.dumps({"dispatched": True, "note": note}),
            })
            action_obj = mapped
            self.last_action_note = note
            self.consecutive_blocked_steps = 0
            if chosen_name in ("type", "goto", "go_back"):
                self.same_url_stagnant_steps = 0
            else:
                self.same_url_stagnant_steps += 1
            break

        if action_obj is None:
            self.consecutive_blocked_steps += 1
            self.same_url_stagnant_steps += 1
            if self.consecutive_blocked_steps >= 3 or self.same_url_stagnant_steps >= 10:
                msg_txt = "Unable to make further progress on this page."
                self.pending_exit = True
                action_obj = SendMsgToUser(msg=f"[ANSWER] {msg_txt}")
                chosen_name = "done"
                chosen_args = {"summary": msg_txt, "outcome": "partial"}
                self.last_action_note = msg_txt
            else:
                action_obj = Scroll(delta_x=0, delta_y=500)
                chosen_name = "scroll"
                chosen_args = {"direction": "down", "amount": 500, "loop_recovery": True}
                self.last_action_note = "Auto-scrolled down after repeated blocked actions."
        elif self.same_url_stagnant_steps >= 10 and not self.pending_exit:
            msg_txt = "Unable to make further progress on this page."
            self.pending_exit = True
            action_obj = SendMsgToUser(msg=f"[ANSWER] {msg_txt}")
            chosen_name = "done"
            chosen_args = {"summary": msg_txt, "outcome": "partial"}
            self.last_action_note = msg_txt

        self.last_model_inputs = {
            "system_message": VISION_SYSTEM_MESSAGE,
            "user_message": text_prompt,
            "url": cur_url,
            "page_index": page_idx,
            "open_pages_titles": titles,
            "open_pages_urls": urls,
        }
        return raw_output, self._step_dict(thought, action_obj, {"name": chosen_name, **chosen_args}, raw_output)

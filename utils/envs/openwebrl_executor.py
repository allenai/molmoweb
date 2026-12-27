"""Synchronous port of OpenWebRL's tool execution (openwebrl/env/web_env.py `WebEnv.step`
and `execute_single_action` + handlers, plus `BrowserbaseWebEnv.execute_single_action`'s
per-action CAPTCHA wait) onto this repo's Playwright envs.

Feedback strings, coordinate scaling (0-1000 `point_2d` -> CSS pixels of the viewport),
key validation and the post-action settle are kept identical; deviations are noted inline.
Used for the `OpenWebRLToolCalls` action emitted by agent/openwebrl_vllm.py.
"""
from __future__ import annotations

import copy
import time
from typing import Any

# openwebrl/env/config.yaml: resize_scale 1000, dpr 1, wait_timeout 10000 ms
RESIZE_SCALE = 1000
DPR = 1
WAIT_TIMEOUT_MS = 10000
DEFAULT_BROWSER_ACTUAL_VALUE_MAX_CHARS = 512


def _truncate(text: object, max_chars: int) -> str:
    from agent.openwebrl_vllm import truncate_feedback_text
    return truncate_feedback_text(text, max_chars)


# --- openwebrl/env/utils/keyboard.py validate_and_correct_key -----------------

_KEY_ALIASES = {"ctrl": "Control", "cmd": "Meta", "command": "Meta", "esc": "Escape", "return": "Enter"}
_KEY_MAPPING = {
    "accept": "Accept", "add": "Add", "alt": "Alt", "altleft": "AltLeft", "altright": "AltRight",
    "apps": "Apps", "backspace": "Backspace", "browserback": "BrowserBack",
    "browserfavorites": "BrowserFavorites", "browserforward": "BrowserForward",
    "browserhome": "BrowserHome", "browserrefresh": "BrowserRefresh",
    "browsersearch": "BrowserSearch", "browserstop": "BrowserStop", "capslock": "CapsLock",
    "clear": "Clear", "convert": "Convert", "ctrl": "Control", "ctrlleft": "ControlLeft",
    "ctrlright": "ControlRight", "decimal": "Decimal", "del": "Delete", "delete": "Delete",
    "divide": "Divide", "down": "ArrowDown", "end": "End", "enter": "Enter", "esc": "Escape",
    "escape": "Escape", "execute": "Execute",
    **{f"f{i}": f"F{i}" for i in range(1, 25)},
    "final": "Final", "fn": "Fn", "hanguel": "Hanguel", "hangul": "Hangul", "hanja": "Hanja",
    "help": "Help", "home": "Home", "insert": "Insert", "junja": "Junja", "kana": "Kana",
    "kanji": "Kanji", "launchapp1": "LaunchApp1", "launchapp2": "LaunchApp2",
    "launchmail": "LaunchMail", "launchmediaselect": "LaunchMediaSelect", "left": "ArrowLeft",
    "modechange": "ModeChange", "multiply": "Multiply", "nexttrack": "MediaTrackNext",
    "nonconvert": "NonConvert", **{f"num{i}": f"Numpad{i}" for i in range(10)},
    "numlock": "NumLock", "pagedown": "PageDown", "pageup": "PageUp", "pause": "Pause",
    "pgdn": "PageDown", "pgup": "PageUp", "playpause": "MediaPlayPause",
    "prevtrack": "MediaTrackPrevious", "print": "Print", "printscreen": "PrintScreen",
    "prntscrn": "PrintScreen", "prtsc": "PrintScreen", "prtscr": "PrintScreen",
    "return": "Enter", "right": "ArrowRight", "scrolllock": "ScrollLock", "select": "Select",
    "separator": "Separator", "shift": "Shift", "shiftleft": "ShiftLeft",
    "shiftright": "ShiftRight", "sleep": "Sleep", "space": "Space", "stop": "MediaStop",
    "subtract": "Subtract", "tab": "Tab", "up": "ArrowUp", "volumedown": "VolumeDown",
    "volumemute": "VolumeMute", "volumeup": "VolumeUp", "win": "Meta", "winleft": "MetaLeft",
    "winright": "MetaRight", "yen": "Yen", "command": "Meta", "option": "Alt",
    "optionleft": "AltLeft", "optionright": "AltRight", "control": "Control",
    "controlleft": "ControlLeft", "controlright": "ControlRight", "meta": "Meta",
    "metaleft": "MetaLeft", "metaright": "MetaRight", "arrowup": "ArrowUp",
    "arrowdown": "ArrowDown", "arrowleft": "ArrowLeft", "arrowright": "ArrowRight",
}
_LEGAL_KEYS = [
    "Alt", "Control", "Meta", "Shift", "Enter", "Tab", "Space", "Backspace", "Delete", "Escape",
    "Insert", "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "Home", "End", "PageUp",
    "PageDown", *[f"F{i}" for i in range(1, 13)], *[f"Numpad{i}" for i in range(10)],
    "NumpadAdd", "NumpadSubtract", "NumpadMultiply", "NumpadDivide", "NumpadDecimal",
    "NumpadEnter", "PrintScreen", "ScrollLock", "Pause", "CapsLock", "NumLock", "VolumeUp",
    "VolumeDown", "VolumeMute", "MediaPlayPause", "MediaStop", "MediaTrackNext",
    "MediaTrackPrevious", "Backquote", "Minus", "Equal", "Backslash", "BracketLeft",
    "BracketRight", "Semicolon", "Quote", "Comma", "Period", "Slash",
]
_LEGAL_KEYS_LOWER = {k.lower(): k for k in _LEGAL_KEYS}


def validate_and_correct_key(key: str) -> str | None:
    if len(key) == 1:
        return key
    k = key.lower()
    if k in _KEY_ALIASES:
        return _KEY_ALIASES[k]
    if k in _KEY_MAPPING:
        return _KEY_MAPPING[k]
    if k in _LEGAL_KEYS_LOWER:
        return _LEGAL_KEYS_LOWER[k]
    return None


# --- JS snippets copied from web_env.py ----------------------------------------

_ELEMENT_DESC_JS = """
({x, y}) => {
    const el = document.elementFromPoint(x, y);
    if (!el) return null;
    const tag = el.tagName.toLowerCase();
    const role = el.getAttribute('role') || '';
    const type = el.getAttribute('type') || '';
    const ariaLabel = el.getAttribute('aria-label') || '';
    const checked = typeof el.checked === 'boolean' ? el.checked : null;
    let text = (el.textContent || '').trim();
    if (text.length > 30) text = text.substring(0, 30) + '...';
    return { tag, role, type, ariaLabel, checked, text };
}
"""

_FOCUSED_DESC_JS = """() => {
    const el = document.activeElement;
    if (!el || el === document.body) return null;
    const tag = el.tagName.toLowerCase();
    const role = el.getAttribute('role') || '';
    const type = el.getAttribute('type') || '';
    const ariaLabel = el.getAttribute('aria-label') || '';
    const placeholder = el.getAttribute('placeholder') || '';
    let text = (el.textContent || '').trim();
    if (text.length > 30) text = text.substring(0, 30) + '...';
    return { tag, role, type, ariaLabel, placeholder, text };
}"""

_EDITABLE_JS = """() => { const el = document.activeElement; if (!el) return false;
    const tag = el.tagName.toLowerCase();
    if (tag === 'textarea' || tag === 'select') return true;
    if (tag === 'input') return !['button','submit','reset','checkbox','radio','file','image','range','color','hidden'].includes((el.type||'text').toLowerCase());
    return el.isContentEditable || el.getAttribute('role') === 'textbox' || el.getAttribute('role') === 'combobox' || el.getAttribute('role') === 'searchbox'; }"""

_SCROLL_AT_JS = """
({x, y, deltaX, deltaY}) => {
    let el = document.elementFromPoint(x, y);
    while (el && el !== document.body && el !== document.documentElement) {
        const style = window.getComputedStyle(el);
        const overflowY = style.overflowY;
        const overflowX = style.overflowX;
        const isScrollableY =
            (overflowY === 'auto' || overflowY === 'scroll') &&
            el.scrollHeight > el.clientHeight;
        const isScrollableX =
            (overflowX === 'auto' || overflowX === 'scroll') &&
            el.scrollWidth > el.clientWidth;
        if ((deltaY !== 0 && isScrollableY) || (deltaX !== 0 && isScrollableX)) {
            el.scrollBy(deltaX, deltaY);
            return;
        }
        el = el.parentElement;
    }
    window.scrollBy(deltaX, deltaY);
}
"""

# WebEnv.setup_dialog_interceptor: accept the native dialog, show a DOM stand-in.
_MOCK_DIALOG_JS = """
({ type, message, defaultValue, dialogId }) => {
    const existingMock = document.getElementById('mock-dialog-container');
    if (existingMock) existingMock.remove();
    const container = document.createElement('div');
    container.id = 'mock-dialog-container';
    container.style = `position: fixed; top: 0; left: 0; right: 0; bottom: 0; display: flex;
        align-items: center; justify-content: center; z-index: 99999;
        font-family: system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;`;
    const overlay = document.createElement('div');
    overlay.style = `position: absolute; top: 0; left: 0; right: 0; bottom: 0; background: rgba(0, 0, 0, 0.5); z-index: 1;`;
    const dialog = document.createElement('div');
    dialog.id = dialogId;
    dialog.style = `background: white; border-radius: 8px; box-shadow: 0 4px 23px 0 rgba(0, 0, 0, 0.2);
        padding: 20px; min-width: 320px; max-width: 90vw; position: relative; z-index: 2; overflow: hidden;`;
    const messageElement = document.createElement('div');
    messageElement.style = `margin-bottom: 20px; font-size: 14px; color: #333; line-height: 1.5; word-break: break-word;`;
    messageElement.textContent = message;
    const buttonsContainer = document.createElement('div');
    buttonsContainer.style = `display: flex; justify-content: flex-end; gap: 10px;`;
    let inputElement = null;
    if (type === 'prompt') {
        inputElement = document.createElement('input');
        inputElement.type = 'text';
        inputElement.value = defaultValue || '';
        inputElement.style = `width: 100%; padding: 10px; border: 1px solid #ddd; border-radius: 4px; margin-bottom: 15px; font-size: 14px;`;
    }
    const okButton = document.createElement('button');
    okButton.className = 'ok-button';
    okButton.textContent = 'OK';
    okButton.style = `padding: 8px 16px; background: #0d6efd; border: none; border-radius: 4px; cursor: pointer; font-size: 14px; color: white;`;
    okButton.addEventListener('click', () => { container.remove(); });
    buttonsContainer.appendChild(okButton);
    dialog.appendChild(messageElement);
    if (inputElement) dialog.appendChild(inputElement);
    dialog.appendChild(buttonsContainer);
    container.appendChild(overlay);
    container.appendChild(dialog);
    document.body.appendChild(container);
    const handleKeyDown = (e) => { if (e.key === 'Escape') { container.remove(); document.removeEventListener('keydown', handleKeyDown); } };
    document.addEventListener('keydown', handleKeyDown);
    overlay.addEventListener('click', () => { container.remove(); });
}
"""


class OpenWebRLExecutor:
    """Executes OpenWebRL tool calls on `env.page`, tracking the active tab like WebEnv.

    `env` is a utils.envs.browser_env.BrowserEnv; the executor reads env.context /
    env.page and returns the page that should be active afterwards.
    """

    def __init__(self, env):
        self.env = env
        self.context = env.context
        self.page = env.page
        self._pending_dialogs: list[tuple[Any, dict]] = []
        if not hasattr(env, "_owrl_dialog_pages"):
            env._owrl_dialog_pages = set()
        self._attach_dialog_handler(self.page)

    # -- page bookkeeping ---------------------------------------------------

    @property
    def css_size(self) -> tuple[int, int]:
        vp = None
        try:
            vp = self.page.viewport_size
        except Exception:
            pass
        if vp:
            return int(vp["width"]), int(vp["height"])
        return int(self.env.viewport_width), int(self.env.viewport_height)

    def _attach_dialog_handler(self, page) -> None:
        key = id(page)
        if key in self.env._owrl_dialog_pages:
            return
        self.env._owrl_dialog_pages.add(key)

        def intercept(dialog):
            try:
                dtype = dialog.type
                info = {
                    "type": dtype,
                    "message": dialog.message,
                    "defaultValue": dialog.default_value if dtype == "prompt" else "",
                    "dialogId": f"mock-dialog-{int(time.time() * 1000)}",
                }
                if dtype == "prompt":
                    dialog.accept(info["defaultValue"])
                else:
                    dialog.accept()
                # The DOM stand-in is injected after the action returns (calling page
                # APIs from inside a sync-Playwright event handler can deadlock); OpenWebRL
                # injects it from a fire-and-forget task, i.e. also asynchronously.
                self._pending_dialogs.append((page, info))
            except Exception:
                try:
                    dialog.dismiss()
                except Exception:
                    pass

        try:
            page.on("dialog", intercept)
        except Exception:
            pass

    def _flush_dialogs(self) -> None:
        while self._pending_dialogs:
            page, info = self._pending_dialogs.pop(0)
            try:
                if not page.is_closed():
                    page.evaluate(_MOCK_DIALOG_JS, info)
            except Exception:
                pass

    def _adopt_new_pages(self, before: list) -> None:
        """WebEnv.setup_global_page_listener: any new page becomes the active page."""
        try:
            pages = list(self.context.pages)
        except Exception:
            return
        new = [p for p in pages if p not in before]
        if not new:
            return
        page = new[-1]
        self.page = page
        try:
            page.wait_for_load_state("domcontentloaded", timeout=WAIT_TIMEOUT_MS)
        except Exception:
            pass
        self._pin_viewport(page)
        self._attach_dialog_handler(page)

    def _pin_viewport(self, page) -> None:
        # A CDP-attached browser does not apply the context viewport to new tabs; OpenWebRL's
        # paper backend (browser_use_env.py, BROWSER_USE_FORCE_VIEWPORT) pins every new page.
        try:
            page.set_viewport_size({"width": int(self.env.viewport_width), "height": int(self.env.viewport_height)})
        except Exception:
            pass

    def _settle(self, may_navigate: bool = True) -> None:
        # WebEnv._settle_after_action / _settle_until_ready (fast path, default). The
        # readiness check in browser_env.py is the same JS with the same constants.
        from utils.envs.browser_env import _settle_until_ready
        try:
            _settle_until_ready(self.page, may_navigate=may_navigate)
        except Exception:
            pass

    def _captcha_wait(self) -> None:
        fn = getattr(self.env, "_wait_for_captcha_if_needed", None)
        if fn is not None:
            try:
                fn()
            except Exception:
                pass

    # -- step ---------------------------------------------------------------

    def run(self, action) -> Any:
        """WebEnv.step: execute every call, record (tool_name, tool_response); `terminated`
        is decided by the LAST call only.

        Resumes after the calls that already have a response: Episode._env_step retries a
        failed env.step, and re-running the batch would repeat clicks and typing."""
        for call in action.calls[len(action.tool_responses):]:
            before = list(self.context.pages)
            flag, msg = self.execute_single_action(call)
            self._flush_dialogs()
            self._adopt_new_pages(before)
            self._captcha_wait()
            action.tool_responses.append({"tool_name": call.get("name"), "tool_response": msg})
            action.terminated = call.get("name") == "done" and flag
        if action.terminated:
            args = action.calls[-1].get("args") or {}
            action.msg = f"[ANSWER] {args.get('response', '')}"
        return self.page

    def execute_single_action(self, action: dict) -> tuple[bool, str]:
        action_type = action["name"]
        parameters = copy.deepcopy(action.get("args", {}))
        try:
            css_w, css_h = self.css_size
            screen_size = (css_w * DPR, css_h * DPR)
            if "point_2d" in parameters and parameters["point_2d"] is not None:
                point = parameters["point_2d"]
                if isinstance(point, list) and len(point) >= 2:
                    point[0] = point[0] / DPR
                    point[1] = point[1] / DPR
                    point[0] = point[0] / RESIZE_SCALE * screen_size[0]
                    point[1] = point[1] / RESIZE_SCALE * screen_size[1]
                    parameters["point_2d"] = point
            for coord_key in ["start_point_2d", "end_point_2d"]:
                if coord_key in parameters and parameters[coord_key] is not None:
                    point = parameters[coord_key]
                    if isinstance(point, list) and len(point) >= 2:
                        point[0] = point[0] / DPR
                        point[1] = point[1] / DPR
                        point[0] = point[0] / RESIZE_SCALE * screen_size[0]
                        point[1] = point[1] / RESIZE_SCALE * screen_size[1]
                        parameters[coord_key] = point
            handlers = {
                "click": self._click, "write": self._write, "scroll": self._scroll,
                "press_keys": self._press_keys, "wait": self._wait, "done": self._done,
                "goto_url": self._goto_url, "go_back": self._go_back, "hover": self._hover,
                "drag": self._drag, "new_tab": self._new_tab, "switch_tab": self._switch_tab,
                "close_tab": self._close_tab,
                # call_user blocks on stdin in OpenWebRL and is not in tool_list.json.
            }
            handler = handlers.get(action_type)
            if handler:
                return handler(parameters)
            return False, f"Error: Action {action_type} is not supported by the environment!"
        except Exception as e:
            return False, f"Error occurred when parsing actions in the environment: {e}"

    # -- helpers --------------------------------------------------------------

    def _element_description(self, x: float, y: float) -> str:
        try:
            info = self.page.evaluate(_ELEMENT_DESC_JS, {"x": x, "y": y})
            if not info:
                return ""
            desc = f"<{info['tag']}>"
            if info.get("type"):
                desc += f" type={info['type']}"
            if info.get("role"):
                desc += f" role={info['role']}"
            if info.get("checked") is not None:
                desc += " checked" if info["checked"] else " unchecked"
            if info.get("ariaLabel"):
                desc += f" \"{info['ariaLabel']}\""
            elif info.get("text"):
                desc += f" \"{info['text']}\""
            return desc
        except Exception:
            return ""

    def _focused_description(self) -> str:
        try:
            info = self.page.evaluate(_FOCUSED_DESC_JS)
            if not info:
                return ""
            desc = f"<{info['tag']}>"
            if info.get("type"):
                desc += f" type={info['type']}"
            if info.get("role"):
                desc += f" role={info['role']}"
            if info.get("ariaLabel"):
                desc += f" \"{info['ariaLabel']}\""
            elif info.get("placeholder"):
                desc += f" \"{info['placeholder']}\""
            elif info.get("text"):
                desc += f" \"{info['text']}\""
            return desc
        except Exception:
            return ""

    # -- handlers (web_env.py _execute_*) ----------------------------------------

    def _click(self, parameters: dict) -> tuple[bool, str]:
        try:
            point_2d = parameters.get("point_2d")
            if not point_2d or len(point_2d) != 2:
                return False, "Failed: `click` requires a valid `point_2d` [x, y]."
            x, y = point_2d[0], point_2d[1]
            clicks = parameters.get("clicks", 1)
            button = parameters.get("button", "left")

            elem_desc = self._element_description(x, y)
            pre_url = self.page.url
            pre_pages = list(self.context.pages)
            pre_tab_count = len(pre_pages)

            self.page.mouse.click(x, y, button=button, click_count=clicks)
            self._settle()
            # WebEnv's page listener has usually switched to a new tab by now.
            self._adopt_new_pages(pre_pages)

            target = f" on {elem_desc}" if elem_desc else ""
            feedback = f"Succeed: `click`{target} at ({x:.0f}, {y:.0f}) executed."
            post_url = self.page.url
            post_tab_count = len(self.context.pages)
            if post_url != pre_url:
                feedback += f" Page navigated to {post_url}."
            if post_tab_count > pre_tab_count:
                feedback += f" New tab opened (tab {post_tab_count - 1})."
            if post_url == pre_url and post_tab_count == pre_tab_count:
                feedback += " Note: no visible navigation or new tab detected."
            return True, feedback
        except Exception as e:
            return False, f"Failed: `click` execution failed: {e}"

    def _write(self, parameters: dict) -> tuple[bool, str]:
        try:
            message = parameters.get("message", "")
            if not message:
                return False, "Failed: `write` requires a non-empty `message`."
            elem_desc = self._focused_description()
            pre_url = self.page.url
            try:
                editable = self.page.evaluate(_EDITABLE_JS)
            except Exception:
                editable = True
            if not editable:
                return False, (
                    f"Failed: `write` skipped because no text field is focused"
                    f"{(' (focus is on ' + elem_desc + ')') if elem_desc else ''}. "
                    "Click on the input field first, then write."
                )
            self.page.keyboard.press("Control+A")
            self.page.keyboard.press("Backspace")
            self.page.keyboard.type(message)
            self._settle()

            target = f" into {elem_desc}" if elem_desc else ""
            feedback = f"Succeed: `write` typed \"{message}\"{target}."
            post_url = self.page.url
            if post_url != pre_url:
                feedback += f" Page navigated to {post_url}."
            try:
                actual_value = self.page.evaluate(
                    "() => document.activeElement ? (document.activeElement.value || document.activeElement.textContent || '') : ''"
                )
                if actual_value and actual_value != message:
                    displayed = _truncate(actual_value, DEFAULT_BROWSER_ACTUAL_VALUE_MAX_CHARS)
                    feedback += (
                        f" Note: the field's actual value is \"{displayed}\", "
                        "which differs from the typed text."
                    )
            except Exception:
                pass
            return True, feedback
        except Exception as e:
            return False, f"Failed: `write` execution failed: {e}"

    def _scroll(self, parameters: dict) -> tuple[bool, str]:
        try:
            direction = parameters.get("direction", "down")
            amount = parameters.get("amount", 0.5)
            amount = max(0.0, min(1.0, float(amount)))
            point_2d = parameters.get("point_2d")
            css_w, css_h = self.css_size
            if direction in ["up", "down"]:
                delta_x = 0
                delta_y = -css_h * amount if direction == "up" else css_h * amount
            else:
                delta_x = -css_w * amount if direction == "left" else css_w * amount
                delta_y = 0

            pre_scroll = self.page.evaluate("() => ({x: window.scrollX, y: window.scrollY})")
            if point_2d and len(point_2d) == 2:
                x, y = float(point_2d[0]), float(point_2d[1])
                self.page.mouse.move(x, y)
                self.page.evaluate(_SCROLL_AT_JS, {"x": x, "y": y, "deltaX": delta_x, "deltaY": delta_y})
            else:
                self.page.evaluate(f"window.scrollBy({delta_x}, {delta_y});")
            self._settle(may_navigate=False)
            target = f" at ({point_2d[0]}, {point_2d[1]})" if point_2d else ""
            feedback = f"Succeed: `scroll` {direction} by {amount:.0%}{target} executed."
            post_scroll = self.page.evaluate("() => ({x: window.scrollX, y: window.scrollY})")
            dx = post_scroll["x"] - pre_scroll["x"]
            dy = post_scroll["y"] - pre_scroll["y"]
            if abs(dx) < 1 and abs(dy) < 1 and not point_2d:
                feedback += " Note: page scroll position did not change and may be at a boundary."
            return True, feedback
        except Exception as e:
            return False, f"Failed: `scroll` execution failed: {e}"

    def _press_keys(self, parameters: dict) -> tuple[bool, str]:
        try:
            keys = parameters.get("keys", [])
            presses = parameters.get("presses", 1)
            is_hotkey = parameters.get("is_hotkey", False)
            if isinstance(keys, str):
                keys = [keys]
            if not keys:
                return False, "Failed: `press_keys` requires a non-empty `keys` list."
            legal_keys = [v for v in (validate_and_correct_key(k) for k in keys) if v]
            if not legal_keys:
                return False, f"Failed: no valid keys found in {keys}."
            pre_url = self.page.url
            if is_hotkey:
                combo = "+".join(legal_keys)
                for _ in range(presses):
                    self.page.keyboard.press(combo)
            else:
                for key in legal_keys:
                    for _ in range(presses):
                        self.page.keyboard.press(key)
                        if len(legal_keys) > 1:
                            self.page.wait_for_timeout(100)
            self._settle()
            feedback = f"Succeed: `press_keys` {legal_keys} executed."
            post_url = self.page.url
            if post_url != pre_url:
                feedback += f" Page navigated to {post_url}."
            return True, feedback
        except Exception as e:
            return False, f"Failed: `press_keys` execution failed: {e}"

    def _wait(self, parameters: dict) -> tuple[bool, str]:
        try:
            seconds = parameters.get("seconds", 3)
            self.page.wait_for_timeout(int(seconds) * 1000)
            return True, f"Succeed: waited {seconds} seconds."
        except Exception as e:
            return False, f"Failed: `wait` execution failed: {e}"

    def _done(self, parameters: dict) -> tuple[bool, str]:
        response = parameters.get("response", "")
        return True, f"Succeed: task marked as done. Response: {response}"

    def _go_back(self, parameters: dict) -> tuple[bool, str]:
        try:
            self.page.go_back(timeout=WAIT_TIMEOUT_MS)
            self._settle()
            return True, "Succeed: `go_back` executed."
        except Exception as e:
            return False, f"Failed: `go_back` execution failed: {e}"

    def _hover(self, parameters: dict) -> tuple[bool, str]:
        try:
            point_2d = parameters.get("point_2d")
            if not point_2d or len(point_2d) != 2:
                return False, "Failed: `hover` requires a valid `point_2d` [x, y]."
            x, y = float(point_2d[0]), float(point_2d[1])
            elem_desc = self._element_description(x, y)
            self.page.mouse.move(x, y)
            self.page.wait_for_timeout(2000)
            target = f" on {elem_desc}" if elem_desc else ""
            return True, f"Succeed: `hover`{target} at ({x:.0f}, {y:.0f}) executed."
        except Exception as e:
            return False, f"Failed: `hover` execution failed: {e}"

    def _drag(self, parameters: dict) -> tuple[bool, str]:
        try:
            start_point = parameters.get("start_point_2d")
            end_point = parameters.get("end_point_2d")
            steps = parameters.get("steps", 10)
            if not start_point or len(start_point) != 2:
                return False, "Failed: `drag` requires a valid `start_point_2d` [x, y]."
            if not end_point or len(end_point) != 2:
                return False, "Failed: `drag` requires a valid `end_point_2d` [x, y]."
            fx, fy = float(start_point[0]), float(start_point[1])
            tx, ty = float(end_point[0]), float(end_point[1])
            self.page.mouse.move(fx, fy)
            self.page.mouse.down(button="left")
            self.page.mouse.move(tx, ty, steps=steps)
            self.page.mouse.up(button="left")
            self.page.wait_for_timeout(500)
            return True, "Succeed: `drag` executed."
        except Exception as e:
            return False, f"Failed: `drag` execution failed: {e}"

    def _goto_url(self, parameters: dict) -> tuple[bool, str]:
        try:
            url = parameters.get("url")
            if not url:
                return False, "Failed: `goto_url` requires a non-empty `url`."
            self.page.goto(url, timeout=WAIT_TIMEOUT_MS)
            self._settle(may_navigate=False)
            return True, f"Succeed: `goto_url` navigated to {url}."
        except Exception as e:
            return False, f"Failed: `goto_url` execution failed: {e}"

    def _new_tab(self, parameters: dict) -> tuple[bool, str]:
        try:
            new_page = self.context.new_page()
            self.page = new_page
            self._pin_viewport(new_page)
            self._attach_dialog_handler(new_page)
            self.page.goto("about:blank", timeout=WAIT_TIMEOUT_MS)
            self.page.wait_for_timeout(500)
            tab_index = self.context.pages.index(self.page)
            return True, f"Succeed: `new_tab` opened blank tab (tab {tab_index})."
        except Exception as e:
            return False, f"Failed: `new_tab` execution failed: {e}"

    def _switch_tab(self, parameters: dict) -> tuple[bool, str]:
        try:
            tab_index = parameters.get("tab_index")
            if tab_index is None:
                return False, "Failed: `switch_tab` requires a `tab_index`."
            pages = self.context.pages
            if tab_index < 0 or tab_index >= len(pages):
                return False, f"Failed: `switch_tab` tab_index {tab_index} out of range (0-{len(pages) - 1})."
            self.page = pages[tab_index]
            self.page.bring_to_front()
            self.page.wait_for_timeout(500)
            return True, f"Succeed: `switch_tab` switched to tab {tab_index} ({self.page.url})."
        except Exception as e:
            return False, f"Failed: `switch_tab` execution failed: {e}"

    def _close_tab(self, parameters: dict) -> tuple[bool, str]:
        try:
            pages = self.context.pages
            if len(pages) <= 1:
                return False, "Failed: `close_tab` cannot close the last remaining tab."
            current_index = pages.index(self.page)
            self.page.close()
            remaining = self.context.pages
            new_index = min(current_index, len(remaining) - 1)
            self.page = remaining[new_index]
            self.page.bring_to_front()
            self.page.wait_for_timeout(500)
            return True, f"Succeed: `close_tab` closed tab {current_index}, now on tab {new_index}."
        except Exception as e:
            return False, f"Failed: `close_tab` execution failed: {e}"


def execute_openwebrl_tool_calls(env, action):
    """Run all calls of an OpenWebRLToolCalls action; returns the page to make active."""
    return OpenWebRLExecutor(env).run(action)

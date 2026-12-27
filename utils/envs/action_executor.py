"""
Action execution for browser environments.

All coordinate-based actions store pixel values. The executor just runs them.
Each agent is responsible for converting its own coordinate system to pixels.
"""
import time
from pathlib import Path

from agent.actions import (
    ALL_ACTIONS,
    AskUserQuestion,
    BrowserNav,
    Click,
    FindInPage,
    GeminiTypeTextAt,
    Goto,
    HoverAt,
    KeyboardPress,
    KeyboardType,
    KeyToggle,
    MemorizeFact,
    MouseButton,
    MouseClick,
    MouseDragAndDrop,
    MouseMove,
    Noop,
    ReportInfeasible,
    Scroll,
    ScrollAt,
    SendMsgToUser,
)

FIND_OVERLAY_JS = (Path(__file__).parent / "find_overlay.js").read_text()


def execute_action(page, action: ALL_ACTIONS) -> tuple[bool, str]:
    """Execute an action on a Playwright page. Returns (success, error_msg).

    All coordinate-based actions must already contain pixel values.
    """
    try:
        if isinstance(action, Click):
            return _click_by_bid(page, action)

        if isinstance(action, MouseClick):
            if action.click_type == "double":
                page.mouse.dblclick(action.x, action.y, button=action.button)
            elif action.click_type == "triple":
                page.mouse.click(action.x, action.y, button=action.button, click_count=3)
            else:
                page.mouse.click(action.x, action.y, button=action.button)
            time.sleep(1)
            return True, ""

        if isinstance(action, MouseMove):
            page.mouse.move(action.x, action.y)
            return True, ""

        if isinstance(action, MouseButton):
            page.mouse.move(action.x, action.y)
            (page.mouse.down if action.event == "down" else page.mouse.up)()
            return True, ""

        if isinstance(action, KeyToggle):
            (page.keyboard.down if action.event == "down" else page.keyboard.up)(action.key)
            return True, ""

        if isinstance(action, HoverAt):
            page.mouse.move(action.x, action.y)
            time.sleep(action.duration)
            return True, ""

        if isinstance(action, MouseDragAndDrop):
            page.mouse.move(action.from_x, action.from_y)
            page.mouse.down()
            page.mouse.move(action.to_x, action.to_y)
            page.mouse.up()
            return True, ""

        if isinstance(action, Scroll):
            page.mouse.wheel(action.delta_x, action.delta_y)
            return True, ""

        if isinstance(action, ScrollAt):
            page.mouse.move(action.x, action.y)
            page.mouse.wheel(action.delta_x, action.delta_y)
            return True, ""

        if isinstance(action, GeminiTypeTextAt):
            return _type_at(page, action)

        if isinstance(action, KeyboardType):
            page.keyboard.type(action.text)
            return True, ""

        if isinstance(action, KeyboardPress):
            page.keyboard.press(action.key)
            time.sleep(1)
            return True, ""

        if isinstance(action, FindInPage):
            page.evaluate(FIND_OVERLAY_JS)
            return True, ""

        if isinstance(action, Goto):
            page.goto(action.url, wait_until="domcontentloaded", timeout=60000)
            return True, ""

        if isinstance(action, BrowserNav):
            if action.nav_type == "go_back":
                page.go_back(timeout=30000)
            elif action.nav_type == "go_forward":
                page.go_forward(timeout=30000)
            elif action.nav_type == "new_tab":
                page.context.new_page()
            elif action.nav_type == "tab_focus":
                pages = page.context.pages
                if 0 <= action.index < len(pages):
                    pages[action.index].bring_to_front()
            return True, ""

        if isinstance(action, Noop):
            time.sleep(5)
            return True, ""

        # Agent-side bookkeeping only -- nothing to do in the browser.
        if isinstance(action, (SendMsgToUser, ReportInfeasible, MemorizeFact, AskUserQuestion)):
            return True, ""

        return False, f"Unknown action type: {type(action)}"

    except Exception as e:
        return False, str(e)


CLICK_TIMEOUT_MS = 5000


def _click_by_bid(page, action: Click) -> tuple[bool, str]:
    """Click the element carrying this bid.

    no_wait_after is essential here. Without it Playwright performs the click and then
    blocks waiting for any navigation it scheduled; on a real page that wait alone blew
    the old 500ms budget, so a click whose call log ended in "click action done" was
    reported back as a failure. Roughly half of all actions were reported failed while
    having actually succeeded, and the agent was told its click didn't work. The env
    already waits for load state after every action in BrowserEnv.step(), so there is
    nothing to gain from waiting here.
    """
    def _do(force: bool):
        elem = page.locator(f'[bid="{action.bid}"]').first
        kwargs = dict(
            button=action.button,
            timeout=CLICK_TIMEOUT_MS,
            force=force,
            no_wait_after=True,
        )
        if action.click_type == "double":
            elem.dblclick(**kwargs)
        else:
            elem.click(**kwargs)

    try:
        page.locator(f'[bid="{action.bid}"]').first.scroll_into_view_if_needed(
            timeout=CLICK_TIMEOUT_MS
        )
    except Exception:
        pass  # off-screen or detached; the click below reports the real problem

    try:
        _do(force=False)
        time.sleep(1)
        return True, ""
    except Exception:
        # Retry ignoring actionability checks: covers elements overlapped by a sticky
        # header or a banner, which are still the intended click target.
        try:
            _do(force=True)
            time.sleep(1)
            return True, ""
        except Exception as e2:
            return False, str(e2)


def _type_at(page, action: GeminiTypeTextAt) -> tuple[bool, str]:
    try:
        page.mouse.click(action.x, action.y)
        time.sleep(0.3)

        if action.clear_before_typing:
            page.keyboard.press("ControlOrMeta+a")
            time.sleep(0.05)
            page.keyboard.press("Backspace")
            time.sleep(0.05)

        if action.text:
            page.keyboard.type(action.text)
            time.sleep(0.1)

        if action.press_enter:
            page.keyboard.press("Enter")

        return True, ""
    except Exception as e:
        return False, str(e)

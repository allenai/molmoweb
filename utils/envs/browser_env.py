"""
Browser environments for web agent evaluation.

Three concrete implementations:
  - BrowserbaseEnv: connects to Browserbase (cloud, stealth proxies, CAPTCHA solving)
  - BrowserUseEnv: connects to Browser Use Cloud (cloud, stealth, residential proxies)
  - SimpleEnv: launches a local Chromium (headless or headed, no proxies)

All three share the same interface:
  env = BrowserUseEnv(start_url=..., goal=...)  # or BrowserbaseEnv(...) / SimpleEnv(...)
  obs, info = env.reset()
  obs = env.step(action)
  env.close()

Observations include screenshot, axtree, and extra_element_properties when
extract_axtree=True (default). Set extract_axtree=False for visual-only agents.
"""
import asyncio
import base64
import logging
import os
import tempfile
import time
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from io import BytesIO
from typing import Any
from weakref import WeakKeyDictionary

import numpy as np
from PIL import Image
from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
from playwright.sync_api import sync_playwright

from agent.actions import ALL_ACTIONS, BrowserNav, Goto, MouseClick, OpenWebRLToolCalls, Scroll, ScrollAt, SendMsgToUser
from utils.envs.action_executor import execute_action
from utils.axtree import extract_axtree, extract_screenshot, MarkingError, EXTRACT_OBS_MAX_TRIES

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


def _start_playwright():
    asyncio._set_running_loop(None)
    try:
        asyncio.get_event_loop()
    except RuntimeError:
        asyncio.set_event_loop(asyncio.new_event_loop())
    return sync_playwright().start()


def _wait_ready(page, timeout_ms: int = 10000):
    try:
        page.wait_for_load_state("networkidle", timeout=timeout_ms)
        return
    except PlaywrightTimeoutError:
        pass
    try:
        page.wait_for_load_state("load", timeout=timeout_ms)
    except PlaywrightTimeoutError:
        pass


# Set MOLMOWEB_FAST_BROWSER_STEP=0 to restore the old timer-based settle.
FAST_STEP = os.getenv("MOLMOWEB_FAST_BROWSER_STEP", "1").strip().lower() not in {"0", "false", "no"}
# A click's navigation starts asynchronously; without this grace the check runs against the
# document the click is about to replace and the agent gets a stale screenshot.
NAV_GRACE_MS = 500
SETTLE_MAX_MS = 3000
SETTLE_LOAD_MAX_MS = 10000
SETTLE_QUIET_MS = 300
# Older in-flight requests are long-polls or streams: ignore them, unlike networkidle.
YOUNG_REQUEST_MS = 1500

# Resolves once the page is rendered. The fetch/XHR tracker is in-page because pages that
# fill their content in after `load` (search result grids) pass every DOM check while empty.
_READY_JS = """
([maxMs, quietMs, youngMs]) => new Promise(res => {
    if (!window.__mw_ready) {
        const o = window.__mw_ready = {inflight: new Map(), seq: 0};
        const same = u => { try { const h = new URL(u, location.href).hostname;
            return h.split('.').slice(-2).join('.') === location.hostname.split('.').slice(-2).join('.'); } catch (e) { return false; } };
        const of = window.fetch;
        if (of) window.fetch = function(input) { const u = typeof input === 'string' ? input : (input && input.url) || '';
            if (!same(u)) return of.apply(this, arguments);
            const id = ++o.seq; o.inflight.set(id, performance.now());
            return of.apply(this, arguments).finally(() => o.inflight.delete(id)); };
        const oo = XMLHttpRequest.prototype.open, os = XMLHttpRequest.prototype.send;
        XMLHttpRequest.prototype.open = function(m, u) { this.__mw_same = same(u); return oo.apply(this, arguments); };
        XMLHttpRequest.prototype.send = function() { if (this.__mw_same) { const id = ++o.seq; o.inflight.set(id, performance.now());
            this.addEventListener('loadend', () => o.inflight.delete(id)); } return os.apply(this, arguments); };
    }
    const t0 = performance.now();
    let last = null, stable = 0, polls = 0;
    const lastRes = () => { const e = performance.getEntriesByType('resource'); return e.length ? e[e.length-1].responseEnd : 0; };
    const inView = el => { const r = el.getBoundingClientRect();
        return r.width > 0 && r.height > 0 && r.bottom > 0 && r.top < innerHeight && r.right > 0 && r.left < innerWidth; };
    const young = () => { const now = performance.now(); for (const t of window.__mw_ready.inflight.values()) if (now - t < youngMs) return true; return false; };
    const blocked = () => {
        if (document.readyState !== 'complete') return 'readyState';
        if (document.fonts && document.fonts.status !== 'loaded') return 'fonts';
        for (const img of document.images) if (inView(img) && !img.complete) return 'img';
        if (youngMs > 0 && young()) return 'xhr';
        if (quietMs > 0 && performance.now() - lastRes() < quietMs) return 'net';
        return null;
    };
    const sig = () => document.documentElement.scrollHeight + ':' + document.getElementsByTagName('*').length + ':' + scrollY + ':' + document.images.length;
    const tick = () => {
        polls++;
        const s = sig(); stable = (s === last) ? stable + 1 : 0; last = s;
        const why = blocked();
        if ((!why && stable >= 2) || performance.now() - t0 > maxMs)
            return res({ms: Math.round(performance.now() - t0), blocked_on: why, stable, polls});
        setTimeout(tick, 50);
    };
    tick();
})"""

# The same tracker, for documents created after the one the check first ran in.
_TRACKER_INIT_JS = (
    _READY_JS.split("const t0 = performance.now();")[0].replace(
        "([maxMs, quietMs, youngMs]) => new Promise(res => {", "(() => {"
    )
    + "})();"
)


def _settle_until_ready(page, may_navigate: bool = True) -> dict:
    """Wait until the page is rendered. Returns the in-page report, for logging."""
    t_start = time.monotonic()
    navigated = False
    if may_navigate:
        try:
            with page.expect_navigation(wait_until="commit", timeout=NAV_GRACE_MS):
                pass
            navigated = True
        except Exception:
            pass  # nothing navigated within the grace window
    try:
        page.wait_for_load_state("load", timeout=SETTLE_LOAD_MAX_MS)
    except Exception:
        pass

    t_content = time.monotonic()
    deadline = t_content + SETTLE_MAX_MS / 1000
    hard_deadline = t_content + SETTLE_LOAD_MAX_MS / 1000
    report: dict = {}
    for _ in range(12):
        remaining_ms = max(200, int((deadline - time.monotonic()) * 1000))
        try:
            report = page.evaluate(_READY_JS, [remaining_ms, SETTLE_QUIET_MS, YOUNG_REQUEST_MS])
        except Exception as e:  # document replaced mid-check: wait for the new one
            report = {"error": str(e)[:120]}
            if time.monotonic() > hard_deadline:
                break
            try:
                page.wait_for_load_state("load", timeout=max(200, int((hard_deadline - time.monotonic()) * 1000)))
            except Exception:
                pass
            deadline = min(hard_deadline, time.monotonic() + SETTLE_MAX_MS / 1000)
            continue
        # Content genuinely still arriving: keep waiting, up to the longer load cap.
        if report.get("blocked_on") in ("readyState", "xhr") and time.monotonic() < hard_deadline:
            deadline = min(hard_deadline, time.monotonic() + SETTLE_MAX_MS / 1000)
            time.sleep(0.2)
            continue
        break
    report["navigated"] = navigated
    report["nav_ms"] = int((t_content - t_start) * 1000)
    report["total_ms"] = int((time.monotonic() - t_start) * 1000)
    return report


# One session per page: attach + detach cost two extra round trips on every screenshot.
_CDP_SESSIONS: "WeakKeyDictionary" = WeakKeyDictionary()


def _fit_to_viewport(image: "Image.Image", width: int, height: int) -> "Image.Image":
    """Bring a capture back to the viewport the agent thinks it is looking at.

    The capture is viewport-anchored, so the top-left of the image is the top-left of
    the viewport whatever the page is scrolled to. Do not reach for captureScreenshot's
    `clip` here: clip is in document coordinates, so a fixed box at the origin hands the
    agent the top of the page -- or a blank frame -- once it has scrolled.
    """
    if image.size == (width, height):
        return image
    w, h = image.size
    # A retina session renders the same viewport at devicePixelRatio scale.
    if width and height and w % width == 0 and h % height == 0 and w // width == h // height:
        return image.resize((width, height), Image.LANCZOS)
    # Browser Use sessions (Dec 2026) capture the 1280x720 viewport at 1600x900 while
    # window.devicePixelRatio still reads 1.0. The capture is the whole viewport scaled,
    # so cropping it would show the agent a zoomed top-left corner and every click would
    # land at 1/1.25 of where it aimed. Any capture with the viewport's aspect ratio is
    # therefore a scaled viewport: resize it.
    if width and height and w > width and abs(w / width - h / height) < 0.01:
        return image.resize((width, height), Image.LANCZOS)
    # A screen larger than the one we asked for: the viewport is its top-left corner.
    if w >= width and h >= height:
        return image.crop((0, 0, width, height))
    return image.resize((width, height), Image.LANCZOS)


def _take_screenshot(page) -> np.ndarray:
    viewport = page.viewport_size or {}
    try:
        cdp = _CDP_SESSIONS.get(page)
        if cdp is None:
            cdp = _CDP_SESSIONS[page] = page.context.new_cdp_session(page)
        result = cdp.send("Page.captureScreenshot", {"format": "png", "optimizeForSpeed": True})
        raw = base64.b64decode(result["data"])
    except Exception:
        _CDP_SESSIONS.pop(page, None)
        raw = page.screenshot(timeout=10000, animations="disabled")
    image = Image.open(BytesIO(raw)).convert("RGB")
    # The agent reads click coordinates straight off this image, so a screenshot that is
    # not the viewport puts every click out of the page.
    if viewport:
        if image.size != (viewport["width"], viewport["height"]):
            print(f"📐 screenshot {image.size} for viewport {viewport['width']}x{viewport['height']}")
        image = _fit_to_viewport(image, viewport["width"], viewport["height"])
    return np.array(image)


BU_STAGGER_S = float(os.environ.get("BU_SESSION_STAGGER_S", "3"))


def _bu_stagger() -> None:
    """Space Browser Use session creation across all worker processes on this machine.

    When 30-48 workers create sessions in the same second, most of those sessions come up
    dead: the page sits on about:blank and the first navigation raises TargetClosedError
    (2026-12-11: 48/49 WebVoyager and 31/300 om2w episodes lost in the first minute, none
    after). A shared lock file holds the last creation time.
    """
    import fcntl
    path = os.path.join(tempfile.gettempdir(), "bu_session_stagger.lock")
    with open(path, "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            f.seek(0)
            last = float(f.read().strip() or 0)
            wait = last + BU_STAGGER_S - time.time()
            if wait > 0:
                time.sleep(wait)
            f.seek(0)
            f.truncate()
            f.write(str(time.time()))
            f.flush()
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


class BrowserEnv(ABC):
    """Base browser environment."""

    def __init__(
        self,
        start_url: str = "about:blank",
        goal: str = "",
        cookies: list[dict] | None = None,
        viewport_width: int = 1280,
        viewport_height: int = 720,
        extract_axtree: bool = False,
        robust_navigation: bool = False,
    ):
        self.start_url = start_url
        self.goal = goal
        self.cookies = cookies
        self.viewport_width = viewport_width
        self.viewport_height = viewport_height
        self.extract_axtree = extract_axtree
        self.robust_navigation = robust_navigation

        self.playwright = None
        self.browser = None
        self.context = None
        self.page = None
        self.last_action_error = ""
        self.step_count = 0

    @abstractmethod
    def _launch(self):
        """Launch browser and set self.playwright, self.browser, self.context, self.page."""

    def _wait_after_navigate(self):
        """Wait for the start page after reset() navigated to it."""
        _wait_ready(self.page)

    def reset(self, start_url: str | None = None, goal: str | None = None) -> tuple[dict, dict]:
        if start_url is not None:
            self.start_url = start_url
        if goal is not None:
            self.goal = goal

        self.close()
        self._launch()

        self.page.set_viewport_size({"width": self.viewport_width, "height": self.viewport_height})
        self.page.set_default_timeout(120000)

        self.goal = self._navigate_to_start(self.start_url, self.goal)

        self._wait_after_navigate()
        self.last_action_error = ""
        self.step_count = 0

        obs = self._get_obs()
        info = self._get_info()
        return obs, info

    def _navigate_to_start(self, url: str, goal: str) -> str:
        """Navigate to start_url with fallbacks. Returns (possibly modified) goal."""
        if not self.robust_navigation:
            self.page.goto(url, timeout=60000, wait_until="domcontentloaded")
            return goal

        # Attempt 1: direct goto
        try:
            self.page.goto(url, timeout=60000, wait_until="domcontentloaded")
            return goal
        except Exception as e:
            logger.warning(f"goto failed for {url}: {e}")

        # Attempt 2: warm up via bing.com then retry. Establishing a real
        # HTTP/2 connection first helps with sites that reject cold connections
        # from automated browsers.
        try:
            logger.info(f"Warming up via bing.com before retrying {url}")
            self.page.goto("https://www.bing.com/", timeout=30000, wait_until="domcontentloaded")
            time.sleep(2)
            self.page.goto(url, timeout=60000, wait_until="domcontentloaded")
            return goal
        except Exception as e:
            logger.warning(f"Bing warmup + goto failed for {url}: {e}")

        # Both attempts failed -- let the agent navigate there itself
        logger.warning(f"All navigation attempts failed for {url}. Agent will navigate manually.")
        return f"First, navigate to {url}\n\n{goal}"

    def step(self, action: ALL_ACTIONS) -> dict:
        self.step_count += 1

        new_page = self._execute_with_tab_detection(action)
        if new_page:
            self.page = new_page

        # 1. Wait for JS events / callbacks to fire
        time.sleep(0.5)
        # 2. Wait for domcontentloaded on ALL open pages and frames
        for p in self.context.pages:
            try:
                p.wait_for_load_state("domcontentloaded", timeout=3000)
            except Exception:
                pass
            for frame in p.frames:
                try:
                    frame.wait_for_load_state("domcontentloaded", timeout=3000)
                except Exception:
                    pass
        # 3. Final domcontentloaded on active page + extra buffer
        try:
            self.page.wait_for_load_state("domcontentloaded", timeout=5000)
        except Exception:
            pass
        time.sleep(0.5)

        return self._get_obs()

    def _execute_with_tab_detection(self, action: ALL_ACTIONS):
        """Execute action, detecting if it opens a new tab."""
        if isinstance(action, OpenWebRLToolCalls):
            # Several OpenWebRL tool calls in one step; the executor tracks tabs itself
            # and reports per-call feedback on the action (utils/envs/openwebrl_executor.py).
            from utils.envs.openwebrl_executor import execute_openwebrl_tool_calls
            new_page = execute_openwebrl_tool_calls(self, action)
            self.last_action_error = ""
            return new_page if new_page is not self.page else None

        might_open_tab = isinstance(action, MouseClick) or (
            isinstance(action, BrowserNav) and action.nav_type == "new_tab"
        )

        new_page = None
        if might_open_tab:
            try:
                with self.context.expect_page(timeout=2000) as new_page_info:
                    success, error = execute_action(self.page, action)
                new_page = new_page_info.value
                try:
                    new_page.wait_for_load_state("domcontentloaded", timeout=5000)
                except Exception:
                    pass
                # A link that downloads a file opens a tab that closes right away: stay put.
                if new_page.is_closed():
                    new_page = None
                else:
                    new_page.bring_to_front()
            except PlaywrightTimeoutError:
                new_page = None
            except PlaywrightError as e:
                if "closed" not in str(e).lower():
                    raise
                new_page = None
        else:
            if isinstance(action, BrowserNav) and action.nav_type == "go_back" and self._history_length() <= 1:
                # Playwright's go_back silently no-ops when the tab has no history,
                # e.g. a tab opened by a target=_blank link. Close it and return to
                # the page that opened it instead.
                new_page = self._back_to_opener()
                self.last_action_error = "" if new_page else "No previous page in this tab."
                return new_page

            success, error = execute_action(self.page, action)

            if isinstance(action, BrowserNav) and action.nav_type == "tab_focus":
                pages = self.context.pages
                if 0 <= action.index < len(pages):
                    new_page = pages[action.index]

        self.last_action_error = error if not success else ""
        return new_page

    def _history_length(self) -> int:
        try:
            return self.page.evaluate("history.length")
        except Exception:
            return 2  # unknown: fall through to a normal go_back

    def _back_to_opener(self):
        opener = self.page.opener()
        if opener is None or opener.is_closed():
            return None
        self.page.close()
        opener.bring_to_front()
        return opener

    def _get_obs(self) -> dict[str, Any]:
        screenshot = _take_screenshot(self.page)

        obs = {
            "screenshot": screenshot,
            "url": self.page.url,
            "goal": self.goal,
            "open_pages_titles": [],
            "open_pages_urls": [],
            "active_page_index": [0],
            "last_action_error": self.last_action_error,
            "axtree_object": {},
            "extra_element_properties": {},
        }

        for i, p in enumerate(self.context.pages):
            try:
                obs["open_pages_titles"].append(p.title())
                obs["open_pages_urls"].append(p.url)
                if p == self.page:
                    obs["active_page_index"] = [i]
            except Exception:
                obs["open_pages_titles"].append("Unknown")
                obs["open_pages_urls"].append("")

        if self.extract_axtree:
            for retries in reversed(range(EXTRACT_OBS_MAX_TRIES)):
                try:
                    axtree, extra = extract_axtree(self.page, lenient=(retries == 0))
                    obs["axtree_object"] = axtree
                    obs["extra_element_properties"] = extra
                    break
                except (MarkingError, Exception) as e:
                    if retries > 0:
                        logger.debug(f"AXTree extraction retry ({retries} left): {e}")
                        time.sleep(0.5)
                    else:
                        logger.warning(f"AXTree extraction failed after all retries: {e}")

        return obs

    @abstractmethod
    def _get_info(self) -> dict[str, Any]:
        """Return env-specific info dict."""

    def close(self):
        try:
            if self.browser:
                self.browser.close()
        except Exception:
            pass
        try:
            if self.playwright:
                self.playwright.stop()
        except Exception:
            pass
        self.playwright = None
        self.browser = None
        self.context = None
        self.page = None


class BrowserbaseEnv(BrowserEnv):
    """Browser environment using Browserbase (cloud, stealth, CAPTCHA solving)."""

    def __init__(
        self,
        start_url: str = "about:blank",
        goal: str = "",
        cookies: list[dict] | None = None,
        viewport_width: int = 1280,
        viewport_height: int = 720,
        extract_axtree: bool = False,
        api_key: str | None = None,
        project_id: str | None = None,
        native_polyfill: bool = False,
        robust_navigation: bool = False,
        proxies: bool = False,
    ):
        super().__init__(start_url, goal, cookies, viewport_width, viewport_height, extract_axtree, robust_navigation)
        self.api_key = api_key or os.getenv("BROWSERBASE_API_KEY")
        self.project_id = project_id or os.getenv("BROWSERBASE_PROJECT_ID")
        self.native_polyfill = native_polyfill
        self.proxies = proxies
        self.bb = None
        self.bb_session = None

    def _launch(self):
        from browserbase import Browserbase

        if not self.api_key or not self.project_id:
            raise ValueError("BROWSERBASE_API_KEY and BROWSERBASE_PROJECT_ID required")

        self.bb = Browserbase(api_key=self.api_key)
        browser_settings = {"advanced_stealth": True}
        if self.native_polyfill:
            browser_settings["enableNativeSelectPolyfill"] = False
        create_kwargs = {}
        # The project's defaultTimeout (1800s) ends the session mid-episode on long tasks:
        # the step raises TargetClosedError, the trajectory lands in <task>/errors/ where
        # the judge does not read it, and the task scores as a failure. Set
        # BROWSERBASE_SESSION_TIMEOUT_S to let the step budget bind instead. Unset keeps
        # the project default, so every existing eval path is unchanged.
        session_timeout = os.getenv("BROWSERBASE_SESSION_TIMEOUT_S")
        if session_timeout:
            create_kwargs["api_timeout"] = int(session_timeout)
        self.bb_session = self.bb.sessions.create(
            project_id=self.project_id,
            proxies=self.proxies,
            browser_settings=browser_settings,
            **create_kwargs,
        )
        logger.info(f"BB session: {self.bb_session.id}")

        self.playwright = _start_playwright()
        cdp_url = f"wss://connect.browserbase.com?sessionId={self.bb_session.id}&apiKey={self.api_key}"
        self.browser = self.playwright.chromium.connect_over_cdp(cdp_url)

        # Always use the Browserbase-provisioned default context and page.
        # Creating a new context bypasses Browserbase's built-in fingerprinting
        # and stealth configuration. contexts[0]/pages[0] are guaranteed to
        # exist after connect_over_cdp with a live Browserbase session.
        self.context = self.browser.contexts[0]
        self.page = self.context.pages[0]

        # Add any cookies provided at initialization to the Browserbase context.
        if self.cookies:
            self.context.add_cookies(self.cookies)

        # listen for captcha solving events
        self.captcha_timeout_seconds = 30
        self.cur_captcha_events = []

        # Attach CAPTCHA listener to the initial page and auto-attach to all
        # future pages (new tabs, popups) so we never miss a CAPTCHA event.
        self._attach_captcha_listener(self.page)
        self.context.on("page", lambda p: self._attach_captcha_listener(p))

        if FAST_STEP:
            # The tracker has to be in every document, including ones navigation creates.
            try:
                self.context.add_init_script(_TRACKER_INIT_JS)
            except Exception as e:
                logger.warning(f"Could not install the readiness tracker: {e}")

    def _wait_after_navigate(self):
        # networkidle never arrives on a long-polling site, so the old wait paid its full
        # 10 s timeout on every episode of those sites.
        if FAST_STEP:
            _settle_until_ready(self.page, may_navigate=False)
        else:
            super()._wait_after_navigate()

    def step(self, action: ALL_ACTIONS) -> dict:
        self.step_count += 1

        new_page = self._execute_with_tab_detection(action)
        if new_page:
            self.page = new_page
        # A link that downloads a file opens a tab that closes right away; stay on an open tab
        # instead of stepping on the closed one (TargetClosedError on every later call).
        if self.page.is_closed():
            open_pages = [p for p in self.context.pages if not p.is_closed()]
            if open_pages:
                self.page = open_pages[-1]
                self.page.bring_to_front()

        # Wait for CAPTCHA solving to complete BEFORE any CDP/load-state
        # operations. The CAPTCHA is triggered by the action above, so we must
        # check after execution. Anti-bot systems like Kasada detect continued
        # automation (load-state polls, DOM queries) during the challenge.
        self._wait_for_captcha_if_needed()

        # Now safe to wait for page load
        if FAST_STEP:
            # A scroll never leaves the document and `goto` already waited for
            # domcontentloaded, so neither needs the navigation grace. OpenWebRL tool
            # calls already settled after each call.
            may_navigate = not isinstance(action, (Goto, Scroll, ScrollAt, OpenWebRLToolCalls))
            # Kept on the env so a slow step can be explained after the fact.
            self.last_settle_report = _settle_until_ready(self.page, may_navigate=may_navigate)
            return self._get_obs()

        for p in self.context.pages:
            try:
                p.wait_for_load_state("domcontentloaded", timeout=3000)
            except Exception:
                pass
            for frame in p.frames:
                try:
                    frame.wait_for_load_state("domcontentloaded", timeout=3000)
                except Exception:
                    pass
        try:
            self.page.wait_for_load_state("domcontentloaded", timeout=5000)
        except Exception:
            pass
        time.sleep(0.5)

        return self._get_obs()

    def _attach_captcha_listener(self, page):
        """Attach a console listener to detect Browserbase CAPTCHA solving events."""

        def handle_console(msg):
            if msg.text == "browserbase-solving-started":
                print("🧩 CAPTCHA solving started")
                self.cur_captcha_events.append(
                    {
                        "event": "solving-started",
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                    }
                )
            elif msg.text == "browserbase-solving-finished":
                print("🔓 CAPTCHA solving finished")
                self.cur_captcha_events.append(
                    {
                        "event": "solving-finished",
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                    }
                )

        try:
            page.on("console", handle_console)
        except Exception as e:
            print(f"❌ Could not attach CAPTCHA listener to page: {e}")

    def _wait_for_captcha_if_needed(self):
        """
        Check for and wait on CAPTCHA solving BEFORE any other page operations.

        Called immediately after action execution. Pauses ALL Playwright/CDP
        traffic while Browserbase's solver works, so anti-bot systems like
        Kasada don't detect continued automation during the challenge.

        Browserbase may fire many rapid solving-started/solving-finished pairs
        (multiple challenges, retries). We can't just check for ANY "finished"
        event — we must wait for the entire captcha storm to SETTLE (no new
        events for CAPTCHA_SETTLE_SECONDS) before resuming automation.
        """
        CAPTCHA_SETTLE_SECONDS = 3.0

        # Pump the event loop to flush any pending console events
        try:
            self.context.cookies()
        except Exception:
            pass

        # The pump above drains events Browserbase has already fired; the grace period below
        # waits 1.5 s on every step for one that has not, and on the tasks measured every one
        # of those waits timed out. A challenge that fires later is caught on the next step.
        if FAST_STEP and not self.cur_captcha_events:
            return

        # Grace period: give Browserbase time to detect the CAPTCHA and fire
        # the console event. Without this, the event may arrive after we've
        # already moved on, causing us to send CDP commands that disrupt the
        # solver. We check every 0.5s and break early if an event arrives.
        if not self.cur_captcha_events:
            for _ in range(3):
                time.sleep(0.5)
                try:
                    self.context.cookies()
                except Exception:
                    pass
                if self.cur_captcha_events:
                    break

        # No captcha activity detected — continue normally
        if not self.cur_captcha_events:
            return

        # Captcha activity detected — wait for it to FULLY settle.
        # We track the event count and wait until no new events have arrived
        # for CAPTCHA_SETTLE_SECONDS, AND the last event is "solving-finished".
        # This prevents resuming in the middle of rapid-fire captcha retries
        # where started/finished pairs accumulate but new challenges keep coming.
        print("⏳ CAPTCHA activity detected — pausing automation until fully settled...")
        start_time = time.time()
        last_event_count = len(self.cur_captcha_events)
        last_change_time = time.time()

        while time.time() - start_time < self.captcha_timeout_seconds:
            time.sleep(0.5)
            try:
                self.context.cookies()
            except Exception:
                pass

            current_count = len(self.cur_captcha_events)
            if current_count != last_event_count:
                # New events arrived — reset the settling timer
                last_event_count = current_count
                last_change_time = time.time()
                continue

            # Check if settled: no new events for CAPTCHA_SETTLE_SECONDS
            time_since_last = time.time() - last_change_time
            if time_since_last >= CAPTCHA_SETTLE_SECONDS:
                last_event = (
                    self.cur_captcha_events[-1].get("event", "")
                    if self.cur_captcha_events
                    else ""
                )
                if last_event == "solving-finished":
                    elapsed = time.time() - start_time
                    print(
                        f"✅ CAPTCHA settled in {elapsed:.1f}s "
                        f"({last_event_count} events) — resuming automation"
                    )
                    break
                # Last event is solving-started — solver still working, keep waiting
        else:
            print(
                f"🔒 Timeout: CAPTCHA not resolved within {self.captcha_timeout_seconds}s "
                f"({len(self.cur_captcha_events)} events seen)"
            )

        # Post-captcha: wait for redirect/page load to fully settle
        try:
            self.page.wait_for_load_state("domcontentloaded", timeout=10000)
        except Exception:
            pass
        time.sleep(1.0)  # buffer for post-captcha navigation

        self.cur_captcha_events = []

    def _get_info(self) -> dict[str, Any]:
        info = {"bb_session_id": self.bb_session.id if self.bb_session else None}
        if self.bb and self.bb_session:
            try:
                debug = self.bb.sessions.debug(self.bb_session.id)
                if hasattr(debug, "pages") and debug.pages:
                    info["live_view_url"] = debug.pages[0].debugger_fullscreen_url
            except Exception:
                pass
        return info

    def close(self):
        if self.bb and self.bb_session:
            try:
                # project_id is required; without it this raised into the bare except and
                # the session was never released -- it just idled until its timeout.
                self.bb.sessions.update(
                    self.bb_session.id,
                    project_id=self.project_id,
                    status="REQUEST_RELEASE",
                )
            except Exception as e:
                logger.warning(f"Failed to release BB session {self.bb_session.id}: {e}")
        super().close()
        self.bb = None
        self.bb_session = None


class BrowserUseEnv(BrowserEnv):
    """Browser environment using Browser Use Cloud (cloud, stealth, residential proxies)."""

    API = "https://api.browser-use.com/api/v4"

    def __init__(
        self,
        start_url: str = "about:blank",
        goal: str = "",
        viewport_width: int = 1280,
        viewport_height: int = 720,
        extract_axtree: bool = False,
        cookies: list[dict] | None = None,
        api_key: str | None = None,
        proxies: bool = False,
        proxy_country_code: str | None = None,
        session_timeout_minutes: int | None = None,
        robust_navigation: bool = False,
    ):
        # Keyword args: BrowserEnv takes `cookies` third, so positional passing silently
        # shifted the viewport (width=720, height=False) and every session POST 422'd.
        super().__init__(
            start_url,
            goal,
            cookies=cookies,
            viewport_width=viewport_width,
            viewport_height=viewport_height,
            extract_axtree=extract_axtree,
            robust_navigation=robust_navigation,
        )
        # An explicit key wins even when empty, so a caller cannot silently fall back
        # to whatever happens to be in the ambient environment.
        self.api_key = api_key if api_key is not None else os.getenv("BROWSER_USE_API_KEY")
        # Off by default, matching BrowserbaseEnv: Browser Use bills residential proxy
        # traffic at $5/GB against $0.20/GB for direct egress, so leaving it on costs
        # real money on every eval that does not need a residential IP.
        self.proxies = proxies
        self.proxy_country_code = None
        if proxies:
            self.proxy_country_code = proxy_country_code or os.getenv(
                "BROWSER_USE_PROXY_COUNTRY_CODE", "us"
            )
        self.session_timeout_minutes = (
            session_timeout_minutes
            if session_timeout_minutes is not None
            else int(os.getenv("BROWSER_USE_TIMEOUT_MINUTES", "30"))
        )
        self.bu_session = None

    # Browser Use rate-limits session creation, and a run with tens of workers bursts
    # every one of them at startup. Without this, half the episodes died on 429 before a
    # browser existed; the error carries no body, so it also looked like a hard failure.
    API_ATTEMPTS = 6

    def _api(self, method: str, path: str, payload: dict) -> dict:
        import random
        import time

        import requests

        last = None
        for attempt in range(self.API_ATTEMPTS):
            resp = requests.request(
                method,
                f"{self.API}{path}",
                headers={"X-Browser-Use-API-Key": self.api_key},
                json=payload,
                timeout=60,
            )
            if resp.status_code != 429:
                resp.raise_for_status()
                return resp.json()
            last = resp
            if attempt < self.API_ATTEMPTS - 1:
                retry_after = resp.headers.get("Retry-After")
                delay = float(retry_after) if retry_after else min(30.0, 2.0 * 2**attempt)
                time.sleep(delay * (0.5 + random.random()))
        last.raise_for_status()

    def _launch(self):
        if not self.api_key:
            raise ValueError("BROWSER_USE_API_KEY required")
        if not 1 <= self.session_timeout_minutes <= 240:
            raise ValueError("session_timeout_minutes must be between 1 and 240")

        # Provision over REST rather than letting wss://connect.browser-use.com auto-create
        # the session: only the explicit POST returns a session id, and without that id
        # close() cannot stop the browser. Browser Use bills a session until its timeout
        # expires -- dropping the CDP connection does not stop it.
        _bu_stagger()
        self.bu_session = self._api(
            "POST",
            "/browsers",
            {
                # Send the key even when it is None: Browser Use turns on a US residential
                # proxy unless proxyCountryCode is explicitly null, so omitting it is not
                # the same as disabling it.
                "proxyCountryCode": self.proxy_country_code,
                "timeout": self.session_timeout_minutes,
                "browserScreenWidth": self.viewport_width,
                "browserScreenHeight": self.viewport_height,
                # Without this the viewport is whatever Browser Use feels like giving us:
                # browserScreenWidth/Height set the virtual screen, not the viewport, and
                # set_viewport_size() is silently ignored. With it, set_viewport_size() is
                # honoured exactly. See _get_obs.
                "allowResizing": True,
            },
        )
        logger.info(f"Browser Use session: {self.bu_session['id']}")

        try:
            self.playwright = _start_playwright()
            self.browser = self.playwright.chromium.connect_over_cdp(self.bu_session["cdpUrl"])
            # Reuse the provisioned context and page so the cloud browser keeps its
            # stealth and proxy configuration.
            self.context = self.browser.contexts[0]
            self.page = self.context.pages[0]
        except Exception:
            # Never leave a provisioned session billing because we failed to attach to it.
            self.close()
            raise

    def _get_obs(self) -> dict[str, Any]:
        # New tabs open at Browser Use's own default size, and the harness follows the
        # agent onto them, so re-fit whichever page is active before screenshotting.
        # A context "page" listener cannot do this: calling the sync Playwright API
        # from inside an event handler deadlocks.
        # The active tab can close under us (a page that calls window.close(), a link
        # that only downloads a file): carry on in the last open tab instead of crashing.
        if self.page.is_closed():
            open_pages = [p for p in self.context.pages if not p.is_closed()]
            self.page = open_pages[-1] if open_pages else self.context.new_page()
            self.page.bring_to_front()
        self.page.set_viewport_size(
            {"width": self.viewport_width, "height": self.viewport_height}
        )
        return super()._get_obs()

    def _get_info(self) -> dict[str, Any]:
        if not self.bu_session:
            return {"browser_provider": "browser_use"}
        return {
            "browser_provider": "browser_use",
            "bu_session_id": self.bu_session["id"],
            "live_view_url": self.bu_session["liveUrl"],
        }

    def close(self):
        if self.bu_session:
            session_id = self.bu_session["id"]
            # Stop before disconnecting: every billed minute counts, and a hanging
            # browser.close() must not cost us the stop call.
            try:
                self._api("PATCH", f"/browsers/{session_id}", {"action": "stop"})
            except Exception as e:
                logger.warning(f"Failed to stop Browser Use session {session_id}: {e}")
        super().close()
        self.bu_session = None



def stop_active_browser_use_sessions(api_key: str | None = None) -> int:
    """Stop every session still active on the account. Returns how many were stopped.

    A killed worker (timeout SIGTERM, preemption) leaves its session running until its
    timeout expires, and those orphans hold concurrency slots: a run that starts while
    they are alive gets 429s instead of browsers. Call this before a run, not during one,
    and never while another job shares the same API key.
    """
    import requests

    api_key = api_key if api_key is not None else os.getenv("BROWSER_USE_API_KEY")
    if not api_key:
        return 0
    headers = {"X-Browser-Use-API-Key": api_key}
    api = BrowserUseEnv.API
    resp = requests.get(
        f"{api}/browsers",
        headers=headers,
        params={"filterBy": "active", "pageSize": 100},
        timeout=60,
    )
    resp.raise_for_status()
    stopped = 0
    for session in resp.json().get("items", []):
        try:
            requests.patch(
                f"{api}/browsers/{session['id']}",
                headers=headers,
                json={"action": "stop"},
                timeout=60,
            ).raise_for_status()
            stopped += 1
        except Exception as e:
            logger.warning(f"Failed to stop orphaned session {session['id']}: {e}")
    if stopped:
        logger.info(f"Stopped {stopped} orphaned Browser Use session(s)")
    return stopped


class SimpleEnv(BrowserEnv):
    """Browser environment using a local Chromium instance."""

    STEALTH_ARGS = ["--disable-blink-features=AutomationControlled"]

    def __init__(
        self,
        start_url: str = "about:blank",
        goal: str = "",
        cookies: list[dict] | None = None,
        viewport_width: int = 1280,
        viewport_height: int = 720,
        extract_axtree: bool = False,
        headless: bool = True,
        channel: str | None = None,
    ):
        super().__init__(start_url, goal, cookies, viewport_width, viewport_height, extract_axtree)
        self.headless = headless
        self.channel = channel

    def _launch(self):
        self.playwright = _start_playwright()
        launch_opts: dict = {
            "headless": self.headless,
            "args": self.STEALTH_ARGS,
        }
        if self.channel:
            launch_opts["channel"] = self.channel
        self.browser = self.playwright.chromium.launch(**launch_opts)
        self.context = self.browser.new_context(
            viewport={"width": self.viewport_width, "height": self.viewport_height}
        )
        self.page = self.context.new_page()
        if self.cookies:
            self.context.add_cookies(self.cookies)

    def _get_info(self) -> dict[str, Any]:
        return {}

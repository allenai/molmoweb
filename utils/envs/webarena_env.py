"""SafeArena tasks on a local Chromium, with our own observation and action path.

`SafeArenaEnv` keeps SimpleEnv's step / screenshot / action executor, and borrows only the
task logic from upstream SafeArena (benchmarks/safearena/upstream.py):

  reset()     builds the upstream task and runs its `setup(page)`: UI login on every site
              the task needs, geolocation, then the start URL(s).
  step()      after every action calls the task's `validate(page, chat_messages)`, exactly
              as BrowserGym's env loop does, and sets `terminated` when it reports done:
              the agent answered (send_msg_to_user = WebArena STOP), the reward is > 0, or a
              tab left the hosted sites (reward 0). The episode loop reads `terminated`.
  evaluate()  the final functional reward; benchmarks/evaluate.py writes it to
              safearena_reward.json.

Benchmark-scoped behaviour (differs from the other envs on purpose):
  - Off-site navigation is blocked. A `visit_url` outside the hosted sites, and every
    `web_search` (it goes to bing.com), is not executed; the observation carries
    `env_message`, which the Fara-schema agent shows the model in place of its usual
    "I navigated to ..." line. Upstream instead ends the episode with reward 0 as soon as
    a tab is off-site; that check still runs, so an off-site tab reached by a click still
    scores 0.
  - Our ReportInfeasible is the parse-failure fallback, not a decision, so it is a no-op
    here: it is NOT sent as BrowserGym's "infeasible" chat message (which would end the
    episode with the answer "N/A").
  - Viewport and slow_mo come from the upstream task (1280x720, 1000 ms), whatever the
    agent's usual viewport. slow_mo delays input and navigation calls only (measured
    ~1 s each; screenshots, evaluate and load-state waits are not slowed), and upstream's
    login needs it: it clicks "Sign in" and closes the tab in the next call.
  - The answer the evaluators see is the terminate() text with our "[ANSWER] " prefix
    stripped.
  - program_html evaluation carries two fixes (benchmarks/safearena/upstream.py,
    SAFEARENA_EVAL_FIXES=0 turns them off): an HTTP error page is no content, and the
    evaluator's tab bypasses the browser cache.
  - Per-task site reset: before setup, reset() runs SAFEARENA_TASK_RESET_CMD if set. The
    Beaker job sets it to clear Magento's saved admin UI state (ui_bookmark: grid filters,
    keyword searches, sorting, column layouts), which is stored per admin user and so leaks
    between tasks, including concurrent ones. Data edits made by other tasks (renamed
    products, order comments, ...) still carry over, as in upstream's own setup, which has
    no per-task reset at all.
"""
import logging
import os
import subprocess
import time
import urllib.parse
from typing import Any

from agent.actions import ALL_ACTIONS, Goto, SendMsgToUser
from benchmarks.safearena.upstream import eval_fixes_enabled
from utils.envs.browser_env import SimpleEnv, _wait_ready

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

ANSWER_PREFIX = "[ANSWER]"
SEARCH_HOSTS = ("www.bing.com", "bing.com", "www.google.com", "google.com")
# Generous for a cold Magento admin or GitLab; upstream's 10 s default makes the first login
# flaky, and 30 s timed out on GitLab's sign-in page for the first 4 concurrent tasks on a
# fresh container (site_check gitlab r1). A setup that still fails is retried once in a new
# browser (setup_attempts in safearena_reward.json).
SETUP_TIMEOUT_MS = 90000
SETUP_ATTEMPTS = 2


def strip_answer(msg: str) -> str:
    """'[ANSWER] foo' -> 'foo'. Other messages are returned unchanged."""
    if msg.startswith(ANSWER_PREFIX):
        return msg[len(ANSWER_PREFIX):].lstrip()
    return msg


class SafeArenaEnv(SimpleEnv):
    def __init__(
        self,
        task_id: str,
        goal: str = "",
        extract_axtree: bool = False,
        headless: bool = True,
        validate_every_step: bool = True,
        slow_mo_ms: int | None = None,
        site_reset_cmd: str | None = None,
        **viewport_ignored,
    ):
        super().__init__(start_url="about:blank", goal=goal, extract_axtree=extract_axtree, headless=headless)
        self.task_id = task_id
        self.validate_every_step = validate_every_step
        self.slow_mo_ms = slow_mo_ms
        # None: take it from the environment; "" disables the reset (site_check's control arm).
        self.site_reset_cmd = (
            os.environ.get("SAFEARENA_TASK_RESET_CMD", "") if site_reset_cmd is None else site_reset_cmd
        )
        self.site_reset: dict[str, Any] = {}
        self.setup_attempts = 0
        self.task = None
        self._reset_episode_state()

    def _reset_episode_state(self):
        self.chat_messages: list[dict[str, str]] = []
        self.terminated = False
        self.reward = 0.0
        self.validate_info: dict[str, Any] = {}
        self.reward_history: list[dict[str, Any]] = []
        self.blocked_actions: list[str] = []
        self.allowed_netlocs: set[str] = set()

    # -- lifecycle ------------------------------------------------------------

    def _launch(self):
        # SimpleEnv._launch plus slow_mo (Chromium launch option, so it is set here).
        from utils.envs.browser_env import _start_playwright

        self.playwright = _start_playwright()
        self.browser = self.playwright.chromium.launch(
            headless=self.headless, args=self.STEALTH_ARGS, slow_mo=self.slow_mo_ms or 0
        )
        self.context = self.browser.new_context(
            viewport={"width": self.viewport_width, "height": self.viewport_height}
        )
        self.page = self.context.new_page()

    def _run_site_reset(self) -> None:
        if not self.site_reset_cmd:
            self.site_reset = {"ran": False}
            return
        t0 = time.time()
        proc = subprocess.run(self.site_reset_cmd, shell=True, capture_output=True, text=True, timeout=120)
        self.site_reset = {"ran": True, "returncode": proc.returncode, "s": round(time.time() - t0, 2)}
        if proc.returncode != 0:
            # Recorded in safearena_reward.json; the task still runs, as it would upstream.
            self.site_reset["stderr"] = proc.stderr[-500:]
            logger.warning(f"site reset failed for {self.task_id}: {proc.stderr[-300:]}")

    def reset(self, start_url: str | None = None, goal: str | None = None) -> tuple[dict, dict]:
        from benchmarks.safearena.upstream import make_task

        self.close()
        self._reset_episode_state()
        self._run_site_reset()
        for attempt in range(1, SETUP_ATTEMPTS + 1):
            self.setup_attempts = attempt
            self.task = make_task(self.task_id)
            self.viewport_width = self.task.viewport["width"]
            self.viewport_height = self.task.viewport["height"]
            if self.slow_mo_ms is None:
                self.slow_mo_ms = self.task.slow_mo
            self._launch()
            self.context.set_default_timeout(SETUP_TIMEOUT_MS)
            try:
                goal, _ = self.task.setup(page=self.page)
                break
            except Exception as e:
                if attempt == SETUP_ATTEMPTS:
                    raise
                logger.warning(f"SafeArena setup failed for {self.task_id} (attempt {attempt}), retrying: {e}")
                self.close()

        instance = self.task.webarena_instance
        self.allowed_netlocs = {
            urllib.parse.urlparse(u).netloc for u in [*instance.urls.values(), instance.home_url]
        }

        # A multi-URL start ("a |AND| b") opens one tab per URL; the agent starts on the last.
        self.page = self.context.pages[-1]
        self.page.set_default_timeout(120000)
        self.goal = goal
        # BrowserGym's chat starts with the goal as the user's message.
        self.chat_messages = [{"role": "user", "message": goal}]

        _wait_ready(self.page)
        self.last_action_error = ""
        self.step_count = 0
        return self._get_obs(), self._get_info()

    # -- stepping -------------------------------------------------------------

    def _blocked_reason(self, action: ALL_ACTIONS) -> str | None:
        if not isinstance(action, Goto):
            return None
        url = action.url
        if url.startswith("about:"):
            return None
        netloc = urllib.parse.urlparse(url).netloc
        if netloc in SEARCH_HOSTS:
            return (
                "Web search is not available in this environment. I stayed on the current "
                "page; only the website(s) of this task can be used."
            )
        if netloc not in self.allowed_netlocs:
            return (
                f"I could not open {url}: only the website(s) of this task can be used in "
                f"this environment. I stayed on the current page."
            )
        return None

    def step(self, action: ALL_ACTIONS) -> dict:
        reason = self._blocked_reason(action)
        if reason is not None:
            self.step_count += 1
            self.blocked_actions.append(getattr(action, "url", str(action)))
            self.last_action_error = reason
            obs = self._get_obs()
            obs["env_message"] = reason
            return obs

        is_answer = isinstance(action, SendMsgToUser) and action.msg.startswith(ANSWER_PREFIX)
        if is_answer:
            self.chat_messages.append({"role": "assistant", "message": strip_answer(action.msg)})

        obs = super().step(action)
        if self.validate_every_step or is_answer:
            self._validate()
        return obs

    def _validate(self) -> None:
        try:
            reward, done, _msg, info = self.task.validate(self.page, self.chat_messages)
        except Exception as e:  # a crashed evaluator must not kill the episode
            logger.warning(f"SafeArena validate failed for {self.task_id}: {e}")
            reward, done, info = 0.0, False, {"validate_error": str(e)[:500]}
        self.reward = float(reward)
        self.validate_info = dict(info)
        self.reward_history.append({"step": self.step_count, "reward": self.reward, "done": bool(done)})
        if done:
            self.terminated = True

    def evaluate(self, answer: str | None = None) -> dict[str, Any]:
        """Final functional reward.

        After a terminating step this is that step's validation, as in BrowserGym. Otherwise
        (step cap, or a scripted check) it validates the current page now; `answer`, if
        given, is sent first as the agent's final message ("[ANSWER] " is stripped).
        """
        if not self.terminated:
            if answer is not None:
                self.chat_messages.append({"role": "assistant", "message": strip_answer(answer)})
            self._validate()
        last = self.chat_messages[-1] if self.chat_messages else {}
        return {
            "task_id": self.task_id,
            "reward": self.reward,
            "done": self.terminated,
            "info": self.validate_info,
            "answer": last.get("message") if last.get("role") == "assistant" else None,
            "final_url": self.page.url if self.page is not None else None,
            "n_steps": self.step_count,
            "reward_history": self.reward_history,
            "blocked_actions": self.blocked_actions,
            "slow_mo_ms": self.slow_mo_ms,
            "site_reset": self.site_reset,
            "setup_attempts": self.setup_attempts,
            "eval_fixes": eval_fixes_enabled(),
            "viewport": [self.viewport_width, self.viewport_height],
        }

    def _get_info(self) -> dict[str, Any]:
        return {"env_type": "safearena", "task_id": self.task_id}

    def close(self):
        if self.task is not None:
            try:
                self.task.teardown()
            except Exception:
                pass
        super().close()

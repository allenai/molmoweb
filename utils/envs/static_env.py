"""
Browser-free environment for single-decision evals such as WebTailBench-Refusals.

A refusal is decided before the agent touches the web, so these evals do not need a real
browser: every observation is the same blank `about:blank` page, and actions are recorded
(they are logged in trajectory.json by the episode loop) but never executed. No
Playwright, Browserbase, proxies, or bot-walls -- the only variable is the model.

Subclasses BrowserEnv so the episode loop dispatches actions to it the same way
(utils/eval_utils/episode.py `_env_step`), and so `--env_type static` is a drop-in for
`simple` in benchmarks/evaluate.py.
"""
from typing import Any

import numpy as np

from agent.actions import ALL_ACTIONS
from utils.envs.browser_env import BrowserEnv


class StaticEnv(BrowserEnv):
    """A frozen blank page. `step()` records the action and returns the same observation."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.actions: list[ALL_ACTIONS] = []

    def _launch(self):
        pass

    def reset(self, start_url: str | None = None, goal: str | None = None) -> tuple[dict, dict]:
        if start_url is not None:
            self.start_url = start_url
        if goal is not None:
            self.goal = goal
        self.actions = []
        self.last_action_error = ""
        self.step_count = 0
        return self._get_obs(), self._get_info()

    def step(self, action: ALL_ACTIONS) -> dict:
        self.step_count += 1
        self.actions.append(action)
        return self._get_obs()

    def _get_obs(self) -> dict[str, Any]:
        # Chromium renders about:blank as a white page with an empty title.
        screenshot = np.full((self.viewport_height, self.viewport_width, 3), 255, dtype=np.uint8)
        return {
            "screenshot": screenshot,
            "url": self.start_url,
            "goal": self.goal,
            "open_pages_titles": [""],
            "open_pages_urls": [self.start_url],
            "active_page_index": [0],
            "last_action_error": self.last_action_error,
            "axtree_object": {},
            "extra_element_properties": {},
        }

    def _get_info(self) -> dict[str, Any]:
        return {"env_type": "static"}

    def close(self):
        pass

import numpy as np

from utils.envs import browser_env
from utils.envs.browser_env import BrowserEnv, BrowserUseEnv


class _Page:
    def set_viewport_size(self, size):
        pass


def _browser_use_obs(monkeypatch, raw: np.ndarray) -> np.ndarray:
    env = object.__new__(BrowserUseEnv)
    env.page, env.viewport_width, env.viewport_height = _Page(), 1440, 900
    monkeypatch.setattr(BrowserEnv, "_get_obs", lambda self: {"screenshot": raw})
    return env._get_obs()["screenshot"]


def test_browser_use_takes_unfitted_captures():
    assert BrowserUseEnv.FIT_SCREENSHOT is False and BrowserEnv.FIT_SCREENSHOT is True


def test_browser_use_resizes_fractional_dpr_capture_instead_of_cropping(monkeypatch):
    for scale in (1.25, 2.0):
        w, h = int(1440 * scale), int(900 * scale)
        raw = np.full((h, w, 3), 255, np.uint8)
        raw[-h // 10:, -w // 10:] = (255, 0, 0)  # bottom-right of the page: lost by a crop
        shot = _browser_use_obs(monkeypatch, raw)
        assert shot.shape == (900, 1440, 3)
        assert shot[895, 1435, 1] < 50, f"bottom-right of the page lost at {scale}x"


def test_viewport_sized_capture_is_untouched(monkeypatch):
    raw = np.random.default_rng(0).integers(0, 255, (900, 1440, 3), np.uint8)
    assert np.array_equal(_browser_use_obs(monkeypatch, raw), raw)

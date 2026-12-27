import importlib
import sys
import unittest
from unittest import mock

import numpy, PIL.Image  # noqa: F401  preload C extensions so the sys.modules patch below never reloads them


class TestSimpleEnvParams(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.dict(
            sys.modules,
            {
                "playwright": mock.MagicMock(),
                "playwright.sync_api": mock.MagicMock(),
                "agent.actions": mock.MagicMock(),
                "utils.envs.action_executor": mock.MagicMock(),
                "utils.axtree": mock.MagicMock(),
            },
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        if "utils.envs.browser_env" not in sys.modules:
            self.addCleanup(sys.modules.pop, "utils.envs.browser_env", None)
        self.browser_env = importlib.import_module("utils.envs.browser_env")

    def test_default_params_preserves_original_behavior(self):
        mock_pw = mock.MagicMock()
        mock_browser = mock.MagicMock()
        mock_context = mock.MagicMock()
        mock_page = mock.MagicMock()

        mock_pw.chromium.launch.return_value = mock_browser
        mock_browser.new_context.return_value = mock_context
        mock_context.new_page.return_value = mock_page

        with mock.patch.object(self.browser_env, "_start_playwright", return_value=mock_pw):
            env = self.browser_env.SimpleEnv()
            env._launch()

        mock_pw.chromium.launch.assert_called_once_with(
            headless=True,
            args=["--disable-blink-features=AutomationControlled"],
        )
        mock_browser.new_context.assert_called_once_with(
            viewport={"width": 1280, "height": 720},
        )
        self.assertEqual(env._get_info(), {})

    def test_custom_locale_timezone_geolocation_and_proxy(self):
        mock_pw = mock.MagicMock()
        mock_browser = mock.MagicMock()
        mock_context = mock.MagicMock()
        mock_page = mock.MagicMock()

        mock_pw.chromium.launch.return_value = mock_browser
        mock_browser.new_context.return_value = mock_context
        mock_context.new_page.return_value = mock_page

        with mock.patch.object(self.browser_env, "_start_playwright", return_value=mock_pw):
            env = self.browser_env.SimpleEnv(
                locale="en-US",
                timezone_id="America/New_York",
                geolocation={"latitude": 40.7128, "longitude": -74.0060},
                extra_http_headers={"Accept-Language": "en-US,en;q=0.9"},
                proxy={"server": "http://127.0.0.1:8080"},
            )
            env._launch()

        mock_pw.chromium.launch.assert_called_once_with(
            headless=True,
            args=["--disable-blink-features=AutomationControlled"],
            proxy={"server": "http://127.0.0.1:8080"},
        )
        mock_browser.new_context.assert_called_once_with(
            viewport={"width": 1280, "height": 720},
            locale="en-US",
            timezone_id="America/New_York",
            geolocation={"latitude": 40.7128, "longitude": -74.0060},
            permissions=["geolocation"],
            extra_http_headers={"Accept-Language": "en-US,en;q=0.9"},
            proxy={"server": "http://127.0.0.1:8080"},
        )
        info = env._get_info()
        self.assertEqual(info["locale"], "en-US")
        self.assertEqual(info["timezone_id"], "America/New_York")
        self.assertEqual(info["proxy"], "http://127.0.0.1:8080")


if __name__ == "__main__":
    unittest.main()

"""OpenWebRL agent: runs released OpenWebRL checkpoints (e.g. OpenWebRL/OpenWebRL-4B,
Qwen3-VL-4B based) the way OpenWebRL's own official eval does.

Reference implementation (paths relative to the OpenWebRL repo):
  openwebrl/run_evaluate.py            -> sampling params, --turn-level eval
  openwebrl/generate_browser.py        -> `_generate_turn_sample_impl`: message list,
                                          screenshot window, chat template, parsing,
                                          stop conditions
  openwebrl/adapters/browser_adapter.py-> observation / tool-response user turns
  openwebrl/base/utils.py              -> ToolParser (sglang qwen25 detector + regex fallback)
  openwebrl/response_format.py         -> `browser_env` response mode
  openwebrl/env/web_env.py             -> tool execution + feedback text
                                          (ported in utils/envs/openwebrl_executor.py)

Settings pinned to the official preset (scripts/run_evaluation.sh, EVAL_SCORE_MODE=official):
  BROWSER_RESPONSE_FORMAT_MODE=browser_env, BROWSER_INCLUDE_TOOL_RESPONSE=1,
  TURN_HISTORY_REASONING_MODE=full, CONTEXT_NUM_SCREENSHOTS=1, a visible `<think>\n`
  prefill, temperature 0.6 / top_p 0.95 / top_k 20 / max 4096 new tokens, 32768 context,
  max 3 consecutive parse failures, 0-1000 `point_2d` coordinates, 1280x1000 viewport.

One model turn == one molmoweb env step: all `<tool_call>` blocks of a response are
executed sequentially inside that step by an `OpenWebRLToolCalls` action. `done` as the
last call ends the episode: the step's action carries `msg="[ANSWER] <response>"` (what
the judges read) and the next step is a model-free `[EXIT]`.

`tests/test_openwebrl_parity.py` drives OpenWebRL's own rollout loop and this agent on the
same synthetic trajectory and asserts byte-identical rendered prompts.
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from agent.actions import ActionOutput, OpenWebRLToolCalls, SendMsgToUser
from agent.utils import AgentBase

# ---------------------------------------------------------------------------
# Constants (see module docstring for provenance)
# ---------------------------------------------------------------------------

OPENWEBRL_VIEWPORT_WIDTH = 1280   # openwebrl/env/config.yaml width/height, dpr 1
OPENWEBRL_VIEWPORT_HEIGHT = 1000
DEFAULT_CHECKPOINT = "OpenWebRL/OpenWebRL-4B"
DEFAULT_ENDPOINT = "http://localhost:8006"

_PROMPT_DIR = Path(__file__).parent / "openwebrl_prompts"
# Byte-for-byte copies of openwebrl/env/prompts/{system_prompt_browser_env.md,tool_list.json};
# the parity test checks them against the OpenWebRL checkout.
with open(_PROMPT_DIR / "system_prompt_browser_env.md", "r") as _f:
    SYSTEM_PROMPT = _f.read()
with open(_PROMPT_DIR / "tool_list.json", "r") as _f:
    TOOL_LIST: list[dict] = json.load(_f)
TOOL_NAMES = [t["function"]["name"] for t in TOOL_LIST if t.get("type") == "function" and "function" in t]

THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
IMAGE_PLACEHOLDER = "<|vision_start|><|image_pad|><|vision_end|>"
SCREENSHOT_PLACEHOLDER = "screenshot:\n" + IMAGE_PLACEHOLDER

TOOL_RESPONSE_MAX_CHARS = 512          # feedback_utils.DEFAULT_BROWSER_TOOL_RESPONSE_MAX_CHARS
CONTEXT_NUM_SCREENSHOTS = 1
MAX_CONSECUTIVE_PARSE_FAILURES = 3
MAX_CONTEXT_LEN = 32768
PARSE_FAILURE_RESPONSE = "Failed to parse tool calls from the response. Please try again with correct format."

OFFICIAL_SAMPLING = {
    "temperature": 0.6,
    "top_p": 0.95,
    "top_k": 20,
    "max_new_tokens": 4096,
    "repetition_penalty": 1.0,
}


# ---------------------------------------------------------------------------
# Text helpers (ports of OpenWebRL functions; names kept for cross-reference)
# ---------------------------------------------------------------------------

def normalize_feedback_text(text: object) -> str:
    """openwebrl/feedback_utils.py"""
    if not text:
        return ""
    return " ".join(str(text).split())


def truncate_feedback_text(text: object, max_chars: int, *, head_ratio: float = 0.7) -> str:
    """openwebrl/feedback_utils.py"""
    normalized = normalize_feedback_text(text)
    max_chars = int(max_chars or 0)
    if max_chars <= 0 or len(normalized) <= max_chars:
        return normalized
    marker = f" ... [truncated {len(normalized) - max_chars} chars] ... "
    if max_chars <= len(marker):
        return normalized[:max_chars]
    head_chars = max(int((max_chars - len(marker)) * head_ratio), 1)
    tail_chars = max(max_chars - len(marker) - head_chars, 1)
    return normalized[:head_chars] + marker + normalized[-tail_chars:]


def build_observation_message(observation: dict | None, prefix_text: str = "", role: str = "user") -> dict:
    """BrowserAdapter._build_observation_message (use_screenshot=True, use_a11ytree=False).

    `observation` is in OpenWebRL's shape: screenshot (PNG bytes), screen_size (w, h),
    all_tab_url [{index, url, title, active}], active_tab_url.
    """
    message = {"role": role, "content": [{"type": "text", "text": prefix_text}]}
    if not observation:
        return message

    screen_size = observation.get("screen_size") or ["", ""]
    all_tabs = observation.get("all_tab_url") or []
    active_tab_index = None
    active_tab_url = observation.get("active_tab_url", "")
    for tab in all_tabs:
        if tab.get("active"):
            active_tab_index = tab.get("index")
            break

    obs_lines = ["<observation>", f"screen size: {screen_size[0]} x {screen_size[1]}"]
    if active_tab_index is not None:
        obs_lines.append(f"Current tab: {active_tab_index}")
        obs_lines.append("Available tabs:")
        for tab in all_tabs:
            idx = tab.get("index", "")
            url = tab.get("url", "")
            title = tab.get("title", "")
            active_suffix = " (active)" if tab.get("active") else ""
            tail = f" - {title}" if title else ""
            obs_lines.append(f"- Tab {idx}{active_suffix}: {url}{tail}")
    else:
        obs_lines.append(f"url: {active_tab_url}")
    obs_text = "\n".join(obs_lines)

    screenshot = observation.get("screenshot", None)
    if not isinstance(screenshot, bytes):
        raise TypeError(f"Screenshot must be bytes, got {type(screenshot)}")
    screenshot_b64 = base64.b64encode(screenshot).decode("utf-8")
    obs_text += "\n" + SCREENSHOT_PLACEHOLDER
    message["content"].append({"type": "image_url", "image_url": f"data:image/png;base64,{screenshot_b64}"})

    obs_text += "\n</observation>"
    message["content"][0]["text"] += obs_text
    return message


def latest_user_message(user_intent: str, observation: dict) -> dict:
    """BrowserAdapter._get_latest_user_message"""
    prefix_text = f"<user_request>\n{user_intent}\n</user_request>\n\n"
    return build_observation_message(observation, prefix_text=prefix_text, role="user")


def tool_responses_to_message(tool_responses: list[dict], observation: dict | None) -> dict:
    """BrowserAdapter._convert_tool_responses_to_msgs with include_tool_response=True."""
    if len(tool_responses) == 0:
        raise ValueError("Tool responses is empty.")
    lines = [truncate_feedback_text(t.get("tool_response", ""), TOOL_RESPONSE_MAX_CHARS) for t in tool_responses]
    prefix_text = "<tool_response>\n" + "\n".join(lines) + "\n"
    if observation:
        prefix_text += "\n"
    msg = build_observation_message(observation, prefix_text=prefix_text, role="user")
    msg["content"][0]["text"] += "\n</tool_response>"
    return msg


def filter_screenshots(mm_messages: list[dict], k: int) -> list[dict]:
    """Step 2 of the turn loop in _generate_turn_sample_impl: keep the last k screenshots."""
    user_img_indices = [
        i for i, msg in enumerate(mm_messages)
        if msg["role"] == "user"
        and isinstance(msg.get("content"), list)
        and any(item.get("type") == "image_url" for item in msg["content"])
    ]
    indices_to_keep = set(user_img_indices[-k:])
    out = []
    for i, msg in enumerate(mm_messages):
        if i in user_img_indices and i not in indices_to_keep:
            new_content = []
            for item in msg["content"]:
                if item.get("type") == "text":
                    new_content.append({"type": "text", "text": item["text"].replace(SCREENSHOT_PLACEHOLDER, "")})
            out.append({"role": msg["role"], "content": new_content})
        else:
            out.append(msg)
    return out


def process_multimodal_messages(mm_messages: list[dict]) -> tuple[list[dict], list[str]]:
    """BrowserAdapter._process_multimodal_messages"""
    image_data_list: list[str] = []
    processed: list[dict] = []
    n_placeholders = 0
    for mm_msg in mm_messages:
        content = mm_msg.get("content", "")
        if isinstance(content, list):
            text_parts = []
            for item in content:
                if item.get("type") == "text":
                    text_parts.append(item.get("text", ""))
                elif item.get("type") == "image_url":
                    image_data_list.append(item.get("image_url", ""))
            combined = "\n".join(text_parts)
            n_placeholders += combined.count(IMAGE_PLACEHOLDER)
            processed.append({"role": mm_msg["role"], "content": combined})
        else:
            processed.append(mm_msg)
    if n_placeholders != len(image_data_list):
        raise ValueError("Number of image placeholders does not match number of images.")
    return processed, image_data_list


_ASSISTANT_BLOCK_RE = re.compile(r"(<\|im_start\|>assistant\s*\n)(.*?)(<\|im_end\|>)", re.DOTALL)


def restore_assistant_history_blocks_in_prompt(prompt_text: str, messages: list[dict]) -> str:
    """generate_browser._restore_assistant_history_blocks_in_prompt"""
    contents = [m.get("content", "") for m in messages if m.get("role") == "assistant" and isinstance(m.get("content"), str)]
    if not contents:
        return prompt_text
    idx = 0

    def _replace(match: re.Match) -> str:
        nonlocal idx
        if idx >= len(contents):
            return match.group(0)
        content = contents[idx]
        idx += 1
        return f"{match.group(1)}{content}{match.group(3)}"

    return _ASSISTANT_BLOCK_RE.sub(_replace, prompt_text, count=len(contents))


def ensure_prompt_ends_with_visible_thinking_tag(prompt_text: str) -> str:
    """response_format.ensure_prompt_ends_with_visible_thinking_tag (prefill on)."""
    stripped = prompt_text.rstrip()
    if stripped.endswith(THINK_OPEN):
        return stripped + "\n"
    return f"{stripped}\n{THINK_OPEN}\n"


def restore_prefilled_thinking_tag_for_history(response_text: str, prompt_text: str) -> str:
    """generate_browser._restore_prefilled_thinking_tag_for_history"""
    if response_text.lstrip().startswith(THINK_OPEN):
        return response_text
    if prompt_text.rstrip().endswith(THINK_OPEN):
        return f"{THINK_OPEN}\n{response_text}"
    return response_text


def normalize_response_text(text: str) -> str:
    """_ensure_im_end_w_new_line followed by BaseGymEnvAdapter.preprocess_response."""
    text = text.rstrip()
    if not text.endswith("<|im_end|>"):
        text += "<|im_end|>"
    text += "\n"
    text = text.rstrip()
    if text.endswith("<|im_end|>"):
        text = text[:-10]
    return text


# ---------------------------------------------------------------------------
# Tool-call parsing: openwebrl.base.utils.ToolParser with sglang 0.5.6 importable
# (the official eval image), i.e. FunctionCallParser(qwen25).parse_non_stream, falling
# back to ToolParser._parse_regex if that raises anything other than JSONDecodeError.
# ---------------------------------------------------------------------------

_QWEN25_BOT = "<tool_call>\n"
_QWEN25_EOT = "\n</tool_call>"
_QWEN25_BLOCK_RE = re.compile(rf"{re.escape(_QWEN25_BOT)}(.*?){re.escape(_QWEN25_EOT)}", re.DOTALL)
_REGEX_BLOCK_RE = r"<tool_call>\s*(\{.*?\})\s*</tool_call>"


def _parse_qwen25(text: str, tool_names: list[str]) -> list[dict]:
    """sglang Qwen25Detector.detect_and_parse + parse_base_json (unknown tools dropped)."""
    if _QWEN25_BOT not in text:
        return []
    calls = []
    for block in _QWEN25_BLOCK_RE.findall(text):
        try:
            parsed = json.loads(block.strip())
        except json.JSONDecodeError:
            continue
        acts = parsed if isinstance(parsed, list) else [parsed]
        for act in acts:
            name = act.get("name")  # non-dict -> AttributeError, as in sglang
            if not (name and name in tool_names):
                continue
            calls.append({
                "name": name,
                "parameters": json.dumps(act.get("parameters") or act.get("arguments", {}), ensure_ascii=False),
            })
    return calls


def _parse_regex(text: str) -> tuple[bool, list[dict]]:
    matches = re.findall(_REGEX_BLOCK_RE, text, re.DOTALL)
    calls = []
    if matches:
        try:
            for m in matches:
                data = json.loads(m)
                if "name" in data:
                    calls.append({"name": data["name"], "parameters": data.get("arguments", data.get("parameters", {}))})
        except json.JSONDecodeError:
            return False, []
    return True, calls


def parse_tool_calls(text: str, tool_names: list[str] = TOOL_NAMES) -> list[dict] | None:
    """Return the `{"name", "args"}` actions OpenWebRL would execute, or None for a parse
    failure (OpenWebRL: `not (parsed.success and len(parsed.calls) > 0)`)."""
    try:
        calls = _parse_qwen25(text, tool_names)
        success = True
    except Exception:
        success, calls = _parse_regex(text)
    if not (success and calls):
        return None
    # BrowserAdapter.actions_from_parsed
    return [
        {"name": c["name"], "args": json.loads(c["parameters"]) if isinstance(c["parameters"], str) else c["parameters"]}
        for c in calls
    ]


# ---------------------------------------------------------------------------
# Observation conversion (molmoweb obs -> OpenWebRL observation dict)
# ---------------------------------------------------------------------------

def _png_bytes(image_np: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(image_np.astype("uint8")).save(buf, format="PNG")
    return buf.getvalue()


def molmoweb_obs_to_openwebrl(obs: dict) -> dict:
    """WebEnv observation: screen size is the screenshot (dpr 1), tab titles cut at 50
    chars as WebEnv.get_all_tab_urls does."""
    shot = obs["screenshot"]
    h, w = shot.shape[:2]
    urls = list(obs.get("open_pages_urls") or [])
    titles = list(obs.get("open_pages_titles") or [])
    active = int((obs.get("active_page_index") or [0])[0])
    tabs = []
    for i, url in enumerate(urls):
        title = titles[i] if i < len(titles) else ""
        if len(title) > 50:
            title = title[:50]
        tabs.append({"index": i, "url": url, "title": title, "active": i == active})
    return {
        "screenshot": _png_bytes(shot),
        "screen_size": (w, h),
        "all_tab_url": tabs,
        "active_tab_url": obs.get("url", ""),
    }


# ---------------------------------------------------------------------------
# Predictor: agent/openwebrl_vllm_server.py exposes an SGLang-style /generate
# ---------------------------------------------------------------------------

class OpenWebRLPredictor:
    def __init__(self, endpoint: str, sampling_params: dict | None = None,
                 max_context_len: int = MAX_CONTEXT_LEN, timeout_s: float = 600.0):
        self.url = endpoint.rstrip("/") + "/generate"
        self.sampling_params = dict(sampling_params or OFFICIAL_SAMPLING)
        self.max_context_len = max_context_len
        self.timeout_s = timeout_s

    def generate(self, text: str, image_data: list[str]) -> dict:
        import requests
        from tenacity import retry, stop_after_attempt, wait_exponential

        @retry(stop=stop_after_attempt(5), wait=wait_exponential(multiplier=5.0, min=5.0, max=60.0), reraise=True)
        def _post() -> dict:
            r = requests.post(
                self.url,
                json={
                    "text": text,
                    "image_data": image_data,
                    "sampling_params": self.sampling_params,
                    "max_context_len": self.max_context_len,
                },
                timeout=self.timeout_s,
            )
            r.raise_for_status()
            return r.json()

        return _post()


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

class OpenWebRLAgent(AgentBase):
    """Serve the checkpoint with `python -m agent.openwebrl_vllm_server` (raw-text /generate,
    not the OpenAI API). Everything else is pinned to OpenWebRL's official eval preset."""

    VIEWPORT = (OPENWEBRL_VIEWPORT_WIDTH, OPENWEBRL_VIEWPORT_HEIGHT)

    @classmethod
    def from_eval_args(cls, endpoint=None, model_checkpoint=None, **_):
        # The tokenizer renders the prompt client-side, so it must be the served checkpoint's.
        return cls(endpoint=(endpoint or DEFAULT_ENDPOINT).rstrip("/"),
                   model_checkpoint=model_checkpoint or os.environ.get("CKPT") or DEFAULT_CHECKPOINT)

    def __init__(self, endpoint: str = DEFAULT_ENDPOINT, model_checkpoint: str = DEFAULT_CHECKPOINT,
                 predictor: Any = None, tokenizer: Any = None):
        if tokenizer is None:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(model_checkpoint, trust_remote_code=True)
        self.tokenizer = tokenizer
        self.predictor = predictor or OpenWebRLPredictor(endpoint)
        self.reset()

    def reset(self):
        self.mm_messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
        self.step_index = 0
        self.consecutive_parse_failures = 0
        self.last_batch: OpenWebRLToolCalls | None = None
        self.last_parse_failed = False
        self.last_observation: dict | None = None
        self.pending_exit = False
        self.last_model_inputs: dict | None = None
        self.prompts: list[str] = []          # rendered prompt per model call (debug / tests)

    def get_last_model_inputs(self):
        return self.last_model_inputs

    # -- prompt -------------------------------------------------------------

    def apply_chat_template(self, text_msgs: list[dict]) -> str:
        """TokenHandler.apply_chat_template(..., tools=tool_list, enable_thinking=False):
        browser_env mode's chat_template_enable_thinking is False because
        scripts/run_evaluation.sh assigns SLIME_BROWSER_CHAT_TEMPLATE_ENABLE_THINKING
        without exporting it."""
        kwargs = {"add_generation_prompt": True, "tokenize": False, "tools": TOOL_LIST, "enable_thinking": False}
        try:
            return self.tokenizer.apply_chat_template(text_msgs, **kwargs)
        except TypeError:
            kwargs.pop("enable_thinking")
            return self.tokenizer.apply_chat_template(text_msgs, **kwargs)

    def build_prompt(self) -> tuple[str, list[str], list[dict]]:
        filtered = filter_screenshots(self.mm_messages, CONTEXT_NUM_SCREENSHOTS)
        # TURN_HISTORY_REASONING_MODE=full: _compress_turn_history_messages is the identity.
        text_msgs, images = process_multimodal_messages(filtered)
        prompt = self.apply_chat_template(text_msgs)
        prompt = restore_assistant_history_blocks_in_prompt(prompt, filtered)
        prompt = ensure_prompt_ends_with_visible_thinking_tag(prompt)
        return prompt, images, filtered

    # -- stepping -----------------------------------------------------------

    def _step(self, thought: str, action_obj, args: Any, raw_output: str) -> dict:
        ao = ActionOutput(thought=thought, action=action_obj)
        self.step_index += 1
        return {
            "action_output": ao,
            "thought": thought,
            "action_str": ao.to_str(),
            "action": args,
            "action_json_str": json.dumps({"thought": thought, "action": args}, default=str),
            "action_description": ao.describe(),
            "raw_output": raw_output,
            "index": self.step_index,
        }

    def _exit(self, reason: str, raw_output: str = "") -> tuple[str, dict]:
        self.pending_exit = False
        return raw_output, self._step("", SendMsgToUser(msg="[EXIT]"), {"exit_reason": reason}, raw_output)

    def next_user_message(self, obs: dict) -> dict:
        if self.step_index == 0:
            observation = molmoweb_obs_to_openwebrl(obs)
            self.last_observation = observation
            return latest_user_message(obs["goal"], observation)
        if self.last_parse_failed:
            # OpenWebRL re-sends the observation the failed response was made on.
            return tool_responses_to_message([{"tool_response": PARSE_FAILURE_RESPONSE}], self.last_observation)
        observation = molmoweb_obs_to_openwebrl(obs)
        self.last_observation = observation
        return tool_responses_to_message(self.last_batch.tool_responses, observation)

    def predict_action(self, obs: dict) -> tuple[str, dict]:
        if self.pending_exit:
            return self._exit("task_completed")
        if self.last_batch is not None and self.last_batch.terminated:
            return self._exit("task_completed")

        self.mm_messages.append(self.next_user_message(obs))
        self.last_parse_failed = False
        prompt, images, _ = self.build_prompt()
        self.prompts.append(prompt)

        out = self.predictor.generate(prompt, images)
        finish = (out.get("finish_reason") or {}).get("type", "stop")
        self.last_model_inputs = {
            "user_message": prompt,
            "n_images": len(images),
            "prompt_tokens": out.get("prompt_tokens"),
            "finish_reason": finish,
            "url": obs.get("url", ""),
        }
        if finish == "context_limit":
            # input + max_new_tokens > rollout_max_context_len: stop before generating.
            return self._exit("generation_length_limit")

        raw = out.get("text", "")
        response = normalize_response_text(raw)
        history_text = restore_prefilled_thinking_tag_for_history(response, prompt)
        self.mm_messages.append({"role": "assistant", "content": history_text})
        thought = history_text.split(THINK_CLOSE)[0].replace(THINK_OPEN, "").strip() if THINK_CLOSE in history_text else ""

        if finish == "length":
            return self._exit("generation_length_limit", raw)
        if finish == "abort":
            return self._exit("generation_abort", raw)

        actions = parse_tool_calls(response)
        if actions is None:
            self.consecutive_parse_failures += 1
            if self.consecutive_parse_failures >= MAX_CONSECUTIVE_PARSE_FAILURES:
                return self._exit("format_error_failed", raw)
            self.last_parse_failed = True
            self.last_batch = None
            # Nothing to execute; the step only re-observes (the screenshot is ignored).
            batch = OpenWebRLToolCalls(calls=[])
            return raw, self._step(thought, batch, {"parse_failure": True}, raw)

        self.consecutive_parse_failures = 0
        batch = OpenWebRLToolCalls(calls=actions)
        step = self._step(thought, batch, actions, raw)
        # The env executes this exact instance and writes tool_responses / terminated on it.
        self.last_batch = step["action_output"].action
        return raw, step

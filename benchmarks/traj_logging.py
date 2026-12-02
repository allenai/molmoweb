import json
from datetime import datetime
from typing import Any

import numpy as np
import fasthtml.common as ft
from PIL import Image, ImageDraw

from agent.actions import get_node_properties
from utils.eval_utils.episode import Interaction
from utils.eval_utils.episode_logger import LocalEpisodeLogger
from utils.vis_utils.html import create_page, save_html
from utils.vis_utils.vis import *


KEYS_TO_STRIP = {"axtree_str", "system_message", "user_message", "image_np"}


def _strip_non_serializable(obj: Any) -> Any:
    """Recursively strip numpy arrays and other non-JSON-serializable values."""
    if isinstance(obj, dict):
        return {
            k: _strip_non_serializable(v)
            for k, v in obj.items()
            if k not in KEYS_TO_STRIP and not isinstance(v, np.ndarray)
        }
    if isinstance(obj, list):
        return [_strip_non_serializable(item) for item in obj]
    if isinstance(obj, np.ndarray):
        return None
    return obj


# Long model output has to wrap instead of forcing the card to scroll sideways.
WRAP_STYLE = "white-space: pre-wrap; overflow-wrap: anywhere;"

CLICK_ACTION_NAMES = {"click", "dblclick", "mouse_click", "mouse_dblclick"}


def click_point(action_output: dict[str, Any]) -> tuple[float, float] | None:
    """Pixel (x, y) the agent clicked, or None if this step is not a click.

    Coordinate agents store the click as x/y viewport pixels; bid-based agents
    store the element bbox as [x, y, width, height], so use its centre.
    """
    if action_output.get("action_name") not in CLICK_ACTION_NAMES:
        return None
    action = action_output.get("action") or {}
    if action.get("x") is not None and action.get("y") is not None:
        return float(action["x"]), float(action["y"])
    bbox = action.get("bbox")
    if bbox and len(bbox) == 4:
        x, y, w, h = bbox
        return float(x) + float(w) / 2, float(y) + float(h) / 2
    return None


def click_marker(action_output: dict[str, Any], width: int, height: int) -> ft.FT | None:
    """A small red ring with a green centre dot, positioned over the screenshot."""
    point = click_point(action_output)
    if point is None or width <= 0 or height <= 0:
        return None
    x_pct = 100.0 * point[0] / width
    y_pct = 100.0 * point[1] / height
    return ft.Div(
        ft.Div(
            style=(
                "width: 5px; height: 5px; border-radius: 50%;"
                " background: #00cc00;"
            )
        ),
        style=(
            f"position: absolute; left: {x_pct:.3f}%; top: {y_pct:.3f}%;"
            " transform: translate(-50%, -50%);"
            " width: 16px; height: 16px; box-sizing: border-box;"
            " border: 2px solid #ff0000; border-radius: 50%;"
            " display: flex; align-items: center; justify-content: center;"
            " pointer-events: none;"
        ),
    )


def stringify(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, (dict, list)):
        return json.dumps(v, ensure_ascii=False, indent=2)
    return str(v)


def readable(value: Any, depth: int = 0) -> str:
    """A JSON value as indented text, with the real characters instead of the
    \\uXXXX and \\n escapes the model emits. Scalars stay on the caller's line;
    anything multi-line starts its own."""
    pad = "  " * depth
    if isinstance(value, dict):
        lines = [f"{pad}{k}:{readable(v, depth + 1)}" for k, v in value.items()]
    elif isinstance(value, list):
        lines = [f"{pad}-{readable(v, depth + 1)}" for v in value]
    elif isinstance(value, str) and "\n" in value:
        lines = [pad + line for line in value.splitlines()]
    else:
        return f" {value}"
    return "\n" + "\n".join(lines) if lines else f" {json.dumps(value)}"


def log_episode(
    interactions: list[Interaction],
    metadata: dict[str, Any],
    outdir: str,
    instruction: str,
    task_type: str,
    bb_session_id: str | None = None,
):
    instruction = stringify(instruction)
    task_type = stringify(task_type)

    logger = LocalEpisodeLogger(outdir)
    trajectory = {}

    logger.log_json(metadata, "metadata.json")

    # Save Browserbase session ID if available
    if bb_session_id is not None:
        logger.write_to_file(bb_session_id, "BB_session_id.txt")

    user_message_strs: list[str] = []
    screenshot_sizes: list[tuple[int, int]] = []
    for i, interaction in enumerate(interactions):
        screenshot = Image.fromarray(interaction.state["obs"]["screenshot"])
        screenshot_sizes.append(screenshot.size)

        screenshot_name = logger.log_screenshot(screenshot, step=i + 1)

        # Empty for visual agents (extract_axtree=False); skip the folder entirely.
        if interaction.state["obs"].get("extra_element_properties"):
            _ = logger.log_extra_element_properties(
                interaction.state["obs"]["extra_element_properties"], step=i + 1
            )

        last_model_inputs = interaction.state.get("agent_inputs", None)
        other_obs: dict[str, Any] | None = None
        if last_model_inputs is not None:
            other_obs = _strip_non_serializable({
                k: v for k, v in last_model_inputs.items()
                if k not in KEYS_TO_STRIP
            })
            user_message = stringify(last_model_inputs.get("user_message"))
        else:
            user_message = ""
        user_message_strs.append(user_message)

        user_message_name = logger.log_user_message(
            user_message_str=user_message, step=i + 1
        )

        if interaction is not None and interaction.action is not None:
            action = {
                "action_str": interaction.action.get("action_str"),
                "action_description": interaction.action.get(
                    "action_description"
                ),
            }
            ao = interaction.action["action_output"].model_dump()
            ao["action_name"] = interaction.action["action_output"].action.name
            if ao["action_name"] in ("click", "dblclick"):
                bid = ao["action"]["bid"]
                extra_props = interaction.state["obs"].get(
                    "extra_element_properties", {}
                )
                axtree = interaction.state["obs"].get("axtree_object", {})
                ao["action"]["bbox"] = extra_props.get(bid, {}).get(
                    "bbox", None
                )
                # Only get node properties if axtree is populated (not empty for visual agents)
                ao["action"]["node_properties"] = (
                    get_node_properties(bid, axtree) if axtree else None
                )
            action["action_output"] = ao
        else:
            action = {
                "action_str": None,
                "action_description": None,
                "action_output": {
                    "thought": None,
                    "action": None,
                    "action_name": None,
                },
            }

        trajectory[i + 1] = {
            "screenshot": screenshot_name,
            "user_message": user_message_name,
            "other_obs": other_obs,
            "action": action,
            "error": interaction.error,
            "action_timestamp": interaction.action_timestamp,
            "raw_output": getattr(interaction, "raw_output", None),
        }

    logger.log_json(trajectory, "trajectory.json")

    elements = [
        ft.H1(f"{stringify(metadata.get('eps_name'))} ({task_type})"),
        ft.H2("Instruction"),
        ft.I(instruction),
        ft.H2("Trajectory"),
    ]

    for k, traj_step in trajectory.items():
        action = traj_step["action"]
        raw_output = traj_step.get("raw_output", None)

        ts = traj_step.get("action_timestamp")
        if ts is None:
            action_timestamp = "N/A"
        else:
            try:
                action_timestamp = datetime.fromtimestamp(ts).strftime(
                    "%Y-%m-%d | %H:%M:%S.%f"
                )
            except Exception:
                action_timestamp = "N/A"

        action_output_pretty = readable(action.get("action_output", {})).strip()

        # Overlay the click marker on top of the (unmodified) saved screenshot.
        width, height = screenshot_sizes[k - 1]
        marker = click_marker(action.get("action_output", {}), width, height)
        screenshot_img = ft.Div(
            ft.Img(
                src=f"images/{traj_step['screenshot']}",
                style="display: block; width: 100%; height: auto;",
            ),
            *([marker] if marker is not None else []),
            style="position: relative; width: fit-content; max-width: 100%;",
        )

        elements.extend(
            [
                ft.Div(
                    ft.Card(
                        ft.Div(
                            ft.Div(
                                screenshot_img,
                                cls="col-xs-6",
                            ),
                            ft.Br(),
                            ft.Div(
                                ft.H6("Thought"),
                                ft.P(
                                    stringify(
                                        action.get("action_output", {}).get(
                                            "thought"
                                        )
                                    ),
                                    style=WRAP_STYLE,
                                ),
                                ft.H6("Action"),
                                ft.P(stringify(action.get("action_str"))),
                                ft.H6("Action Description"),
                                ft.P(
                                    stringify(action.get("action_description"))
                                ),
                                cls="col-xs-6",
                            ),
                            cls="row",
                        ),
                        header=ft.Div(
                            f"Step {k}",
                            ft.Code(action_timestamp, style="float: right;"),
                        ),
                        footer=ft.Div(
                            ft.Details(
                                ft.Summary("User Message"),
                                ft.Pre(
                                    ft.Code(stringify(user_message_strs[k - 1])),
                                    style=WRAP_STYLE,
                                ),
                            ),
                            ft.Details(
                                ft.Summary("LLM Output (structured)"),
                                ft.Pre(ft.Code(action_output_pretty), style=WRAP_STYLE),
                            ),
                            ft.Details(
                                ft.Summary("LLM Raw Output"),
                                ft.Pre(ft.Code(stringify(raw_output))),
                            ),
                        ),
                    ),
                ),
            ]
        )

    logger.write_to_file(ft.to_xml(create_page(elements)), "trajectory.html")

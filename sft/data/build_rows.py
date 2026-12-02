"""Turn one recorded episode into SFT rows: one row per step, ending at that step's assistant turn.

Row format (LlamaFactory sharegpt):
  system    "molmoweb"
  messages  user/assistant turns. The first user turn is the task goal; later ones carry the current URL, what the
            previous action did, and a fixed prompt. Only the newest user turn has the screenshot ("<image>\\n...");
            older turns keep their text. The window is the step-1 pair plus the last MAX_PAST_STEPS steps.
  assistant "<thought>\\n<tool_call>\\n{"name": "computer_use", "arguments": {...}}\\n</tool_call>"
Clicks are in a 0-1000 space, drawn from a Gaussian around the target element's centre (seed `random` per episode
for a reproducible build).
"""
import json
import os
import random
import re

SCREENSHOT_W, SCREENSHOT_H = 1280, 720   # the space recorded bboxes and scroll deltas live in
DISPLAY_SIZE = 1000                      # click coordinate space
MAX_PAST_STEPS = 30
SYSTEM = "molmoweb"
USER_MESSAGE = "Here is the next screenshot. Think about what to do next."
MAX_URL_LENGTH = 100
IMAGE_PLACEHOLDER = "<image>"
MEDIA_PLACEHOLDERS = ("<image>", "<video>", "<audio>")  # LlamaFactory errors on stray ones in page text

# Screenshot agents log mouse_click / mouse_dblclick; older trajectories log click / dblclick.
ACTION_NAME_ALIASES = {"mouse_click": "click", "mouse_dblclick": "dblclick"}
COORD_ACTIONS = {"click", "dblclick", "scroll", "scroll_at", "mouse_drag_and_drop"}
SKIP_ACTIONS = {"hover_at"}
CLICK_NAMES = {("left", "single"): "left_click", ("left", "double"): "double_click",
               ("left", "triple"): "triple_click", ("right", "single"): "right_click"}
# A few episodes stored the whole call as the message: "send_msg_to_user(text='[ANSWER] ...')".
_WRAPPED_MSG = re.compile(r"^send_msg_to_user\(\s*text\s*=\s*(['\"])(.*)\1\s*\)$", re.S)


# --- recorded action -> normalised action -------------------------------------------------------------------------

def _click_point(bbox, margin_percent=0.1):
    x_min, y_min, x_max, y_max = bbox
    x_sigma = (1 - margin_percent) * ((x_max - x_min) / 2) / 3
    y_sigma = (1 - margin_percent) * ((y_max - y_min) / 2) / 3
    return random.gauss((x_min + x_max) / 2, x_sigma), random.gauss((y_min + y_max) / 2, y_sigma)


def _norm_point(x, y, w, h, upper=DISPLAY_SIZE):
    x, y = round(x / w * upper, 1), round(y / h * upper, 1)
    return max(0, min(x, upper)), max(0, min(y, upper))


def _norm_scroll(dx, dy, w, h, upper=100):  # viewport percentages
    def n(d, dim):
        if dim == 0:
            return 0.0
        v = round(abs(d) / dim * upper, 1)
        return v if d >= 0 else -v
    return n(dx, w), n(dy, h)


def format_action(action_output, w=SCREENSHOT_W, h=SCREENSHOT_H):
    """Recorded action -> dict with normalised coordinates, or None if it has no screen target."""
    name = ACTION_NAME_ALIASES.get(action_output.get("action_name"), action_output.get("action_name"))
    action = action_output.get("action") or {}
    out = {"name": name}
    if name not in COORD_ACTIONS:
        if "bid" in action or "node_properties" in action:  # axtree-only action
            return None
        out.update(action)
        return out
    if name in ("click", "dblclick"):
        bbox = action.get("bbox")
        if not bbox or len(bbox) != 4:
            if action.get("x") is None or action.get("y") is None:
                return None
            x, y = float(action["x"]), float(action["y"])
        else:
            x1, y1, bw, bh = bbox
            x, y = _click_point([x1, y1, x1 + bw, y1 + bh])
        out["x"], out["y"] = _norm_point(x, y, w, h)
        out["button"] = action.get("button", "")
        out["click_type"] = action.get("click_type", "")
        return out
    if name == "scroll":
        out["delta_x"], out["delta_y"] = _norm_scroll(action.get("delta_x", 0), action.get("delta_y", 0), w, h)
        return out
    if name == "scroll_at":
        nx, ny = _norm_point(action["x"], action["y"], w, h)
        dx, dy = _norm_scroll(action.get("delta_x", 0), action.get("delta_y", 0), w, h)
        out.update({"x": nx, "y": ny, "delta_x": dx, "delta_y": dy})
        return out
    if name == "mouse_drag_and_drop":
        fx, fy = _norm_point(action["from_x"], action["from_y"], w, h)
        tx, ty = _norm_point(action["to_x"], action["to_y"], w, h)
        out.update({"from_x": fx, "from_y": fy, "to_x": tx, "to_y": ty})
        return out
    return None


def _raw_msg(formatted):
    msg = str(formatted.get("msg", "")).strip()
    m = _WRAPPED_MSG.match(msg)
    return m.group(2).strip() if m else msg


def _answer_text(formatted):
    msg = _raw_msg(formatted)
    return msg[len("[ANSWER]"):].strip() if msg.startswith("[ANSWER]") else msg


def _to_px(v, dim):
    return round(v / DISPLAY_SIZE * dim)


# --- normalised action -> computer_use call -----------------------------------------------------------------------

def to_tool_call(f):
    """Normalised action -> (computer_use arguments, what the next user turn says it did), or None."""
    name = f.get("name")
    if name == "click":
        x, y = float(f["x"]), float(f["y"])
        action = CLICK_NAMES.get(((f.get("button") or "left").lower(), (f.get("click_type") or "single").lower()))
        if action is None:
            return None
        px, py = float(_to_px(x, SCREENSHOT_W)), float(_to_px(y, SCREENSHOT_H))
        verb = {"left_click": "clicked", "right_click": "right-clicked",
                "double_click": "double-clicked", "triple_click": "triple-clicked"}[action]
        return {"action": action, "coordinate": [x, y]}, f"I {verb} at coordinates ({px}, {py})."
    if name == "scroll":  # delta_y is +down in % of the viewport; pixels is +up in the 0-1000 space
        dy, dx = float(f.get("delta_y", 0) or 0), float(f.get("delta_x", 0) or 0)
        if dy == 0 and dx != 0:
            pixels = dx * (DISPLAY_SIZE / 100.0)
            return ({"action": "hscroll", "pixels": round(pixels, 1)},
                    f"I scrolled horizontally by {int(pixels * SCREENSHOT_W / DISPLAY_SIZE)} pixels.")
        pixels = -dy * (DISPLAY_SIZE / 100.0)
        return {"action": "scroll", "pixels": round(pixels, 1)}, f"I scrolled {'up' if pixels > 0 else 'down'}."
    if name == "goto":
        url = str(f.get("url", ""))
        return ({"action": "visit_url", "url": url}, f"I navigated to {url}.") if url else None
    if name == "keyboard_type":
        text = str(f.get("text", ""))
        return {"action": "type", "text": text}, f"I typed '{text}'."
    if name == "keyboard_press":
        key = str(f.get("key", ""))
        if not key:
            return None
        keys = key.split("+")
        return {"action": "key", "keys": keys}, f"I pressed the following keys: {'+'.join(keys)}"
    if name == "send_msg_to_user":  # only the final answer reaches here (see convert_episode)
        return {"action": "terminate", "answer": _answer_text(f)}, _answer_text(f)
    if name == "report_infeasible":
        reason = str(f.get("infeasibility_reason", ""))
        return {"action": "terminate", "answer": reason}, reason
    if name == "noop":
        return {"action": "wait", "time": 3}, "I waited for the page to change."
    if name == "browser_nav":
        if (f.get("nav_type") or "") != "go_back":
            return None
        return {"action": "history_back"}, "I clicked the browser back button."
    if name == "mouse_drag_and_drop":
        tx, ty = float(f["to_x"]), float(f["to_y"])
        px, py = float(_to_px(tx, SCREENSHOT_W)), float(_to_px(ty, SCREENSHOT_H))
        return {"action": "left_click_drag", "coordinate": [tx, ty]}, f"I dragged to ({px}, {py})."
    return None


# --- episode -> rows ----------------------------------------------------------------------------------------------

def read_goal(ep_dir, traj):
    """metadata.json['goal'], falling back to the # GOAL block of user_message_001."""
    try:
        with open(os.path.join(ep_dir, "metadata.json")) as f:
            goal = (json.load(f).get("goal") or "").strip()
        if goal:
            return goal
    except Exception:
        pass
    um = (traj.get("1") or {}).get("user_message")
    if not um:
        return ""
    try:
        with open(os.path.join(ep_dir, "user_message", um)) as f:
            text = f.read()
    except OSError:
        return ""
    if "# GOAL" not in text:
        return ""
    return text.split("# GOAL", 1)[1].split("\n\n")[0].strip()


def convert_episode(ep_dir):
    """Returns (rows, skip/count stats)."""
    stats = {"eps": 1, "steps": 0, "rows": 0}

    def skip(reason):
        stats[reason] = stats.get(reason, 0) + 1

    if not os.path.isdir(os.path.join(ep_dir, "user_message")):
        skip("skip_no_user_message")
        return [], stats
    try:
        with open(os.path.join(ep_dir, "trajectory.json")) as f:
            traj = json.load(f)
    except Exception:
        skip("skip_bad_trajectory")
        return [], stats
    goal = read_goal(ep_dir, traj)
    if not goal:
        skip("skip_no_goal")
        return [], stats

    keys = sorted(traj, key=int)
    # Exactly one step becomes `terminate`: the last answer that no real action follows. [EXIT] messages, repeated
    # answers and mid-episode answers are dropped.
    answer_keys, last_real = [], -1
    for i, key in enumerate(keys):
        out = (traj[key].get("action") or {}).get("action_output") or {}
        name = out.get("action_name")
        if name == "send_msg_to_user":
            if not _raw_msg(out.get("action") or {}).startswith("[EXIT]"):
                answer_keys.append((i, key))
        elif name:
            last_real = i
    terminal_key = None
    for i, key in answer_keys:
        if i > last_real:
            terminal_key = key

    rows, turns, pending_observation = [], [], ""
    for key in keys:
        step = traj[key]
        stats["steps"] += 1
        out = (step.get("action") or {}).get("action_output")
        if not out:
            skip("skip_no_action_output")
            continue
        name = out.get("action_name")
        if not name or name in SKIP_ACTIONS:
            skip("skip_action_" + str(name))
            continue
        if name == "send_msg_to_user" and key != terminal_key:
            skip("skip_nonterminal_msg")
            continue
        shot = step.get("screenshot")
        if not shot:
            skip("skip_no_screenshot")
            continue
        shot_path = os.path.join(ep_dir, "images", shot)
        if not os.path.exists(shot_path):
            skip("skip_missing_screenshot")
            continue
        formatted = format_action(out)
        if formatted is None:
            skip("skip_unrepresentable_" + str(name))
            continue
        thought = (out.get("thought") or "").strip()
        if not thought:
            skip("skip_empty_thought")
            continue
        mapped = to_tool_call(formatted)
        if mapped is None:
            skip("skip_unmappable_" + str(name))
            continue
        args, observation = mapped

        if not turns:
            user_text = goal
        else:
            url = (step.get("other_obs") or {}).get("url") or ""
            prefix = f"Current URL: {url if len(url) <= MAX_URL_LENGTH else url[:MAX_URL_LENGTH] + '...'}\n" if url else ""
            user_text = (f"{prefix}{pending_observation}\n{USER_MESSAGE}" if pending_observation
                         else f"{prefix}{USER_MESSAGE}")
        call = json.dumps({"name": "computer_use", "arguments": args}, ensure_ascii=False)
        turns.append({"role": "user", "text": user_text, "shot": shot_path})
        turns.append({"role": "assistant", "text": f"{thought}\n<tool_call>\n{call}\n</tool_call>"})
        pending_observation = observation

        row = _row(turns)
        if row is None:
            skip("skip_media_placeholder")
            continue
        rows.append(row)
        stats["rows"] += 1
    return rows, stats


def _row(turns):
    keep_from = max(0, len(turns) - 2 * (MAX_PAST_STEPS + 1))
    window = turns[keep_from:]
    if keep_from > 0:
        window = turns[0:2] + window  # the goal turn stays
    last_user = max(i for i, t in enumerate(window) if t["role"] == "user")
    messages, images = [], []
    for i, t in enumerate(window):
        if t["role"] == "assistant":
            messages.append({"role": "assistant", "content": t["text"]})
        elif i == last_user:
            messages.append({"role": "user", "content": f"{IMAGE_PLACEHOLDER}\n{t['text']}"})
            images.append(t["shot"])
        else:
            messages.append({"role": "user", "content": t["text"]})
    if any(ph in m["content"] for m in messages for ph in MEDIA_PLACEHOLDERS[1:]):
        return None
    if sum(m["content"].count(IMAGE_PLACEHOLDER) for m in messages) != len(images):
        return None
    return {"messages": messages, "images": images, "system": SYSTEM}

"""Agent server for the MolmoWeb Chrome extension.

Serves MolmoWeb2's `Molmoweb2VLLMAgent` (agent/molmoweb2_vllm.py) over HTTP.
The extension posts a screenshot and the page URL; the server returns the next action
in viewport pixels. Prompting, history and coordinate mapping happen in the agent.

    uv run python extension/server/agent_server.py      # from the repository root

Endpoints:
    GET  /health  -> {"ok", "vllm_models", "config"}
    POST /step    {"session", "goal", "url", "screenshot"} -> {"thought", "args", "action", "observation", ...}
    POST /reset   {"session"} -> {"ok"}
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image

SESSION_TTL_S = 3600
REPO_ROOT = Path(__file__).resolve().parents[2]


def to_executor_action(a) -> dict:
    """Converts an agent action into the {kind, ...} dict the extension executes."""
    name = type(a).__name__
    if name == "MouseClick":
        return {"kind": "mouse_click", "x": a.x, "y": a.y, "button": a.button, "clickType": a.click_type}
    if name == "MouseMove":
        return {"kind": "mouse_move", "x": a.x, "y": a.y}
    if name == "MouseDragAndDrop":
        return {"kind": "drag_and_drop", "fromX": a.from_x, "fromY": a.from_y, "toX": a.to_x, "toY": a.to_y}
    if name == "Scroll":
        return {"kind": "scroll", "deltaX": a.delta_x, "deltaY": a.delta_y}
    if name == "KeyboardType":
        return {"kind": "type", "text": a.text}
    if name == "KeyboardPress":
        return {"kind": "keypress", "key": a.key}
    if name == "Goto":
        return {"kind": "goto", "url": a.url}
    if name == "BrowserNav":
        return {"kind": "browser_nav", "navType": a.nav_type, "index": a.index}
    if name == "Noop":
        return {"kind": "noop", "reason": a.noop_reason}
    if name == "MemorizeFact":
        return {"kind": "memorize_fact", "fact": a.fact}
    if name == "AskUserQuestion":
        return {"kind": "ask_user_question", "question": a.question}
    if name == "SendMsgToUser":
        return {"kind": "answer", "msg": a.msg}
    if name == "ReportInfeasible":
        return {"kind": "report_infeasible", "reason": a.infeasibility_reason}
    return {"kind": "report_infeasible", "reason": f"Unsupported action {name}"}


def decode_screenshot(data_url: str) -> np.ndarray:
    b64 = data_url.split(",", 1)[1] if data_url.startswith("data:") else data_url
    return np.array(Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB"))


class Sessions:
    """One agent per extension session; idle sessions expire after SESSION_TTL_S."""

    def __init__(self, make_agent):
        self.make_agent = make_agent
        self.lock = threading.Lock()
        self.items: dict[str, tuple[object, float]] = {}

    def get(self, sid: str):
        with self.lock:
            now = time.time()
            for k in [k for k, (_, t) in self.items.items() if now - t > SESSION_TTL_S]:
                del self.items[k]
            agent = self.items[sid][0] if sid in self.items else self.make_agent()
            self.items[sid] = (agent, now)
            return agent

    def drop(self, sid: str):
        with self.lock:
            self.items.pop(sid, None)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--vllm", default=os.environ.get("VLLM_URL", "http://localhost:8000"))
    p.add_argument("--model-name", default=None, help="default: the model vLLM serves")
    p.add_argument("--host", default="127.0.0.1",
                   help="use 0.0.0.0 to accept connections from other machines (no authentication)")
    p.add_argument("--port", type=int, default=8001)
    p.add_argument("--molmoweb-root", default=os.environ.get("MOLMOWEB_ROOT", str(REPO_ROOT)),
                   help="molmoweb repository root (default: the one containing this file)")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.8)
    args = p.parse_args()

    sys.path.insert(0, args.molmoweb_root)
    from agent.molmoweb2_vllm import Molmoweb2VLLMAgent
    base = args.vllm.rstrip("/")
    endpoint = base if base.endswith("/v1") else f"{base}/v1"
    config = {
        "endpoint": endpoint, "model_name": args.model_name,
        "temperature": args.temperature, "top_p": args.top_p,
    }
    sessions = Sessions(lambda: Molmoweb2VLLMAgent(**config))

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: dict):
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(data)

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

        def do_GET(self):
            if self.path != "/health":
                return self._send(404, {"error": "not found"})
            try:
                with urllib.request.urlopen(f"{endpoint}/models", timeout=5) as r:
                    models = [m["id"] for m in json.load(r).get("data", [])]
            except Exception as e:
                return self._send(502, {"ok": False, "error": f"vLLM at {endpoint} unreachable: {e}"})
            ok = args.model_name in models if args.model_name else bool(models)
            self._send(200, {"ok": ok, "vllm_models": models, "config": config})

        def do_POST(self):
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                sid = str(req["session"])
                if self.path == "/reset":
                    sessions.drop(sid)
                    return self._send(200, {"ok": True})
                if self.path != "/step":
                    return self._send(404, {"error": "not found"})
                agent = sessions.get(sid)
                obs = {
                    "goal": req["goal"],
                    "url": req.get("url", ""),
                    "screenshot": decode_screenshot(req["screenshot"]),
                    "active_page_index": [0],
                }
                _, step = agent.predict_action(obs)
                action = to_executor_action(step["action_output"].action)
                if action["kind"] == "answer":
                    sessions.drop(sid)
                self._send(200, {
                    "thought": step["thought"],
                    "args": step["action"],
                    "action": action,
                    "observation": agent.last_model_inputs["observation"],
                    "raw_output": step["raw_output"],
                    "index": step["index"],
                })
            except Exception as e:
                self._send(500, {"error": f"{type(e).__name__}: {e}"})

        def log_message(self, fmt, *a):
            sys.stderr.write(f"[agent_server] {self.address_string()} {fmt % a}\n")

    print(f"[agent_server] vLLM {endpoint}, listening on {args.host}:{args.port}", flush=True)
    print(f"[agent_server] config {json.dumps(config)}", flush=True)
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()

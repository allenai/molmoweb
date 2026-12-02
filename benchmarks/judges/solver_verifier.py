"""
Solver-side trajectory verifier: did this attempt actually accomplish the task?

This is the selector for a best-of-k solver. It is deliberately NOT the benchmark judge:
scoring uses `webjudge_online_mind2web` (o4-mini), while this runs on a frontier Gemini or
OpenAI model. Selecting with the scoring judge would be circular, and for the real
trajectory-generation pipeline the verifier has to stand on its own anyway.

It is tuned for precision over recall. A rejected attempt costs only compute; an accepted
bad attempt poisons the training set.
"""
import json
import os
from typing import Literal

from PIL import Image
from pydantic import BaseModel, Field

VERIFIER_MODEL = os.environ.get("VERIFIER_MODEL", "gemini-3.1-pro-preview")
VERIFIER_BACKBONE = os.environ.get("VERIFIER_BACKBONE", "gemini")
# Screenshots per trajectory handed to the verifier: first, last, and an even spread.
MAX_FRAMES = int(os.environ.get("VERIFIER_MAX_FRAMES", "12"))
# "direct" asks whether the attempt looks right. "derive" makes the verifier work out
# the answer from the evidence itself before comparing -- a much harder check to pass
# by plausibility alone, which is what limits precision in direct mode.
VERIFIER_MODE = os.environ.get("VERIFIER_MODE", "direct")
# Independent votes; acceptance requires unanimity, trading recall for precision.
VERIFIER_VOTES = int(os.environ.get("VERIFIER_VOTES", "1"))

SYSTEM = """You verify whether a web agent actually accomplished a task.

You are given the task, the sequence of actions the agent took, its final answer, and
screenshots sampled across the episode in order (the last one is the final state).

Decide whether every requirement of the task was satisfied, judging only from the evidence
in front of you.

Be strict, and default to rejecting:
- Every constraint the task states -- each filter, attribute, range, sort order, date,
  location, quantity, frequency -- must have been applied and be visible in the evidence.
  A result that merely happens to satisfy a constraint, without the constraint having been
  applied, is not enough.
- Every piece of information the task asks for must appear in the final answer, with real
  values rather than a description of where to find them.
- Any value in the answer that does not appear anywhere in the evidence is a fabrication.
  Reject.
- For a task that changes state, the evidence must show the change took effect.

Reject if you are unsure. `confidence` is your probability that an independent strict
grader would call this a success.
"""


SYSTEM_DERIVE = """You check a web agent's work by doing the task yourself from its evidence.

You are given the task, the actions the agent took, its final answer, and screenshots
sampled across the episode in order (the last is the final state).

Work in this order:
1. List every constraint the task states -- each filter, attribute, range, sort order,
   date, location, quantity, frequency.
2. For each constraint, decide from the screenshots and actions whether it was actually
   applied through the site's interface and is visible in the evidence. Applying it is what
   counts; a result that merely happens to satisfy it does not.
3. Ignoring the agent's answer entirely, work out what the answer should be from the
   evidence alone, and record that as `derived_answer`. If the evidence does not determine
   an answer, say so.
4. Only then compare your derived answer with the agent's.

Accept only when every constraint was applied and your independently derived answer agrees
with the agent's. Reject if the evidence does not determine an answer, if any value in the
agent's answer does not appear in the evidence, or if you are unsure.

`confidence` is your probability that an independent strict grader would call this success.
"""


class DeriveVerdict(BaseModel):
    constraints: list[str] = Field(description="Every constraint the task states.")
    constraints_applied: list[str] = Field(
        description="Which of those constraints the evidence shows were actually applied."
    )
    derived_answer: str = Field(
        description="The answer you derive from the evidence alone, ignoring the agent's."
    )
    agrees_with_agent: bool = Field(
        description="Whether your derived answer agrees with the agent's answer."
    )
    reason: str = Field(description="One or two sentences justifying the decision.")
    accept: bool = Field(description="True only if the task was fully accomplished.")
    confidence: float = Field(
        description="Probability from 0 to 1 that a strict grader would call this success."
    )


class VerifierVerdict(BaseModel):
    unmet_requirements: list[str] = Field(
        description="Task requirements not demonstrably satisfied. Empty if all were."
    )
    fabricated_values: list[str] = Field(
        description="Values in the answer not supported by the evidence. Empty if none."
    )
    reason: str = Field(description="One or two sentences justifying the decision.")
    accept: bool = Field(description="True only if the task was fully accomplished.")
    confidence: float = Field(
        description="Probability from 0 to 1 that a strict grader would call this success."
    )


# Held at module level: a client created inline as a temporary can be garbage-collected
# mid-request, which surfaces as "Cannot send a request, as the client has been closed".
_CLIENT = None


def _client():
    global _CLIENT
    if _CLIENT is None:
        if VERIFIER_BACKBONE == "gemini":
            from google import genai
            _CLIENT = genai.Client()
        else:
            from openai import OpenAI
            _CLIENT = OpenAI()
    return _CLIENT


def _sample_frames(n: int, k: int) -> list[int]:
    """Indices of k frames spread across n, always keeping the first and last."""
    if n <= k:
        return list(range(n))
    step = (n - 1) / (k - 1)
    return sorted({round(i * step) for i in range(k)})


def read_attempt(sample_dir: str) -> tuple[list[Image.Image], list[str], str]:
    """Screenshots, action strings, and final answer for one attempt."""
    trajectory = json.load(open(os.path.join(sample_dir, "trajectory.json")))
    steps = [trajectory[k] for k in sorted(trajectory, key=int)]

    answer, last_msg = None, None
    actions = []
    for step in steps:
        out = step["action"]["action_output"]
        actions.append(step["action"].get("action_str") or "")
        action = out.get("action") or {}
        msg = action.get("msg")
        if msg:
            if msg.startswith("[ANSWER]"):
                answer = msg[len("[ANSWER]"):].strip()
            elif not msg.startswith("[EXIT]"):
                last_msg = msg
    if answer is None:
        answer = last_msg or "(the agent never produced an answer)"

    images = []
    for i in _sample_frames(len(steps), MAX_FRAMES):
        path = os.path.join(sample_dir, "images", steps[i]["screenshot"])
        if os.path.exists(path):
            with Image.open(path) as img:
                images.append((i + 1, img.copy()))
    return images, actions, answer


def _user_text(task: str, actions: list[str], answer: str) -> str:
    numbered = "\n".join(f"{i + 1}. {a}" for i, a in enumerate(actions))
    return (
        f"# TASK\n{task}\n\n"
        f"# ACTIONS THE AGENT TOOK ({len(actions)} steps)\n{numbered}\n\n"
        f"# THE AGENT'S FINAL ANSWER\n{answer}\n"
    )


def _cache_name() -> str:
    if VERIFIER_MODE == "direct" and VERIFIER_VOTES == 1:
        return "solver_verifier_verdict.json"  # keep the original path comparable
    return f"solver_verifier_{VERIFIER_MODE}_v{VERIFIER_VOTES}.json"


def verify_attempt(task: str, sample_dir: str) -> dict:
    """Verify one attempt. Result is cached next to the trajectory."""
    cache = os.path.join(sample_dir, _cache_name())
    if os.path.exists(cache):
        try:
            return json.load(open(cache))
        except Exception:
            pass

    votes = [_verify_once(task, sample_dir) for _ in range(VERIFIER_VOTES)]
    if VERIFIER_VOTES == 1:
        verdict = votes[0]
    else:
        verdict = dict(
            votes[0],
            accept=all(v.get("accept") for v in votes),
            confidence=min(float(v.get("confidence", 0.0)) for v in votes),
            votes=[bool(v.get("accept")) for v in votes],
        )
    verdict["verifier_model"] = VERIFIER_MODEL
    verdict["verifier_mode"] = VERIFIER_MODE
    with open(cache, "w") as f:
        json.dump(verdict, f, indent=2)
    return verdict


def _verify_once(task: str, sample_dir: str) -> dict:
    images, actions, answer = read_attempt(sample_dir)
    text = _user_text(task, actions, answer)
    system = SYSTEM_DERIVE if VERIFIER_MODE == "derive" else SYSTEM
    schema = DeriveVerdict if VERIFIER_MODE == "derive" else VerifierVerdict

    if VERIFIER_BACKBONE == "gemini":
        import io as _io

        from google.genai import types

        parts = [types.Part.from_text(text=text)]
        for step_i, img in images:
            buf = _io.BytesIO()
            img.save(buf, format="PNG")
            parts.append(types.Part.from_text(text=f"screenshot at step {step_i}:"))
            parts.append(types.Part.from_bytes(data=buf.getvalue(), mime_type="image/png"))
        resp = _client().models.generate_content(
            model=VERIFIER_MODEL,
            contents=[types.Content(role="user", parts=parts)],
            config=types.GenerateContentConfig(
                system_instruction=system,
                response_mime_type="application/json",
                response_schema=schema,
                thinking_config=types.ThinkingConfig(thinking_level="high"),
            ),
        )
        return schema.model_validate_json(resp.text).model_dump()
    else:
        import base64
        import io as _io

        content = [{"type": "input_text", "text": text}]
        for step_i, img in images:
            buf = _io.BytesIO()
            img.save(buf, format="PNG")
            b64 = base64.b64encode(buf.getvalue()).decode()
            content.append({"type": "input_text", "text": f"screenshot at step {step_i}:"})
            content.append(
                {"type": "input_image", "image_url": f"data:image/png;base64,{b64}"}
            )
        resp = _client().responses.parse(
            model=VERIFIER_MODEL,
            instructions=system,
            input=[{"role": "user", "content": content}],
            text_format=schema,
            reasoning={"effort": "high"},
        )
        return resp.output_parsed.model_dump()

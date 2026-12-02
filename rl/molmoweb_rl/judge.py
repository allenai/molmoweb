"""Episode reward from an LLM judge (OpenAI chat completions API).

The prompt follows Online-Mind2Web's WebJudge: the task, the agent's action history and the last
8 screenshots. The judge lists the task's key points, writes a note and a 1-5 relevance score
per screenshot, and ends with a Status line. Returns (1.0 or 0.0, judge text), or (None, error)
when the API never answered, so the caller can drop the episode instead of scoring it.
"""

import asyncio
import base64
import io
import math
import os

import numpy as np
from openai import AsyncOpenAI
from PIL import Image

MODEL = os.environ.get("JUDGE_MODEL", "gpt-6-luna")
N_SHOTS = 8
MAX_PIXELS = 921600

SYSTEM = """You are an expert in evaluating the performance of a web navigation agent. The agent is designed to help a human user navigate a website to complete a task. Given the user's task, the agent's action history and screenshots of the web pages in the agent's trajectory, your goal is to determine whether the agent has completed the task and achieved all requirements.

First identify the key points explicitly stated in the task description: critical elements, conditions, or steps explicitly mentioned in the task. Do not infer or add any unstated elements. Words such as "best," "highest," "cheapest," "latest," "most recent," "lowest," "closest," "highest-rated," "largest," and "newest" must go through the sort function (e.g., the key point should be "Filter by highest").

Then judge the trajectory. Your judgment must strictly follow the following evaluation criteria!
*Important Evaluation Criteria*:
1: The filtered results must be displayed correctly. If filters were not properly applied (i.e., missing selection, missing confirmation, or no visible effect in results), the task is not considered successful.
2: You must carefully check whether these snapshots and action history meet these key points. Ensure that specific filter conditions, such as "best," "highest," "cheapest," "latest," "most recent," "lowest," "closest," "highest-rated," "largest," and "newest" are correctly applied using the filter function(e.g., sort function).
3: Certain key points or requirements should be applied by the filter. Otherwise, a search with all requirements as input will be deemed a failure since it cannot guarantee that all results meet the requirements!
4: If the task requires filtering by a specific range of money, years, or the number of beds and bathrooms, the applied filter must exactly match the given requirement. Any deviation results in failure. To ensure the task is successful, the applied filter must precisely match the specified range without being too broad or too narrow.
Examples of Failure Cases:
- If the requirement is less than $50, but the applied filter is less than $25, it is a failure.
- If the requirement is $1500-$2500, but the applied filter is $2000-$2500, it is a failure.
- If the requirement is $25-$200, but the applied filter is $0-$200, it is a failure.
- If the required years are 2004-2012, but the filter applied is 2001-2012, it is a failure.
- If the required years are before 2015, but the applied filter is 2000-2014, it is a failure.
- If the task requires exactly 2 beds, but the filter applied is 2+ beds, it is a failure.
5: Some tasks require a submission action or a display of results to be considered successful.
6: If the retrieved information is invalid or empty(e.g., No match was found), but the agent has correctly performed the required action, it should still be considered successful.
7: If the current page already displays all available items, then applying a filter is not necessary. As long as the agent selects items that meet the requirements (e.g., the cheapest or lowest price), the task is still considered successful.

*IMPORTANT*
Format your response exactly as shown below:

Key points
<numbered list of the key points, one per line>

Final response
Thoughts: <your thoughts and reasoning process based on double-checking each key points and the evaluation criteria>
Status: "success" or "failure\""""

_NOTES_RULE = """Then examine each screenshot in order. For each one, write one or two sentences on what it shows that matters for the task: the page, any search query, which filters and sort options are visibly selected, and the results displayed. Give each screenshot a relevance score from 1 to 5 (1: no necessary steps or relevant information; 3: some relevant steps or hints but lacking clarity or completeness; 5: clearly displays necessary steps or evidence crucial for completing the task).

Then judge the trajectory."""
_NOTES_FORMAT = """Key points
<numbered list of the key points, one per line>

Screenshot notes
Screenshot <k>: <what it shows> Score: <1-5>
<one line per screenshot, in order>

Final response"""


SYSTEM_NOTES = SYSTEM.replace("Then judge the trajectory.", _NOTES_RULE).replace(
    "Key points\n<numbered list of the key points, one per line>\n\nFinal response", _NOTES_FORMAT)

_client = None


def _jpeg_url(shot: np.ndarray) -> str:
    im = Image.fromarray(shot)
    if im.width * im.height > MAX_PIXELS:
        f = math.sqrt(MAX_PIXELS / (im.width * im.height))
        im = im.resize((int(im.width * f), int(im.height * f)))
    buf = io.BytesIO()
    im.convert("RGB").save(buf, format="JPEG")
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def build_messages(task: str, actions: list[str], shots: list[np.ndarray]) -> list[dict]:
    n = len(shots)
    picked = range(max(0, n - N_SHOTS), n)
    history = "\n".join(f"{i + 1}. {a}" for i, a in enumerate(actions))
    content = [{"type": "text", "text": f"User Task: {task}\n\nAction History:\n{history}\n\n"
                f"Screenshots from the agent's trajectory ({len(picked)} of {n} shown):\n"}]
    for k in picked:
        content.append({"type": "text", "text": f"Screenshot {k + 1} of {n}:\n"})
        content.append({"type": "image_url", "image_url": {"url": _jpeg_url(shots[k]), "detail": "high"}})
        if k != n - 1:
            content.append({"type": "text", "text": "\n"})
    return [{"role": "system", "content": SYSTEM_NOTES}, {"role": "user", "content": content}]


def parse_verdict(text: str) -> float:
    """1.0 if the last Status line says success; a missing Status line counts as failure."""
    parts = (text or "").lower().rsplit("status:", 1)
    return 1.0 if len(parts) == 2 and "success" in parts[1] else 0.0


async def judge(task: str, actions: list[str], shots: list[np.ndarray]) -> tuple[float | None, str]:
    global _client
    _client = _client or AsyncOpenAI()
    messages = build_messages(task, actions, shots)
    for attempt in range(4):
        try:
            response = await asyncio.wait_for(
                _client.chat.completions.create(model=MODEL, messages=messages, max_completion_tokens=8192),
                timeout=float(os.environ.get("JUDGE_TIMEOUT_SECS", "120")))
            text = response.choices[0].message.content or ""
            return parse_verdict(text), text
        except Exception as e:
            last = repr(e)
            await asyncio.sleep(5 * (attempt + 1))
    return None, f"judge failed: {last}"

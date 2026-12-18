"""vLLM server for agent/openwebrl_vllm.py with an SGLang-style raw-text /generate.

OpenWebRL's eval sends a fully rendered prompt (chat template already applied, history
blocks restored, `<think>\\n` prefilled) plus screenshots to SGLang's /generate. The OpenAI
chat endpoint would re-template the messages, so this wraps vLLM's AsyncLLM directly:
the prompt text carries `<|vision_start|><|image_pad|><|vision_end|>` placeholders that the
Qwen3-VL processor expands, exactly as SGLang does.

POST /generate {"text", "image_data": [data URLs], "sampling_params": {temperature, top_p,
top_k, max_new_tokens, repetition_penalty}, "max_context_len"}
  -> {"text", "finish_reason": {"type": stop|length|abort|context_limit}, "prompt_tokens",
      "completion_tokens"}

"context_limit" reproduces generate_browser.py's pre-generation guard: prompt tokens
(counted with the checkpoint's HF processor, as `_encode_with_processor` does) plus
max_new_tokens exceeding rollout_max_context_len (32768) ends the episode untried.

Pinned to the official preset: 32768 context (SGLANG_CONTEXT_LENGTH in the reference), bf16,
up to 4 images per prompt. Env: CKPT (default OpenWebRL/OpenWebRL-4B), PORT (8006), HOST.

    CKPT=OpenWebRL/OpenWebRL-4B python -m agent.openwebrl_vllm_server
"""

from __future__ import annotations

import asyncio
import base64
import io
import os
import uuid

import uvicorn
from fastapi import FastAPI
from PIL import Image
from pydantic import BaseModel

CKPT = os.environ.get("CKPT", "OpenWebRL/OpenWebRL-4B")
MAX_MODEL_LEN = 32768
GPU_MEMORY_UTILIZATION = 0.9
LIMIT_MM_IMAGES = 4

app = FastAPI()
_engine = None
_processor = None
_proc_lock = None  # created on the server loop


class GenerateRequest(BaseModel):
    text: str
    image_data: list[str] = []
    sampling_params: dict = {}
    max_context_len: int | None = None


def _decode(data_url: str) -> Image.Image:
    b64 = data_url.split(",", 1)[1] if "," in data_url else data_url
    return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")


def _count_prompt_tokens(text: str, images: list[Image.Image]) -> int:
    if not images:
        return len(_processor.tokenizer.encode(text, add_special_tokens=False))
    out = _processor(text=[text], images=images, return_tensors="pt")
    return int(out["input_ids"].shape[-1])


@app.on_event("startup")
async def _startup() -> None:
    global _engine, _processor, _proc_lock
    _proc_lock = asyncio.Lock()
    from transformers import AutoProcessor
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    _processor = AutoProcessor.from_pretrained(CKPT, trust_remote_code=True)
    args = AsyncEngineArgs(
        model=CKPT,
        dtype="bfloat16",
        max_model_len=MAX_MODEL_LEN,
        gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
        tensor_parallel_size=1,
        limit_mm_per_prompt={"image": LIMIT_MM_IMAGES},
        trust_remote_code=True,
        disable_log_stats=True,
    )
    _engine = AsyncLLM.from_engine_args(args)
    print(f"[openwebrl_vllm_server] ready: {CKPT} max_model_len={MAX_MODEL_LEN}", flush=True)


@app.get("/health")
async def health():
    return {"ok": _engine is not None}


@app.post("/generate")
async def generate(req: GenerateRequest):
    from vllm import SamplingParams

    images = [_decode(u) for u in req.image_data]
    sp = req.sampling_params
    max_new = int(sp.get("max_new_tokens", 4096))

    async with _proc_lock:  # one processor call at a time; it is not documented thread-safe
        n_prompt = await asyncio.to_thread(_count_prompt_tokens, req.text, images)
    if req.max_context_len and n_prompt + max_new > req.max_context_len:
        return {"text": "", "finish_reason": {"type": "context_limit"},
                "prompt_tokens": n_prompt, "completion_tokens": 0}

    params = SamplingParams(
        temperature=float(sp.get("temperature", 0.0)),
        top_p=float(sp.get("top_p", 1.0)),
        top_k=int(sp.get("top_k", -1)),
        repetition_penalty=float(sp.get("repetition_penalty", 1.0)),
        max_tokens=max_new,
        skip_special_tokens=True,   # SGLang default
    )
    prompt = {"prompt": req.text}
    if images:
        prompt["multi_modal_data"] = {"image": images}

    final = None
    async for out in _engine.generate(prompt, params, request_id=uuid.uuid4().hex):
        final = out
    comp = final.outputs[0]
    finish = comp.finish_reason or "stop"
    if finish not in ("stop", "length"):
        finish = "abort"
    return {
        "text": comp.text,
        "finish_reason": {"type": finish},
        "prompt_tokens": len(final.prompt_token_ids or []),
        "completion_tokens": len(comp.token_ids),
    }


def main() -> None:
    uvicorn.run(app, host=os.environ.get("HOST", "0.0.0.0"), port=int(os.environ.get("PORT", "8006")),
                log_level="warning")


if __name__ == "__main__":
    main()

"""Launches a vLLM OpenAI-compatible server for Fara-1.5 inference.

Deliberately serves the checkpoint's own chat template with no override and no
reasoning parser, matching the reference harness's plain `vllm serve <model>`.
That template opens a <think> block in the generation prompt, so responses come
back as reasoning, then the visible text, then the <tool_call> -- which is what
agent/fara15_vllm.py parses. Passing --chat-template or a reasoning parser here
would change the prompt the model was trained against.

Env vars: CKPT (default: microsoft/Fara1.5-9B), PORT (8005),
HOST, SERVED_MODEL_NAME, TENSOR_PARALLEL_SIZE, MAX_MODEL_LEN (65536),
GPU_MEMORY_UTILIZATION, LIMIT_MM_IMAGES (10), GDN_PREFILL_BACKEND.
"""

import json
import os
import sys

DEFAULT_CKPT = "microsoft/Fara1.5-9B"


def main() -> None:
    ckpt = os.environ.get("CKPT", DEFAULT_CKPT)
    port = os.environ.get("PORT", "8005")
    host = os.environ.get("HOST", "0.0.0.0")
    served_model_name = os.environ.get("SERVED_MODEL_NAME", "model")
    tensor_parallel_size = os.environ.get("TENSOR_PARALLEL_SIZE", "1")
    # Fara supports 262144 tokens, but a browsing trajectory with 3 screenshots
    # stays well under 64k; a smaller window leaves more room for the KV cache.
    max_model_len = os.environ.get("MAX_MODEL_LEN", "65536")
    gpu_memory_utilization = os.environ.get("GPU_MEMORY_UTILIZATION", "0.9")
    limit_mm_images = os.environ.get("LIMIT_MM_IMAGES", "10")

    # Resolve the api_server path directly from the installed vllm package so that
    # a competing system-level vllm in the container cannot shadow it via
    # Python's -m module resolution.
    import vllm.entrypoints.openai.api_server as _api_mod
    api_server_path = _api_mod.__file__
    print(f"[fara15_vllm_server] vllm={__import__('vllm').__version__} api_server={api_server_path}")

    cmd = [
        sys.executable, api_server_path,
        "--model", ckpt,
        "--host", host,
        "--port", port,
        "--served-model-name", served_model_name,
        "--tensor-parallel-size", tensor_parallel_size,
        "--max-model-len", max_model_len,
        "--gpu-memory-utilization", gpu_memory_utilization,
        "--dtype", "bfloat16",
        # vLLM 0.19 parses this as JSON, not as key=value.
        "--limit-mm-per-prompt", json.dumps({"image": int(limit_mm_images)}),
        "--trust-remote-code",
        "--disable-uvicorn-access-log",
        # Silence the per-interval "Avg prompt throughput: ... GPU KV cache usage: ..."
        # lines, which otherwise flood the logs for the whole eval.
        "--disable-log-stats",
    ]

    use_gdn = os.environ.get("GDN_PREFILL_BACKEND", "1").strip() not in ("0", "false", "no")
    if use_gdn:
        cmd += ["--gdn-prefill-backend", "triton"]  # avoid ninja JIT for Qwen3.5 GDN layers

    print(f"[fara15_vllm_server] Starting vLLM server: {' '.join(cmd)}")
    os.execvp(sys.executable, cmd)


if __name__ == "__main__":
    main()

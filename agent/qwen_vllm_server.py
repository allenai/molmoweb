"""Launches a vLLM OpenAI-compatible server for Qwen inference.
Env vars: CKPT (required), PORT (8003), HOST, SERVED_MODEL_NAME, TENSOR_PARALLEL_SIZE,
MAX_MODEL_LEN (32768), ENABLE_THINKING, GPU_MEMORY_UTILIZATION."""

import os
import sys


def main() -> None:
    ckpt = os.environ.get("CKPT", "Qwen/Qwen3.5-9B")
    port = os.environ.get("PORT", "8003")
    host = os.environ.get("HOST", "0.0.0.0")
    served_model_name = os.environ.get("SERVED_MODEL_NAME", "model")
    tensor_parallel_size = os.environ.get("TENSOR_PARALLEL_SIZE", "1")
    max_model_len = os.environ.get("MAX_MODEL_LEN", "32768")
    gpu_memory_utilization = os.environ.get("GPU_MEMORY_UTILIZATION", "0.9")
    enable_thinking = os.environ.get("ENABLE_THINKING", "0").strip() in ("1", "true", "yes")

    # Resolve the api_server path directly from the installed vllm package so that
    # a competing system-level vllm in the container cannot shadow it via
    # Python's -m module resolution.
    import vllm.entrypoints.openai.api_server as _api_mod
    api_server_path = _api_mod.__file__
    print(f"[qwen_vllm_server] vllm={__import__('vllm').__version__} api_server={api_server_path}")

    cmd = [
        sys.executable, api_server_path,
        "--model", ckpt,
        "--host", host,
        "--port", port,
        "--served-model-name", served_model_name,
        "--tensor-parallel-size", tensor_parallel_size,
        "--max-model-len", max_model_len,
        "--gpu-memory-utilization", gpu_memory_utilization,
        "--trust-remote-code",
        "--disable-uvicorn-access-log",
        # Silence the per-interval "Avg prompt throughput: ... GPU KV cache usage: ..."
        # lines, which otherwise flood the logs for the whole eval.
        "--disable-log-stats",
    ]

    use_gdn = os.environ.get("GDN_PREFILL_BACKEND", "1").strip() not in ("0", "false", "no")
    if use_gdn:
        cmd += ["--gdn-prefill-backend", "triton"]  # avoid ninja JIT for Qwen3.5 GDN layers


    if enable_thinking:
        # Enable the Qwen3 reasoning parser so <think>...</think> blocks are
        # exposed in reasoning_content rather than leaking into the main text.
        cmd += ["--enable-reasoning-parser", "--reasoning-parser", "qwen3"]

    print(f"[qwen_vllm_server] Starting vLLM server: {' '.join(cmd)}")
    os.execvp(sys.executable, cmd)


if __name__ == "__main__":
    main()

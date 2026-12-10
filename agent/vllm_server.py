"""Launches a vLLM OpenAI-compatible server for one of the vLLM-backed agents.

    python -m agent.vllm_server <agent_type>      # fara15 | molmoweb2 | qwen35_computer_use | qwen_vllm | glm_solver

Each preset is the serving config that agent's prompt was built against:

  fara15, molmoweb2, qwen35_computer_use
      The checkpoint's own chat template with no override and no reasoning parser, matching
      the reference harness's plain `vllm serve <model>`. Fara's template opens a <think>
      block in the generation prompt, so responses come back as reasoning, then the visible
      text, then the <tool_call>; molmoweb2 and qwen35_computer_use turn thinking off per
      request (chat_template_kwargs enable_thinking=false). Passing --chat-template or a
      reasoning parser would change the prompt the model was trained against.
  qwen_vllm, qwen_vllm_axtree
      32k context; ENABLE_THINKING=1 adds the qwen3 reasoning parser so <think> blocks land in
      reasoning_content instead of the main text.
  glm_solver
      GLM-5.3-Flash FP8 on 8 GPUs; needs a vLLM build that has the model (the
      vllm/vllm-openai:glm53-flash image). Thinking is always on, so the glm45 reasoning
      parser is required, and the agent requests actions as native tool calls (glm47 parser).

Env vars: CKPT (default: the preset's model), PORT (the agent's default endpoint port),
HOST, SERVED_MODEL_NAME, TENSOR_PARALLEL_SIZE, MAX_MODEL_LEN, GPU_MEMORY_UTILIZATION,
LIMIT_MM_IMAGES, GDN_PREFILL_BACKEND, ENABLE_THINKING.

Deliberately imports nothing from agent/: it runs in the vLLM venv, which does not carry the
agents' dependencies.
"""

import json
import os
import sys

_TOOL_CALL = {
    "port": "8005",
    # A browsing trajectory with 3 screenshots stays well under 64k; a smaller window than
    # the model's 262k leaves more room for the KV cache.
    "max_model_len": "65536",
    "dtype": "bfloat16",
    "limit_mm_images": "10",
}

PRESETS = {
    "fara15": {**_TOOL_CALL, "ckpt": "microsoft/Fara1.5-9B"},
    "molmoweb2": {**_TOOL_CALL, "ckpt": "allenai/molmoweb2_9B"},
    "qwen35_computer_use": {**_TOOL_CALL, "ckpt": "Qwen/Qwen3.5-9B"},
    "qwen_vllm": {"ckpt": "Qwen/Qwen3.5-9B", "port": "8003", "max_model_len": "32768",
                  "reasoning_parser": True},
}
PRESETS["qwen_vllm_axtree"] = PRESETS["qwen_vllm"]
PRESETS["glm_solver"] = {
    "ckpt": "zai-org/GLM-5.3-Flash", "port": "8000", "max_model_len": "131072",
    "served_model_name": "glm-5.3-flash",   # what agent/glm_solver_agent.py requests
    "tensor_parallel_size": "8", "limit_mm_images": "8", "gdn": False,
    "extra": ["--max-num-seqs", "64", "--reasoning-parser", "glm45",
              "--tool-call-parser", "glm47", "--enable-auto-tool-choice",
              "--safetensors-load-strategy=prefetch"],
}


def _on(name: str, default: str) -> bool:
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes")


def build_command(agent_type: str, api_server_path: str) -> list[str]:
    if agent_type not in PRESETS:
        raise SystemExit(f"unknown agent_type {agent_type!r}; one of: {', '.join(PRESETS)}")
    preset = PRESETS[agent_type]
    env = os.environ.get
    cmd = [
        sys.executable, api_server_path,
        "--model", env("CKPT", preset["ckpt"]),
        "--host", env("HOST", "0.0.0.0"),
        "--port", env("PORT", preset["port"]),
        "--served-model-name", env("SERVED_MODEL_NAME", preset.get("served_model_name", "model")),
        "--tensor-parallel-size", env("TENSOR_PARALLEL_SIZE", preset.get("tensor_parallel_size", "1")),
        "--max-model-len", env("MAX_MODEL_LEN", preset["max_model_len"]),
        "--gpu-memory-utilization", env("GPU_MEMORY_UTILIZATION", "0.9"),
    ]
    if "dtype" in preset:
        cmd += ["--dtype", preset["dtype"]]
    if "limit_mm_images" in preset:
        # vLLM 0.19 parses this as JSON, not as key=value.
        limit = int(env("LIMIT_MM_IMAGES", preset["limit_mm_images"]))
        cmd += ["--limit-mm-per-prompt", json.dumps({"image": limit})]
    cmd += [
        "--trust-remote-code",
        "--disable-uvicorn-access-log",
        # Silence the per-interval "Avg prompt throughput: ... GPU KV cache usage: ..."
        # lines, which otherwise flood the logs for the whole eval.
        "--disable-log-stats",
    ]
    cmd += preset.get("extra", [])
    if preset.get("gdn", True) and _on("GDN_PREFILL_BACKEND", "1"):
        cmd += ["--gdn-prefill-backend", "triton"]  # avoid ninja JIT for Qwen3.5 GDN layers
    if preset.get("reasoning_parser") and _on("ENABLE_THINKING", "0"):
        cmd += ["--enable-reasoning-parser", "--reasoning-parser", "qwen3"]
    return cmd


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(f"usage: python -m agent.vllm_server <{'|'.join(PRESETS)}>")
    # Resolve the api_server path from the installed vllm package so that a competing
    # system-level vllm in the container cannot shadow it via -m module resolution.
    import vllm.entrypoints.openai.api_server as _api_mod

    cmd = build_command(sys.argv[1], _api_mod.__file__)
    print(f"[vllm_server] vllm={__import__('vllm').__version__} api_server={_api_mod.__file__}")
    print(f"[vllm_server] Starting vLLM server: {' '.join(cmd)}")
    os.execvp(sys.executable, cmd)


if __name__ == "__main__":
    main()

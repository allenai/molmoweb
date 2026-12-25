FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Only install what the extension agent server imports; benchmark/training dependencies
# and vLLM stay out of this lightweight container.
RUN pip install --no-cache-dir \
    "numpy>=2.0" \
    "Pillow>=11.0" \
    "openai>=2.8.1" \
    "pydantic>=2.0" \
    "tenacity==9.1.2"

COPY agent/ /app/agent/
COPY extension/server/agent_server.py /app/extension/server/agent_server.py

EXPOSE 8001
ENTRYPOINT ["python", "-u", "/app/extension/server/agent_server.py"]

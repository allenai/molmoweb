"""Thin async OpenAI chat client for the vendored Universal Verifier.

Replaces fara's ``webeval.oai_clients`` (Azure/OpenAI wrappers + retry
load-balancer). The verifier only needs ``await client.create(messages=...,
json_output=...)`` returning an object with ``.content`` and
``supports_json()``. Messages are plain OpenAI chat dicts.
"""

from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

from openai import AsyncOpenAI

# Paper: GPT-5.2 for rubric generation / scoring, o4-mini for the per-screenshot
# relevance matrix (Step 2). Override with UV_JUDGE_MODEL / UV_RELEVANCE_MODEL.
DEFAULT_JUDGE_MODEL = "gpt-5.2"
DEFAULT_RELEVANCE_MODEL = "gpt-6-luna"  # o4-mini was deprecated by OpenAI (404 model_not_found)


@dataclass
class RequestUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    num_calls: int = 1

    def __add__(self, other: "RequestUsage") -> "RequestUsage":
        return RequestUsage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            reasoning_tokens=self.reasoning_tokens + other.reasoning_tokens,
            num_calls=self.num_calls + other.num_calls,
        )


@dataclass
class CreateResult:
    content: Any
    usage: RequestUsage = field(default_factory=RequestUsage)
    finish_reason: Optional[str] = None
    cached: bool = False
    message: Any = None
    tool_calls: Optional[list] = None


class ChatCompletionClient:
    """Interface the verifier code is written against."""

    model: str = ""

    def supports_json(self) -> bool:
        return True

    async def create(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]] = (),
        json_output: Optional[bool] = None,
        extra_create_args: Mapping[str, Any] = {},
    ) -> CreateResult:
        raise NotImplementedError


class OpenAIChatClient(ChatCompletionClient):
    """``openai.AsyncOpenAI`` chat-completions client.

    ``max_concurrency`` bounds in-flight requests per client: one trajectory
    fans out ~50 parallel relevance calls, and the judge runs many
    trajectories in parallel processes.
    """

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
        max_retries: int = 8,
        timeout: float = 600.0,
        max_concurrency: int = 8,
        **create_kwargs: Any,
    ):
        self.model = model
        self._create_kwargs = create_kwargs
        self.client = AsyncOpenAI(
            api_key=api_key or os.environ.get("OPENAI_API_KEY"),
            base_url=base_url,
            max_retries=max_retries,
            timeout=timeout,
        )
        self._max_concurrency = max_concurrency
        self._semaphores: dict[Any, asyncio.Semaphore] = {}
        self.total_usage = RequestUsage(num_calls=0)

    def _semaphore(self) -> asyncio.Semaphore:
        # One semaphore per event loop (the judge calls asyncio.run per trajectory).
        loop = asyncio.get_running_loop()
        sem = self._semaphores.get(loop)
        if sem is None:
            sem = self._semaphores[loop] = asyncio.Semaphore(self._max_concurrency)
        return sem

    async def create(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]] = (),
        json_output: Optional[bool] = None,
        extra_create_args: Mapping[str, Any] = {},
    ) -> CreateResult:
        kwargs: dict[str, Any] = {"model": self.model, "messages": list(messages)}
        if json_output:
            kwargs["response_format"] = {"type": "json_object"}
        if tools:
            kwargs["tools"] = list(tools)
        kwargs.update(self._create_kwargs)
        kwargs.update(extra_create_args)

        async with self._semaphore():
            response = await self.client.chat.completions.create(**kwargs)

        usage = RequestUsage()
        if response.usage is not None:
            details = getattr(response.usage, "completion_tokens_details", None)
            usage = RequestUsage(
                prompt_tokens=response.usage.prompt_tokens or 0,
                completion_tokens=response.usage.completion_tokens or 0,
                reasoning_tokens=(getattr(details, "reasoning_tokens", 0) or 0),
            )
        self.total_usage += usage
        msg = response.choices[0].message
        return CreateResult(
            content=msg.content if msg.content is not None else "",
            usage=usage,
            finish_reason=response.choices[0].finish_reason,
            message=msg,
            tool_calls=list(msg.tool_calls) if getattr(msg, "tool_calls", None) else None,
        )


def make_default_clients(
    judge_model: str | None = None, relevance_model: str | None = None
) -> tuple[OpenAIChatClient, OpenAIChatClient]:
    """(gpt5_client, o4mini_client) in MMRubricAgentConfig's terminology."""
    judge_model = judge_model or os.environ.get("UV_JUDGE_MODEL", DEFAULT_JUDGE_MODEL)
    relevance_model = relevance_model or os.environ.get(
        "UV_RELEVANCE_MODEL", DEFAULT_RELEVANCE_MODEL
    )
    return OpenAIChatClient(judge_model), OpenAIChatClient(relevance_model)

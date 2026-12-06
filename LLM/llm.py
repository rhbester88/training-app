"""Thin LLM provider interface.

The planner only needs one operation: send a system prompt plus a message list,
get text back with usage numbers. Keeping the interface this small means you can
swap providers and models to compare cost, latency and quality without touching
planner code.

Provider SDKs are imported lazily so the package works without them installed.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Protocol

Message = dict[str, str]  # {"role": "user" | "assistant", "content": "..."}


@dataclass(frozen=True)
class LLMResponse:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    model: str = ""


class LLMClient(Protocol):
    model: str

    def complete(self, system: str, messages: list[Message]) -> LLMResponse: ...


class AnthropicClient:
    """Anthropic Messages API. Reads ANTHROPIC_API_KEY from the environment."""

    def __init__(
        self,
        model: str = "claude-sonnet-5-5",  # check the docs for current model names
        max_tokens: int = 16000,
        temperature: float | None = None,
        client: Any = None,
    ) -> None:
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self._client = client
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature

    def complete(self, system: str, messages: list[Message]) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": system,
            "messages": messages,
        }
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        start = time.perf_counter()
        resp = self._client.messages.create(**kwargs)
        latency = time.perf_counter() - start
        text = "".join(b.text for b in resp.content if getattr(b, "type", None) == "text")
        return LLMResponse(
            text=text,
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
            latency_s=latency,
            model=self.model,
        )


class OpenAIClient:
    """OpenAI Chat Completions API. Reads OPENAI_API_KEY from the environment."""

    def __init__(
        self,
        model: str,
        max_tokens: int = 16000,
        temperature: float | None = None,
        client: Any = None,
    ) -> None:
        if client is None:
            import openai

            client = openai.OpenAI()
        self._client = client
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature

    def complete(self, system: str, messages: list[Message]) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_completion_tokens": self.max_tokens,
            "messages": [{"role": "system", "content": system}, *messages],
        }
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        start = time.perf_counter()
        resp = self._client.chat.completions.create(**kwargs)
        latency = time.perf_counter() - start
        usage = resp.usage
        return LLMResponse(
            text=resp.choices[0].message.content or "",
            input_tokens=getattr(usage, "prompt_tokens", 0),
            output_tokens=getattr(usage, "completion_tokens", 0),
            latency_s=latency,
            model=self.model,
        )


@dataclass
class ScriptedClient:
    """Returns pre-written responses in order. For tests and offline demos.

    Records every call so tests can assert on the prompts that were sent.
    """

    responses: list[str]
    model: str = "scripted"
    calls: list[tuple[str, list[Message]]] = field(default_factory=list)

    def complete(self, system: str, messages: list[Message]) -> LLMResponse:
        self.calls.append((system, [dict(m) for m in messages]))
        if len(self.calls) > len(self.responses):
            raise RuntimeError("ScriptedClient ran out of responses")
        text = self.responses[len(self.calls) - 1]
        return LLMResponse(
            text=text,
            input_tokens=100,
            output_tokens=max(1, len(text) // 4),
            latency_s=0.01,
            model=self.model,
        )
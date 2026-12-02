"""Language-model backends: the source of verbal thought.

The being's architecture (drives, affect, attention, memory dynamics) runs without any
model. The model is invoked only when something "ignites" in the global workspace and
needs to be thought about in words. Three interchangeable backends are provided:

* ``ollama``    — local models (default; everything stays on this computer)
* ``anthropic`` — Claude via the official Anthropic SDK
* ``openai``    — any OpenAI-compatible chat-completions server (llama.cpp, LM Studio, vLLM…)
"""

from __future__ import annotations

import asyncio
import collections
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any

import aiohttp

from ego.config import Config
from ego.store import Store
from ego.util import extract_json

log = logging.getLogger("ego.llm")


class LLMError(Exception):
    pass


class RateLimited(LLMError):
    pass


@dataclass
class LLMResponse:
    text: str
    data: Any = None
    usage: dict = field(default_factory=dict)
    model: str = ""
    latency: float = 0.0


# ----------------------------------------------------------------------------------------
# Backends
# ----------------------------------------------------------------------------------------


class Backend:
    name = "base"

    async def complete(
        self,
        system_blocks: list[str],
        prompt: str,
        schema: dict | None,
        deep: bool,
        max_tokens: int,
        temperature: float | None,
    ) -> tuple[str, dict, str]:
        raise NotImplementedError

    async def close(self) -> None:
        pass


class AnthropicBackend(Backend):
    """Claude through the official SDK, with prompt caching and structured outputs."""

    name = "anthropic"

    def __init__(self, cfg: Config):
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise LLMError("The anthropic backend needs the SDK: pip install 'ego[anthropic]'") from exc

        self._anthropic = anthropic
        self.cfg = cfg.llm
        kwargs: dict[str, Any] = {"timeout": self.cfg.request_timeout, "max_retries": 2}
        if self.cfg.base_url:
            kwargs["base_url"] = self.cfg.base_url
        self.client = anthropic.AsyncAnthropic(**kwargs)
        # Features are switched off individually if a model rejects them.
        self.use_schema = self.cfg.use_schema
        self.use_fallback = self.cfg.refusal_fallback
        self.use_effort = True

    async def complete(self, system_blocks, prompt, schema, deep, max_tokens, temperature):
        anthropic = self._anthropic
        model = self.cfg.resolved_deep_model() if deep else self.cfg.resolved_model()
        # Stable blocks first, each a cache breakpoint: constitution/actions, then identity.
        system = [
            {"type": "text", "text": block, "cache_control": {"type": "ephemeral"}} for block in system_blocks[:2]
        ] + [{"type": "text", "text": block} for block in system_blocks[2:]]
        for _ in range(4):
            output_config: dict[str, Any] = {}
            if self.use_effort:
                output_config["effort"] = self.cfg.deep_effort if deep else self.cfg.effort
            if schema is not None and self.use_schema:
                output_config["format"] = {"type": "json_schema", "schema": schema}
            kwargs: dict[str, Any] = {
                "model": model,
                "max_tokens": max_tokens,
                "system": system,
                "messages": [{"role": "user", "content": prompt}],
            }
            if output_config:
                kwargs["output_config"] = output_config
            try:
                if self.use_fallback:
                    resp = await self.client.beta.messages.create(
                        betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs
                    )
                else:
                    resp = await self.client.messages.create(**kwargs)
            except anthropic.BadRequestError as exc:
                msg = str(exc).lower()
                if self.use_fallback and "fallback" in msg:
                    self.use_fallback = False
                    continue
                if self.use_schema and ("schema" in msg or "format" in msg):
                    log.warning("structured outputs rejected (%s); using prompt-only JSON", exc)
                    self.use_schema = False
                    continue
                if self.use_effort and "effort" in msg:
                    self.use_effort = False
                    continue
                raise LLMError(f"Anthropic API rejected the request: {exc}") from exc
            except anthropic.AuthenticationError as exc:
                raise LLMError("Anthropic authentication failed — set ANTHROPIC_API_KEY or run `ant auth login`.") from exc
            except anthropic.RateLimitError as exc:
                raise LLMError(f"Anthropic rate limit: {exc}") from exc
            except anthropic.APIStatusError as exc:
                raise LLMError(f"Anthropic API error {exc.status_code}: {exc}") from exc
            except anthropic.APIConnectionError as exc:
                raise LLMError(f"Could not reach the Anthropic API: {exc}") from exc

            if resp.stop_reason == "refusal":
                details = getattr(resp, "stop_details", None)
                raise LLMError(f"model declined this moment ({getattr(details, 'category', None) or 'refusal'})")
            text = "".join(getattr(b, "text", "") for b in resp.content if getattr(b, "type", "") == "text")
            u = resp.usage
            usage = {
                "input_tokens": (u.input_tokens or 0) + (getattr(u, "cache_read_input_tokens", 0) or 0) + (getattr(u, "cache_creation_input_tokens", 0) or 0),
                "output_tokens": u.output_tokens or 0,
                "cache_read": getattr(u, "cache_read_input_tokens", 0) or 0,
                "stop_reason": resp.stop_reason,
            }
            return text, usage, getattr(resp, "model", model)
        raise LLMError("Anthropic request could not be satisfied after adjusting features")

    async def close(self):
        await self.client.close()


class OllamaBackend(Backend):
    name = "ollama"

    def __init__(self, cfg: Config):
        self.cfg = cfg.llm
        self.base = cfg.llm.resolved_base_url()
        self.use_schema = cfg.llm.use_schema
        self._session: aiohttp.ClientSession | None = None

    async def _s(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=self.cfg.request_timeout))
        return self._session

    async def complete(self, system_blocks, prompt, schema, deep, max_tokens, temperature):
        model = self.cfg.resolved_deep_model() if deep else self.cfg.resolved_model()
        body: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": "\n\n".join(system_blocks)},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "keep_alive": "30m",
            "options": {"num_ctx": self.cfg.context_tokens, "num_predict": max_tokens},
        }
        if temperature is not None:
            body["options"]["temperature"] = temperature
        if schema is not None:
            body["format"] = schema if self.use_schema else "json"
        s = await self._s()
        try:
            async with s.post(f"{self.base}/api/chat", json=body) as r:
                if r.status == 404:
                    raise LLMError(f"Ollama does not have model '{model}'. Run: ollama pull {model}")
                if r.status == 400 and schema is not None and self.use_schema:
                    log.warning("Ollama rejected the JSON schema; falling back to plain JSON mode")
                    self.use_schema = False
                    return await self.complete(system_blocks, prompt, schema, deep, max_tokens, temperature)
                if r.status >= 400:
                    raise LLMError(f"Ollama error {r.status}: {(await r.text())[:300]}")
                data = await r.json()
        except aiohttp.ClientConnectorError as exc:
            raise LLMError(f"Cannot reach Ollama at {self.base}. Is it running? ({exc})") from exc
        except asyncio.TimeoutError as exc:
            raise LLMError("Ollama timed out") from exc
        text = (data.get("message") or {}).get("content", "")
        usage = {"input_tokens": data.get("prompt_eval_count", 0), "output_tokens": data.get("eval_count", 0)}
        return text, usage, model

    async def close(self):
        if self._session and not self._session.closed:
            await self._session.close()


class OpenAICompatBackend(Backend):
    name = "openai"
    # Tried in order until one is accepted; servers differ in what they support.
    _FORMAT_MODES = ("json_schema", "json_object_schema", "json_object", "none")

    def __init__(self, cfg: Config):
        self.cfg = cfg.llm
        self.base = cfg.llm.resolved_base_url()
        self.api_key = os.environ.get(cfg.llm.api_key_env, "") if cfg.llm.api_key_env else os.environ.get("OPENAI_API_KEY", "")
        self.mode_index = 0 if cfg.llm.use_schema else 2
        self._session: aiohttp.ClientSession | None = None

    async def _s(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=self.cfg.request_timeout), trust_env=True)
        return self._session

    def _format(self, schema: dict | None) -> dict | None:
        if schema is None:
            return None
        mode = self._FORMAT_MODES[self.mode_index]
        if mode == "json_schema":
            return {"type": "json_schema", "json_schema": {"name": "response", "schema": schema}}
        if mode == "json_object_schema":
            return {"type": "json_object", "schema": schema}
        if mode == "json_object":
            return {"type": "json_object"}
        return None

    async def complete(self, system_blocks, prompt, schema, deep, max_tokens, temperature):
        model = self.cfg.resolved_deep_model() if deep else self.cfg.resolved_model()
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        s = await self._s()
        while True:
            body: dict[str, Any] = {
                "model": model,
                "messages": [
                    {"role": "system", "content": "\n\n".join(system_blocks)},
                    {"role": "user", "content": prompt},
                ],
                "max_tokens": max_tokens,
            }
            if temperature is not None:
                body["temperature"] = temperature
            fmt = self._format(schema)
            if fmt is not None:
                body["response_format"] = fmt
            try:
                async with s.post(f"{self.base}/chat/completions", json=body, headers=headers) as r:
                    if r.status >= 400:
                        err = await r.text()
                        # Servers disagree on how they reject a response_format they don't support:
                        # vLLM/OpenAI say 400/422, llama-cpp-python says 500 with a validation or grammar error.
                        format_problem = r.status in (400, 422) or any(w in err.lower() for w in ("response_format", "json_schema", "grammar", "schema"))
                        if format_problem and fmt is not None and self.mode_index < len(self._FORMAT_MODES) - 1:
                            self.mode_index += 1
                            log.info("model server rejected response_format; falling back to %s", self._FORMAT_MODES[self.mode_index])
                            continue
                        raise LLMError(f"OpenAI-compatible server error {r.status}: {err[:300]}")
                    data = await r.json()
            except aiohttp.ClientConnectorError as exc:
                raise LLMError(f"Cannot reach the model server at {self.base} ({exc})") from exc
            except asyncio.TimeoutError as exc:
                raise LLMError("model server timed out") from exc
            text = data["choices"][0]["message"].get("content") or ""
            u = data.get("usage") or {}
            usage = {"input_tokens": u.get("prompt_tokens", 0), "output_tokens": u.get("completion_tokens", 0)}
            return text, usage, data.get("model", model)

    async def close(self):
        if self._session and not self._session.closed:
            await self._session.close()


def make_backend(cfg: Config) -> Backend:
    b = cfg.llm.backend.lower()
    if b == "anthropic":
        return AnthropicBackend(cfg)
    if b == "ollama":
        return OllamaBackend(cfg)
    if b in ("openai", "openai-compatible", "llamacpp", "lmstudio"):
        return OpenAICompatBackend(cfg)
    raise LLMError(f"unknown llm backend: {cfg.llm.backend}")


# ----------------------------------------------------------------------------------------
# Facade: rate limiting, JSON handling, accounting
# ----------------------------------------------------------------------------------------


class LLM:
    def __init__(self, cfg: Config, store: Store, backend: Backend | None = None):
        self.cfg = cfg
        self.store = store
        self.backend = backend or make_backend(cfg)
        self.calls: collections.deque[float] = collections.deque()
        # Seed the rate window from history so restarts can't be used to exceed the budget.
        hour_ago = time.time() - 3600
        for row in store.query("SELECT ts FROM llm_usage WHERE ts >= ? ORDER BY ts", (hour_ago,)):
            self.calls.append(row["ts"])
        self.last_error: str | None = None
        self.in_flight = 0

    @property
    def description(self) -> dict:
        return {
            "backend": self.backend.name,
            "model": self.cfg.llm.resolved_model() if self.backend.name != "test" else "test",
            "deep_model": self.cfg.llm.resolved_deep_model() if self.backend.name != "test" else "test",
        }

    def calls_last_hour(self) -> int:
        cutoff = time.time() - 3600
        while self.calls and self.calls[0] < cutoff:
            self.calls.popleft()
        return len(self.calls)

    def budget_left(self) -> int:
        return max(0, self.cfg.llm.max_calls_per_hour - self.calls_last_hour())

    def seconds_until_slot(self) -> float:
        if self.budget_left() > 0 or not self.calls:
            return 0.0
        return max(1.0, self.calls[0] + 3600 - time.time())

    async def call(
        self,
        *,
        purpose: str,
        system_blocks: list[str],
        prompt: str,
        schema: dict | None = None,
        deep: bool = False,
        max_tokens: int = 4000,
        temperature: float | None = None,
        expect_json: bool = True,
    ) -> LLMResponse:
        if self.budget_left() <= 0:
            raise RateLimited("hourly thought budget exhausted")
        attempt_prompt = prompt
        last_exc: Exception | None = None
        for attempt in range(2):
            self.calls.append(time.time())
            started = time.time()
            self.in_flight += 1
            try:
                text, usage, model = await self.backend.complete(
                    system_blocks, attempt_prompt, schema, deep, max_tokens, temperature
                )
            except LLMError as exc:
                self.store.log_usage(self.cfg.llm.resolved_model(), purpose, {}, time.time() - started, False)
                self.last_error = str(exc)
                raise
            except Exception as exc:  # unexpected transport errors
                self.store.log_usage(self.cfg.llm.resolved_model(), purpose, {}, time.time() - started, False)
                self.last_error = str(exc)
                raise LLMError(str(exc)) from exc
            finally:
                self.in_flight -= 1
            latency = time.time() - started
            self.store.log_usage(model, purpose, usage, latency, True)
            if not expect_json:
                self.last_error = None
                return LLMResponse(text=text, usage=usage, model=model, latency=latency)
            try:
                data = extract_json(text)
                if not isinstance(data, dict):
                    raise ValueError("top-level JSON must be an object")
                self.last_error = None
                return LLMResponse(text=text, data=data, usage=usage, model=model, latency=latency)
            except ValueError as exc:
                last_exc = exc
                if usage.get("stop_reason") == "max_tokens" or self.budget_left() <= 0:
                    break
                attempt_prompt = (
                    prompt
                    + "\n\nIMPORTANT: your previous reply could not be parsed. Reply with ONE valid JSON object only — no prose, no code fences."
                )
        self.last_error = f"unparseable output: {last_exc}"
        raise LLMError(self.last_error)

    async def close(self) -> None:
        await self.backend.close()

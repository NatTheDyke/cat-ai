"""
Async llama-server HTTP client (ARCHITECTURE.md v2.2 §4.3).

Supports:
- Explicit `id_slot` pinning (Slot 0 Perception, Slot 1 Executive, Slot 2 Worker/Consolidator)
- Pre-sampling token `logprobs` extraction and normalized probability helper
- SSE streaming with immediate HTTP stream-close slot preemption
- Qwen-style 3-step client thinking-cap fallback (stream -> abort at cap -> append `</think>`)
- Native `llama-server` `/health`, `/slots`, and `/tokenize` inspection endpoints
"""

from __future__ import annotations

import asyncio
import json
import math
import time
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from typing import Any, Self

import httpx


@dataclass(frozen=True)
class LlamaTimings:
    """Normalized client + server timing telemetry from a single inference call."""

    wall_ms: float
    ttft_ms: float | None = None
    prompt_n: int | None = None
    cache_n: int | None = None
    prompt_ms: float | None = None
    predicted_n: int | None = None
    predicted_ms: float | None = None
    predicted_per_second: float | None = None

    @classmethod
    def from_raw(
        cls,
        *,
        wall_ms: float,
        ttft_ms: float | None,
        raw_timings: dict[str, Any] | None,
    ) -> LlamaTimings:
        t = raw_timings or {}
        return cls(
            wall_ms=wall_ms,
            ttft_ms=ttft_ms,
            prompt_n=t.get("prompt_n"),
            cache_n=t.get("cache_n"),
            prompt_ms=t.get("prompt_ms"),
            predicted_n=t.get("predicted_n"),
            predicted_ms=t.get("predicted_ms"),
            predicted_per_second=t.get("predicted_per_second"),
        )


@dataclass(frozen=True)
class TokenLogprob:
    token: str
    logprob: float


@dataclass(frozen=True)
class CompletionResult:
    content: str
    reasoning_content: str | None
    finish_reason: str | None
    id_slot: int | None
    timings: LlamaTimings
    first_token_top_logprobs: tuple[TokenLogprob, ...] = ()
    thinking_capped: bool = False
    aborted: bool = False
    raw_usage: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class StreamDelta:
    content: str = ""
    reasoning_content: str = ""
    finish_reason: str | None = None
    first_token_top_logprobs: tuple[TokenLogprob, ...] = ()
    timings: dict[str, Any] | None = None


def normalize_candidate_logprobs(
    top_logprobs: Sequence[TokenLogprob],
    candidates: Sequence[str],
    floor_logprob: float = -20.0,
) -> dict[str, float]:
    """
    Compute a normalized probability distribution over exact candidate labels
    (e.g., ('S', 'N', 'E')) from raw top-k token logprobs.
    """
    lp_map: dict[str, float] = {}
    for entry in top_logprobs:
        tok = entry.token.strip()
        if tok in candidates and (tok not in lp_map or entry.logprob > lp_map[tok]):
            lp_map[tok] = entry.logprob

    raw_lps = {c: lp_map.get(c, floor_logprob) for c in candidates}
    max_lp = max(raw_lps.values())
    exps = {c: math.exp(lp - max_lp) for c, lp in raw_lps.items()}
    total = sum(exps.values())
    if total <= 0.0:
        uniform = 1.0 / len(candidates)
        return dict.fromkeys(candidates, uniform)
    return {c: exps[c] / total for c in candidates}


def _extract_top_logprobs(choice: dict[str, Any]) -> tuple[TokenLogprob, ...]:
    lp_obj = choice.get("logprobs")
    if not isinstance(lp_obj, dict):
        return ()
    content_lps = lp_obj.get("content")
    if not isinstance(content_lps, list) or not content_lps:
        return ()
    first = content_lps[0]
    if not isinstance(first, dict):
        return ()
    top_list = first.get("top_logprobs")
    if not isinstance(top_list, list):
        return ()
    out: list[TokenLogprob] = []
    for item in top_list:
        if isinstance(item, dict) and "token" in item and "logprob" in item:
            out.append(TokenLogprob(token=str(item["token"]), logprob=float(item["logprob"])))
    return tuple(out)


class LlamaServerClient:
    """Async HTTP client tailored to llama.cpp's llama-server."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080",
        *,
        default_timeout: float = 60.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(default_timeout, connect=10.0),
            transport=transport,
        )

    async def close(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    async def health(self) -> dict[str, Any]:
        resp = await self._client.get("/health")
        resp.raise_for_status()
        return resp.json()

    async def get_slots(self) -> list[dict[str, Any]]:
        resp = await self._client.get("/slots")
        resp.raise_for_status()
        data = resp.json()
        return data if isinstance(data, list) else [data]

    async def tokenize(self, content: str, *, add_special: bool = False) -> list[int]:
        resp = await self._client.post(
            "/tokenize",
            json={"content": content, "add_special": add_special},
        )
        resp.raise_for_status()
        return list(resp.json().get("tokens", []))

    def _build_chat_payload(
        self,
        *,
        messages: list[dict[str, Any]],
        model: str,
        id_slot: int | None,
        max_tokens: int,
        temperature: float,
        enable_thinking: bool | None,
        stream: bool,
        logprobs: bool = False,
        top_logprobs: int | None = None,
        response_format: dict[str, Any] | None = None,
        grammar: str | None = None,
        reasoning_budget: int | None = None,
        cache_prompt: bool = True,
        extra_params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": stream,
            "cache_prompt": cache_prompt,
        }
        if id_slot is not None:
            payload["id_slot"] = id_slot
        if enable_thinking is not None:
            payload["chat_template_kwargs"] = {"enable_thinking": enable_thinking}
        if logprobs:
            payload["logprobs"] = True
            if top_logprobs is not None:
                payload["top_logprobs"] = top_logprobs
        if response_format is not None:
            payload["response_format"] = response_format
        if grammar is not None:
            payload["grammar"] = grammar
        if reasoning_budget is not None:
            payload["reasoning_budget"] = reasoning_budget
        if stream:
            payload["stream_options"] = {"include_usage": True}
        if extra_params:
            payload.update(extra_params)
        return payload

    async def chat_complete(
        self,
        *,
        messages: list[dict[str, Any]],
        model: str = "qwen3-30b-a3b",
        id_slot: int | None = None,
        max_tokens: int = 256,
        temperature: float = 0.2,
        enable_thinking: bool | None = None,
        logprobs: bool = False,
        top_logprobs: int | None = None,
        response_format: dict[str, Any] | None = None,
        grammar: str | None = None,
        reasoning_budget: int | None = None,
        cache_prompt: bool = True,
        timeout_sec: float | None = None,
        extra_params: dict[str, Any] | None = None,
    ) -> CompletionResult:
        """Execute a non-streaming /v1/chat/completions request with explicit id_slot."""
        payload = self._build_chat_payload(
            messages=messages,
            model=model,
            id_slot=id_slot,
            max_tokens=max_tokens,
            temperature=temperature,
            enable_thinking=enable_thinking,
            stream=False,
            logprobs=logprobs,
            top_logprobs=top_logprobs,
            response_format=response_format,
            grammar=grammar,
            reasoning_budget=reasoning_budget,
            cache_prompt=cache_prompt,
            extra_params=extra_params,
        )
        t0 = time.perf_counter()
        resp = await self._client.post(
            "/v1/chat/completions",
            json=payload,
            timeout=timeout_sec,
        )
        wall_ms = (time.perf_counter() - t0) * 1000.0
        resp.raise_for_status()
        data = resp.json()
        choice = data["choices"][0]
        msg = choice.get("message", {})
        return CompletionResult(
            content=msg.get("content") or "",
            reasoning_content=msg.get("reasoning_content"),
            finish_reason=choice.get("finish_reason"),
            id_slot=data.get("id_slot", id_slot),
            timings=LlamaTimings.from_raw(
                wall_ms=wall_ms,
                ttft_ms=None,
                raw_timings=data.get("timings"),
            ),
            first_token_top_logprobs=_extract_top_logprobs(choice),
            raw_usage=data.get("usage", {}),
        )

    async def chat_stream(
        self,
        *,
        messages: list[dict[str, Any]],
        model: str = "qwen3-30b-a3b",
        id_slot: int | None = None,
        max_tokens: int = 512,
        temperature: float = 0.2,
        enable_thinking: bool | None = None,
        logprobs: bool = False,
        top_logprobs: int | None = None,
        response_format: dict[str, Any] | None = None,
        grammar: str | None = None,
        reasoning_budget: int | None = None,
        cache_prompt: bool = True,
        abort_event: asyncio.Event | None = None,
        timeout_sec: float | None = None,
        extra_params: dict[str, Any] | None = None,
    ) -> AsyncIterator[StreamDelta]:
        """
        Stream SSE deltas from /v1/chat/completions.
        Setting `abort_event` closes the HTTP stream immediately to release the llama-server slot.
        """
        payload = self._build_chat_payload(
            messages=messages,
            model=model,
            id_slot=id_slot,
            max_tokens=max_tokens,
            temperature=temperature,
            enable_thinking=enable_thinking,
            stream=True,
            logprobs=logprobs,
            top_logprobs=top_logprobs,
            response_format=response_format,
            grammar=grammar,
            reasoning_budget=reasoning_budget,
            cache_prompt=cache_prompt,
            extra_params=extra_params,
        )
        async with self._client.stream(
            "POST",
            "/v1/chat/completions",
            json=payload,
            timeout=timeout_sec,
        ) as resp:
            resp.raise_for_status()
            first_seen = False
            async for raw_line in resp.aiter_lines():
                if abort_event is not None and abort_event.is_set():
                    break
                if not raw_line.startswith("data:"):
                    continue
                body = raw_line[5:].strip()
                if not body or body == "[DONE]":
                    break
                event = json.loads(body)
                choices = event.get("choices") or []
                timings = event.get("timings")
                if not choices:
                    if timings:
                        yield StreamDelta(timings=timings)
                    continue
                choice = choices[0]
                delta = choice.get("delta") or {}
                top_lps: tuple[TokenLogprob, ...] = ()
                if not first_seen:
                    top_lps = _extract_top_logprobs(choice)
                    if delta.get("content") or delta.get("reasoning_content"):
                        first_seen = True
                yield StreamDelta(
                    content=delta.get("content") or "",
                    reasoning_content=delta.get("reasoning_content") or "",
                    finish_reason=choice.get("finish_reason"),
                    first_token_top_logprobs=top_lps,
                    timings=timings,
                )

    async def chat_complete_with_thinking_cap(
        self,
        *,
        messages: list[dict[str, Any]],
        thinking_cap_tokens: int,
        model: str = "qwen3-30b-a3b",
        id_slot: int | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.3,
        response_format: dict[str, Any] | None = None,
        grammar: str | None = None,
        abort_event: asyncio.Event | None = None,
        timeout_sec: float | None = None,
    ) -> CompletionResult:
        """
        Qwen-documented 3-step client thinking-cap fallback (ARCHITECTURE.md v2.2 §4.3):
        1. If thinking_cap_tokens == 0, disable thinking directly.
        2. Otherwise stream reasoning deltas on `id_slot`; if reasoning chunks exceed
           `thinking_cap_tokens` before answer tokens start, abort the stream.
        3. Continue on the SAME `id_slot` with the partial `<think>...</think>` prefilled
           and `enable_thinking=False` (or grammar/schema applied) to finish cleanly.
        """
        if thinking_cap_tokens <= 0:
            return await self.chat_complete(
                messages=messages,
                model=model,
                id_slot=id_slot,
                max_tokens=max_tokens,
                temperature=temperature,
                enable_thinking=False,
                response_format=response_format,
                grammar=grammar,
                timeout_sec=timeout_sec,
            )

        t0 = time.perf_counter()
        ttft_ms: float | None = None
        reasoning_parts: list[str] = []
        content_parts: list[str] = []
        reasoning_chunks = 0
        capped = False
        finish_reason: str | None = None
        last_timings: dict[str, Any] | None = None
        local_abort = asyncio.Event()

        async for delta in self.chat_stream(
            messages=messages,
            model=model,
            id_slot=id_slot,
            max_tokens=max_tokens + thinking_cap_tokens,
            temperature=temperature,
            enable_thinking=True,
            abort_event=local_abort,
            timeout_sec=timeout_sec,
        ):
            if abort_event is not None and abort_event.is_set():
                local_abort.set()
                return CompletionResult(
                    content="".join(content_parts),
                    reasoning_content="".join(reasoning_parts) or None,
                    finish_reason="aborted",
                    id_slot=id_slot,
                    timings=LlamaTimings.from_raw(
                        wall_ms=(time.perf_counter() - t0) * 1000.0,
                        ttft_ms=ttft_ms,
                        raw_timings=last_timings,
                    ),
                    aborted=True,
                )

            if ttft_ms is None and (delta.reasoning_content or delta.content):
                ttft_ms = (time.perf_counter() - t0) * 1000.0
            if delta.timings:
                last_timings = delta.timings
            if delta.finish_reason:
                finish_reason = delta.finish_reason

            if delta.reasoning_content:
                reasoning_parts.append(delta.reasoning_content)
                reasoning_chunks += 1
                if reasoning_chunks >= thinking_cap_tokens and not content_parts:
                    capped = True
                    local_abort.set()
                    break
            if delta.content:
                content_parts.append(delta.content)

        if not capped:
            return CompletionResult(
                content="".join(content_parts),
                reasoning_content="".join(reasoning_parts) or None,
                finish_reason=finish_reason,
                id_slot=id_slot,
                timings=LlamaTimings.from_raw(
                    wall_ms=(time.perf_counter() - t0) * 1000.0,
                    ttft_ms=ttft_ms,
                    raw_timings=last_timings,
                ),
                thinking_capped=False,
            )

        # Step 3: Continue on the SAME slot with truncated reasoning closed.
        # Note: llama-server's sampler throws 400 when `continue_final_message` is combined
        # with `response_format` / `grammar`, so for structured outputs we inject the capped
        # reasoning as a compact non-thinking finalization turn on the same `id_slot`.
        partial_thought = "".join(reasoning_parts).strip()
        if response_format is not None or grammar is not None:
            continuation_messages = [
                *messages,
                {
                    "role": "user",
                    "content": (
                        f"[Internal reasoning budget reached]\n{partial_thought}\n\n"
                        "Stop thinking and output ONLY the final structured JSON response now."
                    ),
                },
            ]
            extra_follow: dict[str, Any] | None = None
        else:
            continuation_messages = [
                *messages,
                {
                    "role": "assistant",
                    "content": f"<think>\n{partial_thought}\n[Thinking budget reached.]\n</think>\n",
                },
            ]
            extra_follow = {
                "continue_final_message": True,
                "add_generation_prompt": False,
            }
        follow_up = await self.chat_complete(
            messages=continuation_messages,
            model=model,
            id_slot=id_slot,
            max_tokens=max_tokens,
            temperature=temperature,
            enable_thinking=False,
            response_format=response_format,
            grammar=grammar,
            timeout_sec=timeout_sec,
            extra_params=extra_follow,
        )
        total_wall = (time.perf_counter() - t0) * 1000.0
        return CompletionResult(
            content=follow_up.content,
            reasoning_content=partial_thought,
            finish_reason=follow_up.finish_reason,
            id_slot=follow_up.id_slot,
            timings=LlamaTimings(
                wall_ms=total_wall,
                ttft_ms=ttft_ms,
                prompt_n=follow_up.timings.prompt_n,
                cache_n=follow_up.timings.cache_n,
                prompt_ms=follow_up.timings.prompt_ms,
                predicted_n=follow_up.timings.predicted_n,
                predicted_ms=follow_up.timings.predicted_ms,
                predicted_per_second=follow_up.timings.predicted_per_second,
            ),
            thinking_capped=True,
        )

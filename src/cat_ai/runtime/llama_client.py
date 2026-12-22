"""
Async llama-server HTTP client (ARCHITECTURE.md v2.3 §4.3).

Supports:
- Explicit `id_slot` pinning (Slot 0 Perception, Slot 1 Executive, Slot 2 Worker/Consolidator)
- Pre-sampling token `logprobs` extraction and normalized probability helper
- SSE streaming with pre-header, mid-stream, and inter-pass abort hygiene (zero leaked tasks)
- Qwen-style 2-pass client thinking-cap execution (stream -> /apply-template -> /completion)
- Native `llama-server` `/health`, `/slots` (with server-confirmed release polling), and `/tokenize`
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Self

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


def normalize_candidate_logprobs_with_mass(
    top_logprobs: Sequence[TokenLogprob],
    candidates: Sequence[str],
    floor_logprob: float = -20.0,
) -> tuple[dict[str, float], float]:
    """
    Compute (normalized_probs, combined_candidate_mass) over exact candidate labels
    (e.g., ('S', 'N', 'E')) from raw top-k token logprobs.

    `combined_candidate_mass` is the raw un-rescaled sum of exp(logprob) across
    matched candidate tokens in `top_logprobs`; low mass signals the model placed
    most probability on unexpected non-candidate tokens.
    """
    lp_map: dict[str, float] = {}
    for entry in top_logprobs:
        tok = entry.token.strip()
        if tok in candidates and (tok not in lp_map or entry.logprob > lp_map[tok]):
            lp_map[tok] = entry.logprob

    candidate_mass = min(1.0, sum(math.exp(lp) for lp in lp_map.values()))
    raw_lps = {c: lp_map.get(c, floor_logprob) for c in candidates}
    max_lp = max(raw_lps.values())
    exps = {c: math.exp(lp - max_lp) for c, lp in raw_lps.items()}
    total = sum(exps.values())
    if total <= 0.0:
        uniform = 1.0 / len(candidates)
        return dict.fromkeys(candidates, uniform), 0.0
    return {c: exps[c] / total for c in candidates}, candidate_mass


def normalize_candidate_logprobs(
    top_logprobs: Sequence[TokenLogprob],
    candidates: Sequence[str],
    floor_logprob: float = -20.0,
) -> dict[str, float]:
    """Compute a normalized probability distribution over exact candidate labels."""
    probs, _ = normalize_candidate_logprobs_with_mass(top_logprobs, candidates, floor_logprob)
    return probs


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


def _extract_completion_top_logprobs(data: dict[str, Any]) -> tuple[TokenLogprob, ...]:
    """Extract first-token top logprobs from llama-server's native POST /completion response."""
    probs_list = data.get("completion_probabilities")
    if not isinstance(probs_list, list) or not probs_list:
        return ()
    first = probs_list[0]
    if not isinstance(first, dict):
        return ()
    top_list = first.get("top_logprobs")
    if isinstance(top_list, list) and top_list:
        out: list[TokenLogprob] = []
        for item in top_list:
            if isinstance(item, dict) and "token" in item and "logprob" in item:
                out.append(TokenLogprob(token=str(item["token"]), logprob=float(item["logprob"])))
        if out:
            return tuple(out)
    legacy_probs = first.get("probs")
    if isinstance(legacy_probs, list) and legacy_probs:
        out = []
        for item in legacy_probs:
            if isinstance(item, dict) and "tok_str" in item and "prob" in item:
                p = float(item["prob"])
                lp = math.log(p) if p > 0.0 else -20.0
                out.append(TokenLogprob(token=str(item["tok_str"]), logprob=lp))
        return tuple(out)
    return ()


_CONTROL_TOKEN_RE = re.compile(
    r"</?think>|<\|im_start\|>|<\|im_end\|>|<\|endoftext\|>",
    re.IGNORECASE,
)

_MUSE_CONTROL_TOKEN_RE = re.compile(
    r"</?think>|<\|start\|>|<\|message\|>|<\|eom\|>|<\|eot\|>|<\|patch\|>|<\|video\|>",
    re.IGNORECASE,
)


def _sanitize_thinking_prefill(text: str) -> str:
    """Strip think tags and Qwen3 ChatML control tokens iteratively before raw /completion prefill."""
    cleaned = text
    while True:
        updated = _CONTROL_TOKEN_RE.sub("", cleaned)
        if updated == cleaned:
            return cleaned.strip()
        cleaned = updated


def _escape_muse_spark_control(text: str) -> str:
    """
    Sanitize reasoning text for Muse Spark Open (`Muse-Glimmer-1.5`) raw `/completion` prefill.

    Strips known special tokens iteratively and applies the model's exact `esc()` rule
    (`<|` -> `< |`, `<image>` -> `< image>`, `<video>` -> `< video>`) so thought content can
    never break out of `to=self` or inject a `to=user` / `<|eom|>` / `<|eot|>` channel switch.
    """
    cleaned = text
    while True:
        updated = _MUSE_CONTROL_TOKEN_RE.sub("", cleaned)
        if updated == cleaned:
            break
        cleaned = updated
    cleaned = (
        cleaned.replace("<|", "< |").replace("<image>", "< image>").replace("<video>", "< video>")
    )
    return cleaned.strip()


def is_muse_spark_rendered_prompt(rendered_prompt: str) -> bool:
    """Return True when `/apply-template` output uses Muse Spark Open (`<|start|>assistant`)."""
    return rendered_prompt.rstrip().endswith("<|start|>assistant")


def build_pass2_thinking_prompt(
    rendered_prompt: str,
    reasoning_text: str,
    *,
    capped: bool = False,
) -> tuple[str, str]:
    """
    Construct the Pass-2 raw `/completion` prompt + sanitized thought for both:
    - **Muse Spark Open (`Muse-Glimmer-1.5`)**: `<|start|>assistant to=self<|message|>...<|eom|><|start|>assistant to=user<|message|>`
    - **Qwen3 / DeepSeek `<think>`**: `<think>\\n...\\n</think>\\n\\n`
    """
    suffix_note = "\n[Thinking budget reached.]" if capped else ""
    if is_muse_spark_rendered_prompt(rendered_prompt):
        thought = _escape_muse_spark_control(reasoning_text)
        if thought or suffix_note:
            full_prompt = (
                f"{rendered_prompt} to=self<|message|>"
                f"{thought}{suffix_note}<|eom|>"
                "<|start|>assistant to=user<|message|>"
            )
        else:
            full_prompt = f"{rendered_prompt} to=user<|message|>"
        return full_prompt, thought

    thought = _sanitize_thinking_prefill(reasoning_text)
    if rendered_prompt.endswith("<think>\n"):
        full_prompt = f"{rendered_prompt}{thought}{suffix_note}\n</think>\n\n"
    elif rendered_prompt.rstrip().endswith("<think>"):
        full_prompt = f"{rendered_prompt}\n{thought}{suffix_note}\n</think>\n\n"
    else:
        full_prompt = f"{rendered_prompt}<think>\n{thought}{suffix_note}\n</think>\n\n"
    return full_prompt, thought


def _slot_is_idle(slot: dict[str, Any]) -> bool:
    """Return True iff a `/slots` entry explicitly reports idle (`not is_processing` and `state == 0`)."""
    if bool(slot.get("is_processing", False)):
        return False
    raw_state = slot.get("state", 0)
    if raw_state is None:
        return True
    if isinstance(raw_state, bool):
        return not raw_state
    try:
        return int(raw_state) == 0
    except (TypeError, ValueError):
        return False


async def _iter_lines_abortable(
    resp: httpx.Response, abort_event: asyncio.Event | None
) -> AsyncIterator[str]:
    """Iterate HTTP SSE lines while racing against abort_event (zero leaked child tasks — M6)."""
    if abort_event is None:
        async for line in resp.aiter_lines():
            yield line
        return
    if abort_event.is_set():
        return
    it = resp.aiter_lines().__aiter__()
    abort_task: asyncio.Task[bool] = asyncio.create_task(abort_event.wait())
    next_task: asyncio.Task[str] | None = None
    try:
        while not abort_event.is_set():
            next_task = asyncio.create_task(it.__anext__())
            done, _ = await asyncio.wait(
                {next_task, abort_task}, return_when=asyncio.FIRST_COMPLETED
            )
            if abort_task in done:
                break
            finished_task = next_task
            next_task = None
            try:
                line = finished_task.result()
            except StopAsyncIteration:
                break
            yield line
    finally:
        if next_task is not None:
            if not next_task.done():
                next_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, StopAsyncIteration, Exception):
                await next_task
        if not abort_task.done():
            abort_task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await abort_task
        aclose = getattr(it, "aclose", None)
        if aclose is not None:
            with contextlib.suppress(Exception):
                await aclose()


class TokenizationUnavailableError(RuntimeError):
    """
    Raised when live exact rendered tokenization (`/apply-template` + `/tokenize`) fails (`P2-H1`).
    Live admission must fail closed rather than silently falling back to a character heuristic.
    """


class SyntheticMockTokenizer:
    """
    Offline deterministic tokenizer used ONLY with `httpx.MockTransport` unit tests whose mock
    handlers do not stub `/apply-template` or `/tokenize`. Never used for live server admission.
    """

    @staticmethod
    def count_text(text: str) -> int:
        if not text:
            return 0
        # Byte-aware conservative mock estimator (handles multi-byte UTF-8 deterministically).
        utf8_bytes = len(text.encode("utf-8"))
        return max(math.ceil(utf8_bytes / 2.8), 1)

    @classmethod
    def count_messages(
        cls,
        messages: Sequence[dict[str, Any]],
        *,
        extra_suffix: str = "",
    ) -> int:
        parts: list[str] = []
        for m in messages:
            role = str(m.get("role", ""))
            content = str(m.get("content", ""))
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        rendered = "".join(parts) + "<|im_start|>assistant\n" + extra_suffix
        return cls.count_text(rendered)


class LlamaServerClient:
    """Async HTTP client tailored to llama.cpp's llama-server."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080",
        *,
        default_timeout: float = 60.0,
        transport: httpx.AsyncBaseTransport | None = None,
        template_family: Literal["auto", "chatml_think", "muse_spark"] = "auto",
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(default_timeout, connect=10.0),
            transport=transport,
        )
        self._template_family = template_family
        self._detected_muse_spark: bool | None = (
            True
            if template_family == "muse_spark"
            else (False if template_family == "chatml_think" else None)
        )

    async def _uses_muse_spark_template(
        self,
        *,
        timeout_sec: float | None = None,
        abort_event: asyncio.Event | None = None,
    ) -> bool:
        """
        Detect once per live client whether the loaded model uses the Muse Spark Open chat
        template (`<|start|>assistant`, which requires explicit ` to=user<|message|>` prefill
        for non-thinking single-token logprob and token-1 JSON-schema requests).
        """
        if self._detected_muse_spark is not None:
            return self._detected_muse_spark
        if self.is_mock_transport:
            self._detected_muse_spark = False
            return False
        try:
            probe = await self.apply_template(
                [{"role": "user", "content": "hi"}],
                add_generation_prompt=True,
                enable_thinking=False,
                timeout_sec=min(timeout_sec, 10.0) if timeout_sec is not None else 10.0,
                abort_event=abort_event,
            )
            if not probe and abort_event is not None and abort_event.is_set():
                return False
            self._detected_muse_spark = is_muse_spark_rendered_prompt(probe)
        except (httpx.HTTPError, TimeoutError, ValueError, KeyError, OSError):
            # Leave `_detected_muse_spark = None` so transient errors retry on next call.
            return False
        return bool(self._detected_muse_spark)

    @property
    def is_mock_transport(self) -> bool:
        """Return True iff this client is backed by an offline `httpx.MockTransport`."""
        return isinstance(getattr(self._client, "_transport", None), httpx.MockTransport)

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

    async def erase_slot(
        self,
        id_slot: int,
        *,
        timeout_sec: float | None = None,
    ) -> tuple[bool, int, float]:
        """
        Issue `POST /slots/{id_slot}?action=erase` for backend-confirmed logical KV cache
        invalidation (`C1`, `C3`, `P2-C2`).

        When `llama-server` is started without `--slot-save-path` (required to keep KV caches
        strictly RAM-only), `POST /slots/{id_slot}?action=erase` returns HTTP `501`
        (`not_supported_error`). In that explicit `501` case only, fall back to a serialized
        RAM-only 1-token wipe (`POST /completion` with `prompt="."`, `n_predict=0`,
        `id_slot=id_slot`, `cache_prompt=False`), which invokes `llama_memory_seq_rm` on the
        slot's prior KV sequence without writing anything to disk.

        Any `500`/non-501 error, wipe failure, timeout, or transport error fails closed returning
        `(False, 0, elapsed_ms)`.
        """
        t0 = time.perf_counter()
        timeout = httpx.USE_CLIENT_DEFAULT if timeout_sec is None else max(timeout_sec, 0.01)
        try:
            resp = await self._client.post(
                f"/slots/{int(id_slot)}",
                params={"action": "erase"},
                content=b"",
                timeout=timeout,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if 200 <= resp.status_code < 300:
                n_erased = 0
                if resp.content:
                    try:
                        payload = resp.json()
                        if isinstance(payload, dict):
                            n_erased = int(payload.get("n_erased", 0) or 0)
                    except (ValueError, TypeError):
                        n_erased = 0
                return True, n_erased, elapsed_ms

            if resp.status_code == 501:
                # Server explicitly reports `/slots/:id` actions disabled (no `--slot-save-path`).
                # Perform serialized RAM-only slot KV overwrite via `cache_prompt=False, n_predict=0`.
                wipe_resp = await self._client.post(
                    "/completion",
                    json={
                        "prompt": ".",
                        "n_predict": 0,
                        "id_slot": int(id_slot),
                        "cache_prompt": False,
                        "temperature": 0.0,
                    },
                    timeout=timeout,
                )
                total_ms = (time.perf_counter() - t0) * 1000.0
                if 200 <= wipe_resp.status_code < 300:
                    return True, 1, total_ms
                return False, 0, total_ms

            return False, 0, elapsed_ms
        except (httpx.HTTPError, TimeoutError, OSError):
            return False, 0, (time.perf_counter() - t0) * 1000.0

    async def tokenize(
        self,
        content: str,
        *,
        add_special: bool = False,
        parse_special: bool | None = None,
        timeout_sec: float | None = None,
    ) -> list[int]:
        payload: dict[str, Any] = {"content": content, "add_special": add_special}
        if parse_special is not None:
            payload["parse_special"] = parse_special
        timeout = httpx.USE_CLIENT_DEFAULT if timeout_sec is None else max(timeout_sec, 0.01)
        resp = await self._client.post("/tokenize", json=payload, timeout=timeout)
        resp.raise_for_status()
        return list(resp.json().get("tokens", []))

    async def count_rendered_tokens_strict(
        self,
        *,
        messages: list[dict[str, Any]] | None = None,
        prompt: str | None = None,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
        reasoning_effort: str | None = None,
        extra_suffix: str = "",
        timeout_sec: float | None = None,
        abort_event: asyncio.Event | None = None,
        allow_mock_fallback: bool = False,
    ) -> tuple[int, bool]:
        """
        Authoritative full-rendered token accounting (`H1`, `P2-H1`):
        1. Renders `messages` via `POST /apply-template` (when supplied) and appends `extra_suffix`
           (e.g. Stage 2 suffix or Pass-2 continuation framing).
        2. Tokenizes the exact serialized prompt via `POST /tokenize` (`add_special=True`,
           `parse_special=True`) matching backend submission.
        3. On a live server (or when `allow_mock_fallback=False`), raises
           `TokenizationUnavailableError` on ANY HTTP/transport/decode failure — NEVER falling
           back to `chars / 2.8` or `1 char = 1 token`.
        4. Returns `(token_count, is_exact)`.
        """
        if messages is None and prompt is None:
            raise ValueError("Either messages or prompt must be supplied")
        try:
            if messages is not None:
                rendered = await self.apply_template(
                    messages,
                    add_generation_prompt=add_generation_prompt,
                    enable_thinking=enable_thinking,
                    reasoning_effort=reasoning_effort,
                    timeout_sec=timeout_sec,
                    abort_event=abort_event,
                )
                if not rendered and abort_event is not None and abort_event.is_set():
                    raise TokenizationUnavailableError(
                        "Template rendering aborted before completion"
                    )
                if (
                    not enable_thinking
                    and add_generation_prompt
                    and not extra_suffix
                    and is_muse_spark_rendered_prompt(rendered)
                    and (not messages or messages[-1].get("role") != "assistant")
                ):
                    # Matches llama-server's muse-glimmer continue_final_message="content" framing
                    rendered = (
                        f"{rendered} to=self<|message|>\n<|eom|>"
                        "<|start|>assistant to=user<|message|>"
                    )
                full_text = f"{rendered}{extra_suffix}"
            else:
                full_text = f"{prompt or ''}{extra_suffix}"
            tokens = await self.tokenize(
                full_text,
                add_special=True,
                parse_special=True,
                timeout_sec=timeout_sec,
            )
            return len(tokens), True
        except TokenizationUnavailableError:
            raise
        except (
            httpx.HTTPError,
            TimeoutError,
            ValueError,
            KeyError,
            TypeError,
            OSError,
            AssertionError,
        ) as exc:
            if allow_mock_fallback and self.is_mock_transport:
                if messages is not None:
                    return (
                        SyntheticMockTokenizer.count_messages(messages, extra_suffix=extra_suffix),
                        False,
                    )
                return SyntheticMockTokenizer.count_text(f"{prompt or ''}{extra_suffix}"), False
            raise TokenizationUnavailableError(
                f"Authoritative rendered tokenization failed: {type(exc).__name__}: {exc}"
            ) from exc

    async def count_tokens(
        self,
        text: str,
        *,
        add_special: bool = False,
        fallback_chars_per_token: float = 2.8,
    ) -> tuple[int, bool]:
        """
        Count tokens via `POST /tokenize`, returning `(count, True)`.
        On HTTP/transport/decode error, falls back conservatively to
        `ceil(len(text) / fallback_chars_per_token)` (0 for empty text) returning `(estimate, False)`.
        """
        try:
            tokens = await self.tokenize(text, add_special=add_special)
            return len(tokens), True
        except (httpx.HTTPError, ValueError, KeyError, TypeError, OSError):
            if not text:
                return 0, False
            cpt = fallback_chars_per_token if fallback_chars_per_token > 0.0 else 2.8
            return max(math.ceil(len(text) / cpt), 1), False

    async def wait_slot_released(
        self,
        id_slot: int,
        *,
        timeout_sec: float = 5.0,
        poll_interval_sec: float = 0.05,
    ) -> tuple[bool, float]:
        """
        Poll `GET /slots` until the slot with `id == id_slot` reports idle
        (`not is_processing` and `state == 0`).

        Returns `(confirmed, elapsed_ms)`. Missing slot ids or transport errors are handled
        conservatively (keep polling until `timeout_sec`, then return `(False, elapsed_ms)`).
        """
        t0 = time.perf_counter()
        deadline = t0 + max(timeout_sec, 0.0)
        sleep_step = max(poll_interval_sec, 0.0)
        attempts = 0

        while True:
            now = time.perf_counter()
            remaining = deadline - now
            if attempts > 0 and remaining <= 0.0:
                return False, (now - t0) * 1000.0
            attempts += 1

            slots: list[dict[str, Any]] = []
            try:
                if timeout_sec > 0.0:
                    slots = await asyncio.wait_for(
                        self.get_slots(),
                        timeout=max(remaining, 0.01),
                    )
                else:
                    slots = await self.get_slots()
            except (httpx.HTTPError, TimeoutError, ValueError, OSError):
                slots = []

            slot = next(
                (
                    s
                    for s in slots
                    if isinstance(s, dict)
                    and not isinstance(s.get("id"), bool)
                    and s.get("id") == id_slot
                ),
                None,
            )
            if slot is not None and _slot_is_idle(slot):
                return True, (time.perf_counter() - t0) * 1000.0

            now_after = time.perf_counter()
            remaining_after = deadline - now_after
            if remaining_after <= 0.0:
                return False, (now_after - t0) * 1000.0
            await asyncio.sleep(min(sleep_step, remaining_after))

    async def _post_abortable(
        self,
        url: str,
        *,
        json: dict[str, Any],
        timeout_sec: float | None = None,
        abort_event: asyncio.Event | None = None,
    ) -> httpx.Response | None:
        """Execute a POST request while racing against `abort_event`; returns None if aborted."""
        if abort_event is not None and abort_event.is_set():
            return None
        timeout = httpx.USE_CLIENT_DEFAULT if timeout_sec is None else timeout_sec
        if abort_event is None:
            return await self._client.post(url, json=json, timeout=timeout)

        post_task: asyncio.Task[httpx.Response] = asyncio.create_task(
            self._client.post(url, json=json, timeout=timeout)
        )
        abort_task: asyncio.Task[bool] = asyncio.create_task(abort_event.wait())
        try:
            done, _ = await asyncio.wait(
                {post_task, abort_task}, return_when=asyncio.FIRST_COMPLETED
            )
            if abort_task in done:
                if not post_task.done():
                    post_task.cancel()
                late_resp: httpx.Response | None = None
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    late_resp = await post_task
                if late_resp is not None:
                    with contextlib.suppress(Exception):
                        await late_resp.aclose()
                return None
            resp = post_task.result()
            if abort_event.is_set():
                with contextlib.suppress(Exception):
                    await resp.aclose()
                return None
            return resp
        except BaseException:
            if not post_task.done():
                post_task.cancel()
            late_resp_exc: httpx.Response | None = None
            with contextlib.suppress(asyncio.CancelledError, Exception):
                late_resp_exc = await post_task
            if late_resp_exc is not None:
                with contextlib.suppress(Exception):
                    await late_resp_exc.aclose()
            raise
        finally:
            if not abort_task.done():
                abort_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await abort_task

    @contextlib.asynccontextmanager
    async def _open_stream_abortable(
        self,
        method: str,
        url: str,
        *,
        json: dict[str, Any],
        timeout_sec: float | None = None,
        abort_event: asyncio.Event | None = None,
    ) -> AsyncIterator[httpx.Response | None]:
        """
        Open a streaming HTTP response while racing header wait against `abort_event`.
        Cancels pending sends and closes any late-arriving responses cleanly on abort or cancellation.
        """
        if abort_event is not None and abort_event.is_set():
            yield None
            return

        timeout = httpx.USE_CLIENT_DEFAULT if timeout_sec is None else timeout_sec
        if abort_event is None:
            async with self._client.stream(method, url, json=json, timeout=timeout) as resp:
                yield resp
            return

        request = self._client.build_request(method, url, json=json, timeout=timeout)
        send_task: asyncio.Task[httpx.Response] = asyncio.create_task(
            self._client.send(request, stream=True)
        )
        abort_task: asyncio.Task[bool] = asyncio.create_task(abort_event.wait())
        resp: httpx.Response | None = None
        try:
            try:
                done, _ = await asyncio.wait(
                    {send_task, abort_task}, return_when=asyncio.FIRST_COMPLETED
                )
                if abort_task in done:
                    if not send_task.done():
                        send_task.cancel()
                    late_resp: httpx.Response | None = None
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        late_resp = await send_task
                    if late_resp is not None:
                        with contextlib.suppress(Exception):
                            await late_resp.aclose()
                    resp = None
                else:
                    resp = send_task.result()
                    if abort_event.is_set():
                        with contextlib.suppress(Exception):
                            await resp.aclose()
                        resp = None
            except BaseException:
                if not send_task.done():
                    send_task.cancel()
                late_resp_exc: httpx.Response | None = None
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    late_resp_exc = await send_task
                if late_resp_exc is not None and late_resp_exc is not resp:
                    with contextlib.suppress(Exception):
                        await late_resp_exc.aclose()
                raise
            finally:
                if not abort_task.done():
                    abort_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await abort_task

            yield resp
        finally:
            if resp is not None:
                with contextlib.suppress(Exception):
                    await resp.aclose()

    async def apply_template(
        self,
        messages: list[dict[str, Any]],
        *,
        add_generation_prompt: bool = True,
        enable_thinking: bool = True,
        reasoning_effort: str | None = None,
        timeout_sec: float | None = None,
        abort_event: asyncio.Event | None = None,
    ) -> str:
        """Render messages using llama-server's native POST /apply-template endpoint."""
        template_kwargs: dict[str, Any] = {"enable_thinking": enable_thinking}
        if reasoning_effort is not None:
            template_kwargs["reasoning_effort"] = reasoning_effort
        resp = await self._post_abortable(
            "/apply-template",
            json={
                "messages": messages,
                "add_generation_prompt": add_generation_prompt,
                "chat_template_kwargs": template_kwargs,
            },
            timeout_sec=timeout_sec,
            abort_event=abort_event,
        )
        if resp is None:
            return ""
        resp.raise_for_status()
        return str(resp.json()["prompt"])

    async def raw_complete(
        self,
        *,
        prompt: str,
        id_slot: int | None = None,
        n_predict: int = 1024,
        temperature: float = 0.3,
        json_schema: dict[str, Any] | None = None,
        grammar: str | None = None,
        n_probs: int | None = None,
        stop: list[str] | None = None,
        cache_prompt: bool = True,
        abort_event: asyncio.Event | None = None,
        timeout_sec: float | None = None,
        extra_params: dict[str, Any] | None = None,
    ) -> CompletionResult:
        """Execute a raw POST /completion request with optional json_schema, GBNF, or logprobs."""
        payload: dict[str, Any] = {
            "prompt": prompt,
            "n_predict": n_predict,
            "temperature": temperature,
            "cache_prompt": cache_prompt,
            "stream": False,
        }
        if id_slot is not None:
            payload["id_slot"] = id_slot
        if json_schema is not None:
            payload["json_schema"] = json_schema
        if grammar is not None:
            payload["grammar"] = grammar
        if n_probs is not None and n_probs > 0:
            payload["n_probs"] = int(n_probs)
            payload["post_sampling_probs"] = False
        if stop:
            payload["stop"] = list(stop)
        if extra_params:
            payload.update(extra_params)

        t0 = time.perf_counter()
        if abort_event is not None and abort_event.is_set():
            return CompletionResult(
                content="",
                reasoning_content=None,
                finish_reason="aborted",
                id_slot=id_slot,
                timings=LlamaTimings(wall_ms=(time.perf_counter() - t0) * 1000.0),
                aborted=True,
            )
        resp = await self._post_abortable(
            "/completion",
            json=payload,
            timeout_sec=timeout_sec,
            abort_event=abort_event,
        )
        wall_ms = (time.perf_counter() - t0) * 1000.0
        if resp is None or (abort_event is not None and abort_event.is_set()):
            return CompletionResult(
                content="",
                reasoning_content=None,
                finish_reason="aborted",
                id_slot=id_slot,
                timings=LlamaTimings(wall_ms=wall_ms),
                aborted=True,
            )
        resp.raise_for_status()
        data = resp.json()
        return CompletionResult(
            content=data.get("content") or "",
            reasoning_content=None,
            finish_reason=data.get("stop_type"),
            id_slot=data.get("id_slot", id_slot),
            timings=LlamaTimings.from_raw(
                wall_ms=wall_ms,
                ttft_ms=None,
                raw_timings=data.get("timings"),
            ),
            first_token_top_logprobs=_extract_completion_top_logprobs(data),
        )

    async def raw_stream(
        self,
        *,
        prompt: str,
        id_slot: int | None = None,
        n_predict: int = 1024,
        temperature: float = 0.3,
        json_schema: dict[str, Any] | None = None,
        grammar: str | None = None,
        stop: list[str] | None = None,
        cache_prompt: bool = True,
        abort_event: asyncio.Event | None = None,
        timeout_sec: float | None = None,
        extra_params: dict[str, Any] | None = None,
    ) -> AsyncIterator[StreamDelta]:
        """Stream SSE deltas from raw POST /completion with optional json_schema or GBNF grammar."""
        if abort_event is not None and abort_event.is_set():
            return
        payload: dict[str, Any] = {
            "prompt": prompt,
            "n_predict": n_predict,
            "temperature": temperature,
            "cache_prompt": cache_prompt,
            "stream": True,
        }
        if id_slot is not None:
            payload["id_slot"] = id_slot
        if json_schema is not None:
            payload["json_schema"] = json_schema
        if grammar is not None:
            payload["grammar"] = grammar
        if stop:
            payload["stop"] = list(stop)
        if extra_params:
            payload.update(extra_params)

        async with self._open_stream_abortable(
            "POST",
            "/completion",
            json=payload,
            timeout_sec=timeout_sec,
            abort_event=abort_event,
        ) as resp:
            if resp is None:
                return
            resp.raise_for_status()
            async for raw_line in _iter_lines_abortable(resp, abort_event):
                if abort_event is not None and abort_event.is_set():
                    break
                if not raw_line.startswith("data:"):
                    continue
                body = raw_line[5:].strip()
                if not body or body == "[DONE]":
                    break
                event = json.loads(body)
                yield StreamDelta(
                    content=event.get("content") or "",
                    finish_reason=event.get("stop_type") if event.get("stop") else None,
                    timings=event.get("timings"),
                )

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
        reasoning_effort: str | None = None,
        cache_prompt: bool = True,
        add_generation_prompt: bool | None = None,
        continue_final_message: str | bool | None = None,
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
        if add_generation_prompt is not None:
            payload["add_generation_prompt"] = add_generation_prompt
        if continue_final_message is not None:
            payload["continue_final_message"] = continue_final_message
        if enable_thinking is not None or reasoning_effort is not None:
            ctk: dict[str, Any] = {}
            if enable_thinking is not None:
                ctk["enable_thinking"] = enable_thinking
            if reasoning_effort is not None:
                ctk["reasoning_effort"] = reasoning_effort
            payload["chat_template_kwargs"] = ctk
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
        reasoning_effort: str | None = None,
        cache_prompt: bool = True,
        abort_event: asyncio.Event | None = None,
        timeout_sec: float | None = None,
        extra_params: dict[str, Any] | None = None,
    ) -> CompletionResult:
        """Execute a non-streaming /v1/chat/completions request with explicit id_slot."""
        add_generation_prompt_opt: bool | None = None
        continue_final_message_opt: str | bool | None = None
        effective_messages = messages
        effective_enable_thinking = enable_thinking

        if enable_thinking is False and await self._uses_muse_spark_template(
            timeout_sec=timeout_sec, abort_event=abort_event
        ):
            if grammar is not None:
                # Raw GBNF grammars without response_format need direct /completion prefill.
                t0 = time.perf_counter()
                rendered = await self.apply_template(
                    messages,
                    add_generation_prompt=True,
                    enable_thinking=False,
                    reasoning_effort=reasoning_effort,
                    timeout_sec=timeout_sec,
                    abort_event=abort_event,
                )
                if not rendered and abort_event is not None and abort_event.is_set():
                    return CompletionResult(
                        content="",
                        reasoning_content=None,
                        finish_reason="aborted",
                        id_slot=id_slot,
                        timings=LlamaTimings(wall_ms=(time.perf_counter() - t0) * 1000.0),
                        aborted=True,
                    )
                direct_prompt = (
                    f"{rendered} to=user<|message|>"
                    if is_muse_spark_rendered_prompt(rendered)
                    else rendered
                )
                json_schema: dict[str, Any] | None = None
                if response_format is not None and response_format.get("type") == "json_schema":
                    json_schema = response_format.get("json_schema", {}).get("schema")
                return await self.raw_complete(
                    prompt=direct_prompt,
                    id_slot=id_slot,
                    n_predict=max_tokens,
                    temperature=temperature,
                    json_schema=json_schema,
                    grammar=grammar,
                    n_probs=(top_logprobs or 5) if logprobs else None,
                    stop=["<|eot|>", "<|eom|>"],
                    cache_prompt=cache_prompt,
                    abort_event=abort_event,
                    timeout_sec=timeout_sec,
                    extra_params=extra_params,
                )
            # Native Muse Spark Open /v1/chat/completions continuation:
            # Non-empty reasoning_content (`"\n"`) satisfies `continue_msg.empty() == false` so
            # llama-server advances past `to=self<|message|>\n<|eom|><|start|>assistant to=user<|message|>`,
            # landing token 1 directly on S/N/E or JSON schema while preserving `message_spans`
            # SWA context checkpointing at the last user message boundary (~90% cache reuse).
            if not messages or messages[-1].get("role") != "assistant":
                effective_messages = [
                    *messages,
                    {"role": "assistant", "reasoning_content": "\n", "content": ""},
                ]
            add_generation_prompt_opt = False
            continue_final_message_opt = "content"
            effective_enable_thinking = None

        payload = self._build_chat_payload(
            messages=effective_messages,
            model=model,
            id_slot=id_slot,
            max_tokens=max_tokens,
            temperature=temperature,
            enable_thinking=effective_enable_thinking,
            stream=False,
            logprobs=logprobs,
            top_logprobs=top_logprobs,
            response_format=response_format,
            grammar=grammar,
            reasoning_budget=reasoning_budget,
            reasoning_effort=reasoning_effort,
            cache_prompt=cache_prompt,
            add_generation_prompt=add_generation_prompt_opt,
            continue_final_message=continue_final_message_opt,
            extra_params=extra_params,
        )
        t0 = time.perf_counter()
        if abort_event is not None and abort_event.is_set():
            return CompletionResult(
                content="",
                reasoning_content=None,
                finish_reason="aborted",
                id_slot=id_slot,
                timings=LlamaTimings(wall_ms=(time.perf_counter() - t0) * 1000.0),
                aborted=True,
            )
        resp = await self._post_abortable(
            "/v1/chat/completions",
            json=payload,
            timeout_sec=timeout_sec,
            abort_event=abort_event,
        )
        wall_ms = (time.perf_counter() - t0) * 1000.0
        if resp is None or (abort_event is not None and abort_event.is_set()):
            return CompletionResult(
                content="",
                reasoning_content=None,
                finish_reason="aborted",
                id_slot=id_slot,
                timings=LlamaTimings(wall_ms=wall_ms),
                aborted=True,
            )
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
        reasoning_effort: str | None = None,
        cache_prompt: bool = True,
        abort_event: asyncio.Event | None = None,
        timeout_sec: float | None = None,
        extra_params: dict[str, Any] | None = None,
    ) -> AsyncIterator[StreamDelta]:
        """
        Stream SSE deltas from /v1/chat/completions.
        Setting `abort_event` closes the HTTP stream immediately to release the llama-server slot.
        """
        if abort_event is not None and abort_event.is_set():
            return
        add_generation_prompt_opt: bool | None = None
        continue_final_message_opt: str | bool | None = None
        effective_messages = messages
        effective_enable_thinking = enable_thinking
        if enable_thinking is False and await self._uses_muse_spark_template(
            timeout_sec=timeout_sec, abort_event=abort_event
        ):
            if grammar is not None:
                rendered = await self.apply_template(
                    messages,
                    add_generation_prompt=True,
                    enable_thinking=False,
                    reasoning_effort=reasoning_effort,
                    timeout_sec=timeout_sec,
                    abort_event=abort_event,
                )
                if not rendered and abort_event is not None and abort_event.is_set():
                    return
                direct_prompt = (
                    f"{rendered} to=user<|message|>"
                    if is_muse_spark_rendered_prompt(rendered)
                    else rendered
                )
                json_schema: dict[str, Any] | None = None
                if response_format is not None and response_format.get("type") == "json_schema":
                    json_schema = response_format.get("json_schema", {}).get("schema")
                async for delta in self.raw_stream(
                    prompt=direct_prompt,
                    id_slot=id_slot,
                    n_predict=max_tokens,
                    temperature=temperature,
                    json_schema=json_schema,
                    grammar=grammar,
                    stop=["<|eot|>", "<|eom|>"],
                    cache_prompt=cache_prompt,
                    abort_event=abort_event,
                    timeout_sec=timeout_sec,
                    extra_params=extra_params,
                ):
                    yield delta
                return
            if not messages or messages[-1].get("role") != "assistant":
                effective_messages = [
                    *messages,
                    {"role": "assistant", "reasoning_content": "\n", "content": ""},
                ]
            add_generation_prompt_opt = False
            continue_final_message_opt = "content"
            effective_enable_thinking = None
        payload = self._build_chat_payload(
            messages=effective_messages,
            model=model,
            id_slot=id_slot,
            max_tokens=max_tokens,
            temperature=temperature,
            enable_thinking=effective_enable_thinking,
            stream=True,
            logprobs=logprobs,
            top_logprobs=top_logprobs,
            response_format=response_format,
            grammar=grammar,
            reasoning_budget=reasoning_budget,
            reasoning_effort=reasoning_effort,
            cache_prompt=cache_prompt,
            add_generation_prompt=add_generation_prompt_opt,
            continue_final_message=continue_final_message_opt,
            extra_params=extra_params,
        )
        async with self._open_stream_abortable(
            "POST",
            "/v1/chat/completions",
            json=payload,
            timeout_sec=timeout_sec,
            abort_event=abort_event,
        ) as resp:
            if resp is None:
                return
            resp.raise_for_status()
            first_seen = False
            async for raw_line in _iter_lines_abortable(resp, abort_event):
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
        reasoning_effort: str | None = None,
        abort_event: asyncio.Event | None = None,
        timeout_sec: float | None = None,
        on_content_delta: Callable[[str], Awaitable[None]] | None = None,
        on_before_pass2: Callable[[], None] | None = None,
        extra_params: dict[str, Any] | None = None,
    ) -> CompletionResult:
        """
        Unified thinking-cap execution (Phase 0 Bug #1 & E1/E2; supports Qwen3 `<think>` and
        Muse Spark Open / Muse-Glimmer `to=self` -> `to=user` templates):
        - If thinking_cap_tokens <= 0: single constrained non-thinking pass (streamed via
          chat_stream when `on_content_delta` is supplied).
        - If thinking_cap_tokens > 0:
          1. Stream reasoning on `id_slot` wrapped in `contextlib.aclosing(...)` so the
             HTTP stream closes immediately upon break, stopping at the first answer token
             OR when `thinking_cap_tokens` is reached.
          2. Render the prompt via `/apply-template`, pre-fill sanitized reasoning in the
             template's native assistant reasoning channel (`<think>...</think>\\n\\n` for Qwen3
             or ` to=self<|message|>...<|eom|><|start|>assistant to=user<|message|>` for
             Muse-Glimmer), and finish via `/completion` (`raw_stream` when `on_content_delta`
             is supplied) with `json_schema` / `grammar` on the SAME `id_slot`.
        """
        t0 = time.perf_counter()
        if abort_event is not None and abort_event.is_set():
            return CompletionResult(
                content="",
                reasoning_content=None,
                finish_reason="aborted",
                id_slot=id_slot,
                timings=LlamaTimings(wall_ms=(time.perf_counter() - t0) * 1000.0),
                aborted=True,
            )
        if thinking_cap_tokens <= 0:
            if on_content_delta is None:
                return await self.chat_complete(
                    messages=messages,
                    model=model,
                    id_slot=id_slot,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    enable_thinking=False,
                    response_format=response_format,
                    grammar=grammar,
                    reasoning_effort=reasoning_effort,
                    abort_event=abort_event,
                    timeout_sec=timeout_sec,
                    extra_params=extra_params,
                )
            content_parts: list[str] = []
            ttft_ms: float | None = None
            finish_reason: str | None = None
            last_timings: dict[str, Any] | None = None
            aborted = False
            gen = self.chat_stream(
                messages=messages,
                model=model,
                id_slot=id_slot,
                max_tokens=max_tokens,
                temperature=temperature,
                enable_thinking=False,
                response_format=response_format,
                grammar=grammar,
                reasoning_effort=reasoning_effort,
                abort_event=abort_event,
                timeout_sec=timeout_sec,
                extra_params=extra_params,
            )
            async with contextlib.aclosing(gen) as stream:
                async for delta in stream:
                    if abort_event is not None and abort_event.is_set():
                        aborted = True
                        break
                    if delta.timings:
                        last_timings = delta.timings
                    if delta.finish_reason:
                        finish_reason = delta.finish_reason
                    if delta.content:
                        if ttft_ms is None:
                            ttft_ms = (time.perf_counter() - t0) * 1000.0
                        content_parts.append(delta.content)
                        await on_content_delta(delta.content)
            if abort_event is not None and abort_event.is_set():
                aborted = True
            return CompletionResult(
                content="".join(content_parts),
                reasoning_content=None,
                finish_reason="aborted" if aborted else finish_reason,
                id_slot=id_slot,
                timings=LlamaTimings.from_raw(
                    wall_ms=(time.perf_counter() - t0) * 1000.0,
                    ttft_ms=ttft_ms,
                    raw_timings=last_timings,
                ),
                aborted=aborted,
            )

        ttft_ms = None
        reasoning_parts: list[str] = []
        reasoning_chunks = 0
        capped = False
        last_timings = None

        stream_gen = self.chat_stream(
            messages=messages,
            model=model,
            id_slot=id_slot,
            max_tokens=thinking_cap_tokens + 16,
            temperature=temperature,
            enable_thinking=True,
            reasoning_effort=reasoning_effort,
            abort_event=abort_event,
            timeout_sec=timeout_sec,
            extra_params=extra_params,
        )
        async with contextlib.aclosing(stream_gen) as stream:
            async for delta in stream:
                if abort_event is not None and abort_event.is_set():
                    return CompletionResult(
                        content="",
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

                if delta.reasoning_content:
                    reasoning_parts.append(delta.reasoning_content)
                    reasoning_chunks += 1
                    if reasoning_chunks >= thinking_cap_tokens:
                        capped = True
                        break

                # Stop Pass 1 as soon as the model transitions past reasoning into answer tokens
                if delta.content:
                    break

        # Check abort_event and optional Checkpoint-4 context revalidation immediately before Pass 2 (`M6`, `P2-C4`)
        if on_before_pass2 is not None:
            on_before_pass2()
        raw_thought = "".join(reasoning_parts)
        if abort_event is not None and abort_event.is_set():
            return CompletionResult(
                content="",
                reasoning_content=raw_thought or None,
                finish_reason="aborted",
                id_slot=id_slot,
                timings=LlamaTimings.from_raw(
                    wall_ms=(time.perf_counter() - t0) * 1000.0,
                    ttft_ms=ttft_ms,
                    raw_timings=last_timings,
                ),
                thinking_capped=capped,
                aborted=True,
            )

        # Pass 2 (Unified for BOTH capped and uncapped turns):
        # Render via /apply-template and pre-fill sanitized reasoning in the template's native format.
        rendered_prompt = await self.apply_template(
            messages,
            add_generation_prompt=True,
            enable_thinking=True,
            reasoning_effort=reasoning_effort,
            timeout_sec=timeout_sec,
            abort_event=abort_event,
        )
        full_prompt, partial_thought = build_pass2_thinking_prompt(
            rendered_prompt,
            raw_thought,
            capped=capped,
        )
        # Re-check abort_event AFTER /apply-template and BEFORE launching Pass 2 /completion (M6 / P10)
        if abort_event is not None and abort_event.is_set():
            return CompletionResult(
                content="",
                reasoning_content=partial_thought or None,
                finish_reason="aborted",
                id_slot=id_slot,
                timings=LlamaTimings.from_raw(
                    wall_ms=(time.perf_counter() - t0) * 1000.0,
                    ttft_ms=ttft_ms,
                    raw_timings=last_timings,
                ),
                thinking_capped=capped,
                aborted=True,
            )

        json_schema: dict[str, Any] | None = None
        if response_format is not None and response_format.get("type") == "json_schema":
            json_schema = response_format.get("json_schema", {}).get("schema")
        pass2_stop = (
            ["<|eot|>", "<|eom|>"] if is_muse_spark_rendered_prompt(rendered_prompt) else None
        )

        if on_content_delta is None:
            follow_up = await self.raw_complete(
                prompt=full_prompt,
                id_slot=id_slot,
                n_predict=max_tokens,
                temperature=temperature,
                json_schema=json_schema,
                grammar=grammar,
                stop=pass2_stop,
                abort_event=abort_event,
                timeout_sec=timeout_sec,
                extra_params=extra_params,
            )
            total_wall = (time.perf_counter() - t0) * 1000.0
            return CompletionResult(
                content=follow_up.content,
                reasoning_content=partial_thought or None,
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
                thinking_capped=capped,
                aborted=follow_up.aborted,
            )

        # Stream Pass 2 JSON tokens incrementally so SafeReplyStreamer emits first word immediately
        pass2_parts: list[str] = []
        pass2_finish: str | None = None
        pass2_timings: dict[str, Any] | None = None
        aborted = False
        raw_gen = self.raw_stream(
            prompt=full_prompt,
            id_slot=id_slot,
            n_predict=max_tokens,
            temperature=temperature,
            json_schema=json_schema,
            grammar=grammar,
            stop=pass2_stop,
            abort_event=abort_event,
            timeout_sec=timeout_sec,
            extra_params=extra_params,
        )
        async with contextlib.aclosing(raw_gen) as raw_stream:
            async for delta in raw_stream:
                if abort_event is not None and abort_event.is_set():
                    aborted = True
                    break
                if delta.timings:
                    pass2_timings = delta.timings
                if delta.finish_reason:
                    pass2_finish = delta.finish_reason
                if delta.content:
                    pass2_parts.append(delta.content)
                    await on_content_delta(delta.content)

        if abort_event is not None and abort_event.is_set():
            aborted = True
        total_wall = (time.perf_counter() - t0) * 1000.0
        return CompletionResult(
            content="".join(pass2_parts),
            reasoning_content=partial_thought or None,
            finish_reason="aborted" if aborted else pass2_finish,
            id_slot=id_slot,
            timings=LlamaTimings.from_raw(
                wall_ms=total_wall,
                ttft_ms=ttft_ms,
                raw_timings=pass2_timings,
            ),
            thinking_capped=capped,
            aborted=aborted,
        )

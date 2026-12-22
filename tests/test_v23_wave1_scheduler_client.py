"""
Deterministic v2.3 Wave 1A tests for LlamaServerClient abort hygiene (M6, P10)
and InferenceQueue slot admission scheduler (A4, ADD-4, M8, P10).

All concurrency tests use explicit asyncio.Event barriers and httpx.MockTransport
(zero flaky sleeps or live server dependencies).
"""

from __future__ import annotations

import asyncio
import gc
import json
from collections.abc import AsyncIterator

import httpx
import pytest

from cat_ai.config import load_config
from cat_ai.runtime.inference_queue import (
    PRIORITY_CONSOLIDATION,
    PRIORITY_CONTROL,
    PRIORITY_EXECUTIVE,
    PRIORITY_PERCEPTION,
    PRIORITY_WORKER,
    ContextBudgetExceededError,
    InferenceQueue,
    QueueFullError,
    ReservationAbortedError,
    SlotQuarantinedError,
    compute_slot_tokens,
)
from cat_ai.runtime.llama_client import LlamaServerClient


async def _yield_loop(ticks: int = 5) -> None:
    """Cooperatively yield control to the event loop without wall-clock sleeps."""
    for _ in range(ticks):
        await asyncio.sleep(0)


def _extra_pending_tasks(baseline: set[asyncio.Task[object]]) -> list[asyncio.Task[object]]:
    """Return any still-running tasks created after `baseline`."""
    return [t for t in asyncio.all_tasks() if t not in baseline and not t.done()]


class _BarrierSSEStream(httpx.AsyncByteStream):
    """Deterministic streaming body that yields chunk 1, blocks on a barrier, and tracks aclose()."""

    def __init__(
        self,
        *,
        first_chunk: bytes,
        second_chunk: bytes,
        first_sent: asyncio.Event,
        allow_second: asyncio.Event,
        closed_event: asyncio.Event,
    ) -> None:
        self._first_chunk = first_chunk
        self._second_chunk = second_chunk
        self._first_sent = first_sent
        self._allow_second = allow_second
        self._closed_event = closed_event

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield self._first_chunk
        self._first_sent.set()
        await self._allow_second.wait()
        yield self._second_chunk

    async def aclose(self) -> None:
        self._closed_event.set()


class _TrackingStream(httpx.AsyncByteStream):
    """Streaming body recording whether aclose() was called (for late-response cleanup tests)."""

    def __init__(self, body: bytes, closed_event: asyncio.Event) -> None:
        self._body = body
        self._closed_event = closed_event

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield self._body

    async def aclose(self) -> None:
        self._closed_event.set()


# ---------------------------------------------------------------------------
# 1. LlamaServerClient Abort Hygiene (M6 / P10)
# ---------------------------------------------------------------------------


async def test_pre_set_abort_issues_zero_http_requests_across_all_methods() -> None:
    request_count = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal request_count
        request_count += 1
        raise AssertionError(f"Unexpected HTTP call when pre-aborted: {request.url.path}")

    abort_ev = asyncio.Event()
    abort_ev.set()

    async with LlamaServerClient(
        base_url="http://mock", transport=httpx.MockTransport(handler)
    ) as client:
        deltas_chat = [
            d
            async for d in client.chat_stream(
                messages=[{"role": "user", "content": "hi"}],
                id_slot=1,
                abort_event=abort_ev,
            )
        ]
        deltas_raw = [
            d
            async for d in client.raw_stream(
                prompt="hi",
                id_slot=1,
                abort_event=abort_ev,
            )
        ]
        res_chat = await client.chat_complete(
            messages=[{"role": "user", "content": "hi"}],
            id_slot=1,
            abort_event=abort_ev,
        )
        res_raw = await client.raw_complete(
            prompt="hi",
            id_slot=1,
            abort_event=abort_ev,
        )
        res_think = await client.chat_complete_with_thinking_cap(
            messages=[{"role": "user", "content": "hi"}],
            thinking_cap_tokens=32,
            id_slot=1,
            abort_event=abort_ev,
        )

    assert request_count == 0
    assert deltas_chat == []
    assert deltas_raw == []
    assert res_chat.aborted is True and res_chat.content == ""
    assert res_raw.aborted is True and res_raw.content == ""
    assert res_think.aborted is True and res_think.content == ""


@pytest.mark.parametrize("method", ["chat_stream", "raw_stream", "chat_complete", "raw_complete"])
async def test_pre_header_abort_cancels_pending_request_with_zero_leaked_tasks(
    method: str,
) -> None:
    baseline = set(asyncio.all_tasks())
    header_entered = asyncio.Event()
    never_release = asyncio.Event()
    cancelled_in_transport = asyncio.Event()

    async def handler(_request: httpx.Request) -> httpx.Response:
        header_entered.set()
        try:
            await never_release.wait()
        except asyncio.CancelledError:
            cancelled_in_transport.set()
            raise
        raise AssertionError("unreachable")

    abort_ev = asyncio.Event()
    async with LlamaServerClient(
        base_url="http://mock", transport=httpx.MockTransport(handler)
    ) as client:

        async def _run() -> object:
            if method == "chat_stream":
                return [
                    d
                    async for d in client.chat_stream(
                        messages=[{"role": "user", "content": "slow prefill"}],
                        id_slot=2,
                        abort_event=abort_ev,
                    )
                ]
            if method == "raw_stream":
                return [
                    d
                    async for d in client.raw_stream(
                        prompt="slow prefill",
                        id_slot=2,
                        abort_event=abort_ev,
                    )
                ]
            if method == "chat_complete":
                return await client.chat_complete(
                    messages=[{"role": "user", "content": "slow prefill"}],
                    id_slot=2,
                    abort_event=abort_ev,
                )
            return await client.raw_complete(
                prompt="slow prefill",
                id_slot=2,
                abort_event=abort_ev,
            )

        task = asyncio.create_task(_run())
        await header_entered.wait()
        assert not task.done()

        abort_ev.set()
        result = await asyncio.wait_for(task, timeout=1.0)

    assert cancelled_in_transport.is_set()
    if method in ("chat_stream", "raw_stream"):
        assert result == []
    else:
        assert result.aborted is True  # type: ignore[attr-defined]
        assert result.content == ""  # type: ignore[attr-defined]

    await _yield_loop()
    gc.collect()
    assert _extra_pending_tasks(baseline) == []


async def test_pre_header_abort_closes_late_arriving_stream_response() -> None:
    """If headers arrive on the same tick abort_event fires, the late response is still closed."""
    baseline = set(asyncio.all_tasks())
    closed_event = asyncio.Event()
    abort_ev = asyncio.Event()

    async def handler(_request: httpx.Request) -> httpx.Response:
        # Fire abort_event right before returning a streaming response (same tick race)
        abort_ev.set()
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_TrackingStream(b"data: [DONE]\n\n", closed_event),
        )

    async with LlamaServerClient(
        base_url="http://mock", transport=httpx.MockTransport(handler)
    ) as client:
        deltas = [
            d
            async for d in client.chat_stream(
                messages=[{"role": "user", "content": "race"}],
                id_slot=1,
                abort_event=abort_ev,
            )
        ]

    assert deltas == []
    assert closed_event.is_set()
    await _yield_loop()
    gc.collect()
    assert _extra_pending_tasks(baseline) == []


async def test_mid_sse_stream_abort_and_outer_cancelled_error_zero_leaked_tasks() -> None:
    baseline = set(asyncio.all_tasks())

    # Subtest A: Mid-SSE abort via abort_event while blocked waiting for line 2
    first_sent_a = asyncio.Event()
    allow_second_a = asyncio.Event()
    closed_a = asyncio.Event()
    abort_a = asyncio.Event()

    async def handler_a(_request: httpx.Request) -> httpx.Response:
        chunk1 = (
            b'data: {"choices":[{"delta":{"content":"part1"},"finish_reason":null}]}\n\n'
        )
        chunk2 = (
            b'data: {"choices":[{"delta":{"content":"part2"},"finish_reason":"stop"}]}\n\n'
            b"data: [DONE]\n\n"
        )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_BarrierSSEStream(
                first_chunk=chunk1,
                second_chunk=chunk2,
                first_sent=first_sent_a,
                allow_second=allow_second_a,
                closed_event=closed_a,
            ),
        )

    async with LlamaServerClient(
        base_url="http://mock", transport=httpx.MockTransport(handler_a)
    ) as client:
        received: list[str] = []

        async def _consume() -> None:
            async for delta in client.chat_stream(
                messages=[{"role": "user", "content": "stream"}],
                id_slot=2,
                abort_event=abort_a,
            ):
                received.append(delta.content)

        t = asyncio.create_task(_consume())
        await first_sent_a.wait()
        await _yield_loop()
        assert received == ["part1"]
        abort_a.set()
        await asyncio.wait_for(t, timeout=1.0)

    assert received == ["part1"]
    assert closed_a.is_set()
    await _yield_loop()
    gc.collect()
    assert _extra_pending_tasks(baseline) == []


@pytest.mark.parametrize("use_raw", [False, True])
async def test_outer_cancelled_error_during_sse_stream_zero_leaked_tasks(use_raw: bool) -> None:
    baseline = set(asyncio.all_tasks())
    first_sent = asyncio.Event()
    allow_second = asyncio.Event()
    closed = asyncio.Event()
    abort_ev = asyncio.Event()

    async def handler(_request: httpx.Request) -> httpx.Response:
        if use_raw:
            chunk1 = b'data: {"content":"raw1","stop":false}\n\n'
            chunk2 = b'data: {"content":"raw2","stop":true,"stop_type":"eos"}\n\n'
        else:
            chunk1 = b'data: {"choices":[{"delta":{"content":"tok1"},"finish_reason":null}]}\n\n'
            chunk2 = b'data: {"choices":[{"delta":{"content":"tok2"},"finish_reason":"stop"}]}\n\n'
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_BarrierSSEStream(
                first_chunk=chunk1,
                second_chunk=chunk2,
                first_sent=first_sent,
                allow_second=allow_second,
                closed_event=closed,
            ),
        )

    async with LlamaServerClient(
        base_url="http://mock", transport=httpx.MockTransport(handler)
    ) as client:
        seen: list[str] = []

        async def _consume_cancel() -> None:
            if use_raw:
                async for d in client.raw_stream(prompt="raw", id_slot=1, abort_event=abort_ev):
                    seen.append(d.content)
            else:
                async for d in client.chat_stream(
                    messages=[{"role": "user", "content": "hi"}],
                    id_slot=1,
                    abort_event=abort_ev,
                ):
                    seen.append(d.content)

        task = asyncio.create_task(_consume_cancel())
        await first_sent.wait()
        await _yield_loop()
        assert len(seen) == 1

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    assert closed.is_set()
    await _yield_loop()
    gc.collect()
    # Crucial M6 assertion: zero orphaned next_task / abort_task left behind!
    assert _extra_pending_tasks(baseline) == []


async def test_thinking_cap_inter_pass_aborts_all_boundaries_zero_leaked_tasks() -> None:
    baseline = set(asyncio.all_tasks())

    # Boundary 1: Abort fires during Pass 1 stream (between chunk 1 and chunk 2)
    first_sent = asyncio.Event()
    allow_second = asyncio.Event()
    closed_p1 = asyncio.Event()
    abort_p1 = asyncio.Event()
    paths_p1: list[str] = []

    async def handler_p1(request: httpx.Request) -> httpx.Response:
        paths_p1.append(request.url.path)
        if request.url.path == "/v1/chat/completions":
            c1 = b'data: {"choices":[{"delta":{"reasoning_content":"r1 "},"finish_reason":null}]}\n\n'
            c2 = b'data: {"choices":[{"delta":{"reasoning_content":"r2 "},"finish_reason":null}]}\n\n'
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=_BarrierSSEStream(
                    first_chunk=c1,
                    second_chunk=c2,
                    first_sent=first_sent,
                    allow_second=allow_second,
                    closed_event=closed_p1,
                ),
            )
        raise AssertionError(f"Should not reach {request.url.path} after Pass 1 abort")

    async with LlamaServerClient(
        base_url="http://mock", transport=httpx.MockTransport(handler_p1)
    ) as client:
        t1 = asyncio.create_task(
            client.chat_complete_with_thinking_cap(
                messages=[{"role": "user", "content": "think"}],
                thinking_cap_tokens=16,
                id_slot=1,
                abort_event=abort_p1,
            )
        )
        await first_sent.wait()
        await _yield_loop()
        abort_p1.set()
        res1 = await asyncio.wait_for(t1, timeout=1.0)

    assert res1.aborted is True
    assert res1.content == ""
    assert paths_p1 == ["/v1/chat/completions"]
    assert closed_p1.is_set()

    # Boundary 2: Abort fires while /apply-template is awaiting headers -> /completion never called
    tpl_entered = asyncio.Event()
    never = asyncio.Event()
    abort_tpl = asyncio.Event()
    paths_tpl: list[str] = []

    async def handler_tpl(request: httpx.Request) -> httpx.Response:
        paths_tpl.append(request.url.path)
        if request.url.path == "/v1/chat/completions":
            sse = (
                'data: {"choices":[{"delta":{"reasoning_content":"r1"},"finish_reason":null}]}\n\n'
                'data: {"choices":[{"delta":{"content":"{"},"finish_reason":null}]}\n\n'
                "data: [DONE]\n\n"
            )
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"}, content=sse.encode()
            )
        if request.url.path == "/apply-template":
            tpl_entered.set()
            await never.wait()
        raise AssertionError(f"Should not reach {request.url.path}")

    async with LlamaServerClient(
        base_url="http://mock", transport=httpx.MockTransport(handler_tpl)
    ) as client:
        t2 = asyncio.create_task(
            client.chat_complete_with_thinking_cap(
                messages=[{"role": "user", "content": "think"}],
                thinking_cap_tokens=16,
                id_slot=1,
                abort_event=abort_tpl,
            )
        )
        await tpl_entered.wait()
        abort_tpl.set()
        res2 = await asyncio.wait_for(t2, timeout=1.0)

    assert res2.aborted is True
    assert res2.content == ""
    assert paths_tpl == ["/v1/chat/completions", "/apply-template"]

    # Boundary 3: Abort fires right after /apply-template returns -> Pass 2 /completion never called
    abort_p2 = asyncio.Event()
    paths_p2: list[str] = []

    async def handler_p2(request: httpx.Request) -> httpx.Response:
        paths_p2.append(request.url.path)
        if request.url.path == "/v1/chat/completions":
            sse = (
                'data: {"choices":[{"delta":{"reasoning_content":"r1"},"finish_reason":null}]}\n\n'
                'data: {"choices":[{"delta":{"reasoning_content":"r2"},"finish_reason":null}]}\n\n'
                "data: [DONE]\n\n"
            )
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"}, content=sse.encode()
            )
        if request.url.path == "/apply-template":
            abort_p2.set()
            return httpx.Response(200, json={"prompt": "<|im_start|>assistant\n<think>\n"})
        raise AssertionError(f"Pass 2 must not be invoked after abort: {request.url.path}")

    async with LlamaServerClient(
        base_url="http://mock", transport=httpx.MockTransport(handler_p2)
    ) as client:
        res3 = await client.chat_complete_with_thinking_cap(
            messages=[{"role": "user", "content": "think"}],
            thinking_cap_tokens=2,
            id_slot=1,
            abort_event=abort_p2,
        )

    assert res3.aborted is True
    assert res3.content == ""
    assert res3.thinking_capped is True
    assert paths_p2 == ["/v1/chat/completions", "/apply-template"]

    await _yield_loop()
    gc.collect()
    assert _extra_pending_tasks(baseline) == []


# ---------------------------------------------------------------------------
# 2. LlamaServerClient.count_tokens & wait_slot_released
# ---------------------------------------------------------------------------


async def test_count_tokens_exact_and_fallback_on_error() -> None:
    fail_tokenize = False

    async def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/tokenize"
        if fail_tokenize:
            raise httpx.ConnectError("server unavailable", request=request)
        body = json.loads(request.content.decode("utf-8"))
        words = body["content"].split()
        return httpx.Response(200, json={"tokens": list(range(len(words)))})

    async with LlamaServerClient(
        base_url="http://mock", transport=httpx.MockTransport(handler)
    ) as client:
        exact_count, is_exact = await client.count_tokens("hello world from cat ai")
        assert (exact_count, is_exact) == (5, True)

        fail_tokenize = True
        est_28, ok_28 = await client.count_tokens("a" * 28)
        assert (est_28, ok_28) == (10, False)

        est_29, ok_29 = await client.count_tokens("a" * 29)
        assert (est_29, ok_29) == (11, False)

        est_1, ok_1 = await client.count_tokens("x")
        assert (est_1, ok_1) == (1, False)

        est_empty, ok_empty = await client.count_tokens("")
        assert (est_empty, ok_empty) == (0, False)


async def test_wait_slot_released_polls_conservatively_until_idle_or_timeout() -> None:
    poll_step = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal poll_step
        assert request.url.path == "/slots"
        poll_step += 1
        if poll_step == 1:
            raise httpx.ConnectError("transient disconnect", request=request)
        if poll_step == 2:
            # Slot 2 missing from payload -> must keep polling conservatively!
            return httpx.Response(200, json=[{"id": 0, "is_processing": False, "state": 0}])
        if poll_step == 3:
            return httpx.Response(200, json=[{"id": 2, "is_processing": True, "state": 1}])
        if poll_step == 4:
            # is_processing=False but state=1 -> must keep polling!
            return httpx.Response(200, json=[{"id": 2, "is_processing": False, "state": 1}])
        return httpx.Response(200, json=[{"id": 2, "is_processing": False, "state": 0}])

    async with LlamaServerClient(
        base_url="http://mock", transport=httpx.MockTransport(handler)
    ) as client:
        confirmed, elapsed_ms = await client.wait_slot_released(
            2, timeout_sec=1.0, poll_interval_sec=0.0
        )
        assert confirmed is True
        assert elapsed_ms >= 0.0
        assert poll_step == 5

    # Timeout case when slot never reports idle
    async def stuck_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=[{"id": 2, "is_processing": True, "state": 1}])

    async with LlamaServerClient(
        base_url="http://mock", transport=httpx.MockTransport(stuck_handler)
    ) as stuck_client:
        confirmed_stuck, elapsed_stuck = await stuck_client.wait_slot_released(
            2, timeout_sec=0.02, poll_interval_sec=0.005
        )
        assert confirmed_stuck is False
        assert elapsed_stuck >= 15.0


# ---------------------------------------------------------------------------
# 3. InferenceQueue: Server-Confirmed Slot Release & Quarantine (P10)
# ---------------------------------------------------------------------------


async def test_server_confirmed_slot_release_blocks_next_waiter_and_separates_metrics() -> None:
    """
    Mock `/slots` stays `is_processing=True` after client SSE close and flips to idle behind
    an asyncio.Event barrier. Next waiter on the same slot MUST stay blocked until server confirms
    idle, and client_close_ms vs server_release_ms must be recorded separately.
    """
    first_poll_seen = asyncio.Event()
    allow_server_idle = asyncio.Event()
    poll_count = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal poll_count
        assert request.url.path == "/slots"
        poll_count += 1
        if poll_count == 1:
            first_poll_seen.set()
            return httpx.Response(200, json=[{"id": 2, "is_processing": True, "state": 1}])
        # Block deterministically on poll 2 until the test lifts the server-idle barrier
        await allow_server_idle.wait()
        return httpx.Response(200, json=[{"id": 2, "is_processing": False, "state": 0}])

    async with LlamaServerClient(
        base_url="http://mock", transport=httpx.MockTransport(handler)
    ) as client:
        queue = InferenceQueue(
            client=client,
            parallel_slots=3,
            ctx_size=24576,
            per_slot_limit=16384,
            server_release_timeout_sec=2.0,
            poll_interval_sec=0.0,
        )

        res1 = await queue.acquire_slot(
            id_slot=2,
            priority=PRIORITY_CONSOLIDATION,
            prompt_tokens=4000,
            output_tokens=512,
        )

        # Start releasing Slot 2 after simulated client SSE close (1.75 ms)
        release_task = asyncio.create_task(
            queue.release_slot(res1, aborted=True, resident_tokens=0, client_close_ms=1.75)
        )
        # Concurrently enqueue next waiter targeting the same Slot 2
        waiter_task = asyncio.create_task(
            queue.acquire_slot(
                id_slot=2,
                priority=PRIORITY_WORKER,
                prompt_tokens=3000,
                output_tokens=512,
            )
        )

        # Wait for at least one /slots poll confirming server is still processing
        await first_poll_seen.wait()
        await _yield_loop(10)

        # CRITICAL P10 INVARIANT: waiter CANNOT acquire Slot 2 before server confirms idle!
        assert not release_task.done()
        assert not waiter_task.done()
        snap_mid = queue.snapshot_state()
        assert 2 in snap_mid["active_slots"]
        assert snap_mid["queue_depth"] == 1

        # Now flip server /slots to idle
        allow_server_idle.set()
        metrics = await asyncio.wait_for(release_task, timeout=1.0)
        res2 = await asyncio.wait_for(waiter_task, timeout=1.0)

        assert metrics.server_confirmed is True
        assert metrics.quarantined is False
        assert metrics.client_close_ms == pytest.approx(1.75)
        assert metrics.server_release_ms >= 0.0
        assert res2.id_slot == 2
        assert res2.reservation_id != res1.reservation_id

        snap_after = queue.snapshot_state()
        assert snap_after["last_release_metrics"][2] == metrics
        assert snap_after["quarantined_slots"] == []
        await queue.release_slot(res2, aborted=False, resident_tokens=0)


async def test_unconfirmed_server_release_timeout_quarantines_slot_and_recovers_on_probe() -> None:
    server_idle = False

    async def handler(_request: httpx.Request) -> httpx.Response:
        if server_idle:
            return httpx.Response(200, json=[{"id": 2, "is_processing": False, "state": 0}])
        return httpx.Response(200, json=[{"id": 2, "is_processing": True, "state": 1}])

    async with LlamaServerClient(
        base_url="http://mock", transport=httpx.MockTransport(handler)
    ) as client:
        queue = InferenceQueue(
            client=client,
            parallel_slots=3,
            ctx_size=24576,
            per_slot_limit=16384,
            server_release_timeout_sec=0.025,
            poll_interval_sec=0.005,
        )

        res1 = await queue.acquire_slot(
            id_slot=2,
            priority=PRIORITY_CONSOLIDATION,
            prompt_tokens=6000,
            output_tokens=1000,
            template_overhead=128,
        )

        # Queued waiter on Slot 2 must fail with SlotQuarantinedError when release times out
        release_task = asyncio.create_task(
            queue.release_slot(res1, aborted=True, resident_tokens=0, client_close_ms=0.9)
        )
        queued_waiter = asyncio.create_task(
            queue.acquire_slot(
                id_slot=2,
                priority=PRIORITY_WORKER,
                prompt_tokens=2000,
                output_tokens=512,
            )
        )

        metrics = await release_task
        assert metrics.server_confirmed is False
        assert metrics.quarantined is True
        assert metrics.client_close_ms == pytest.approx(0.9)
        assert metrics.server_release_ms >= 15.0

        with pytest.raises(SlotQuarantinedError):
            await queued_waiter

        # Subsequent acquisitions on quarantined Slot 2 must immediately raise SlotQuarantinedError
        with pytest.raises(SlotQuarantinedError):
            await queue.acquire_slot(
                id_slot=2,
                priority=PRIORITY_CONTROL,
                prompt_tokens=500,
                output_tokens=64,
            )

        # Conservative KV reservation stays held while quarantined
        snap = queue.snapshot_state()
        assert snap["quarantined_slots"] == [2]
        assert snap["quarantined_tokens"][2] == 7128
        assert snap["total_reserved_tokens"] == 7128

        # Fresh probe while still busy keeps quarantine intact
        assert await queue.probe_quarantined_slot(2, timeout_sec=0.0) is False
        assert 2 in queue.quarantined_slots

        # Once server reports idle, probe clears quarantine and frees conservative KV hold
        server_idle = True
        assert await queue.probe_quarantined_slot(2, timeout_sec=0.0) is True
        assert 2 not in queue.quarantined_slots
        assert queue.total_reserved_tokens() == 0

        res_recovered = await queue.acquire_slot(
            id_slot=2,
            priority=PRIORITY_WORKER,
            prompt_tokens=1000,
            output_tokens=256,
        )
        assert res_recovered.id_slot == 2
        await queue.release_slot(res_recovered)


# ---------------------------------------------------------------------------
# 4. Profile A KV Budget Admission, Preemption & Bounded Queue Depth
# ---------------------------------------------------------------------------


async def test_profile_a_kv_budget_rejection_preemption_and_server_confirmed_wait() -> None:
    cfg = load_config("config")
    base_server = cfg.models.profiles["profile_a_4090_moe"].server
    assert base_server is not None
    profile_a_server = base_server.model_copy(
        update={"scheduler_mode": "legacy_pinned", "kv_unified_per_slot": 16384}
    )

    slot2_poll_seen = asyncio.Event()
    allow_slot2_idle = asyncio.Event()

    async def server_checker(id_slot: int) -> bool:
        assert id_slot == 2
        slot2_poll_seen.set()
        await allow_slot2_idle.wait()
        return True

    queue = InferenceQueue.from_server_config(
        profile_a_server,
        max_queue_depth=4,
        server_release_timeout_sec=2.0,
        slot_release_checker=server_checker,
    )
    assert queue.ctx_size == 24576
    assert queue.per_slot_limit == 16384
    assert queue.parallel_slots == 3

    # 1. Single request over per_slot_limit (16,384) -> immediate ContextBudgetExceededError
    with pytest.raises(ContextBudgetExceededError):
        await queue.acquire_slot(
            id_slot=1,
            priority=PRIORITY_EXECUTIVE,
            prompt_tokens=15000,
            thinking_tokens=768,
            output_tokens=1536,
            template_overhead=128,
        )

    # 2. Over unified pool (24,576): preempt lower-priority Slot 2 consolidation and WAIT
    #    for server-confirmed release before admitting Slot 1 Executive!
    res_slot0 = await queue.acquire_slot(
        id_slot=0,
        priority=PRIORITY_PERCEPTION,
        prompt_tokens=1500,
        output_tokens=372,
        template_overhead=128,  # 2,000 total
    )
    res_slot2 = await queue.acquire_slot(
        id_slot=2,
        priority=PRIORITY_CONSOLIDATION,
        prompt_tokens=10872,
        output_tokens=1000,
        template_overhead=128,  # 12,000 total (endpoint = 14,000)
    )
    assert queue.total_reserved_tokens() == 14000

    # Executive needs 12,432 tokens -> 14,000 + 12,432 = 26,432 > 24,576!
    exec_task = asyncio.create_task(
        queue.acquire_slot(
            id_slot=1,
            priority=PRIORITY_EXECUTIVE,
            prompt_tokens=10000,
            thinking_tokens=768,
            output_tokens=1536,
            template_overhead=128,
            preempt_lower_priority=True,
        )
    )
    await _yield_loop()

    # Lower-priority Slot 2 was preempted; higher-priority Slot 0 was untouched!
    assert res_slot2.abort_event.is_set()
    assert not res_slot0.abort_event.is_set()
    assert not exec_task.done()

    # Slot 2 closes client SSE and begins server-confirmed release (blocked on barrier)
    slot2_release_task = asyncio.create_task(
        queue.release_slot(res_slot2, aborted=True, resident_tokens=0, client_close_ms=1.1)
    )
    await slot2_poll_seen.wait()
    await _yield_loop(5)

    # Executive STILL cannot acquire until Slot 2 server release is confirmed!
    assert not exec_task.done()

    # Confirm Slot 2 idle -> Executive admitted immediately!
    allow_slot2_idle.set()
    rel_metrics = await asyncio.wait_for(slot2_release_task, timeout=1.0)
    res_slot1 = await asyncio.wait_for(exec_task, timeout=1.0)

    assert rel_metrics.server_confirmed is True
    assert rel_metrics.quarantined is False
    assert res_slot1.id_slot == 1
    assert res_slot1.reserved_tokens == 12432
    assert queue.total_reserved_tokens() == 2000 + 12432

    await queue.release_slot(res_slot1)
    await queue.release_slot(res_slot0)


async def test_bounded_max_queue_depth_priority_order_and_queued_abort_zero_leaked_tasks() -> None:
    baseline = set(asyncio.all_tasks())
    queue = InferenceQueue(
        parallel_slots=3,
        ctx_size=24576,
        per_slot_limit=16384,
        max_queue_depth=3,
    )

    # Hold Slot 2 at high priority so incoming waiters queue cleanly without preempting it
    holder = await queue.acquire_slot(
        id_slot=2,
        priority=PRIORITY_CONTROL,
        prompt_tokens=1000,
        output_tokens=100,
    )

    order: list[str] = []

    async def _wait_and_record(
        label: str, priority: int, abort_ev: asyncio.Event | None = None
    ) -> None:
        res = await queue.acquire_slot(
            id_slot=2,
            priority=priority,
            prompt_tokens=1000,
            output_tokens=100,
            abort_event=abort_ev,
        )
        order.append(label)
        await queue.release_slot(res)

    t_low = asyncio.create_task(_wait_and_record("consolidation", PRIORITY_CONSOLIDATION))
    await _yield_loop()
    t_mid = asyncio.create_task(_wait_and_record("worker", PRIORITY_WORKER))
    await _yield_loop()
    abort_hi = asyncio.Event()
    t_aborted = asyncio.create_task(
        _wait_and_record("exec_aborted", PRIORITY_EXECUTIVE, abort_ev=abort_hi)
    )
    await _yield_loop()

    assert queue.queue_depth == 3

    # 4th queued waiter must immediately raise QueueFullError
    with pytest.raises(QueueFullError):
        await queue.acquire_slot(
            id_slot=2,
            priority=PRIORITY_PERCEPTION,
            prompt_tokens=1000,
            output_tokens=100,
        )

    # Abort queued executive waiter -> immediately raises ReservationAbortedError & frees queue spot
    abort_hi.set()
    with pytest.raises(ReservationAbortedError):
        await asyncio.wait_for(t_aborted, timeout=1.0)
    assert queue.queue_depth == 2

    # Now a new Executive waiter can enqueue into the freed spot
    t_exec = asyncio.create_task(_wait_and_record("executive", PRIORITY_EXECUTIVE))
    await _yield_loop()
    assert queue.queue_depth == 3

    # Release holder -> waiters execute in strict priority order: executive -> worker -> consolidation
    await queue.release_slot(holder)
    await asyncio.wait_for(asyncio.gather(t_exec, t_mid, t_low), timeout=1.0)
    assert order == ["executive", "worker", "consolidation"]

    await _yield_loop()
    gc.collect()
    assert _extra_pending_tasks(baseline) == []


async def test_ctx_size_smaller_than_per_slot_limit_rejects_oversized_request() -> None:
    queue = InferenceQueue(parallel_slots=2, ctx_size=4096, per_slot_limit=8192)
    with pytest.raises(ContextBudgetExceededError):
        await queue.acquire_slot(
            id_slot=0,
            priority=PRIORITY_PERCEPTION,
            prompt_tokens=4000,
            output_tokens=200,
            template_overhead=128,
        )


# ---------------------------------------------------------------------------
# 5. Prefix-Aware KV Accounting & Idle Cache Reclamation
# ---------------------------------------------------------------------------


async def test_prefix_aware_accounting_no_double_count_and_resident_cache_not_free() -> None:
    assert (
        compute_slot_tokens(
            prompt_tokens=1800,
            shared_prefix_tokens=1500,
            output_tokens=320,
            thinking_tokens=0,
            template_overhead=128,
        )
        == 2248
    )

    queue = InferenceQueue(parallel_slots=3, ctx_size=24576, per_slot_limit=16384)

    # Step 1: Slot 0 runs Stage 1 and leaves 1,500 resident prefix tokens in cache
    res_s1 = await queue.acquire_slot(
        id_slot=0,
        priority=PRIORITY_PERCEPTION,
        prompt_tokens=1500,
        output_tokens=1,
        template_overhead=128,
        prefix_key="stage1:room_main",
    )
    await queue.release_slot(res_s1, aborted=False, resident_tokens=1500)

    snap = queue.snapshot_state()
    assert snap["resident_cache_tokens"][0] == 1500
    assert snap["resident_prefix_keys"][0] == "stage1:room_main"
    assert snap["total_reserved_tokens"] == 1500  # Resident cache is NOT treated as free!

    # Step 2: Slot 1 takes 14,000 active tokens (endpoint usage = 15,500)
    res_exec = await queue.acquire_slot(
        id_slot=1,
        priority=PRIORITY_EXECUTIVE,
        prompt_tokens=12000,
        thinking_tokens=768,
        output_tokens=1104,
        template_overhead=128,  # 14,000 exact
    )
    assert queue.total_reserved_tokens() == 15500

    # Step 3: Slot 2 requests 10,000 tokens with preempt_lower_priority=False:
    # 1,500 (Slot 0 resident) + 14,000 (Slot 1 active) + 10,000 = 25,500 > 24,576 -> MUST NOT admit!
    with pytest.raises(TimeoutError):
        await queue.acquire_slot(
            id_slot=2,
            priority=PRIORITY_CONSOLIDATION,
            prompt_tokens=9000,
            output_tokens=872,
            template_overhead=128,
            preempt_lower_priority=False,
            timeout_sec=0.015,
        )

    # Step 4: Stage 2 re-acquires Slot 0 reusing the 1,500-token prefix inside an 8,000-token prompt:
    # slot_total = 8,000 + 320 + 128 = 8,448 (neither 8,448+1,500 double-counted nor 8,448-1,500 free!)
    # Endpoint total = 14,000 (Slot 1) + 8,448 (Slot 0) = 22,448 <= 24,576 -> ADMITTED!
    res_s2 = await queue.acquire_slot(
        id_slot=0,
        priority=PRIORITY_PERCEPTION,
        prompt_tokens=8000,
        shared_prefix_tokens=1500,
        output_tokens=320,
        template_overhead=128,
        prefix_key="stage1:room_main",
        preempt_lower_priority=False,
    )
    assert res_s2.reserved_tokens == 8448
    assert queue.total_reserved_tokens() == 14000 + 8448

    await queue.release_slot(res_s2, resident_tokens=0)
    await queue.release_slot(res_exec, resident_tokens=0)

    # Step 5: Idle resident cache reclamation on lower-priority slot when preempt_lower_priority=True
    res_c = await queue.acquire_slot(
        id_slot=2,
        priority=PRIORITY_CONSOLIDATION,
        prompt_tokens=9000,
        output_tokens=872,
        template_overhead=128,
        prefix_key="consolidation_batch",
    )
    await queue.release_slot(res_c, resident_tokens=10000)

    res_e2 = await queue.acquire_slot(
        id_slot=1,
        priority=PRIORITY_EXECUTIVE,
        prompt_tokens=5000,
        output_tokens=872,
        template_overhead=128,  # 6,000
    )
    assert queue.total_reserved_tokens() == 16000

    # Perception needs 10,000 on Slot 0 -> 10,000 + 6,000 + 10,000 = 26,000 > 24,576.
    # Reclaims idle Consolidation cache on Slot 2 (10,000 -> 0) WITHOUT preempting active Executive!
    res_p = await queue.acquire_slot(
        id_slot=0,
        priority=PRIORITY_PERCEPTION,
        prompt_tokens=9000,
        output_tokens=872,
        template_overhead=128,  # 10,000
        preempt_lower_priority=True,
    )
    assert not res_e2.abort_event.is_set()
    assert queue.resident_cache_tokens[2] == 0
    assert queue.resident_prefix_keys[2] is None
    assert queue.total_reserved_tokens() == 16000

    await queue.release_slot(res_p)
    await queue.release_slot(res_e2)


# ---------------------------------------------------------------------------
# 6. Stage 1 -> Stage 2 Sequence Pinning via slot_session()
# ---------------------------------------------------------------------------


async def test_slot_session_pins_stage1_to_stage2_without_interleaving() -> None:
    queue = InferenceQueue(parallel_slots=3, ctx_size=24576, per_slot_limit=16384)
    timeline: list[str] = []
    stream_a_after_stage1 = asyncio.Event()
    allow_stream_a_stage2 = asyncio.Event()

    async def stream_a() -> None:
        async with queue.slot_session(
            id_slot=0,
            priority=PRIORITY_PERCEPTION,
            prompt_tokens=1800,
            output_tokens=320,
            prefix_key="stream_a:stage1_2",
            resident_tokens_on_release=1500,
        ) as res:
            timeline.append(f"A:stage1:slot{res.id_slot}")
            stream_a_after_stage1.set()
            await allow_stream_a_stage2.wait()
            timeline.append(f"A:stage2:slot{res.id_slot}")

    async def stream_b() -> None:
        async with queue.slot_session(
            id_slot=0,
            priority=PRIORITY_PERCEPTION,
            prompt_tokens=1600,
            output_tokens=320,
            prefix_key="stream_b:stage1_2",
        ) as res:
            timeline.append(f"B:stage1:slot{res.id_slot}")

    task_a = asyncio.create_task(stream_a())
    await stream_a_after_stage1.wait()

    # Stream B arrives while Stream A is between Stage 1 and Stage 2 on Slot 0
    task_b = asyncio.create_task(stream_b())
    await _yield_loop(5)

    assert timeline == ["A:stage1:slot0"]
    assert queue.queue_depth == 1

    allow_stream_a_stage2.set()
    await asyncio.wait_for(asyncio.gather(task_a, task_b), timeout=1.0)

    assert timeline == ["A:stage1:slot0", "A:stage2:slot0", "B:stage1:slot0"]
    assert queue.queue_depth == 0


async def test_slot_session_exception_triggers_server_confirmed_abort_release() -> None:
    release_checked = asyncio.Event()
    allow_idle = asyncio.Event()

    async def checker(id_slot: int) -> bool:
        assert id_slot == 1
        release_checked.set()
        await allow_idle.wait()
        return True

    queue = InferenceQueue(
        parallel_slots=3,
        ctx_size=24576,
        per_slot_limit=16384,
        slot_release_checker=checker,
    )

    async def failing_exec() -> None:
        async with queue.slot_session(
            id_slot=1,
            priority=PRIORITY_EXECUTIVE,
            prompt_tokens=4000,
            output_tokens=512,
        ) as res:
            queue.set_release_hint(res, client_close_ms=2.2)
            raise RuntimeError("simulated stream failure")

    t_fail = asyncio.create_task(failing_exec())
    await release_checked.wait()
    await _yield_loop()
    assert 1 in queue.active_reservations

    allow_idle.set()
    with pytest.raises(RuntimeError, match="simulated stream failure"):
        await t_fail

    assert 1 not in queue.active_reservations
    metrics = queue.last_release_metrics[1]
    assert metrics.server_confirmed is True
    assert metrics.quarantined is False
    assert metrics.client_close_ms == pytest.approx(2.2)


async def test_clear_quarantine_unblocks_kv_constrained_waiter_on_another_slot() -> None:
    async def never_idle(_id_slot: int) -> bool:
        return False

    queue = InferenceQueue(
        parallel_slots=3,
        ctx_size=24576,
        per_slot_limit=16384,
        slot_release_checker=never_idle,
    )

    res2 = await queue.acquire_slot(
        id_slot=2,
        priority=PRIORITY_CONSOLIDATION,
        prompt_tokens=11000,
        output_tokens=872,
        template_overhead=128,  # 12,000
    )
    metrics = await queue.release_slot(res2, aborted=True)
    assert metrics.quarantined is True
    assert queue.total_reserved_tokens() == 12000

    # Slot 1 wants 14,000 -> blocked because quarantined Slot 2 conservatively holds 12,000!
    waiter_slot1 = asyncio.create_task(
        queue.acquire_slot(
            id_slot=1,
            priority=PRIORITY_EXECUTIVE,
            prompt_tokens=12000,
            output_tokens=1872,
            template_overhead=128,  # 14,000
        )
    )
    await _yield_loop(5)
    assert not waiter_slot1.done()

    # Manually clearing quarantine frees Slot 2's conservative KV hold and immediately unblocks Slot 1!
    assert queue.clear_quarantine(2) is True
    res1 = await asyncio.wait_for(waiter_slot1, timeout=1.0)
    assert res1.id_slot == 1
    assert queue.total_reserved_tokens() == 14000
    await queue.release_slot(res1)
    assert queue.clear_quarantine(2) is False


async def test_same_slot_preemption_cancel_during_confirm_and_release_idempotency() -> None:
    baseline = set(asyncio.all_tasks())
    check_entered = asyncio.Event()
    allow_confirm = asyncio.Event()

    async def checker(id_slot: int) -> bool:
        assert id_slot == 2
        check_entered.set()
        await allow_confirm.wait()
        return True

    queue = InferenceQueue(
        parallel_slots=3,
        ctx_size=24576,
        per_slot_limit=16384,
        slot_release_checker=checker,
    )

    # 1. Same-slot preemption: Worker (30) preempts Consolidation (40) on Slot 2
    res_cons = await queue.acquire_slot(
        id_slot=2,
        priority=PRIORITY_CONSOLIDATION,
        prompt_tokens=4000,
        output_tokens=512,
    )
    worker_task = asyncio.create_task(
        queue.acquire_slot(
            id_slot=2,
            priority=PRIORITY_WORKER,
            prompt_tokens=4000,
            output_tokens=512,
            preempt_lower_priority=True,
        )
    )
    await _yield_loop()
    assert res_cons.abort_event.is_set()
    assert not worker_task.done()

    rel_task = asyncio.create_task(queue.release_slot(res_cons, aborted=True, client_close_ms=0.5))
    await check_entered.wait()
    await _yield_loop()
    assert not worker_task.done()

    allow_confirm.set()
    m1 = await asyncio.wait_for(rel_task, timeout=1.0)
    res_worker = await asyncio.wait_for(worker_task, timeout=1.0)
    assert m1.server_confirmed is True and m1.quarantined is False
    assert res_worker.priority == PRIORITY_WORKER

    # Double-release of old reservation MUST be a safe idempotent no-op and not release res_worker!
    m1_again = await queue.release_slot(res_cons, aborted=True)
    assert m1_again == m1
    assert queue.active_reservations[2].reservation_id == res_worker.reservation_id

    # 2. CancelledError while awaiting server-confirmed release -> conservative quarantine!
    check_entered.clear()
    allow_confirm.clear()
    rel_cancel_task = asyncio.create_task(queue.release_slot(res_worker, aborted=True))
    await check_entered.wait()
    rel_cancel_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await rel_cancel_task

    assert 2 in queue.quarantined_slots
    assert queue.last_release_metrics[2].quarantined is True
    assert queue.last_release_metrics[2].server_confirmed is False

    # 3. Outer CancelledError while queued in acquire_slot leaves zero leaked tasks
    queue.clear_quarantine(2)
    holder = await queue.acquire_slot(
        id_slot=0, priority=PRIORITY_CONTROL, prompt_tokens=500, output_tokens=100
    )
    queued = asyncio.create_task(
        queue.acquire_slot(
            id_slot=0,
            priority=PRIORITY_PERCEPTION,
            prompt_tokens=500,
            output_tokens=100,
            abort_event=asyncio.Event(),
        )
    )
    await _yield_loop()
    assert queue.queue_depth == 1
    queued.cancel()
    with pytest.raises(asyncio.CancelledError):
        await queued
    assert queue.queue_depth == 0

    await queue.release_slot(holder)
    await _yield_loop()
    gc.collect()
    assert _extra_pending_tasks(baseline) == []


async def test_equal_priority_fifo_and_non_starvation_of_higher_priority_waiter() -> None:
    queue = InferenceQueue(parallel_slots=3, ctx_size=24576, per_slot_limit=16384)

    # Hold Slot 2 with Consolidation (12,000) so Executive (15,000 on Slot 1) must wait
    res_cons = await queue.acquire_slot(
        id_slot=2,
        priority=PRIORITY_CONSOLIDATION,
        prompt_tokens=11000,
        output_tokens=872,
        template_overhead=128,  # 12,000
    )
    exec_task = asyncio.create_task(
        queue.acquire_slot(
            id_slot=1,
            priority=PRIORITY_EXECUTIVE,
            prompt_tokens=14000,
            output_tokens=872,
            template_overhead=128,  # 15,000
            preempt_lower_priority=True,
        )
    )
    await _yield_loop()
    assert res_cons.abort_event.is_set()
    assert not exec_task.done()

    # Low-priority Consolidation asking for 10,000 on idle Slot 0 (12k+10k <= 24576) MUST NOT
    # jump ahead and starve the waiting higher-priority Executive (10k+15k > 24576)!
    sneaky_cons = asyncio.create_task(
        queue.acquire_slot(
            id_slot=0,
            priority=PRIORITY_CONSOLIDATION,
            prompt_tokens=9000,
            output_tokens=872,
            template_overhead=128,  # 10,000
            preempt_lower_priority=False,
        )
    )
    await _yield_loop(5)
    assert not sneaky_cons.done()

    # Release initial Slot 2 -> Executive gets admitted FIRST, sneaky Consolidation stays queued!
    await queue.release_slot(res_cons, aborted=True)
    res_exec = await asyncio.wait_for(exec_task, timeout=1.0)
    assert res_exec.id_slot == 1
    assert not sneaky_cons.done()

    # Once Executive releases, Consolidation finally runs
    await queue.release_slot(res_exec)
    res_sneaky = await asyncio.wait_for(sneaky_cons, timeout=1.0)
    await queue.release_slot(res_sneaky)

    # Equal-priority FIFO on Slot 0
    order: list[str] = []
    h0 = await queue.acquire_slot(
        id_slot=0, priority=PRIORITY_PERCEPTION, prompt_tokens=500, output_tokens=50
    )

    async def _fifo(name: str) -> None:
        r = await queue.acquire_slot(
            id_slot=0, priority=PRIORITY_PERCEPTION, prompt_tokens=500, output_tokens=50
        )
        order.append(name)
        await queue.release_slot(r)

    f1 = asyncio.create_task(_fifo("first"))
    await _yield_loop()
    f2 = asyncio.create_task(_fifo("second"))
    await _yield_loop()
    f3 = asyncio.create_task(_fifo("third"))
    await _yield_loop()

    await queue.release_slot(h0)
    await asyncio.wait_for(asyncio.gather(f1, f2, f3), timeout=1.0)
    assert order == ["first", "second", "third"]

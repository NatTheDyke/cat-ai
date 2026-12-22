"""Regression tests for fresh-eyes audit findings AUD-01..AUD-06 and Low notes on 07dda2b."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from cat_ai.config import load_config
from cat_ai.runtime.engine import CognitiveEngine
from cat_ai.runtime.inference_queue import (
    PRIORITY_CONSOLIDATION,
    PRIORITY_EXECUTIVE,
    InferenceQueue,
)
from cat_ai.runtime.llama_client import LlamaServerClient
from cat_ai.runtime.resource_allocator import (
    AllocationRequest,
    InterruptionCause,
    LeaseAbortedError,
    PriorityResourceAllocator,
    ScalarDemand,
    ScalarPoolSpec,
    SchedulingClass,
    UnitDemand,
    UnitPoolSpec,
)
from cat_ai.schemas.common import Modality, utc_now
from cat_ai.schemas.perception import AttentionSignals, Percept, SourceHint

pytestmark = pytest.mark.asyncio


class _RecordingHooks:
    """Configurable async lifecycle hooks recording every confirm & evict call."""

    def __init__(
        self,
        *,
        confirm_gate: asyncio.Event | None = None,
        confirm_started: asyncio.Event | None = None,
        evict_gate: asyncio.Event | None = None,
        evict_started: asyncio.Event | None = None,
    ) -> None:
        self.confirm_calls: list[tuple[Any, int]] = []
        self.evict_calls: list[tuple[Any, int]] = []
        self.confirm_gate = confirm_gate
        self.confirm_started = confirm_started
        self.evict_gate = evict_gate
        self.evict_started = evict_started

    async def confirm_unit_released(
        self,
        unit_id: Any,
        *,
        timeout_sec: float,
        backend_epoch: int,
    ) -> tuple[bool, float]:
        self.confirm_calls.append((unit_id, backend_epoch))
        if self.confirm_started is not None:
            self.confirm_started.set()
        if self.confirm_gate is not None:
            await self.confirm_gate.wait()
        return True, 1.0

    async def evict_cached_unit(
        self,
        unit_id: Any,
        *,
        timeout_sec: float,
        backend_epoch: int,
    ) -> tuple[bool, float]:
        self.evict_calls.append((unit_id, backend_epoch))
        if self.evict_started is not None:
            self.evict_started.set()
        if self.evict_gate is not None:
            await self.evict_gate.wait()
        return True, 1.0

    async def probe_quarantined_unit(
        self,
        unit_id: Any,
        *,
        timeout_sec: float,
        backend_epoch: int,
        ambiguous_remote_op: bool,
    ) -> tuple[bool, bool]:
        return True, True


def _make_single_slot_allocator(
    hooks: _RecordingHooks,
    *,
    units: tuple[int, ...] = (0,),
    capacity: int = 10000,
    proven_inplace_peak_bound: bool = True,
) -> PriorityResourceAllocator:
    alloc = PriorityResourceAllocator()
    alloc.register_scalar_pool(ScalarPoolSpec(resource_id="kv", capacity=capacity))
    alloc.register_unit_pool(
        UnitPoolSpec(
            resource_id="slot",
            unit_ids=units,
            coupled_scalar_pool="kv",
            hooks=hooks,
            backend_id="llama",
            proven_inplace_peak_bound=proven_inplace_peak_bound,
        )
    )
    return alloc


# ---------------------------------------------------------------------------
# AUD-01: Privacy KV eviction bypass on unstarted rollback, wake, and release
# ---------------------------------------------------------------------------


async def test_aud01_path_a_unstarted_rollback_evicts_invalidated_cached_snapshot() -> None:
    hooks = _RecordingHooks()
    alloc = _make_single_slot_allocator(hooks, units=(0,), capacity=10000)

    # Seed slot 0 with cached secret KV
    l1 = await alloc.acquire(
        AllocationRequest(
            scheduling_class=SchedulingClass.PERCEPTION,
            base_priority=10,
            unit_demands=(UnitDemand(resource_id="slot", preferred_unit=0),),
            scalar_demands=(ScalarDemand(resource_id="kv", min_units=1000, desired_units=2000),),
            scope_tags=frozenset({"stream:r1", "src:secret1"}),
            requester="seed",
        )
    )
    l1.mark_active()
    l1.set_release_disposition(aborted=False, cached_scalars={"kv": 1500}, wipe_units=False)
    await alloc.release(l1)
    assert alloc.snapshot_state()["unit_pools"]["slot"]["units"]["0"]["state"] == "cached"

    # Occupy KV with an uncoupled lease so a waiter queues, then grant it synchronously onto slot 0
    blocker = await alloc.acquire(
        AllocationRequest(
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            scalar_demands=(ScalarDemand(resource_id="kv", min_units=8500, desired_units=8500),),
            requester="blocker",
        )
    )
    blocker.mark_active()

    invalidated = False
    waiter_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                scheduling_class=SchedulingClass.PERCEPTION,
                base_priority=10,
                unit_demands=(UnitDemand(resource_id="slot", preferred_unit=0),),
                scalar_demands=(
                    ScalarDemand(resource_id="kv", min_units=2000, desired_units=2000),
                ),
                scope_tags=frozenset({"stream:r1", "src:secret1"}),
                validate_context=lambda: (
                    InterruptionCause.PRIVACY_INVALIDATION if invalidated else None
                ),
                requester="queued_r2",
            )
        )
    )
    await asyncio.sleep(0)

    # Release blocker -> synchronously dispatches slot 0 ("cached" -> "reserved") to waiter_task
    await alloc.release(blocker)
    # Before waiter_task wakes, privacy purge invalidates src:secret1!
    invalidated = True
    alloc.invalidate_scopes(scope_tags=frozenset({"src:secret1"}), evict_cached=True)

    with pytest.raises(LeaseAbortedError) as exc_info:
        await waiter_task
    assert exc_info.value.cause == InterruptionCause.PRIVACY_INVALIDATION

    # Allow spawned eviction task to complete
    await asyncio.sleep(0.02)
    assert (0, 1) in hooks.evict_calls
    slot_snap = alloc.snapshot_state()["unit_pools"]["slot"]["units"]["0"]
    assert slot_snap["state"] == "available"
    assert slot_snap["scalar_charge"] == 0


async def test_aud01_path_b_acquire_checkpoint2_rejects_invalidated_lease_without_validator() -> (
    None
):
    hooks = _RecordingHooks()
    alloc = _make_single_slot_allocator(hooks, units=(0,), capacity=10000)

    blocker = await alloc.acquire(
        AllocationRequest(
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand(resource_id="slot", preferred_unit=0),),
            scalar_demands=(ScalarDemand(resource_id="kv", min_units=1000, desired_units=1000),),
            requester="blocker",
        )
    )
    blocker.mark_active()

    # Waiter has NO validate_context callback, only scope_tags!
    waiter_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                scheduling_class=SchedulingClass.PERCEPTION,
                base_priority=10,
                unit_demands=(UnitDemand(resource_id="slot", preferred_unit=0),),
                scalar_demands=(
                    ScalarDemand(resource_id="kv", min_units=1000, desired_units=1000),
                ),
                scope_tags=frozenset({"src:secret2"}),
                requester="waiter_no_validator",
            )
        )
    )
    await asyncio.sleep(0)

    # Release blocker -> synchronously grants lease to waiter_task
    blocker.set_release_disposition(aborted=False, cached_scalars={"kv": 800}, wipe_units=False)
    await alloc.release(blocker)
    # Invalidate waiter's scope BEFORE waiter_task resumes from await asyncio.wait
    alloc.invalidate_scopes(scope_tags=frozenset({"src:secret2"}), evict_cached=True)

    with pytest.raises(LeaseAbortedError) as exc_info:
        await waiter_task
    assert exc_info.value.cause == InterruptionCause.PRIVACY_INVALIDATION
    await asyncio.sleep(0.02)
    assert (0, 1) in hooks.evict_calls
    assert alloc.snapshot_state()["unit_pools"]["slot"]["units"]["0"]["state"] == "available"


async def test_aud01_path_c_unstarted_release_on_cached_slot_must_erase_backend_kv() -> None:
    hooks = _RecordingHooks()
    alloc = _make_single_slot_allocator(hooks, units=(0,), capacity=10000)

    # Seed slot 0 with cached KV
    l1 = await alloc.acquire(
        AllocationRequest(
            scheduling_class=SchedulingClass.PERCEPTION,
            base_priority=10,
            unit_demands=(UnitDemand(resource_id="slot", preferred_unit=0),),
            scalar_demands=(ScalarDemand(resource_id="kv", min_units=1000, desired_units=2000),),
            scope_tags=frozenset({"src:secret3"}),
            requester="seed",
        )
    )
    l1.mark_active()
    l1.set_release_disposition(aborted=False, cached_scalars={"kv": 1500}, wipe_units=False)
    await alloc.release(l1)

    # Acquire slot 0 (reserved, NOT marked active), invalidate before release, exit non-aborted
    l2 = await alloc.acquire(
        AllocationRequest(
            scheduling_class=SchedulingClass.PERCEPTION,
            base_priority=10,
            unit_demands=(UnitDemand(resource_id="slot", preferred_unit=0),),
            scalar_demands=(ScalarDemand(resource_id="kv", min_units=1000, desired_units=2000),),
            scope_tags=frozenset({"src:secret3"}),
            requester="unstarted_r2",
        )
    )
    alloc.invalidate_scopes(scope_tags=frozenset({"src:secret3"}), evict_cached=True)
    l2.set_release_disposition(aborted=False, cached_scalars={}, wipe_units=False)
    await alloc.release(l2)

    assert (0, 1) in hooks.evict_calls
    slot_snap = alloc.snapshot_state()["unit_pools"]["slot"]["units"]["0"]
    assert slot_snap["state"] == "available"
    assert slot_snap["scalar_charge"] == 0


# ---------------------------------------------------------------------------
# AUD-02: ExecutiveDeliberation must report full resident KV occupancy
# ---------------------------------------------------------------------------


async def test_aud02_executive_deliberation_reports_full_resident_occupancy(
    tmp_path: Path,
) -> None:
    cfg = load_config("config", profile_override="profile_a_4090_moe")

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/slots":
            return httpx.Response(200, json=[{"id": i, "is_processing": False} for i in range(3)])
        if request.url.path.startswith("/slots/"):
            return httpx.Response(200, json={"id_slot": 1, "n_erased": 1})
        if request.url.path == "/v1/chat/completions":
            body = json.loads(request.content.decode("utf-8"))
            max_toks = body.get("max_tokens", 128)
            if max_toks == 1:
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "message": {"role": "assistant", "content": "E"},
                                "finish_reason": "length",
                                "logprobs": {
                                    "content": [
                                        {
                                            "token": "E",
                                            "logprob": -0.01,
                                            "top_logprobs": [
                                                {"token": "E", "logprob": -0.01},
                                                {"token": "S", "logprob": -6.0},
                                            ],
                                        }
                                    ]
                                },
                            }
                        ],
                        "timings": {"prompt_n": 350, "cache_n": 0, "predicted_n": 1},
                    },
                )
            schema_name = (body.get("response_format") or {}).get("json_schema", {}).get("name")
            if schema_name == "full_parse":
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": json.dumps(
                                        {
                                            "target_kind": "self",
                                            "intent": "question",
                                            "fact_worthiness": "none",
                                            "complexity_hint": "trivial",
                                            "topic_summary": "General question",
                                            "memory_queries": [],
                                            "mentioned_entities": [],
                                            "matched_watch_indices": [],
                                        }
                                    ),
                                },
                                "finish_reason": "stop",
                            }
                        ],
                        "timings": {"prompt_n": 600, "cache_n": 0, "predicted_n": 40},
                    },
                )
            # Executive response with large real KV occupancy (12,325 tokens)
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": json.dumps(
                                    {"stance": "respond", "streamable_reply": "Here you go!"}
                                ),
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "timings": {"prompt_n": 12000, "cache_n": 300, "predicted_n": 25},
                },
            )
        return httpx.Response(200, json={})

    client = LlamaServerClient(
        base_url="http://mock-aud02.local",
        transport=httpx.MockTransport(_handler),
    )
    async with CognitiveEngine(
        db_path=tmp_path / "aud02.db",
        config=cfg,
        llama_client=client,
        enable_background_consolidation=False,
    ) as engine:
        engine.configure_stream(
            "room:living",
            audience_mode="complete_member_list",
            known_audience_ids=("alice",),
        )
        # Ensure Executive reservation is large enough to cover 12,325 real tokens (no over-grant fault)
        big_text = "@cat " + ("word " * 7000)
        percept = Percept(
            timestamp=utc_now(),
            stream_id="room:living",
            modality=Modality.TEXT,
            source=SourceHint(channel="cli_sim", external_id="alice", display_name="Alice"),
            content=big_text,
            signals=AttentionSignals(direct_mention=True),
        )
        out = await engine.handle_percept(percept)
        assert out is not None and out.text == "Here you go!"

        # Executive's cached slot MUST reflect the full 12,325 tokens, NOT ~373 static prefix tokens!
        cached_map = engine.inference_queue.resident_cache_tokens
        assert max(cached_map.values(), default=0) >= 12325
        kv_snap = engine.inference_queue.allocator.snapshot_state()["scalar_pools"][
            engine.inference_queue.kv_pool_id
        ]
        assert kv_snap["total_charged"] >= 12325
        assert kv_snap["capacity"] - kv_snap["total_charged"] <= (
            cfg.models.current_profile.server.ctx_size - 12325  # type: ignore[union-attr]
        )


# ---------------------------------------------------------------------------
# AUD-03: PerceptionTurn elastic post-grant trim & Slot 0 occupancy reporting
# ---------------------------------------------------------------------------


async def test_aud03_perception_honors_elastic_grant_and_reports_occupancy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = load_config("config", profile_override="profile_a_4090_moe")
    seen_stage2_chars: list[int] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/slots":
            return httpx.Response(200, json=[{"id": i, "is_processing": False} for i in range(3)])
        if request.url.path.startswith("/slots/"):
            return httpx.Response(200, json={"id_slot": 0, "n_erased": 1})
        if request.url.path == "/v1/chat/completions":
            body = json.loads(request.content.decode("utf-8"))
            schema_name = (body.get("response_format") or {}).get("json_schema", {}).get("name")
            if schema_name == "full_parse":
                msgs = body.get("messages", [])
                total_chars = sum(len(m.get("content", "")) for m in msgs)
                seen_stage2_chars.append(total_chars)
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": json.dumps(
                                        {
                                            "target_kind": "self",
                                            "intent": "question",
                                            "fact_worthiness": "none",
                                            "complexity_hint": "trivial",
                                            "topic_summary": "Long question",
                                            "memory_queries": [],
                                            "mentioned_entities": [],
                                            "matched_watch_indices": [],
                                        }
                                    ),
                                },
                                "finish_reason": "stop",
                            }
                        ],
                        "timings": {"prompt_n": 1800, "cache_n": 0, "predicted_n": 50},
                    },
                )
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": json.dumps(
                                    {"stance": "respond", "streamable_reply": "Ack."}
                                ),
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "timings": {"prompt_n": 500, "cache_n": 0, "predicted_n": 10},
                },
            )
        return httpx.Response(200, json={})

    client = LlamaServerClient(
        base_url="http://mock-aud03.local",
        transport=httpx.MockTransport(_handler),
    )
    async with CognitiveEngine(
        db_path=tmp_path / "aud03.db",
        config=cfg,
        llama_client=client,
        enable_background_consolidation=False,
    ) as engine:
        engine.configure_stream(
            "room:living",
            audience_mode="complete_member_list",
            known_audience_ids=("alice",),
        )

        # Stub ExecutiveTurn.run so this test isolates PerceptionTurn while holder pins 21k KV
        async def _noop_exec(*_args: Any, **_kwargs: Any) -> None:
            return None

        monkeypatch.setattr(engine._executive_turn, "first_pass", _noop_exec)
        # Hold 21,000 tokens on Executive slot (from a simulated separate task) so Perception gets
        # an elastic grant much smaller than the 18,000-char user input!
        holder = await engine.inference_queue.acquire_slot(
            id_slot=1,
            priority=PRIORITY_EXECUTIVE,
            prompt_tokens=20000,
            output_tokens=1000,
            template_overhead=0,
            requester="kv_holder",
            track_task_ownership=False,
        )
        engine.inference_queue.mark_reservation_active(holder)
        try:
            huge_msg = "@cat " + ("alpha " * 3000)  # ~18,005 chars (~6,430 est tokens)
            percept = Percept(
                timestamp=utc_now(),
                stream_id="room:living",
                modality=Modality.TEXT,
                source=SourceHint(channel="cli_sim", external_id="alice", display_name="Alice"),
                content=huge_msg,
                signals=AttentionSignals(direct_mention=True),
            )
            # Run full engine turn; Stage 2 runs on Slot 0 while holder holds 21,000 KV tokens,
            # then Executive either runs or degrades cleanly — either way Stage 2 must be trimmed!
            await engine.handle_percept(percept)
            assert seen_stage2_chars, "Expected Stage 2 parse request"
            # Granted prompt budget was ~3,128 tokens (~8,758 chars); dispatched prompt must be trimmed!
            assert seen_stage2_chars[0] < 9500, (
                f"Stage 2 prompt was not trimmed to elastic grant: {seen_stage2_chars[0]} chars"
            )
            # Slot 0 resident KV must reflect reported Stage 2 occupancy (1,850 tokens)
            assert engine.inference_queue.resident_cache_tokens.get(0, 0) == 1850
        finally:
            await engine.inference_queue.release_slot(holder, aborted=False, resident_tokens=0)


async def test_aud03_perception_over_grant_fault_trips_fail_closed(tmp_path: Path) -> None:
    cfg = load_config("config", profile_override="profile_a_4090_moe")

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/slots":
            return httpx.Response(200, json=[{"id": i, "is_processing": False} for i in range(3)])
        if request.url.path.startswith("/slots/"):
            return httpx.Response(200, json={"id_slot": 0, "n_erased": 1})
        if request.url.path == "/v1/chat/completions":
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": json.dumps(
                                    {
                                        "target_kind": "self",
                                        "intent": "question",
                                        "fact_worthiness": "none",
                                        "complexity_hint": "trivial",
                                        "topic_summary": "Over grant",
                                        "memory_queries": [],
                                        "mentioned_entities": [],
                                        "matched_watch_indices": [],
                                    }
                                ),
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    # Backend reports occupancy far above Slot 0's reserved grant
                    "timings": {"prompt_n": 15000, "cache_n": 0, "predicted_n": 50},
                },
            )
        return httpx.Response(200, json={})

    client = LlamaServerClient(
        base_url="http://mock-aud03-over.local",
        transport=httpx.MockTransport(_handler),
    )
    async with CognitiveEngine(
        db_path=tmp_path / "aud03_over.db",
        config=cfg,
        llama_client=client,
        enable_background_consolidation=False,
    ) as engine:
        engine.configure_stream(
            "room:living",
            audience_mode="complete_member_list",
            known_audience_ids=("alice",),
        )
        percept = Percept(
            timestamp=utc_now(),
            stream_id="room:living",
            modality=Modality.TEXT,
            source=SourceHint(channel="cli_sim", external_id="alice", display_name="Alice"),
            content="@cat quick question",
            signals=AttentionSignals(direct_mention=True),
        )
        await engine.handle_percept(percept)
        assert engine.inference_queue.allocator.is_pool_halted(engine.inference_queue.kv_pool_id)
        halted_reason = engine.inference_queue.allocator.snapshot_state()["halted_pools"][
            engine.inference_queue.kv_pool_id
        ]
        assert "exceeded granted lease" in halted_reason


# ---------------------------------------------------------------------------
# AUD-04: Cross-epoch erase race, late-race CancelledError, and validator crash
# ---------------------------------------------------------------------------


async def test_aud04a_cross_epoch_release_never_erases_new_epoch_slot() -> None:
    confirm_gate = asyncio.Event()
    confirm_started = asyncio.Event()
    hooks = _RecordingHooks(confirm_gate=confirm_gate, confirm_started=confirm_started)
    alloc = _make_single_slot_allocator(hooks, units=(0,), capacity=10000)

    lease1 = await alloc.acquire(
        AllocationRequest(
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand(resource_id="slot", preferred_unit=0),),
            scalar_demands=(ScalarDemand(resource_id="kv", min_units=1000, desired_units=1000),),
            requester="epoch1_lease",
        )
    )
    lease1.mark_active()
    lease1.set_release_disposition(aborted=True, wipe_units=True)

    # Start releasing lease1; it pauses inside confirm_unit_released
    rel_task = asyncio.create_task(alloc.release(lease1))
    try:
        await asyncio.wait_for(confirm_started.wait(), timeout=2.0)
        assert hooks.confirm_calls == [(0, 1)]

        # Backend restarts during confirm_unit_released -> epoch 2, slot 0 becomes available
        new_epoch = alloc.handle_backend_restart(backend_id="llama", new_identity="restarted-v2")
        assert new_epoch == 2

        # Active new-epoch lease acquires slot 0 from an independent asyncio task
        lease2 = await asyncio.create_task(
            alloc.acquire(
                AllocationRequest(
                    scheduling_class=SchedulingClass.EXECUTIVE,
                    base_priority=20,
                    unit_demands=(UnitDemand(resource_id="slot", preferred_unit=0),),
                    scalar_demands=(
                        ScalarDemand(resource_id="kv", min_units=1000, desired_units=1000),
                    ),
                    requester="epoch2_lease",
                )
            )
        )
        lease2.mark_active()

        # Now let epoch-1 confirm_unit_released finish -> MUST NOT call evict_cached_unit on slot 0!
        confirm_gate.set()
        await rel_task
        assert hooks.evict_calls == []
        assert alloc.snapshot_state()["unit_pools"]["slot"]["units"]["0"]["state"] == "active"

        # Clean up lease2
        lease2.set_release_disposition(aborted=False, cached_scalars={}, wipe_units=True)
        await alloc.release(lease2)
        assert hooks.evict_calls == [(0, 2)]
    finally:
        confirm_gate.set()
        if not rel_task.done():
            await rel_task


async def test_aud04b_late_race_evict_cancellation_quarantines_cleanly() -> None:
    evict_started = asyncio.Event()
    evict_gate = asyncio.Event()
    hooks1 = _RecordingHooks()
    hooks2 = _RecordingHooks(evict_gate=evict_gate, evict_started=evict_started)

    alloc = PriorityResourceAllocator()
    alloc.register_scalar_pool(ScalarPoolSpec(resource_id="kv1", capacity=10000))
    alloc.register_scalar_pool(ScalarPoolSpec(resource_id="kv2", capacity=10000))
    alloc.register_unit_pool(
        UnitPoolSpec(
            resource_id="slot1",
            unit_ids=(0,),
            coupled_scalar_pool="kv1",
            hooks=hooks1,
            backend_id="b1",
        )
    )
    alloc.register_unit_pool(
        UnitPoolSpec(
            resource_id="slot2",
            unit_ids=(0,),
            coupled_scalar_pool="kv2",
            hooks=hooks2,
            backend_id="b2",
        )
    )

    # Trigger scope invalidation during pool-1's erase so pool-2 hits the late-race erase branch
    orig_evict1 = hooks1.evict_cached_unit

    async def _evict1_and_invalidate(
        unit_id: Any, *, timeout_sec: float, backend_epoch: int
    ) -> tuple[bool, float]:
        res = await orig_evict1(unit_id, timeout_sec=timeout_sec, backend_epoch=backend_epoch)
        alloc.invalidate_scopes(scope_tags=frozenset({"s:late"}), evict_cached=False)
        return res

    hooks1.evict_cached_unit = _evict1_and_invalidate  # type: ignore[method-assign]

    lease = await alloc.acquire(
        AllocationRequest(
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(
                UnitDemand(resource_id="slot1", preferred_unit=0),
                UnitDemand(resource_id="slot2", preferred_unit=0),
            ),
            scalar_demands=(
                ScalarDemand(resource_id="kv1", min_units=1000, desired_units=1000),
                ScalarDemand(resource_id="kv2", min_units=1000, desired_units=1000),
            ),
            scope_tags=frozenset({"s:late"}),
            requester="multi_pool",
        )
    )
    lease.mark_active()
    # Pool 1 wipes (triggering invalidation mid-release), pool 2 wanted to cache -> hits late-race erase
    lease.set_release_disposition(
        aborted=False,
        cached_scalars={"kv2": 500},
        wipe_units=False,
    )

    rel_task = asyncio.create_task(alloc.release(lease))
    await asyncio.wait_for(evict_started.wait(), timeout=2.0)
    rel_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await rel_task

    # Must NOT wedge in "releasing" or leak active leases / task ownership!
    snap = alloc.snapshot_state()
    assert snap["unit_pools"]["slot2"]["units"]["0"]["state"] == "quarantined"
    assert snap["unit_pools"]["slot2"]["units"]["0"]["ambiguous_remote_op"] is True
    assert snap["active_lease_count"] == 0
    assert not alloc._task_owned_leases


async def test_aud04c_validator_exception_during_release_does_not_wedge_slot() -> None:
    hooks = _RecordingHooks()
    alloc = _make_single_slot_allocator(hooks, units=(0,), capacity=10000)

    explode = False

    def _flaky_validator() -> InterruptionCause | None:
        if explode:
            raise RuntimeError("boom in validator")
        return None

    lease = await alloc.acquire(
        AllocationRequest(
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand(resource_id="slot", preferred_unit=0),),
            scalar_demands=(ScalarDemand(resource_id="kv", min_units=1000, desired_units=1000),),
            validate_context=_flaky_validator,
            requester="flaky_val",
        )
    )
    lease.mark_active()
    explode = True
    lease.set_release_disposition(aborted=False, cached_scalars={"kv": 800}, wipe_units=False)
    metrics = await alloc.release(lease)
    assert metrics.backend_confirmed is True
    # Validator error fails closed (erases cache instead of retaining) and frees slot cleanly!
    assert (0, 1) in hooks.evict_calls
    assert alloc.snapshot_state()["unit_pools"]["slot"]["units"]["0"]["state"] == "available"


# ---------------------------------------------------------------------------
# AUD-05: Empty scope_tags invalidation & InferenceQueue(backend_identity=...)
# ---------------------------------------------------------------------------


async def test_aud05_empty_scope_tags_and_backend_identity_do_not_crash(tmp_path: Path) -> None:
    hooks = _RecordingHooks()
    alloc = _make_single_slot_allocator(hooks, units=(0,), capacity=10000)
    assert alloc.invalidate_scopes(scope_tags=frozenset()) == []

    q = InferenceQueue(
        parallel_slots=3,
        ctx_size=16384,
        per_slot_limit=16384,
        scheduler_mode="dynamic_pooled",
        backend_identity="llama-build-12977",
    )
    assert q.invalidate_scopes(scope_tags=set()) == []
    assert q.allocator._backend_identities[q.backend_id] == "llama-build-12977"

    # Engine._evict_ram_ids(set()) must be a clean no-op
    cfg = load_config("config", profile_override="profile_a_4090_moe")
    client = LlamaServerClient(
        base_url="http://mock-aud05.local",
        transport=httpx.MockTransport(lambda _req: httpx.Response(200, json={})),
    )
    async with CognitiveEngine(
        db_path=tmp_path / "aud05.db",
        config=cfg,
        llama_client=client,
        enable_background_consolidation=False,
    ) as engine:
        engine._evict_ram_ids(set())


# ---------------------------------------------------------------------------
# AUD-06: Lower-priority unpinned waiter cannot steal higher waiter's pinned unit
# ---------------------------------------------------------------------------


async def test_aud06_unpinned_lower_waiter_cannot_steal_higher_pinned_unit() -> None:
    alloc = PriorityResourceAllocator()
    alloc.register_scalar_pool(ScalarPoolSpec(resource_id="kv", capacity=10000))
    alloc.register_unit_pool(
        UnitPoolSpec(resource_id="slot", unit_ids=(0, 1), coupled_scalar_pool="kv")
    )

    # Hold slot 1 with 6,000 KV (leaving slot 0 available and 4,000 KV free)
    holder = await alloc.acquire(
        AllocationRequest(
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand(resource_id="slot", pinned_unit=1),),
            scalar_demands=(ScalarDemand(resource_id="kv", min_units=6000, desired_units=6000),),
            preempt_policy="non_preemptible",
            requester="holder_slot1",
        )
    )
    holder.mark_active()

    # High-priority Perception waiter pinned to slot 0 needs 5,000 KV -> must queue
    high_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                scheduling_class=SchedulingClass.PERCEPTION,
                base_priority=10,
                unit_demands=(UnitDemand(resource_id="slot", pinned_unit=0),),
                scalar_demands=(
                    ScalarDemand(resource_id="kv", min_units=5000, desired_units=5000),
                ),
                requester="high_pinned0",
            )
        )
    )
    await asyncio.sleep(0)
    assert not high_task.done()

    # Lower-priority unpinned Consolidation waiter only needs 1,000 KV (fits in free KV & slot 0!)
    # It MUST NOT steal slot 0 out from under high_pinned0!
    low_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                scheduling_class=SchedulingClass.CONSOLIDATION,
                base_priority=PRIORITY_CONSOLIDATION,
                unit_demands=(UnitDemand(resource_id="slot", pinned_unit=None),),
                scalar_demands=(
                    ScalarDemand(resource_id="kv", min_units=1000, desired_units=1000),
                ),
                preempt_policy="non_preemptible",
                requester="low_unpinned",
            )
        )
    )
    await asyncio.sleep(0.02)
    assert not low_task.done(), (
        "Lower-priority unpinned waiter stole higher waiter's pinned unit 0!"
    )

    # Releasing holder wakes high_pinned0 on slot 0 AND low_unpinned can take slot 1
    await alloc.release(holder)
    high_lease = await asyncio.wait_for(high_task, timeout=1.0)
    low_lease = await asyncio.wait_for(low_task, timeout=1.0)
    assert high_lease.assigned_unit("slot") == 0
    assert low_lease.assigned_unit("slot") == 1
    await alloc.release(high_lease)
    await alloc.release(low_lease)


# ---------------------------------------------------------------------------
# Low #4: Transient Muse Spark template probe failure retries instead of pinning False
# ---------------------------------------------------------------------------


async def test_low04_muse_spark_detection_retries_after_transient_error() -> None:
    calls = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        if request.url.path == "/apply-template":
            calls += 1
            if calls == 1:
                raise httpx.ConnectTimeout("transient timeout")
            return httpx.Response(200, json={"prompt": "<|start|>assistant"})
        return httpx.Response(200, json={})

    # Construct non-MockTransport-classified client by subclassing AsyncBaseTransport
    class _FakeLiveTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            return _handler(request)

    client = LlamaServerClient(
        base_url="http://fake-live.local",
        transport=_FakeLiveTransport(),
    )
    try:
        assert await client._uses_muse_spark_template() is False
        assert client._detected_muse_spark is None
        assert await client._uses_muse_spark_template() is True
        assert client._detected_muse_spark is True
    finally:
        await client.close()

"""Regression tests for fresh-eyes re-audit findings REA-01..REA-06 on af3feba."""

from __future__ import annotations

import asyncio
import json
from datetime import timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest

from cat_ai.config import load_config
from cat_ai.memory.consolidator import ConsolidationDaemon
from cat_ai.runtime.embeddings import HashMockEmbedder
from cat_ai.runtime.engine import CognitiveEngine
from cat_ai.runtime.inference_queue import InferenceQueue
from cat_ai.runtime.llama_client import LlamaServerClient, TokenizationUnavailableError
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
from cat_ai.schemas.common import CapturePolicy, InformationLabel, Modality, utc_now
from cat_ai.schemas.perception import AttentionSignals, Percept, SourceHint
from cat_ai.schemas.state import WatchItem

pytestmark = pytest.mark.asyncio


class _Hooks:
    def __init__(self, *, on_evict: Any = None) -> None:
        self.confirm_calls: list[tuple[Any, int]] = []
        self.evict_calls: list[tuple[Any, int]] = []
        self._on_evict = on_evict

    async def confirm_unit_released(
        self, unit_id: Any, *, timeout_sec: float, backend_epoch: int
    ) -> tuple[bool, float]:
        self.confirm_calls.append((unit_id, backend_epoch))
        return True, 1.0

    async def evict_cached_unit(
        self, unit_id: Any, *, timeout_sec: float, backend_epoch: int
    ) -> tuple[bool, float]:
        self.evict_calls.append((unit_id, backend_epoch))
        if self._on_evict is not None:
            self._on_evict(unit_id, backend_epoch)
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


# ---------------------------------------------------------------------------
# REA-01: Multi-unit late-race invalidation & unstarted relabeling
# ---------------------------------------------------------------------------


async def test_rea01_multi_unit_late_race_invalidation_erases_earlier_cached_unit() -> None:
    alloc = PriorityResourceAllocator()
    h1 = _Hooks()

    def _invalidate_during_h2(_uid: Any, _ep: int) -> None:
        alloc.invalidate_scopes(scope_tags=frozenset({"src:secret"}), evict_cached=True)

    h2 = _Hooks(on_evict=_invalidate_during_h2)
    alloc.register_scalar_pool(ScalarPoolSpec(resource_id="kv1", capacity=10000))
    alloc.register_scalar_pool(ScalarPoolSpec(resource_id="kv2", capacity=10000))
    alloc.register_unit_pool(
        UnitPoolSpec(
            resource_id="s1",
            unit_ids=(0,),
            coupled_scalar_pool="kv1",
            hooks=h1,
            backend_id="b1",
        )
    )
    alloc.register_unit_pool(
        UnitPoolSpec(
            resource_id="s2",
            unit_ids=(0,),
            coupled_scalar_pool="kv2",
            hooks=h2,
            backend_id="b2",
        )
    )

    lease = await alloc.acquire(
        AllocationRequest(
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(
                UnitDemand(resource_id="s1", preferred_unit=0),
                UnitDemand(resource_id="s2", preferred_unit=0),
            ),
            scalar_demands=(
                ScalarDemand(resource_id="kv1", min_units=1000, desired_units=1000),
                ScalarDemand(resource_id="kv2", min_units=1000, desired_units=1000),
            ),
            scope_tags=frozenset({"src:secret"}),
            requester="multi",
        )
    )
    lease.mark_active()
    lease.set_release_disposition(aborted=False, cached_scalars={"kv1": 500}, wipe_units=False)
    await alloc.release(lease)

    snap = alloc.snapshot_state()
    assert h2.evict_calls == [(0, 1)]
    assert h1.evict_calls == [(0, 1)]
    assert snap["unit_pools"]["s1"]["units"]["0"]["state"] == "available"
    assert snap["unit_pools"]["s2"]["units"]["0"]["state"] == "available"


async def test_rea01_unstarted_release_cannot_relabel_invalidated_prior_cache() -> None:
    hooks = _Hooks()
    alloc = PriorityResourceAllocator()
    alloc.register_scalar_pool(ScalarPoolSpec(resource_id="kv", capacity=10000))
    alloc.register_unit_pool(
        UnitPoolSpec(
            resource_id="slot",
            unit_ids=(0,),
            coupled_scalar_pool="kv",
            hooks=hooks,
            backend_id="llama",
            proven_inplace_peak_bound=True,
        )
    )

    # Seed slot 0 with cached secret KV
    l1 = await alloc.acquire(
        AllocationRequest(
            scheduling_class=SchedulingClass.PERCEPTION,
            base_priority=10,
            unit_demands=(UnitDemand(resource_id="slot", preferred_unit=0),),
            scalar_demands=(ScalarDemand(resource_id="kv", min_units=1000, desired_units=1000),),
            scope_tags=frozenset({"src:secret"}),
            requester="seed",
        )
    )
    l1.mark_active()
    l1.set_release_disposition(aborted=False, cached_scalars={"kv": 800}, wipe_units=False)
    await alloc.release(l1)

    # Acquire l2 (public scope) without calling mark_active(); invalidate secret; release with cache hint
    l2 = await alloc.acquire(
        AllocationRequest(
            scheduling_class=SchedulingClass.PERCEPTION,
            base_priority=10,
            unit_demands=(UnitDemand(resource_id="slot", preferred_unit=0),),
            scalar_demands=(ScalarDemand(resource_id="kv", min_units=1000, desired_units=1000),),
            scope_tags=frozenset({"src:public"}),
            requester="unstarted_public",
        )
    )
    alloc.invalidate_scopes(scope_tags=frozenset({"src:secret"}), evict_cached=True)
    l2.set_release_disposition(aborted=False, cached_scalars={"kv": 500}, wipe_units=False)
    await alloc.release(l2)

    assert hooks.evict_calls == [(0, 1)]
    unit0 = alloc.snapshot_state()["unit_pools"]["slot"]["units"]["0"]
    assert unit0["state"] == "available"
    assert unit0["scalar_charge"] == 0


# ---------------------------------------------------------------------------
# REA-02: Foreground HTTP timeout must confirm /slots and quarantine busy slot
# ---------------------------------------------------------------------------


async def test_rea02_executive_http_timeout_confirms_slots_and_quarantines_busy_slot(
    tmp_path: Path,
) -> None:
    cfg = load_config("config", profile_override="profile_a_4090_moe")
    slots_checked = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal slots_checked
        if request.url.path == "/slots":
            slots_checked += 1
            # Report all slots STILL processing -> must quarantine!
            return httpx.Response(200, json=[{"id": i, "is_processing": True} for i in range(3)])
        if request.url.path.startswith("/slots/"):
            return httpx.Response(200, json={"id_slot": 1, "n_erased": 1})
        if request.url.path == "/v1/chat/completions":
            body = json.loads(request.content.decode("utf-8"))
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
                                            "topic_summary": "Timeout test",
                                            "memory_queries": [],
                                            "mentioned_entities": [],
                                            "matched_watch_indices": [],
                                        }
                                    ),
                                },
                                "finish_reason": "stop",
                            }
                        ],
                        "timings": {"prompt_n": 300, "cache_n": 0, "predicted_n": 20},
                    },
                )
            # Executive times out while server keeps processing!
            raise httpx.ReadTimeout("simulated executive timeout")
        return httpx.Response(200, json={})

    client = LlamaServerClient(
        base_url="http://mock-rea02-exec.local",
        transport=httpx.MockTransport(_handler),
    )
    async with CognitiveEngine(
        db_path=tmp_path / "rea02_exec.db",
        config=cfg,
        llama_client=client,
        enable_background_consolidation=False,
    ) as engine:
        # Shorten release confirm timeout so busy-slot quarantine finishes quickly
        engine.inference_queue.server_release_timeout_sec = 0.05
        engine.inference_queue.poll_interval_sec = 0.01
        up = engine.inference_queue.allocator._unit_pools[engine.inference_queue.slot_pool_id]
        up.spec = up.spec.__class__(**{**up.spec.__dict__, "release_timeout_sec": 0.05})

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
            content="@cat what is the weather?",
            signals=AttentionSignals(direct_mention=True),
        )
        out = await engine.handle_percept(percept)
        assert out is not None and "trouble reaching" in (out.text or "")
        assert slots_checked >= 1
        assert 1 in engine.inference_queue.quarantined_slots


async def test_rea02_perception_stage1_and_stage2_timeout_quarantines_busy_slot(
    tmp_path: Path,
) -> None:
    cfg = load_config("config", profile_override="profile_a_4090_moe")
    slots_checked = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal slots_checked
        if request.url.path == "/slots":
            slots_checked += 1
            return httpx.Response(200, json=[{"id": i, "is_processing": True} for i in range(3)])
        if request.url.path == "/v1/chat/completions":
            raise httpx.ReadTimeout("simulated perception timeout")
        return httpx.Response(200, json={})

    client = LlamaServerClient(
        base_url="http://mock-rea02-perc.local",
        transport=httpx.MockTransport(_handler),
    )
    async with CognitiveEngine(
        db_path=tmp_path / "rea02_perc.db",
        config=cfg,
        llama_client=client,
        enable_background_consolidation=False,
    ) as engine:
        engine.inference_queue.server_release_timeout_sec = 0.05
        engine.inference_queue.poll_interval_sec = 0.01
        up = engine.inference_queue.allocator._unit_pools[engine.inference_queue.slot_pool_id]
        up.spec = up.spec.__class__(**{**up.spec.__dict__, "release_timeout_sec": 0.05})
        engine.configure_stream(
            "room:living",
            audience_mode="complete_member_list",
            known_audience_ids=("alice",),
        )
        # Ambient turn -> Stage 1 timeout
        p1 = Percept(
            timestamp=utc_now(),
            stream_id="room:living",
            modality=Modality.TEXT,
            source=SourceHint(channel="cli_sim", external_id="alice", display_name="Alice"),
            content="Anyone want tea?",
            signals=AttentionSignals(direct_mention=False),
        )
        assert await engine.handle_percept(p1) is None
        assert slots_checked >= 1
        assert 0 in engine.inference_queue.quarantined_slots

        # Clear quarantine and verify direct Stage 2 timeout also checks /slots & quarantines!
        slots_checked = 0
        engine.inference_queue.allocator.clear_quarantine(engine.inference_queue.slot_pool_id, 0)
        p2 = Percept(
            timestamp=utc_now(),
            stream_id="room:living",
            modality=Modality.TEXT,
            source=SourceHint(channel="cli_sim", external_id="alice", display_name="Alice"),
            content="@cat hello",
            signals=AttentionSignals(direct_mention=True),
        )
        await engine.handle_percept(p2)
        assert slots_checked >= 1
        assert 0 in engine.inference_queue.quarantined_slots


# ---------------------------------------------------------------------------
# REA-03: Unguarded validate_context() in Checkpoint 2 & _dispatch_waiters()
# ---------------------------------------------------------------------------


async def test_rea03_checkpoint2_validator_exception_does_not_wedge_slot() -> None:
    hooks = _Hooks()
    alloc = PriorityResourceAllocator()
    alloc.register_scalar_pool(ScalarPoolSpec(resource_id="kv", capacity=10000))
    alloc.register_unit_pool(
        UnitPoolSpec(
            resource_id="slot",
            unit_ids=(0,),
            coupled_scalar_pool="kv",
            hooks=hooks,
            backend_id="llama",
        )
    )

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

    calls = 0

    def _explode_on_cp2() -> InterruptionCause | None:
        nonlocal calls
        calls += 1
        # Succeed at Checkpoint 1 (acquire) and inside _dispatch_waiters, then explode at Checkpoint 2!
        if calls >= 3:
            raise RuntimeError("boom at checkpoint 2")
        return None

    waiter_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                scheduling_class=SchedulingClass.PERCEPTION,
                base_priority=10,
                unit_demands=(UnitDemand(resource_id="slot", preferred_unit=0),),
                scalar_demands=(
                    ScalarDemand(resource_id="kv", min_units=1000, desired_units=1000),
                ),
                validate_context=_explode_on_cp2,
                requester="flaky_cp2",
            )
        )
    )
    await asyncio.sleep(0)
    await alloc.release(blocker)

    with pytest.raises(LeaseAbortedError) as exc_info:
        await waiter_task
    assert exc_info.value.cause == InterruptionCause.PRIVACY_INVALIDATION
    snap = alloc.snapshot_state()
    assert snap["unit_pools"]["slot"]["units"]["0"]["state"] == "available"
    assert snap["active_lease_count"] == 0
    assert not alloc._task_owned_leases


async def test_rea03_dispatch_waiters_validator_exception_aborts_bad_waiter_and_admits_next() -> (
    None
):
    alloc = PriorityResourceAllocator()
    alloc.register_scalar_pool(ScalarPoolSpec(resource_id="kv", capacity=10000))
    alloc.register_unit_pool(
        UnitPoolSpec(resource_id="slot", unit_ids=(0,), coupled_scalar_pool="kv")
    )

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

    explode_w1 = False

    def _w1_validator() -> InterruptionCause | None:
        if explode_w1:
            raise RuntimeError("boom in dispatch")
        return None

    w1 = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                scheduling_class=SchedulingClass.PERCEPTION,
                base_priority=10,
                unit_demands=(UnitDemand(resource_id="slot", preferred_unit=0),),
                scalar_demands=(
                    ScalarDemand(resource_id="kv", min_units=1000, desired_units=1000),
                ),
                validate_context=_w1_validator,
                requester="poisoned_w1",
            )
        )
    )
    await asyncio.sleep(0)
    w2 = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=20,
                unit_demands=(UnitDemand(resource_id="slot", preferred_unit=0),),
                scalar_demands=(
                    ScalarDemand(resource_id="kv", min_units=1000, desired_units=1000),
                ),
                requester="healthy_w2",
            )
        )
    )
    await asyncio.sleep(0)

    explode_w1 = True
    # release() MUST NOT crash; w1 must fail closed and w2 must be admitted immediately!
    await alloc.release(blocker)
    with pytest.raises(LeaseAbortedError) as exc_info:
        await asyncio.wait_for(w1, timeout=1.0)
    assert exc_info.value.cause == InterruptionCause.PRIVACY_INVALIDATION
    lease2 = await asyncio.wait_for(w2, timeout=1.0)
    assert lease2.assigned_unit("slot") == 0
    await alloc.release(lease2)


# ---------------------------------------------------------------------------
# REA-04: Reclaim & preemption planner respects higher waiters' pinned_unit
# ---------------------------------------------------------------------------


async def test_rea04_reclaim_does_not_spuriously_evict_higher_waiter_pinned_cache() -> None:
    hooks = _Hooks()
    alloc = PriorityResourceAllocator()
    alloc.register_scalar_pool(ScalarPoolSpec(resource_id="kv", capacity=10000))
    alloc.register_unit_pool(
        UnitPoolSpec(
            resource_id="slot",
            unit_ids=(0, 1),
            coupled_scalar_pool="kv",
            hooks=hooks,
            backend_id="llama",
            proven_inplace_peak_bound=True,
        )
    )

    # Seed slot 0 cached (2,000 KV)
    l0 = await alloc.acquire(
        AllocationRequest(
            scheduling_class=SchedulingClass.PERCEPTION,
            base_priority=10,
            unit_demands=(UnitDemand(resource_id="slot", pinned_unit=0),),
            scalar_demands=(ScalarDemand(resource_id="kv", min_units=2000, desired_units=2000),),
            requester="seed0",
        )
    )
    l0.mark_active()
    l0.set_release_disposition(aborted=False, cached_scalars={"kv": 2000}, wipe_units=False)
    await alloc.release(l0)

    # Active non-preemptible lease on slot 1 holds 7,000 KV
    l1 = await alloc.acquire(
        AllocationRequest(
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand(resource_id="slot", pinned_unit=1),),
            scalar_demands=(ScalarDemand(resource_id="kv", min_units=7000, desired_units=7000),),
            preempt_policy="non_preemptible",
            requester="active1",
        )
    )
    l1.mark_active()

    # High-priority waiter pinned to slot 0 needs 4,000 KV -> queues
    w_high = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                scheduling_class=SchedulingClass.PERCEPTION,
                base_priority=10,
                unit_demands=(UnitDemand(resource_id="slot", pinned_unit=0),),
                scalar_demands=(
                    ScalarDemand(resource_id="kv", min_units=4000, desired_units=4000),
                ),
                preempt_lower_priority=False,
                requester="high_pinned0",
            )
        )
    )
    await asyncio.sleep(0)

    # Lower unpinned waiter arrives; MUST NOT evict slot 0's cached KV!
    w_low = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(UnitDemand(resource_id="slot", pinned_unit=None),),
                scalar_demands=(
                    ScalarDemand(resource_id="kv", min_units=1000, desired_units=1000),
                ),
                preempt_lower_priority=True,
                requester="low_unpinned",
            )
        )
    )
    await asyncio.sleep(0.02)
    assert hooks.evict_calls == []
    assert alloc.snapshot_state()["unit_pools"]["slot"]["units"]["0"]["state"] == "cached"
    assert not w_low.done()

    # Clean up
    await alloc.release(l1)
    lh = await asyncio.wait_for(w_high, timeout=1.0)
    ll = await asyncio.wait_for(w_low, timeout=1.0)
    await alloc.release(lh)
    await alloc.release(ll)


async def test_rea04_unpinned_lower_waiter_preempts_slot2_when_slot0_pinned_by_higher() -> None:
    alloc = PriorityResourceAllocator()
    alloc.register_scalar_pool(ScalarPoolSpec(resource_id="kv", capacity=10000))
    alloc.register_unit_pool(
        UnitPoolSpec(resource_id="slot", unit_ids=(0, 1, 2), coupled_scalar_pool="kv")
    )

    # Slot 1 active non_preemptible (4,000 KV); Slot 2 active hard_abort prio=40 (2,000 KV); Slot 0 available
    l1 = await alloc.acquire(
        AllocationRequest(
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand(resource_id="slot", pinned_unit=1),),
            scalar_demands=(ScalarDemand(resource_id="kv", min_units=4000, desired_units=4000),),
            preempt_policy="non_preemptible",
            requester="active1",
            track_task_ownership=False,
        )
    )
    l1.mark_active()
    l2 = await alloc.acquire(
        AllocationRequest(
            scheduling_class=SchedulingClass.CONSOLIDATION,
            base_priority=40,
            unit_demands=(UnitDemand(resource_id="slot", pinned_unit=2),),
            scalar_demands=(ScalarDemand(resource_id="kv", min_units=2000, desired_units=2000),),
            preempt_policy="hard_abort",
            requester="cons2",
            track_task_ownership=False,
        )
    )
    l2.mark_active()

    # High-priority waiter pinned to slot 0 needs 4,500 KV (only 4,000 free, preempt_lower_priority=False)
    w_high = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                scheduling_class=SchedulingClass.PERCEPTION,
                base_priority=10,
                unit_demands=(UnitDemand(resource_id="slot", pinned_unit=0),),
                scalar_demands=(
                    ScalarDemand(resource_id="kv", min_units=4500, desired_units=4500),
                ),
                preempt_lower_priority=False,
                requester="high_pinned0",
            )
        )
    )
    await asyncio.sleep(0)

    # Unpinned Worker (prio=30, min=1000) can legally backfill (4000+4500+1000 <= 10000),
    # cannot take slot 0 (pinned by high), so MUST preempt l2 on slot 2!
    w_low = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(UnitDemand(resource_id="slot", pinned_unit=None),),
                scalar_demands=(
                    ScalarDemand(resource_id="kv", min_units=1000, desired_units=1000),
                ),
                preempt_lower_priority=True,
                requester="worker_low",
            )
        )
    )
    await asyncio.sleep(0.02)
    assert l2.preempt_event.is_set(), (
        "Worker failed to preempt lower-priority Consolidator on slot 2"
    )

    # Releasing l2 admits BOTH w_high on slot 0 AND w_low on slot 2!
    await alloc.release(l2)
    lh = await asyncio.wait_for(w_high, timeout=1.0)
    ll = await asyncio.wait_for(w_low, timeout=1.0)
    assert lh.assigned_unit("slot") == 0
    assert ll.assigned_unit("slot") == 2
    await alloc.release(lh)
    await alloc.release(ll)
    await alloc.release(l1)


# ---------------------------------------------------------------------------
# REA-05: PerceptionTurn public re-parse reports occupancy & catches over-grant
# ---------------------------------------------------------------------------


async def test_rea05_perception_public_reparse_reports_occupancy_and_catches_over_grant(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = load_config("config", profile_override="profile_a_4090_moe")
    parse_calls = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal parse_calls
        if request.url.path == "/slots":
            return httpx.Response(200, json=[{"id": i, "is_processing": False} for i in range(3)])
        if request.url.path.startswith("/slots/"):
            return httpx.Response(200, json={"id_slot": 0, "n_erased": 1})
        if request.url.path == "/v1/chat/completions":
            body = json.loads(request.content.decode("utf-8"))
            if body.get("max_tokens") == 1:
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
                        "timings": {"prompt_n": 400, "cache_n": 0, "predicted_n": 1},
                    },
                )
            schema_name = (body.get("response_format") or {}).get("json_schema", {}).get("name")
            if schema_name == "full_parse":
                parse_calls += 1
                # 1st parse (private lane): fits cleanly, emits memory_queries to trigger pub re-parse
                # 2nd parse (public re-parse): reports massive over-grant occupancy (19,050 tokens)!
                timings = (
                    {"prompt_n": 500, "cache_n": 0, "predicted_n": 30}
                    if parse_calls == 1
                    else {"prompt_n": 19000, "cache_n": 0, "predicted_n": 50}
                )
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
                                            "topic_summary": "Thermostat query",
                                            "memory_queries": ["thermostat"],
                                            "mentioned_entities": [],
                                            "matched_watch_indices": [0, 1],
                                        }
                                    ),
                                },
                                "finish_reason": "stop",
                            }
                        ],
                        "timings": timings,
                    },
                )
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": json.dumps({"stance": "observe_only"}),
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "timings": {"prompt_n": 400, "cache_n": 0, "predicted_n": 10},
                },
            )
        return httpx.Response(200, json={})

    client = LlamaServerClient(
        base_url="http://mock-rea05.local",
        transport=httpx.MockTransport(_handler),
    )
    async with CognitiveEngine(
        db_path=tmp_path / "rea05.db",
        config=cfg,
        llama_client=client,
        enable_background_consolidation=False,
    ) as engine:
        now = utc_now()
        engine.configure_stream(
            "room:shared",
            audience_mode="complete_member_list",
            known_audience_ids=("alice", "bob"),
        )
        engine.configure_stream(
            "dm:alice",
            audience_mode="private_dm",
            known_audience_ids=("alice",),
        )
        # Add both a private watch (triggers stage2_saw_private_watches) and a public watch
        await engine.agenda.add_watch_item(
            WatchItem(
                owner_person_id="alice",
                visibility_scope="private:alice",
                delivery_policy="private_dm_only",
                description="Private reminder about thermostat",
                match_hints=("thermostat",),
                expires_at=now + timedelta(hours=2),
                label=InformationLabel(
                    visibility_constraints=("private:alice",),
                    capture_policy=CapturePolicy.PRIVATE_ONLY,
                    provenance="user_stated",
                ),
            ),
            now=now,
        )
        await engine.agenda.add_watch_item(
            WatchItem(
                owner_person_id="alice",
                visibility_scope="stream:room:shared",
                delivery_policy="current_stream",
                description="Public thermostat watch",
                match_hints=("thermostat",),
                expires_at=now + timedelta(hours=2),
                label=InformationLabel(
                    visibility_constraints=("stream:room:shared",),
                    capture_policy=CapturePolicy.NORMAL,
                    provenance="user_stated",
                ),
            ),
            now=now,
        )

        # Stub executive first_pass so test isolates PerceptionTurn's pub_slot behavior
        async def _noop_exec(*_args: Any, **_kwargs: Any) -> None:
            return None

        monkeypatch.setattr(engine._executive_turn, "first_pass", _noop_exec)

        percept = Percept(
            timestamp=now,
            stream_id="room:shared",
            modality=Modality.TEXT,
            source=SourceHint(channel="cli_sim", external_id="bob", display_name="Bob"),
            content="Did someone touch the thermostat?",
            signals=AttentionSignals(direct_mention=False),
        )
        await engine.handle_percept(percept)
        assert parse_calls == 2
        assert engine.inference_queue.allocator.is_pool_halted(engine.inference_queue.kv_pool_id)


# ---------------------------------------------------------------------------
# REA-06: Consolidator post-grant TokenizationUnavailableError handled cleanly
# ---------------------------------------------------------------------------


async def test_rea06_consolidator_post_grant_tokenization_unavailable_returns_transient(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    cfg = load_config("config", profile_override="profile_a_4090_moe")

    class _FakeLiveTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            if request.url.path == "/slots":
                return httpx.Response(
                    200, json=[{"id": i, "is_processing": False} for i in range(3)]
                )
            if request.url.path.startswith("/slots/"):
                return httpx.Response(200, json={"id_slot": 2, "n_erased": 1})
            return httpx.Response(200, json={})

    client = LlamaServerClient(
        base_url="http://fake-live-rea06.local",
        transport=_FakeLiveTransport(),
    )
    async with CognitiveEngine(
        db_path=tmp_path / "rea06.db",
        config=cfg,
        llama_client=client,
        embedder=HashMockEmbedder(),
        enable_background_consolidation=False,
    ) as engine:
        now = utc_now()
        # Seed 5 unconsolidated STM rows so ConsolidationDaemon runs one batch
        for i in range(5):
            await engine.store.append_short_term_event(
                event_id=f"ev_{i}",
                trace_id=f"tr_{i}",
                stream_id="dm:alice",
                speaker_person_id="alice",
                raw_content=f"Fact number {i} about gardening and tomatoes " * 40,
                visibility_scope="private:alice",
                capture_policy=CapturePolicy.PRIVATE_ONLY,
                provenance="user_stated",
                context_tainted=False,
                event_timestamp=now - timedelta(minutes=10 - i),
            )

        daemon: ConsolidationDaemon = engine.consolidator
        admitted = daemon._admitted_prompt_token_budget()
        holder_box: list[Any] = []
        tok_calls = 0

        async def _flaky_tokenize(*_args: Any, **_kwargs: Any) -> tuple[int, str]:
            nonlocal tok_calls
            tok_calls += 1
            if tok_calls == 1:
                # Simulate a concurrent Executive reservation arriving during pre-grant
                # tokenization so Consolidator receives an elastic shrink (< admitted)
                # inside slot_session and enters the post-grant recount loop.
                holder = await engine.inference_queue.acquire_slot(
                    id_slot=1,
                    priority=20,
                    prompt_tokens=11500,
                    output_tokens=500,
                    template_overhead=0,
                    requester="exec_holder",
                    track_task_ownership=False,
                )
                engine.inference_queue.mark_reservation_active(holder)
                holder_box.append(holder)
                return admitted, "rendered"
            raise TokenizationUnavailableError("simulated post-grant timeout")

        monkeypatch.setattr(client, "count_rendered_tokens_strict", _flaky_tokenize)

        caplog.set_level("WARNING")
        try:
            # Must NOT raise TokenizationUnavailableError; must degrade cleanly at post-grant recount!
            report = await daemon.run_once(force=True, max_batches=1)
            assert tok_calls == 2
            assert report.batches_attempted == 1
            assert report.batches_committed == 0
            assert "post-grant live tokenization failed" in caplog.text
        finally:
            for holder in holder_box:
                await engine.inference_queue.release_slot(holder, aborted=False, resident_tokens=0)


# ---------------------------------------------------------------------------
# Backlog #1: evict_resident_cache(id_slot=...) wakes queued waiters (hooks=None)
# ---------------------------------------------------------------------------


async def test_backlog1_evict_resident_cache_single_slot_wakes_queued_waiter() -> None:
    q = InferenceQueue(
        parallel_slots=1,
        ctx_size=10000,
        per_slot_limit=10000,
        scheduler_mode="dynamic_pooled",
    )
    r1 = await q.acquire_slot(
        id_slot=0,
        priority=10,
        prompt_tokens=4000,
        output_tokens=1000,
        template_overhead=0,
        requester="r1",
    )
    q.mark_reservation_active(r1)
    await q.release_slot(r1, aborted=False, resident_tokens=4000)
    assert q.resident_cache_tokens[0] == 4000

    # Queue a waiter with preempt_lower_priority=False needing 7,000 tokens (cannot fit while 4k cached if unproven)
    q.allocator._unit_pools[q.slot_pool_id].spec = q.allocator._unit_pools[
        q.slot_pool_id
    ].spec.__class__(
        **{
            **q.allocator._unit_pools[q.slot_pool_id].spec.__dict__,
            "proven_inplace_peak_bound": False,
        }
    )
    waiter = asyncio.create_task(
        q.acquire_slot(
            priority=20,
            prompt_tokens=6000,
            output_tokens=1000,
            template_overhead=0,
            preempt_lower_priority=False,
            requester="w_queued",
        )
    )
    await asyncio.sleep(0.01)
    assert not waiter.done()

    # Evicting slot 0 synchronously (hooks=None) must wake waiter immediately!
    freed = q.evict_resident_cache(0)
    assert freed == 4000
    r2 = await asyncio.wait_for(waiter, timeout=1.0)
    assert r2.id_slot == 0
    await q.release_slot(r2, aborted=False, resident_tokens=0)

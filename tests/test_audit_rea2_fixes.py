"""
Regression tests for Fresh-Eyes Re-Audit 2 findings (`REA2-01`..`REA2-07`, `a1e2400..d994ff3`).

Covers:
- REA2-01: Checkpoint 2 `PRIVACY_INVALIDATION` / `AUTH_REVOCATION` / validator exception
  marks `_cache_invalidated = True` before `_undo_unstarted_lease_sync` so prior cached KV
  is evicted instead of restored to `"cached"`.
- REA2-02: Pinned-unit branch in `_can_achieve_target_with_reclaim_or_hard_preempt` enforces
  unit-pool `ClassReserve`s so inadmissible pinned requests never spuriously evict/preempt.
- REA2-03: `_higher_waiter_constraints` uses aged `effective_queue_priority` (preserving
  equal-priority FIFO after aging) and collects higher waiters' `pinned_unit`s unconditionally
  (blocking scalar-only requests from evicting coupled pinned caches).
- REA2-04: Backfill non-starvation ceiling (`max_backfill_scalars`) caps elastic backfill
  grants so higher-priority waiters are never starved once their victims clear.
- REA2-05: `acquire()` fast-path `prefer_full` check passes `higher_waiters=self._waiters`
  so an unpinned lower waiter admits elastically instead of hitting `AllocatorQueueFullError`.
- REA2-06: Multi-unit `release()` late-race sweep re-checks `_safe_validate_context()`, and
  `ResourceLease` tracks per-unit-pool `backend_epochs` across multi-backend leases.
- REA2-07: `PerceptionTurn` `pub_slot` returns `None` immediately when aborted/invalidated
  during `parse_public` instead of falling through to OOB emission / `ExecutiveTurn`.
"""

from __future__ import annotations

import asyncio
from datetime import timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest

from cat_ai.config import load_config
from cat_ai.perception.micro_gate import MicroGateOutput
from cat_ai.runtime.embeddings import HashMockEmbedder
from cat_ai.runtime.engine import CognitiveEngine
from cat_ai.runtime.inference_queue import (
    PRIORITY_EXECUTIVE,
    PRIORITY_EXECUTIVE_ASYNC,
    InferenceQueue,
)
from cat_ai.runtime.llama_client import LlamaServerClient, LlamaTimings
from cat_ai.runtime.resource_allocator import (
    AllocationRequest,
    ClassReserve,
    InterruptionCause,
    LeaseAbortedError,
    PriorityResourceAllocator,
    ScalarDemand,
    ScalarPoolSpec,
    SchedulingClass,
    UnitDemand,
    UnitId,
    UnitPoolSpec,
)
from cat_ai.schemas.common import CapturePolicy, InformationLabel, Modality, utc_now
from cat_ai.schemas.perception import (
    AttentionSignals,
    FullParseLLMOutput,
    IntentType,
    MicroGateResult,
    Percept,
    SourceHint,
)
from cat_ai.schemas.state import WatchItem

pytestmark = pytest.mark.asyncio


class _RecordingHooks:
    """Async UnitLifecycleHooks recording eviction/confirmation calls with optional callbacks."""

    def __init__(self) -> None:
        self.confirm_calls: list[tuple[UnitId, int]] = []
        self.evict_calls: list[tuple[UnitId, int]] = []
        self.evict_callback: Any = None

    async def confirm_unit_released(
        self, unit_id: UnitId, *, timeout_sec: float, backend_epoch: int
    ) -> tuple[bool, float]:
        self.confirm_calls.append((unit_id, backend_epoch))
        return True, 0.5

    async def evict_cached_unit(
        self, unit_id: UnitId, *, timeout_sec: float, backend_epoch: int
    ) -> tuple[bool, float]:
        self.evict_calls.append((unit_id, backend_epoch))
        if self.evict_callback is not None:
            res = self.evict_callback(unit_id, backend_epoch)
            if asyncio.iscoroutine(res):
                await res
        return True, 0.5


def _make_allocator(
    *,
    scalar_pools: list[ScalarPoolSpec],
    unit_pools: list[UnitPoolSpec],
    max_queue_depth: int = 64,
    aging_interval_sec: float = 10.0,
    aging_step: int = 2,
) -> PriorityResourceAllocator:
    alloc = PriorityResourceAllocator(
        max_queue_depth=max_queue_depth,
        aging_interval_sec=aging_interval_sec,
        aging_step=aging_step,
    )
    for sp in scalar_pools:
        alloc.register_scalar_pool(sp)
    for up in unit_pools:
        alloc.register_unit_pool(up)
    return alloc


# ---------------------------------------------------------------------------
# REA2-01: Checkpoint 2 invalidation / validator error evicts prior cached KV
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["privacy", "auth", "exception"])
async def test_rea2_01_checkpoint2_validator_invalidation_evicts_prior_cached_kv(
    mode: str,
) -> None:
    hooks = _RecordingHooks()
    alloc = _make_allocator(
        scalar_pools=[ScalarPoolSpec(resource_id="kv", capacity=10000, unit_name="tokens")],
        unit_pools=[
            UnitPoolSpec(
                resource_id="slot",
                unit_ids=(0, 1),
                coupled_scalar_pool="kv",
                proven_inplace_peak_bound=True,
                hooks=hooks,
            )
        ],
    )

    # 1. Seed Slot 0 with cached KV (2,000 tokens, affinity="s0")
    seed = await alloc.acquire(
        AllocationRequest(
            requester="seed",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot", pinned_unit=0, affinity_key="s0"),),
            scalar_demands=(ScalarDemand("kv", min_units=2000, desired_units=2000),),
            scope_tags=frozenset({"private:alice"}),
            track_task_ownership=False,
        ),
    )
    seed.mark_active()
    seed.set_release_disposition(
        aborted=False,
        cached_scalars={"kv": 2000},
        affinity_key="s0",
        cache_identity="id_s0",
        wipe_units=False,
    )
    await alloc.release(seed)
    assert alloc._unit_pools["slot"].units[0].state == "cached"

    # 2. Occupy Slot 1 with 8,000 KV so queued waiter W (needs 3,000) cannot start immediately
    blocker = await alloc.acquire(
        AllocationRequest(
            requester="blocker",
            scheduling_class=SchedulingClass.PERCEPTION,
            base_priority=10,
            unit_demands=(UnitDemand("slot", pinned_unit=1),),
            scalar_demands=(ScalarDemand("kv", min_units=8000, desired_units=8000),),
            preempt_policy="non_preemptible",
            track_task_ownership=False,
        ),
    )
    blocker.mark_active()

    # 3. Queue W pinned to Slot 0 (warm compatible) with a dynamic validate_context
    state = {"phase": "ok"}
    caller_abort = asyncio.Event()

    def _validator() -> InterruptionCause | None:
        if state["phase"] == "ok":
            return None
        if state["phase"] == "privacy":
            return InterruptionCause.PRIVACY_INVALIDATION
        if state["phase"] == "auth":
            return InterruptionCause.AUTH_REVOCATION
        raise RuntimeError("validator blew up")

    w_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="queued_w",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=20,
                unit_demands=(
                    UnitDemand(
                        "slot",
                        pinned_unit=0,
                        affinity_key="s0",
                        reuse_eligible=lambda cid: cid == "id_s0",
                    ),
                ),
                scalar_demands=(ScalarDemand("kv", min_units=3000, desired_units=3000),),
                scope_tags=frozenset({"private:alice"}),
                validate_context=_validator,
                abort_event=caller_abort,
            )
        )
    )
    await asyncio.sleep(0.01)
    assert not w_task.done()

    # 4. Release blocker (without calling invalidate_scopes!) -> _dispatch_waiters grants
    #    Slot 0 to W (state="reserved", previous_cached_snapshot set) and sets W.ready_event.
    #    Flip validator BEFORE yielding to w_task so Checkpoint 2 sees the invalidation!
    blocker.set_release_disposition(aborted=False, cached_scalars={}, wipe_units=True)
    await alloc.release(blocker)
    state["phase"] = mode

    with pytest.raises(LeaseAbortedError) as exc_info:
        await w_task

    expected_cause = (
        InterruptionCause.AUTH_REVOCATION
        if mode == "auth"
        else InterruptionCause.PRIVACY_INVALIDATION
    )
    assert exc_info.value.cause == expected_cause
    # External caller_abort must NOT have been mutated by Checkpoint 2
    assert not caller_abort.is_set()

    await asyncio.sleep(0.02)
    # Prior cached KV on Slot 0 MUST have been evicted, NEVER left "cached"!
    assert any(uid == 0 for uid, _ in hooks.evict_calls), (
        f"Slot 0 was not evicted on Checkpoint 2 {mode!r}: evict_calls={hooks.evict_calls}"
    )
    assert alloc._unit_pools["slot"].units[0].state == "available"
    assert alloc._unit_pools["slot"].units[0].scalar_charge == 0


# ---------------------------------------------------------------------------
# REA2-02: Pinned-unit reclaim honors unit-pool ClassReserves
# ---------------------------------------------------------------------------


async def test_rea2_02_pinned_reclaim_honors_unit_class_reserves_no_spurious_eviction() -> None:
    hooks = _RecordingHooks()
    alloc = _make_allocator(
        scalar_pools=[ScalarPoolSpec(resource_id="kv", capacity=24576, unit_name="tokens")],
        unit_pools=[
            UnitPoolSpec(
                resource_id="slot",
                unit_ids=(0, 1, 2),
                coupled_scalar_pool="kv",
                proven_inplace_peak_bound=True,
                hooks=hooks,
                reserves=(
                    ClassReserve(SchedulingClass.PERCEPTION, 1),
                    ClassReserve(SchedulingClass.EXECUTIVE, 1),
                ),
            )
        ],
    )

    # Seed Slot 2 with cached EXECUTIVE KV (satisfies the EXECUTIVE unit reserve = 1)
    exec_seed = await alloc.acquire(
        AllocationRequest(
            requester="exec_seed",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot", pinned_unit=2, affinity_key="exec:s2"),),
            scalar_demands=(ScalarDemand("kv", min_units=4000, desired_units=4000),),
            track_task_ownership=False,
        )
    )
    exec_seed.mark_active()
    exec_seed.set_release_disposition(
        aborted=False,
        cached_scalars={"kv": 4000},
        affinity_key="exec:s2",
        cache_identity="exec_id",
        wipe_units=False,
    )
    await alloc.release(exec_seed)
    assert alloc._unit_pools["slot"].units[2].state == "cached"

    # Run WORKER #1 on Slot 0 (occupying the single non-reserved slot)
    w1 = await alloc.acquire(
        AllocationRequest(
            requester="worker_1",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=30,
            unit_demands=(UnitDemand("slot", pinned_unit=0),),
            scalar_demands=(ScalarDemand("kv", min_units=2000, desired_units=2000),),
            preempt_policy="graceful_yield",
            track_task_ownership=False,
        )
    )
    w1.mark_active()

    # WORKER #2 arrives pinned to Slot 2 (incompatible cache, preempt_lower_priority=True).
    # Evicting Slot 2 drops EXECUTIVE charge 1 -> 0 (withheld rises 1 -> 2), so post_u_total(2) + 2 = 4 > 3!
    # Therefore WORKER #2 CANNOT be admitted even if Slot 2 is evicted -> MUST NOT evict Slot 2!
    w2_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="worker_2",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(
                    UnitDemand(
                        "slot",
                        pinned_unit=2,
                        affinity_key="w2",
                        reuse_eligible=lambda cid: cid == "w2_id",
                    ),
                ),
                scalar_demands=(ScalarDemand("kv", min_units=2000, desired_units=2000),),
                preempt_lower_priority=True,
                timeout_sec=1.0,
            )
        )
    )
    await asyncio.sleep(0.03)
    assert not w2_task.done()
    assert hooks.evict_calls == [], f"Spurious eviction on pinned Slot 2: {hooks.evict_calls}"
    assert alloc._unit_pools["slot"].units[2].state == "cached"

    # Once WORKER #1 releases Slot 0, WORKER #2 becomes reserve-feasible, evicts Slot 2, and acquires it!
    w1.set_release_disposition(aborted=False, cached_scalars={}, wipe_units=True)
    await alloc.release(w1)

    w2 = await asyncio.wait_for(w2_task, timeout=1.0)
    assert w2.assigned_unit("slot") == 2
    assert any(uid == 2 for uid, _ in hooks.evict_calls)
    w2.set_release_disposition(aborted=False, cached_scalars={}, wipe_units=True)
    await alloc.release(w2)


# ---------------------------------------------------------------------------
# REA2-03: Aged equal-priority FIFO & scalar-only higher-waiter pinned protection
# ---------------------------------------------------------------------------


async def test_rea2_03a_aged_equal_priority_waiters_preserve_fifo() -> None:
    alloc = _make_allocator(
        scalar_pools=[ScalarPoolSpec(resource_id="kv", capacity=10000, unit_name="tokens")],
        unit_pools=[
            UnitPoolSpec(
                resource_id="slot",
                unit_ids=(0, 1, 2),
                coupled_scalar_pool="kv",
                proven_inplace_peak_bound=True,
            )
        ],
        aging_interval_sec=0.02,
        aging_step=2,
    )

    # Occupy Slot 0 with 6,500 KV (3,500 free -> fits w2(1k), not w1(4k))
    holder = await alloc.acquire(
        AllocationRequest(
            requester="holder",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot", pinned_unit=0),),
            scalar_demands=(ScalarDemand("kv", min_units=6500, desired_units=6500),),
            preempt_policy="non_preemptible",
            track_task_ownership=False,
        )
    )
    holder.mark_active()

    # Queue w1 (base=30, unpinned, needs 4k) then w2 (base=30, unpinned, needs 1k)
    w1_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="w1_first",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(UnitDemand("slot", pinned_unit=None),),
                scalar_demands=(ScalarDemand("kv", min_units=4000, desired_units=4000),),
                preempt_lower_priority=False,
            )
        )
    )
    await asyncio.sleep(0.005)
    w2_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="w2_second",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(UnitDemand("slot", pinned_unit=None),),
                scalar_demands=(ScalarDemand("kv", min_units=1000, desired_units=1000),),
                preempt_lower_priority=False,
            )
        )
    )
    await asyncio.sleep(0.05)  # Both w1 and w2 have aged identically (30 -> 28 -> 26)

    # Trigger _dispatch_waiters (via shrink_scalar releasing 100 tokens, still only 3,600 < 4,000)
    holder.shrink_scalar("kv", 6400, min_occupied_floor=1)
    await asyncio.sleep(0.01)
    assert not w1_task.done()
    assert not w2_task.done(), "Aged w2 cut ahead of equal-priority FIFO predecessor w1!"

    # A newly arriving same-base-priority w3 (unaged, eff=30 > w1's aged eff=26) also must NOT
    # cut ahead of w1!
    w3_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="w3_new",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(UnitDemand("slot", pinned_unit=None),),
                scalar_demands=(ScalarDemand("kv", min_units=1000, desired_units=1000),),
                preempt_lower_priority=False,
            )
        )
    )
    await asyncio.sleep(0.01)
    assert not w3_task.done(), "Newly arrived w3 cut ahead of aged same-base-priority w1!"

    # Releasing holder admits w1 (and then w2, w3 fit too)
    holder.set_release_disposition(aborted=False, cached_scalars={}, wipe_units=True)
    await alloc.release(holder)

    l1 = await asyncio.wait_for(w1_task, timeout=1.0)
    l2 = await asyncio.wait_for(w2_task, timeout=1.0)
    l3 = await asyncio.wait_for(w3_task, timeout=1.0)
    assert l1.acquired_at_mono <= l2.acquired_at_mono <= l3.acquired_at_mono
    for lv in (l1, l2, l3):
        lv.set_release_disposition(aborted=False, cached_scalars={}, wipe_units=True)
        await alloc.release(lv)


async def test_rea2_03b_scalar_only_waiter_respects_higher_waiter_pinned_unit() -> None:
    hooks = _RecordingHooks()
    alloc = _make_allocator(
        scalar_pools=[ScalarPoolSpec(resource_id="kv", capacity=10000, unit_name="tokens")],
        unit_pools=[
            UnitPoolSpec(
                resource_id="slot",
                unit_ids=(0, 1),
                coupled_scalar_pool="kv",
                proven_inplace_peak_bound=True,
                hooks=hooks,
            )
        ],
    )

    # Seed Slot 0 with 4,000 cached KV
    s0 = await alloc.acquire(
        AllocationRequest(
            requester="seed0",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot", pinned_unit=0, affinity_key="k0"),),
            scalar_demands=(ScalarDemand("kv", min_units=4000, desired_units=4000),),
            track_task_ownership=False,
        )
    )
    s0.mark_active()
    s0.set_release_disposition(
        aborted=False,
        cached_scalars={"kv": 4000},
        affinity_key="k0",
        cache_identity="id0",
        wipe_units=False,
    )
    await alloc.release(s0)

    # Hold 4,000 active KV on Slot 1 (prio=25, graceful_yield: preemptible by H after grace
    # so non_preempt=0, leaving backfill_cap = 10000 - 7000 = 3000 >= L.min=3000, strictly
    # isolating the unconditional reserved_pinned_units guard!)
    h1 = await alloc.acquire(
        AllocationRequest(
            requester="hold1",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=25,
            unit_demands=(UnitDemand("slot", pinned_unit=1),),
            scalar_demands=(ScalarDemand("kv", min_units=4000, desired_units=4000),),
            preempt_policy="graceful_yield",
            track_task_ownership=False,
        )
    )
    h1.mark_active()

    # Higher-priority waiter H pinned to Slot 0 needs 7,000 KV (> 6,000 free on warm reuse);
    # queues during 5s drain grace while Slot 1 runs.
    h_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="high_pinned0",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=20,
                unit_demands=(
                    UnitDemand(
                        "slot",
                        pinned_unit=0,
                        affinity_key="k0",
                        reuse_eligible=lambda cid: cid == "id0",
                    ),
                ),
                scalar_demands=(ScalarDemand("kv", min_units=7000, desired_units=7000),),
                preempt_lower_priority=True,
                drain_grace_ms=5000.0,
            )
        )
    )
    await asyncio.sleep(0.01)
    assert not h_task.done()

    # Lower-priority SCALAR-ONLY request L (no unit_demands, needs 3,000 KV, preempt_lower_priority=True)
    # MUST NOT evict Slot 0 (pinned by higher waiter H)!
    l_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="low_scalar_only",
                scheduling_class=SchedulingClass.CONSOLIDATION,
                base_priority=40,
                unit_demands=(),
                scalar_demands=(ScalarDemand("kv", min_units=3000, desired_units=3000),),
                preempt_lower_priority=True,
                timeout_sec=1.0,
            )
        )
    )
    await asyncio.sleep(0.03)
    assert not l_task.done()
    assert hooks.evict_calls == [], (
        f"Scalar-only waiter evicted higher waiter's pinned Slot 0: {hooks.evict_calls}"
    )

    # Cleanup
    h1.set_release_disposition(aborted=False, cached_scalars={}, wipe_units=True)
    await alloc.release(h1)
    hl = await asyncio.wait_for(h_task, timeout=1.0)
    hl.set_release_disposition(aborted=False, cached_scalars={}, wipe_units=True)
    await alloc.release(hl)
    ll = await asyncio.wait_for(l_task, timeout=1.0)
    await alloc.release(ll)


# ---------------------------------------------------------------------------
# REA2-04: Backfill scalar ceiling prevents starving higher-priority waiters
# ---------------------------------------------------------------------------


async def test_rea2_04_backfill_capped_to_prevent_higher_waiter_starvation() -> None:
    q = InferenceQueue(
        parallel_slots=3,
        ctx_size=24576,
        per_slot_limit=24576,
        scheduler_mode="dynamic_pooled",
    )

    # Slot 1 runs active EXECUTIVE (6,000 KV)
    s1_holder = await q.acquire_slot(
        id_slot=1,
        priority=PRIORITY_EXECUTIVE,
        prompt_tokens=5000,
        output_tokens=1000,
        template_overhead=0,
        preempt_policy="non_preemptible",
        requester="exec_current",
        track_task_ownership=False,
    )
    q.mark_reservation_active(s1_holder)

    # Higher-priority H (PRIORITY_EXECUTIVE=20, pinned Slot 1, min=12,000) queues
    h_task = asyncio.create_task(
        q.acquire_slot(
            id_slot=1,
            priority=PRIORITY_EXECUTIVE,
            prompt_tokens=11000,
            min_prompt_tokens=11000,
            output_tokens=1000,
            template_overhead=0,
            preempt_policy="non_preemptible",
            requester="exec_high_waiter",
            track_task_ownership=False,
        )
    )
    await asyncio.sleep(0.01)
    assert not h_task.done()

    # Lower-priority non_preemptible L (PRIORITY_EXECUTIVE_ASYNC=22, unpinned, min=3,000, desired=16,000)
    # backfills while Slot 1 is busy. Its grant MUST be capped so H still gets >= 12,000 when Slot 1 frees!
    low_res = await q.acquire_slot(
        id_slot=None,
        priority=PRIORITY_EXECUTIVE_ASYNC,
        prompt_tokens=15000,
        min_prompt_tokens=2000,
        output_tokens=1000,
        template_overhead=0,
        preempt_policy="non_preemptible",
        requester="exec_low_backfill",
        track_task_ownership=False,
    )
    q.mark_reservation_active(low_res)
    assert low_res.id_slot != 1
    assert low_res.reserved_tokens <= 10016, (
        f"Backfill took {low_res.reserved_tokens} KV, starving queued high waiter H!"
    )

    # Release Slot 1 -> H MUST admit IMMEDIATELY even while non_preemptible L is still active!
    await q.release_slot(s1_holder, aborted=False, resident_tokens=0)
    h_res = await asyncio.wait_for(h_task, timeout=1.0)
    assert h_res.id_slot == 1
    assert h_res.reserved_tokens >= 12000

    await q.release_slot(h_res, aborted=False, resident_tokens=0)
    await q.release_slot(low_res, aborted=False, resident_tokens=0)


# ---------------------------------------------------------------------------
# REA2-05: acquire() fast-path prefer_full passes higher_waiters
# ---------------------------------------------------------------------------


async def test_rea2_05_acquire_fast_path_prefer_full_respects_higher_waiters() -> None:
    hooks = _RecordingHooks()
    # 3-slot pool with max_queue_depth=1: Slot 2 active (4,000), Slot 0 cached (4,000),
    # Slot 1 available (2,000 free).
    alloc = _make_allocator(
        scalar_pools=[ScalarPoolSpec(resource_id="kv", capacity=10000, unit_name="tokens")],
        unit_pools=[
            UnitPoolSpec(
                resource_id="slot",
                unit_ids=(0, 1, 2),
                coupled_scalar_pool="kv",
                proven_inplace_peak_bound=True,
                hooks=hooks,
            )
        ],
        max_queue_depth=1,
    )
    s0 = await alloc.acquire(
        AllocationRequest(
            requester="seed0",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot", pinned_unit=0, affinity_key="k0"),),
            scalar_demands=(ScalarDemand("kv", min_units=4000, desired_units=4000),),
            track_task_ownership=False,
        )
    )
    s0.mark_active()
    s0.set_release_disposition(
        aborted=False,
        cached_scalars={"kv": 4000},
        affinity_key="k0",
        cache_identity="id0",
        wipe_units=False,
    )
    await alloc.release(s0)

    # Active Slot 2 holds 4,000 KV (prio=25, graceful_yield: preemptible by H prio=20 after
    # grace so non_preempt=0, NOT preemptible by L prio=30!), leaving 2,000 free on Slot 1.
    h2 = await alloc.acquire(
        AllocationRequest(
            requester="hold2",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=25,
            unit_demands=(UnitDemand("slot", pinned_unit=2),),
            scalar_demands=(ScalarDemand("kv", min_units=4000, desired_units=4000),),
            preempt_policy="graceful_yield",
            track_task_ownership=False,
        )
    )
    h2.mark_active()

    # High waiter H pinned to Slot 0 needs 7,000 KV (> 6,000 free on warm reuse) -> queues
    # during 5s grace, filling max_queue_depth=1 (max_backfill for L is 10000 - 0 - 7000 = 3000)
    h_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="high_pinned0",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=20,
                unit_demands=(
                    UnitDemand(
                        "slot",
                        pinned_unit=0,
                        affinity_key="k0",
                        reuse_eligible=lambda cid: cid == "id0",
                    ),
                ),
                scalar_demands=(ScalarDemand("kv", min_units=7000, desired_units=7000),),
                preempt_lower_priority=True,
                drain_grace_ms=5000.0,
            )
        )
    )
    await asyncio.sleep(0.01)
    assert not h_task.done()

    # Lower unpinned prefer_full request L (min=1000, desired=5000, preempt_lower_priority=True)
    # arrives when queue is FULL (max_queue_depth=1). Because higher_waiters=self._waiters is
    # passed in acquire(), L recognizes desired=5000 is unreachable without violating H's pinned
    # Slot 0 / backfill cap, and immediately admits elastically on Slot 1 (2,000 KV) instead of
    # raising AllocatorQueueFullError!
    low_lease = await alloc.acquire(
        AllocationRequest(
            requester="low_prefer_full",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=30,
            unit_demands=(UnitDemand("slot", pinned_unit=None),),
            scalar_demands=(ScalarDemand("kv", min_units=1000, desired_units=5000),),
            allocation_preference="prefer_full",
            preempt_lower_priority=True,
            track_task_ownership=False,
        )
    )
    assert low_lease.assigned_unit("slot") == 1
    assert low_lease.granted_scalar("kv") == 2000
    assert hooks.evict_calls == []

    # Cleanup
    low_lease.set_release_disposition(aborted=False, cached_scalars={}, wipe_units=True)
    await alloc.release(low_lease)
    h2.set_release_disposition(aborted=False, cached_scalars={}, wipe_units=True)
    await alloc.release(h2)
    hl = await asyncio.wait_for(h_task, timeout=1.0)
    hl.set_release_disposition(aborted=False, cached_scalars={}, wipe_units=True)
    await alloc.release(hl)


# ---------------------------------------------------------------------------
# REA2-06: Multi-unit release validator flip sweep & per-pool backend epochs
# ---------------------------------------------------------------------------


async def test_rea2_06a_multi_unit_release_sweeps_earlier_unit_on_validate_context_flip() -> None:
    hooks1 = _RecordingHooks()
    hooks2 = _RecordingHooks()
    alloc = _make_allocator(
        scalar_pools=[
            ScalarPoolSpec(resource_id="s1", capacity=5000, unit_name="tokens"),
            ScalarPoolSpec(resource_id="s2", capacity=5000, unit_name="tokens"),
        ],
        unit_pools=[
            UnitPoolSpec(
                resource_id="u1",
                unit_ids=(0,),
                coupled_scalar_pool="s1",
                proven_inplace_peak_bound=True,
                hooks=hooks1,
            ),
            UnitPoolSpec(
                resource_id="u2",
                unit_ids=(0,),
                coupled_scalar_pool="s2",
                proven_inplace_peak_bound=True,
                hooks=hooks2,
            ),
        ],
    )

    invalidated = {"flag": False}

    def _val() -> InterruptionCause | None:
        return InterruptionCause.PRIVACY_INVALIDATION if invalidated["flag"] else None

    # Flip validate_context (WITHOUT calling invalidate_scopes!) while u2 awaits eviction
    def _on_u2_evict(_uid: UnitId, _epoch: int) -> None:
        invalidated["flag"] = True

    hooks2.evict_callback = _on_u2_evict

    lease = await alloc.acquire(
        AllocationRequest(
            requester="multi",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("u1", pinned_unit=0), UnitDemand("u2", pinned_unit=0)),
            scalar_demands=(
                ScalarDemand("s1", min_units=1000, desired_units=1000),
                ScalarDemand("s2", min_units=1000, desired_units=1000),
            ),
            validate_context=_val,
        )
    )
    lease.mark_active()
    # Retain cache on s1/u1, wipe s2/u2 (triggers u2 evict await during which validator flips!)
    lease.set_release_disposition(
        aborted=False,
        cached_scalars={"s1": 1000},
        wipe_units=False,
    )
    await alloc.release(lease)

    assert len(hooks2.evict_calls) == 1
    assert len(hooks1.evict_calls) == 1, "Post-loop sweep failed to erase u1 on validator flip!"
    assert alloc._unit_pools["u1"].units[0].state == "available"
    assert alloc._unit_pools["u1"].units[0].scalar_charge == 0


async def test_rea2_06b_multi_backend_lease_tracks_per_unit_pool_backend_epochs() -> None:
    hooks1 = _RecordingHooks()
    hooks2 = _RecordingHooks()
    alloc = _make_allocator(
        scalar_pools=[
            ScalarPoolSpec(resource_id="s1", capacity=5000, unit_name="tokens"),
            ScalarPoolSpec(resource_id="s2", capacity=5000, unit_name="tokens"),
        ],
        unit_pools=[
            UnitPoolSpec(
                resource_id="u1",
                unit_ids=(0,),
                coupled_scalar_pool="s1",
                backend_id="backend_a",
                proven_inplace_peak_bound=True,
                hooks=hooks1,
            ),
            UnitPoolSpec(
                resource_id="u2",
                unit_ids=(0,),
                coupled_scalar_pool="s2",
                backend_id="backend_b",
                proven_inplace_peak_bound=True,
                hooks=hooks2,
            ),
        ],
    )

    # Bump backend_a's epoch before acquiring so backend_a (epoch 2) != backend_b (epoch 1)
    alloc.handle_backend_restart(backend_id="backend_a")
    assert alloc.backend_epoch("backend_a") == 2
    assert alloc.backend_epoch("backend_b") == 1

    lease = await alloc.acquire(
        AllocationRequest(
            requester="multi_backend",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("u1", pinned_unit=0), UnitDemand("u2", pinned_unit=0)),
            scalar_demands=(
                ScalarDemand("s1", min_units=1000, desired_units=1000),
                ScalarDemand("s2", min_units=1000, desired_units=1000),
            ),
        )
    )
    assert lease.backend_epoch_for("u1") == 2
    assert lease.backend_epoch_for("u2") == 1
    lease.mark_active()
    lease.set_release_disposition(aborted=False, cached_scalars={}, wipe_units=True)
    await alloc.release(lease)

    # Both backends must have received evict_cached_unit with their OWN epoch!
    assert hooks1.evict_calls == [(0, 2)]
    assert hooks2.evict_calls == [(0, 1)]


# ---------------------------------------------------------------------------
# REA2-07: PerceptionTurn pub_slot aborts cleanly on invalidation/turn_abort
# ---------------------------------------------------------------------------


async def test_rea2_07_perception_pub_slot_invalidation_returns_none_before_oob_and_exec(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = load_config("config", profile_override="profile_a_4090_moe")
    slots_checked = 0

    class _FakeLiveTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            nonlocal slots_checked
            if request.url.path == "/slots":
                slots_checked += 1
                return httpx.Response(
                    200, json=[{"id": i, "is_processing": False} for i in range(3)]
                )
            if request.url.path.startswith("/slots/"):
                return httpx.Response(200, json={"id_slot": 0, "n_erased": 1})
            return httpx.Response(200, json={})

    client = LlamaServerClient(
        base_url="http://fake-live-rea207.local",
        transport=_FakeLiveTransport(),
    )
    async with CognitiveEngine(
        db_path=tmp_path / "rea207.db",
        config=cfg,
        llama_client=client,
        embedder=HashMockEmbedder(),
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
        # Seed both a private watch (triggers stage2_saw_private_watches) AND a public watch
        # so PerceptionTurn takes the public room path and runs pub_slot re-parse!
        await engine.agenda.add_watch_item(
            WatchItem(
                owner_person_id="alice",
                visibility_scope="private:alice",
                delivery_policy="private_dm_only",
                description="Private watch about thermostat",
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
                description="Public watch about thermostat",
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

        # Force Stage 1 to ENGAGE and bypass live tokenization for deterministic prompt sizing
        async def _fake_tokenize(*_args: Any, **_kwargs: Any) -> tuple[int, str]:
            return 300, "rendered"

        monkeypatch.setattr(client, "count_rendered_tokens_strict", _fake_tokenize)

        async def _fake_micro_evaluate(*_args: Any, **_kwargs: Any) -> MicroGateOutput:
            return MicroGateOutput(
                result=MicroGateResult(
                    decision="E",
                    prob_silent=0.05,
                    prob_note=0.05,
                    prob_engage=0.90,
                    triggered_by="logprob_gate",
                    latency_ms=5,
                ),
                stage1_messages=[
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "Did someone adjust the thermostat?"},
                ],
                matched_watch_items=(),
                timings=LlamaTimings(prompt_n=250, cache_n=0, predicted_n=1, wall_ms=5.0),
            )

        monkeypatch.setattr(engine.micro_gate, "evaluate", _fake_micro_evaluate)

        parse_calls = 0

        async def _fake_parse(*_args: Any, **_kwargs: Any) -> FullParseLLMOutput:
            nonlocal parse_calls
            parse_calls += 1
            # Return memory_queries so PerceptionTurn enters the pub_slot re-parse path
            return FullParseLLMOutput(
                target_kind="self",
                target_name=None,
                intent=IntentType.QUESTION,
                complexity_hint="trivial",
                fact_worthiness="low",
                topic_summary="thermostat",
                memory_queries=["thermostat history"],
                matched_watch_indices=[1],
            )

        monkeypatch.setattr(engine.full_parser, "parse", _fake_parse)

        # Track whether OOB emission or ExecutiveTurn.first_pass ever get called!
        oob_called = False
        exec_called = False

        async def _spy_oob(*_args: Any, **_kwargs: Any) -> Any:
            nonlocal oob_called
            oob_called = True

        async def _spy_exec(*_args: Any, **_kwargs: Any) -> Any:
            nonlocal exec_called
            exec_called = True

        monkeypatch.setattr(engine._perception._watch_lane, "emit_out_of_band", _spy_oob)
        monkeypatch.setattr(engine._executive_turn, "first_pass", _spy_exec)

        pub_called = False

        async def _fake_parse_public(*_args: Any, **_kwargs: Any) -> FullParseLLMOutput:
            nonlocal pub_called
            pub_called = True
            # Simulate audience revision change mid-parse_public (AUTH_REVOCATION)!
            engine.configure_stream(
                "room:shared",
                audience_mode="complete_member_list",
                known_audience_ids=("alice", "bob", "charlie"),
            )
            return FullParseLLMOutput(
                target_kind="self",
                target_name=None,
                intent=IntentType.QUESTION,
                complexity_hint="trivial",
                fact_worthiness="low",
                topic_summary="thermostat",
                memory_queries=["public thermostat"],
            )

        monkeypatch.setattr(engine.full_parser, "parse_public", _fake_parse_public)

        percept = Percept(
            timestamp=now,
            stream_id="room:shared",
            modality=Modality.TEXT,
            source=SourceHint(channel="cli_sim", external_id="bob", display_name="Bob"),
            content="Did someone adjust the thermostat?",
            signals=AttentionSignals(direct_mention=False),
        )
        await engine.handle_percept(percept)

        assert parse_calls == 1, "Expected Stage 2 private-watch parse before pub_slot"
        assert pub_called, "Expected PerceptionTurn to execute pub_slot re-parse"
        assert slots_checked >= 1, "Expected aborted pub_slot to trigger /slots idle confirmation"
        assert not oob_called, "pub_slot invalidation must return None BEFORE emit_out_of_band!"
        assert not exec_called, "pub_slot invalidation must return None BEFORE ExecutiveTurn!"

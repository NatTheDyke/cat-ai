"""
Regression tests for Fresh-Eyes Re-Audit 4 findings (`REA4-01`..`REA4-07`, `a1e2400..2002fce`).

Covers:
- REA4-01: Warm-reused `"reserved"` and `"active"` slots inherit prior cached `scope_tags`
  and fail closed across `invalidate_scopes()`, Checkpoint 2, `_mark_lease_active()`, and
  `release()` (plus monotonic `_invalidation_seq` preventing cross-tag epoch aliasing).
- REA4-02: `_non_preemptible_*_usage_by_class` counts un-evictable idle `"cached"` slots
  when `hw.request.preempt_lower_priority == False` on both scalar and unit pools.
- REA4-03: In-flight `"evicting"` slots are accounted for in `_plan_reclaim_or_preempt`,
  preventing warm-cache self-eviction (`REA3-04`) and spurious `hard_abort` of active leases (`H3`).
- REA4-04: Synchronous (`hooks=None`) evictions inside `_dispatch_waiters()` and `_grace_fire()`
  immediately re-dispatch and admit queued waiters without deadlocking.
- REA4-05: External `asyncio.CancelledError` arriving during `acquire()` wait-task teardown
  is never swallowed, rolls back any granted unstarted lease, and propagates cancellation cleanly.
- REA4-06: `shrink_lease_scalar()` while `"reserved"` enforces `previous_cached_snapshot[6]`
  as a minimum physical floor (`P2-C2`).
- REA4-07: `halt_pool()` cancels armed grace timers and fails halted waiters immediately;
  `_grace_fire()` checks `validate_context` / `invalidation_event` before `abort_event` (`H4`)
  and guards against halted pools.
"""

from __future__ import annotations

import asyncio

import pytest

from cat_ai.runtime.inference_queue import CacheEligibilityIdentity, InferenceQueue
from cat_ai.runtime.resource_allocator import (
    AllocationRequest,
    ClassReserve,
    InterruptionCause,
    LeaseAbortedError,
    PoolReconciliationHaltedError,
    PriorityResourceAllocator,
    ScalarDemand,
    ScalarPoolSpec,
    SchedulingClass,
    UnitDemand,
    UnitId,
    UnitPoolSpec,
)

pytestmark = pytest.mark.asyncio


class _GatedHooks:
    """Async lifecycle hooks with optional per-unit eviction gate."""

    def __init__(self, *, gated_units: set[UnitId] | None = None) -> None:
        self.confirm_calls: list[tuple[UnitId, int]] = []
        self.evict_calls: list[tuple[UnitId, int]] = []
        self.gated_units: set[UnitId] = set(gated_units or ())
        self.evict_started: dict[UnitId, asyncio.Event] = {
            u: asyncio.Event() for u in self.gated_units
        }
        self.evict_release: dict[UnitId, asyncio.Event] = {
            u: asyncio.Event() for u in self.gated_units
        }

    async def confirm_unit_released(
        self, unit_id: UnitId, *, timeout_sec: float, backend_epoch: int
    ) -> tuple[bool, float]:
        self.confirm_calls.append((unit_id, backend_epoch))
        return True, 0.5

    async def evict_cached_unit(
        self, unit_id: UnitId, *, timeout_sec: float, backend_epoch: int
    ) -> tuple[bool, float]:
        self.evict_calls.append((unit_id, backend_epoch))
        if unit_id in self.gated_units:
            self.evict_started[unit_id].set()
            await self.evict_release[unit_id].wait()
        return True, 0.5


def _make_alloc(
    *,
    scalar_pools: list[ScalarPoolSpec],
    unit_pools: list[UnitPoolSpec],
) -> PriorityResourceAllocator:
    alloc = PriorityResourceAllocator()
    for sp in scalar_pools:
        alloc.register_scalar_pool(sp)
    for up in unit_pools:
        alloc.register_unit_pool(up)
    return alloc


# ---------------------------------------------------------------------------
# REA4-01: Warm-reused slot prior-cache scope invalidation & propagation
# ---------------------------------------------------------------------------


async def test_rea4_01a_warm_reused_reserved_slot_fails_closed_on_prior_scope_invalidation() -> (
    None
):
    hooks = _GatedHooks()
    alloc = _make_alloc(
        scalar_pools=[ScalarPoolSpec(resource_id="kv", capacity=10000)],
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

    # Path 1: Immediate warm-reuse ("reserved") -> invalidate prior scope -> mark_active() fails!
    l1 = await alloc.acquire(
        AllocationRequest(
            requester="turn1",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot", pinned_unit=0, affinity_key="room1"),),
            scalar_demands=(ScalarDemand("kv", min_units=2000, desired_units=2000),),
            scope_tags=frozenset({"stream:room1", "src:secret_ev1"}),
            track_task_ownership=False,
        )
    )
    l1.mark_active()
    l1.set_release_disposition(
        aborted=False,
        cached_scalars={"kv": 2000},
        affinity_key="room1",
        cache_identity="cid_room1",
        wipe_units=False,
    )
    await alloc.release(l1)

    l2 = await alloc.acquire(
        AllocationRequest(
            requester="turn2",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(
                UnitDemand(
                    "slot",
                    pinned_unit=0,
                    affinity_key="room1",
                    reuse_eligible=lambda cid: cid == "cid_room1",
                ),
            ),
            scalar_demands=(ScalarDemand("kv", min_units=2000, desired_units=2000),),
            scope_tags=frozenset({"stream:room1", "src:clean_ev2"}),
            track_task_ownership=False,
        )
    )
    assert alloc._unit_pools["slot"].units[0].state == "reserved"

    # Purge secret_ev1 while L2 is still "reserved" (even with signal_active=False!)
    alloc.invalidate_scopes(
        scope_tags=frozenset({"src:secret_ev1"}),
        cause=InterruptionCause.PRIVACY_INVALIDATION,
        signal_active=False,
        evict_cached=True,
    )
    assert l2.cache_invalidated is True

    # mark_active() MUST fail closed instead of dispatching L2 onto purged KV!
    with pytest.raises(LeaseAbortedError) as exc_info:
        l2.mark_active()
    assert exc_info.value.cause == InterruptionCause.PRIVACY_INVALIDATION

    # Releasing L2 MUST erase backend KV (never retain as cached)
    l2.set_release_disposition(
        aborted=False,
        cached_scalars={"kv": 2000},
        affinity_key="room1",
        cache_identity="cid_room1",
        wipe_units=False,
    )
    await alloc.release(l2)
    assert hooks.evict_calls == [(0, 1)]
    assert alloc._unit_pools["slot"].units[0].state == "available"

    # Path 2: Queued warm-reuse granted at dispatch -> prior scope invalidated before Checkpoint 2!
    hooks.evict_calls.clear()
    ep_s2 = alloc.scope_invalidation_epoch(frozenset({"stream:room1", "src:secret_ev2"}))
    l3 = await alloc.acquire(
        AllocationRequest(
            requester="turn3",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot", pinned_unit=0, affinity_key="room1"),),
            scalar_demands=(ScalarDemand("kv", min_units=2000, desired_units=2000),),
            birth_invalidation_epoch=ep_s2,
            scope_tags=frozenset({"stream:room1", "src:secret_ev2"}),
            track_task_ownership=False,
        )
    )
    l3.mark_active()
    l3.set_release_disposition(
        aborted=False,
        cached_scalars={"kv": 2000},
        affinity_key="room1",
        cache_identity="cid_room1",
        wipe_units=False,
    )
    await alloc.release(l3)

    blocker = await alloc.acquire(
        AllocationRequest(
            requester="blocker",
            scheduling_class=SchedulingClass.PERCEPTION,
            base_priority=10,
            unit_demands=(UnitDemand("slot", pinned_unit=1),),
            scalar_demands=(ScalarDemand("kv", min_units=8000, desired_units=8000),),
            preempt_policy="non_preemptible",
            track_task_ownership=False,
        )
    )
    blocker.mark_active()

    caller_abort = asyncio.Event()
    ep_clean3 = alloc.scope_invalidation_epoch(frozenset({"stream:room1", "src:clean_ev3"}))
    w_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="queued_turn4",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=20,
                unit_demands=(
                    UnitDemand(
                        "slot",
                        pinned_unit=0,
                        affinity_key="room1",
                        reuse_eligible=lambda cid: cid == "cid_room1",
                    ),
                ),
                scalar_demands=(ScalarDemand("kv", min_units=3000, desired_units=3000),),
                birth_invalidation_epoch=ep_clean3,
                scope_tags=frozenset({"stream:room1", "src:clean_ev3"}),
                abort_event=caller_abort,
            )
        )
    )
    await asyncio.sleep(0.01)

    blocker.set_release_disposition(aborted=False, cached_scalars={}, wipe_units=True)
    await alloc.release(blocker)
    # Invalidate prior secret_ev2 BEFORE w_task resumes at Checkpoint 2!
    alloc.invalidate_scopes(
        scope_tags=frozenset({"src:secret_ev2"}),
        cause=InterruptionCause.PRIVACY_INVALIDATION,
        signal_active=False,
        evict_cached=True,
    )

    with pytest.raises(LeaseAbortedError) as exc2:
        await w_task
    assert exc2.value.cause == InterruptionCause.PRIVACY_INVALIDATION
    assert not caller_abort.is_set()
    await asyncio.sleep(0.02)
    assert any(uid == 0 for uid, _ in hooks.evict_calls)
    assert alloc._unit_pools["slot"].units[0].state == "available"


async def test_rea4_01b_warm_reused_active_and_post_release_propagate_prior_scope_tags() -> None:
    hooks = _GatedHooks()
    alloc = _make_alloc(
        scalar_pools=[ScalarPoolSpec(resource_id="kv", capacity=10000)],
        unit_pools=[
            UnitPoolSpec(
                resource_id="slot",
                unit_ids=(0,),
                coupled_scalar_pool="kv",
                proven_inplace_peak_bound=True,
                hooks=hooks,
            )
        ],
    )

    # Bump an unrelated tag first to verify monotonic _invalidation_seq avoids epoch aliasing!
    alloc.invalidate_scopes(scope_tags=frozenset({"src:other_prior"}), evict_cached=False)

    # Turn 1 caches Slot 0 with src:secret_ev1
    t1_tags = frozenset({"stream:room1", "src:secret_ev1"})
    l1 = await alloc.acquire(
        AllocationRequest(
            requester="t1",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot", pinned_unit=0, affinity_key="room1"),),
            scalar_demands=(ScalarDemand("kv", min_units=2000, desired_units=2000),),
            birth_invalidation_epoch=alloc.scope_invalidation_epoch(t1_tags),
            scope_tags=t1_tags,
            track_task_ownership=False,
        )
    )
    l1.mark_active()
    l1.set_release_disposition(
        aborted=False,
        cached_scalars={"kv": 2000},
        affinity_key="room1",
        cache_identity="cid_room1",
        wipe_units=False,
    )
    await alloc.release(l1)

    # Turn 2 warm-reuses Slot 0 cleanly with src:clean_ev2 and retains cache on release
    t2_tags = frozenset({"stream:room1", "src:clean_ev2"})
    l2 = await alloc.acquire(
        AllocationRequest(
            requester="t2",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(
                UnitDemand(
                    "slot",
                    pinned_unit=0,
                    affinity_key="room1",
                    reuse_eligible=lambda cid: cid == "cid_room1",
                ),
            ),
            scalar_demands=(ScalarDemand("kv", min_units=2000, desired_units=2000),),
            birth_invalidation_epoch=alloc.scope_invalidation_epoch(t2_tags),
            scope_tags=t2_tags,
            track_task_ownership=False,
        )
    )
    l2.mark_active()
    l2.set_release_disposition(
        aborted=False,
        cached_scalars={"kv": 2000},
        affinity_key="room1",
        cache_identity="cid_room1",
        wipe_units=False,
    )
    await alloc.release(l2)
    assert alloc._unit_pools["slot"].units[0].state == "cached"

    # Purging Turn 1's src:secret_ev1 MUST still match and evict Slot 0!
    tasks = alloc.invalidate_scopes(
        scope_tags=frozenset({"src:secret_ev1"}),
        cause=InterruptionCause.PRIVACY_INVALIDATION,
        evict_cached=True,
    )
    assert len(tasks) == 1
    await asyncio.gather(*tasks)
    assert hooks.evict_calls == [(0, 1)]
    assert alloc._unit_pools["slot"].units[0].state == "available"


# ---------------------------------------------------------------------------
# REA4-02: Un-evictable cached slots prevent backfill starvation when not hw.preempt
# ---------------------------------------------------------------------------


async def test_rea4_02a_un_evictable_cached_slot_prevents_scalar_backfill_starvation() -> None:
    alloc = _make_alloc(
        scalar_pools=[ScalarPoolSpec(resource_id="kv", capacity=10000)],
        unit_pools=[
            UnitPoolSpec(
                resource_id="slot",
                unit_ids=(0, 1, 2),
                coupled_scalar_pool="kv",
                proven_inplace_peak_bound=True,
            )
        ],
    )

    # Slot 0 cached (4,000 KV)
    s0 = await alloc.acquire(
        AllocationRequest(
            requester="s0",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=30,
            unit_demands=(UnitDemand("slot", pinned_unit=0),),
            scalar_demands=(ScalarDemand("kv", min_units=4000, desired_units=4000),),
            track_task_ownership=False,
        )
    )
    s0.mark_active()
    s0.set_release_disposition(aborted=False, cached_scalars={"kv": 4000}, wipe_units=False)
    await alloc.release(s0)

    # Slot 1 active s1 (2,000 KV, non_preemptible); Slot 2 available
    s1 = await alloc.acquire(
        AllocationRequest(
            requester="s1",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot", pinned_unit=1),),
            scalar_demands=(ScalarDemand("kv", min_units=2000, desired_units=2000),),
            preempt_policy="non_preemptible",
            track_task_ownership=False,
        )
    )
    s1.mark_active()

    # H (pinned Slot 1, min=6,000, preempt_lower_priority=False) queues
    h_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="h_no_preempt",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=20,
                unit_demands=(UnitDemand("slot", pinned_unit=1),),
                scalar_demands=(ScalarDemand("kv", min_units=6000, desired_units=6000),),
                preempt_lower_priority=False,
            )
        )
    )
    await asyncio.sleep(0.01)

    # Lower backfiller L (min=3,000, desired=4,000) MUST NOT backfill onto Slot 2 while
    # Slot 0 (4,000) stays cached (since H cannot evict Slot 0 and would starve on s1 release)!
    l_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="l_backfill",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(UnitDemand("slot", pinned_unit=None),),
                scalar_demands=(ScalarDemand("kv", min_units=3000, desired_units=4000),),
                preempt_policy="hard_abort",
                preempt_lower_priority=True,
                timeout_sec=1.0,
            )
        )
    )
    await asyncio.sleep(0.02)
    # L may get in only by evicting Slot 0 itself (H then still has 10,000 - 4,000 = 6,000).
    assert l_task.done()
    assert alloc._unit_pools["slot"].units[0].state != "cached", (
        "Backfiller admitted while Slot 0 stayed cached!"
    )

    # Releasing s1 admits H immediately!
    s1.set_release_disposition(aborted=False, cached_scalars={}, wipe_units=True)
    await alloc.release(s1)
    hl = await asyncio.wait_for(h_task, timeout=1.0)
    assert hl.assigned_unit("slot") == 1

    hl.set_release_disposition(aborted=False, cached_scalars={}, wipe_units=True)
    await alloc.release(hl)
    ll = await asyncio.wait_for(l_task, timeout=1.0)
    ll.set_release_disposition(aborted=False, cached_scalars={}, wipe_units=True)
    await alloc.release(ll)


async def test_rea4_02b_un_evictable_cached_slot_prevents_unit_backfill_starvation() -> None:
    alloc = _make_alloc(
        scalar_pools=[ScalarPoolSpec(resource_id="kv", capacity=20000)],
        unit_pools=[
            UnitPoolSpec(
                resource_id="slot",
                unit_ids=(0, 1, 2),
                coupled_scalar_pool="kv",
                proven_inplace_peak_bound=True,
                reserves=(ClassReserve(SchedulingClass.PERCEPTION, 1),),
            )
        ],
    )

    # Slot 0 cached WORKER
    s0 = await alloc.acquire(
        AllocationRequest(
            requester="s0",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=30,
            unit_demands=(UnitDemand("slot", pinned_unit=0),),
            scalar_demands=(ScalarDemand("kv", min_units=1000, desired_units=1000),),
            track_task_ownership=False,
        )
    )
    s0.mark_active()
    s0.set_release_disposition(aborted=False, cached_scalars={"kv": 1000}, wipe_units=False)
    await alloc.release(s0)

    # Slot 1 active PERCEPTION; Slot 2 available
    p1 = await alloc.acquire(
        AllocationRequest(
            requester="p1",
            scheduling_class=SchedulingClass.PERCEPTION,
            base_priority=10,
            unit_demands=(UnitDemand("slot", pinned_unit=1),),
            scalar_demands=(ScalarDemand("kv", min_units=1000, desired_units=1000),),
            preempt_policy="non_preemptible",
            track_task_ownership=False,
        )
    )
    p1.mark_active()

    # H (EXECUTIVE, pinned Slot 1, preempt_lower_priority=False) queues
    h_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="h_exec",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=20,
                unit_demands=(UnitDemand("slot", pinned_unit=1),),
                scalar_demands=(ScalarDemand("kv", min_units=1000, desired_units=1000),),
                preempt_lower_priority=False,
            )
        )
    )
    await asyncio.sleep(0.01)

    # L (WORKER) MUST NOT backfill onto Slot 2 while Slot 0 stays cached!
    l_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="l_worker",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(UnitDemand("slot", pinned_unit=None),),
                scalar_demands=(ScalarDemand("kv", min_units=1000, desired_units=1000),),
                preempt_policy="non_preemptible",
                preempt_lower_priority=False,
                timeout_sec=1.0,
            )
        )
    )
    await asyncio.sleep(0.02)
    assert not l_task.done(), "Unit backfiller admitted onto Slot 2 and starved H!"

    p1.set_release_disposition(aborted=False, cached_scalars={}, wipe_units=True)
    await alloc.release(p1)
    hl = await asyncio.wait_for(h_task, timeout=1.0)
    assert hl.assigned_unit("slot") == 1
    hl.set_release_disposition(aborted=False, cached_scalars={}, wipe_units=True)
    await alloc.release(hl)
    ll = await asyncio.wait_for(l_task, timeout=1.0)
    ll.set_release_disposition(aborted=False, cached_scalars={}, wipe_units=True)
    await alloc.release(ll)


# ---------------------------------------------------------------------------
# REA4-03: In-flight async "evicting" slots prevent warm self-evict & spurious hard_abort
# ---------------------------------------------------------------------------


async def test_rea4_03a_async_evicting_slot_preserves_warm_pinned_slot_without_self_eviction() -> (
    None
):
    hooks = _GatedHooks(gated_units={2})
    alloc = _make_alloc(
        scalar_pools=[
            ScalarPoolSpec(
                resource_id="kv",
                capacity=12000,
                reserves=(ClassReserve(SchedulingClass.EXECUTIVE, 4000),),
            )
        ],
        unit_pools=[
            UnitPoolSpec(
                resource_id="slot",
                unit_ids=(0, 1, 2, 3),
                coupled_scalar_pool="kv",
                proven_inplace_peak_bound=True,
                hooks=hooks,
            )
        ],
    )

    # Seed Slot 0 (WORKER 3500 warm pinned), Slot 1 (EXECUTIVE 3000 reserve-bound), Slot 2 (WORKER 1500)
    for uid, cls, prio, kv, cid in (
        (0, SchedulingClass.WORKER, 30, 3500, "w0_id"),
        (1, SchedulingClass.EXECUTIVE, 20, 3000, "e1_id"),
        (2, SchedulingClass.WORKER, 30, 1500, "w2_id"),
    ):
        s = await alloc.acquire(
            AllocationRequest(
                requester=f"seed{uid}",
                scheduling_class=cls,
                base_priority=prio,
                unit_demands=(UnitDemand("slot", pinned_unit=uid, affinity_key=f"a{uid}"),),
                scalar_demands=(ScalarDemand("kv", min_units=kv, desired_units=kv),),
                track_task_ownership=False,
            )
        )
        s.mark_active()
        s.set_release_disposition(
            aborted=False,
            cached_scalars={"kv": kv},
            affinity_key=f"a{uid}",
            cache_identity=cid,
            wipe_units=False,
        )
        await alloc.release(s)

    # Slot 3 active PERCEPTION (3,500 KV) -> warm_av for Slot 0 = 12000 - 4000 - 5000 = 3000 < 3500
    p3 = await alloc.acquire(
        AllocationRequest(
            requester="p3",
            scheduling_class=SchedulingClass.PERCEPTION,
            base_priority=10,
            unit_demands=(UnitDemand("slot", pinned_unit=3),),
            scalar_demands=(ScalarDemand("kv", min_units=3500, desired_units=3500),),
            preempt_policy="non_preemptible",
            track_task_ownership=False,
        )
    )
    p3.mark_active()

    w0_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="w0_warm",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(
                    UnitDemand(
                        "slot",
                        pinned_unit=0,
                        affinity_key="a0",
                        reuse_eligible=lambda cid: cid == "w0_id",
                    ),
                ),
                scalar_demands=(ScalarDemand("kv", min_units=2000, desired_units=2000),),
                preempt_lower_priority=True,
                timeout_sec=1.0,
            )
        )
    )
    await asyncio.wait_for(hooks.evict_started[2].wait(), timeout=1.0)
    # Trigger an extra _dispatch_waiters() pass while Slot 2 is mid-eviction!
    alloc._dispatch_waiters()
    await asyncio.sleep(0.01)

    # ONLY Slot 2 may be evicted; Slot 0's warm cache MUST remain intact!
    assert hooks.evict_calls == [(2, 1)], f"Warm Slot 0 self-evicted: {hooks.evict_calls}"
    assert alloc._unit_pools["slot"].units[0].state == "cached"

    hooks.evict_release[2].set()
    w0 = await asyncio.wait_for(w0_task, timeout=1.0)
    assert w0.assigned_unit("slot") == 0
    assert hooks.evict_calls == [(2, 1)]

    w0.set_release_disposition(aborted=False, cached_scalars={}, wipe_units=True)
    await alloc.release(w0)
    p3.set_release_disposition(aborted=False, cached_scalars={}, wipe_units=True)
    await alloc.release(p3)


async def test_rea4_03b_async_evicting_slot_prevents_spurious_hard_abort_of_active_lease() -> None:
    hooks = _GatedHooks(gated_units={2})
    alloc = _make_alloc(
        scalar_pools=[ScalarPoolSpec(resource_id="kv", capacity=10000)],
        unit_pools=[
            UnitPoolSpec(
                resource_id="slot",
                unit_ids=(0, 1, 2),
                coupled_scalar_pool="kv",
                proven_inplace_peak_bound=True,
                hooks=hooks,
            )
        ],
    )

    for uid, kv in ((0, 4000), (2, 2000)):
        s = await alloc.acquire(
            AllocationRequest(
                requester=f"seed{uid}",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=20,
                unit_demands=(UnitDemand("slot", pinned_unit=uid, affinity_key=f"a{uid}"),),
                scalar_demands=(ScalarDemand("kv", min_units=kv, desired_units=kv),),
                track_task_ownership=False,
            )
        )
        s.mark_active()
        s.set_release_disposition(
            aborted=False,
            cached_scalars={"kv": kv},
            affinity_key=f"a{uid}",
            cache_identity=f"cid{uid}",
            wipe_units=False,
        )
        await alloc.release(s)

    # Slot 1 active CONSOLIDATION (hard_abort, 4,000 KV)
    c1 = await alloc.acquire(
        AllocationRequest(
            requester="c1",
            scheduling_class=SchedulingClass.CONSOLIDATION,
            base_priority=40,
            unit_demands=(UnitDemand("slot", pinned_unit=1),),
            scalar_demands=(ScalarDemand("kv", min_units=4000, desired_units=4000),),
            preempt_policy="hard_abort",
            track_task_ownership=False,
        )
    )
    c1.mark_active()

    # EXECUTIVE pinned Slot 0 (min=6,000): evicting Slot 2 alone gives 6,000 -> MUST NOT abort c1!
    e_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="exec_pinned0",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=20,
                unit_demands=(
                    UnitDemand(
                        "slot",
                        pinned_unit=0,
                        affinity_key="a0",
                        reuse_eligible=lambda cid: cid == "cid0",
                    ),
                ),
                scalar_demands=(ScalarDemand("kv", min_units=6000, desired_units=6000),),
                preempt_lower_priority=True,
                timeout_sec=1.0,
            )
        )
    )
    await asyncio.wait_for(hooks.evict_started[2].wait(), timeout=1.0)
    # Extra dispatch while Slot 2 is "evicting" MUST STILL NOT preempt active CONSOLIDATION c1!
    alloc._dispatch_waiters()
    await asyncio.sleep(0.01)
    assert not c1.preempt_event.is_set(), "Spurious hard_abort while idle Slot 2 was evicting!"

    hooks.evict_release[2].set()
    el = await asyncio.wait_for(e_task, timeout=1.0)
    assert el.assigned_unit("slot") == 0
    assert not c1.preempt_event.is_set()

    el.set_release_disposition(aborted=False, cached_scalars={}, wipe_units=True)
    await alloc.release(el)
    c1.set_release_disposition(aborted=False, cached_scalars={}, wipe_units=True)
    await alloc.release(c1)


# ---------------------------------------------------------------------------
# REA4-04: Synchronous (hooks=None) eviction inside _dispatch_waiters / _grace_fire
# ---------------------------------------------------------------------------


async def test_rea4_04_hooks_none_eviction_inside_dispatch_waiters_and_grace_fire_never_deadlocks() -> (
    None
):
    # 1. InferenceQueue (hooks=None): L1 releases Slot 0 with cached KV while W waits on Slot 0
    q = InferenceQueue(
        parallel_slots=2,
        ctx_size=24576,
        per_slot_limit=24576,
        scheduler_mode="dynamic_pooled",
    )
    l1 = await q.acquire_slot(
        id_slot=0,
        priority=20,
        prompt_tokens=5000,
        output_tokens=1000,
        template_overhead=0,
        prefix_key="stream:a",
        requester="l1",
        track_task_ownership=False,
    )
    q.mark_reservation_active(l1)

    w_task = asyncio.create_task(
        q.acquire_slot(
            id_slot=0,
            priority=20,
            prompt_tokens=5000,
            output_tokens=1000,
            template_overhead=0,
            prefix_key="stream:b",
            cache_identity=CacheEligibilityIdentity(
                stream_id="stream:b",
                audience_revision=1,
                allowed_scopes=("household",),
                capture_policy="normal",
                invalidation_epoch=0,
            ),
            timeout_sec=1.0,
            requester="w_diff_stream",
        )
    )
    await asyncio.sleep(0.01)
    assert not w_task.done()

    # Release L1 retaining 6,000 cached KV -> _dispatch_waiters must synchronously evict and admit W!
    await q.release_slot(
        l1,
        aborted=False,
        resident_tokens=6000,
        cache_identity=CacheEligibilityIdentity(
            stream_id="stream:a",
            audience_revision=1,
            allowed_scopes=("household",),
            capture_policy="normal",
            invalidation_epoch=0,
        ),
        wipe_on_release=False,
    )
    w_res = await asyncio.wait_for(w_task, timeout=1.0)
    assert w_res.id_slot == 0
    await q.release_slot(w_res, aborted=False, resident_tokens=0)

    # 2. Pure allocator with proven_inplace_peak_bound=False & hooks=None
    alloc = _make_alloc(
        scalar_pools=[ScalarPoolSpec(resource_id="kv", capacity=10000)],
        unit_pools=[
            UnitPoolSpec(
                resource_id="slot",
                unit_ids=(0,),
                coupled_scalar_pool="kv",
                proven_inplace_peak_bound=False,
                hooks=None,
            )
        ],
    )
    a1 = await alloc.acquire(
        AllocationRequest(
            requester="a1",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot", pinned_unit=0),),
            scalar_demands=(ScalarDemand("kv", min_units=6000, desired_units=6000),),
            track_task_ownership=False,
        )
    )
    a1.mark_active()
    w2_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="w2",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=20,
                unit_demands=(UnitDemand("slot", pinned_unit=0),),
                scalar_demands=(ScalarDemand("kv", min_units=6000, desired_units=6000),),
                timeout_sec=1.0,
            )
        )
    )
    await asyncio.sleep(0.01)
    a1.set_release_disposition(aborted=False, cached_scalars={"kv": 6000}, wipe_units=False)
    await alloc.release(a1)
    w2 = await asyncio.wait_for(w2_task, timeout=1.0)
    assert w2.assigned_unit("slot") == 0
    await alloc.release(w2)


# ---------------------------------------------------------------------------
# REA4-05: External CancelledError during acquire() wait-task teardown
# ---------------------------------------------------------------------------


async def test_rea4_05_outer_cancellation_during_wait_task_teardown_rolls_back_and_propagates() -> (
    None
):
    loop = asyncio.get_running_loop()
    for hops in range(7):
        alloc = _make_alloc(
            scalar_pools=[ScalarPoolSpec(resource_id="kv", capacity=10000)],
            unit_pools=[
                UnitPoolSpec(
                    resource_id="slot",
                    unit_ids=(0,),
                    coupled_scalar_pool="kv",
                    proven_inplace_peak_bound=True,
                )
            ],
        )
        blocker = await alloc.acquire(
            AllocationRequest(
                requester="blocker",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=20,
                unit_demands=(UnitDemand("slot", pinned_unit=0),),
                scalar_demands=(ScalarDemand("kv", min_units=5000, desired_units=5000),),
                track_task_ownership=False,
            )
        )
        blocker.mark_active()

        w_task = asyncio.create_task(
            alloc.acquire(
                AllocationRequest(
                    requester=f"w_hop_{hops}",
                    scheduling_class=SchedulingClass.EXECUTIVE,
                    base_priority=20,
                    unit_demands=(UnitDemand("slot", pinned_unit=0),),
                    scalar_demands=(ScalarDemand("kv", min_units=5000, desired_units=5000),),
                )
            )
        )
        await asyncio.sleep(0.01)

        cancel_issued = False

        def _schedule_cancel(remaining: int, task: asyncio.Task[object] = w_task) -> None:
            nonlocal cancel_issued
            if remaining <= 0:
                if not task.done():
                    cancel_issued = True
                    task.cancel()
            else:
                loop.call_soon(_schedule_cancel, remaining - 1, task)

        blocker.set_release_disposition(aborted=False, cached_scalars={}, wipe_units=True)
        await alloc.release(blocker)
        _schedule_cancel(hops)

        try:
            lease = await w_task
        except asyncio.CancelledError:
            # Cancelled cleanly -> ZERO leaked active leases!
            assert alloc.snapshot_state()["active_lease_count"] == 0
            assert alloc._unit_pools["slot"].units[0].state == "available"
        else:
            # If cancel was issued while w_task was still suspended inside acquire() teardown,
            # acquire() MUST NOT have swallowed CancelledError and returned a live lease!
            assert not cancel_issued, (
                f"acquire() swallowed outer CancelledError at hop={hops} and returned a live lease!"
            )
            await alloc.release(lease)


# ---------------------------------------------------------------------------
# REA4-06: shrink_lease_scalar() while "reserved" honors previous cached floor
# ---------------------------------------------------------------------------


async def test_rea4_06_shrink_lease_scalar_while_reserved_honors_previous_cached_floor() -> None:
    alloc = _make_alloc(
        scalar_pools=[ScalarPoolSpec(resource_id="kv", capacity=10000)],
        unit_pools=[
            UnitPoolSpec(
                resource_id="slot",
                unit_ids=(0, 1),
                coupled_scalar_pool="kv",
                proven_inplace_peak_bound=True,
            )
        ],
    )

    seed = await alloc.acquire(
        AllocationRequest(
            requester="seed",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot", pinned_unit=0, affinity_key="s0"),),
            scalar_demands=(ScalarDemand("kv", min_units=6000, desired_units=6000),),
            track_task_ownership=False,
        )
    )
    seed.mark_active()
    seed.set_release_disposition(
        aborted=False,
        cached_scalars={"kv": 6000},
        affinity_key="s0",
        cache_identity="id0",
        wipe_units=False,
    )
    await alloc.release(seed)

    warm = await alloc.acquire(
        AllocationRequest(
            requester="warm",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(
                UnitDemand(
                    "slot",
                    pinned_unit=0,
                    affinity_key="s0",
                    reuse_eligible=lambda cid: cid == "id0",
                ),
            ),
            scalar_demands=(ScalarDemand("kv", min_units=2000, desired_units=7000),),
            track_task_ownership=False,
        )
    )
    assert alloc._unit_pools["slot"].units[0].state == "reserved"
    assert warm.charged_scalar("kv") == 7000

    # Shrinking below previous_cached_snapshot[6] (6,000) while "reserved" must clamp at 6,000!
    warm.shrink_scalar("kv", 2000, min_occupied_floor=1)
    assert warm.charged_scalar("kv") == 6000
    assert alloc._unit_pools["slot"].units[0].scalar_charge == 6000

    # Once active (prior snapshot cleared), shrinking below 6,000 succeeds normally!
    warm.mark_active()
    warm.shrink_scalar("kv", 2000, min_occupied_floor=1)
    assert warm.charged_scalar("kv") == 2000
    await alloc.release(warm)


# ---------------------------------------------------------------------------
# REA4-07: halt_pool() cancels grace timers & _grace_fire() honors H4 precedence
# ---------------------------------------------------------------------------


async def test_rea4_07_halt_pool_and_grace_fire_precedence_and_halted_guard() -> None:
    # 1. External halt_pool() cancels grace timer and fails waiter with PoolReconciliationHaltedError
    alloc = _make_alloc(
        scalar_pools=[ScalarPoolSpec(resource_id="kv", capacity=10000)],
        unit_pools=[
            UnitPoolSpec(
                resource_id="slot",
                unit_ids=(0,),
                coupled_scalar_pool="kv",
                proven_inplace_peak_bound=True,
            )
        ],
    )
    gy = await alloc.acquire(
        AllocationRequest(
            requester="gy_victim",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=30,
            unit_demands=(UnitDemand("slot", pinned_unit=0),),
            scalar_demands=(ScalarDemand("kv", min_units=4000, desired_units=4000),),
            preempt_policy="graceful_yield",
            track_task_ownership=False,
        )
    )
    gy.mark_active()

    w_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="exec_halted",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=20,
                unit_demands=(UnitDemand("slot", pinned_unit=0),),
                scalar_demands=(ScalarDemand("kv", min_units=4000, desired_units=4000),),
                preempt_lower_priority=True,
                drain_grace_ms=40.0,
                timeout_sec=1.0,
            )
        )
    )
    await asyncio.sleep(0.01)
    alloc.halt_pool("kv", "external_audit_halt")

    with pytest.raises(PoolReconciliationHaltedError):
        await asyncio.wait_for(w_task, timeout=1.0)
    await asyncio.sleep(0.05)
    assert not gy.preempt_event.is_set(), "Victim was preempted after halt_pool()!"
    await alloc.release(gy)

    # 2. _grace_fire() H4 precedence: PRIVACY_INVALIDATION beats USER_CANCEL when both set!
    alloc2 = _make_alloc(
        scalar_pools=[ScalarPoolSpec(resource_id="kv", capacity=10000)],
        unit_pools=[
            UnitPoolSpec(
                resource_id="slot",
                unit_ids=(0,),
                coupled_scalar_pool="kv",
                proven_inplace_peak_bound=True,
            )
        ],
    )
    gy2 = await alloc2.acquire(
        AllocationRequest(
            requester="gy2",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=30,
            unit_demands=(UnitDemand("slot", pinned_unit=0),),
            scalar_demands=(ScalarDemand("kv", min_units=4000, desired_units=4000),),
            preempt_policy="graceful_yield",
            track_task_ownership=False,
        )
    )
    gy2.mark_active()

    abort_ev = asyncio.Event()
    inv_flag = {"bad": False}

    def _val() -> InterruptionCause | None:
        return InterruptionCause.PRIVACY_INVALIDATION if inv_flag["bad"] else None

    # Arm grace timer manually on a queued waiter (so acquire's abort_task doesn't preempt _grace_fire)
    w2_task = asyncio.create_task(
        alloc2.acquire(
            AllocationRequest(
                requester="w2_h4",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=20,
                unit_demands=(UnitDemand("slot", pinned_unit=0),),
                scalar_demands=(ScalarDemand("kv", min_units=4000, desired_units=4000),),
                preempt_lower_priority=True,
                drain_grace_ms=25.0,
                validate_context=_val,
                abort_event=abort_ev,
                timeout_sec=1.0,
            )
        )
    )
    await asyncio.sleep(0.005)
    inv_flag["bad"] = True
    abort_ev.set()

    with pytest.raises(LeaseAbortedError) as exc_h4:
        await asyncio.wait_for(w2_task, timeout=1.0)
    assert exc_h4.value.cause == InterruptionCause.PRIVACY_INVALIDATION
    await asyncio.sleep(0.04)
    assert not gy2.preempt_event.is_set()
    await alloc2.release(gy2)

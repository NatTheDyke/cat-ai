"""
Regression tests for Fresh-Eyes Re-Audit 5 findings (`REA5-01`..`REA5-03`, `a1e2400..1ea7c7b`).

Covers:
- REA5-01: Synchronous (`hooks=None`) eviction inside `_dispatch_waiters()` immediately restarts
  the pass from the highest-priority waiter so lower-priority waiters cannot steal capacity
  (preventing priority inversion, spurious `hard_abort`, and `prefer_full` `desired_units` theft).
- REA5-02: `H4` typed `InterruptionCause` preservation and `min(causes)` precedence across
  `_mark_lease_active()`, Checkpoint 2, `_grace_fire()`, and `_dispatch_waiters()`.
- REA5-03: Direct non-trivial `_grace_fire()` coverage for both `H4` cause precedence when
  `abort_event` + `validate_context` fire simultaneously and `hooks=None` synchronous eviction
  re-dispatch inside `_grace_fire()`.
"""

from __future__ import annotations

import asyncio
import time
from uuid import uuid4

import pytest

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
    _AllocatorWaiter,
)

pytestmark = pytest.mark.asyncio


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
# REA5-01: Synchronous eviction restarts _dispatch_waiters from highest priority
# ---------------------------------------------------------------------------


async def test_rea5_01a_hooks_none_sync_eviction_restarts_dispatch_no_inversion_or_spurious_preempt() -> (
    None
):
    alloc = _make_alloc(
        scalar_pools=[ScalarPoolSpec(resource_id="kv", capacity=10000)],
        unit_pools=[
            UnitPoolSpec(
                resource_id="slot",
                unit_ids=(0, 1, 2),
                coupled_scalar_pool="kv",
                proven_inplace_peak_bound=True,
                hooks=None,
            )
        ],
    )

    # Active CONSOLIDATION s1 (prio=40, hard_abort, 2,000 KV) on Slot 1
    s1 = await alloc.acquire(
        AllocationRequest(
            requester="s1_cons",
            scheduling_class=SchedulingClass.CONSOLIDATION,
            base_priority=40,
            unit_demands=(UnitDemand("slot", pinned_unit=1),),
            scalar_demands=(ScalarDemand("kv", min_units=2000, desired_units=2000),),
            preempt_policy="hard_abort",
            track_task_ownership=False,
        )
    )
    s1.mark_active()

    # Active s0 (5,500 KV) on Slot 0 -> will release as incompatible cached KV
    s0 = await alloc.acquire(
        AllocationRequest(
            requester="s0_exec",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot", pinned_unit=0, affinity_key="old"),),
            scalar_demands=(ScalarDemand("kv", min_units=5500, desired_units=5500),),
            preempt_policy="non_preemptible",
            track_task_ownership=False,
        )
    )
    s0.mark_active()

    # Queue H (EXECUTIVE, prio=20, min=5,000, incompatible with "old") and L (WORKER, prio=30, min=4,000)
    h_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="h_exec",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=20,
                unit_demands=(
                    UnitDemand(
                        "slot",
                        pinned_unit=None,
                        affinity_key="new",
                        reuse_eligible=lambda cid: cid == "cid_new",
                    ),
                ),
                scalar_demands=(ScalarDemand("kv", min_units=5000, desired_units=5000),),
                preempt_lower_priority=True,
                timeout_sec=1.0,
            )
        )
    )
    await asyncio.sleep(0.005)
    l_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="l_worker",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(UnitDemand("slot", pinned_unit=None),),
                scalar_demands=(ScalarDemand("kv", min_units=4000, desired_units=4000),),
                preempt_policy="non_preemptible",
                preempt_lower_priority=False,
                timeout_sec=1.0,
            )
        )
    )
    await asyncio.sleep(0.01)

    # Release s0 retaining 5,500 cached KV (incompatible with H):
    # H synchronously evicts Slot 0 (freeing 8,000 >= 5,000) and MUST claim it immediately
    # BEFORE L is evaluated — ZERO priority inversion and ZERO spurious hard_abort on s1!
    s0.set_release_disposition(
        aborted=False,
        cached_scalars={"kv": 5500},
        affinity_key="old",
        cache_identity="cid_old",
        wipe_units=False,
    )
    await alloc.release(s0)
    await asyncio.sleep(0.01)

    assert h_task.done(), "Higher-priority H was starved behind lower-priority L!"
    assert not l_task.done(), "Lower-priority L stole capacity freed by H!"
    assert not s1.preempt_event.is_set(), "Spurious hard_abort signaled on active s1!"

    hl = await h_task
    await alloc.release(hl)
    ll = await asyncio.wait_for(l_task, timeout=1.0)
    await alloc.release(ll)
    await alloc.release(s1)


async def test_rea5_01b_hooks_none_sync_eviction_prevents_prefer_full_desired_theft() -> None:
    alloc = _make_alloc(
        scalar_pools=[ScalarPoolSpec(resource_id="kv", capacity=10000)],
        unit_pools=[
            UnitPoolSpec(
                resource_id="slot",
                unit_ids=(0, 1, 2),
                coupled_scalar_pool="kv",
                proven_inplace_peak_bound=True,
                hooks=None,
            )
        ],
    )

    # Hold 7,000 KV on Slot 0 while active (only 3,000 < H.min=4,000 free -> H and L both queue!)
    s0 = await alloc.acquire(
        AllocationRequest(
            requester="s0",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot", pinned_unit=0, affinity_key="old"),),
            scalar_demands=(ScalarDemand("kv", min_units=7000, desired_units=7000),),
            preempt_policy="non_preemptible",
            track_task_ownership=False,
        )
    )
    s0.mark_active()

    # Queue H (prefer_full, min=4,000, desired=8,000, incompatible with "old") and L (min=4,000)
    h_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="h_prefer_full",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=20,
                unit_demands=(
                    UnitDemand(
                        "slot",
                        pinned_unit=None,
                        affinity_key="new",
                        reuse_eligible=lambda cid: cid == "cid_new",
                    ),
                ),
                scalar_demands=(ScalarDemand("kv", min_units=4000, desired_units=8000),),
                allocation_preference="prefer_full",
                preempt_lower_priority=True,
                timeout_sec=1.0,
            )
        )
    )
    await asyncio.sleep(0.005)
    assert not h_task.done()
    l_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="l_worker",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(UnitDemand("slot", pinned_unit=None),),
                scalar_demands=(ScalarDemand("kv", min_units=4000, desired_units=4000),),
                preempt_policy="non_preemptible",
                preempt_lower_priority=False,
                timeout_sec=1.0,
            )
        )
    )
    await asyncio.sleep(0.01)
    assert not l_task.done()

    s0.set_release_disposition(
        aborted=False,
        cached_scalars={"kv": 6000},
        affinity_key="old",
        cache_identity="cid_old",
        wipe_units=False,
    )
    await alloc.release(s0)
    await asyncio.sleep(0.01)

    hl = await asyncio.wait_for(h_task, timeout=1.0)
    assert hl.granted_scalar("kv") == 8000, (
        f"Lower waiter stole prefer_full desired_units: H got {hl.granted_scalar('kv')} < 8000!"
    )
    assert not l_task.done()

    await alloc.release(hl)
    ll = await asyncio.wait_for(l_task, timeout=1.0)
    await alloc.release(ll)


# ---------------------------------------------------------------------------
# REA5-02: H4 InterruptionCause preservation & min(causes) precedence
# ---------------------------------------------------------------------------


async def test_rea5_02a_mark_lease_active_preserves_backend_failure_and_auth_revocation() -> None:
    # 1. handle_backend_restart() on warm-reused "reserved" lease preserves BACKEND_FAILURE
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
    seed = await alloc.acquire(
        AllocationRequest(
            requester="seed",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot", pinned_unit=0, affinity_key="k0"),),
            scalar_demands=(ScalarDemand("kv", min_units=2000, desired_units=2000),),
            scope_tags=frozenset({"stream:r1", "src:e1"}),
            track_task_ownership=False,
        )
    )
    seed.mark_active()
    seed.set_release_disposition(
        aborted=False,
        cached_scalars={"kv": 2000},
        affinity_key="k0",
        cache_identity="cid0",
        wipe_units=False,
    )
    await alloc.release(seed)

    warm1 = await alloc.acquire(
        AllocationRequest(
            requester="warm1",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(
                UnitDemand(
                    "slot",
                    pinned_unit=0,
                    affinity_key="k0",
                    reuse_eligible=lambda cid: cid == "cid0",
                ),
            ),
            scalar_demands=(ScalarDemand("kv", min_units=2000, desired_units=2000),),
            scope_tags=frozenset({"stream:r1", "src:e2"}),
            track_task_ownership=False,
        )
    )
    alloc.handle_backend_restart()
    with pytest.raises(LeaseAbortedError) as exc_bf:
        warm1.mark_active()
    assert exc_bf.value.cause == InterruptionCause.BACKEND_FAILURE
    await alloc.release(warm1)

    # 2. invalidate_scopes(..., cause=AUTH_REVOCATION) on warm-reused slot preserves AUTH_REVOCATION
    seed2 = await alloc.acquire(
        AllocationRequest(
            requester="seed2",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot", pinned_unit=0, affinity_key="k0"),),
            scalar_demands=(ScalarDemand("kv", min_units=2000, desired_units=2000),),
            scope_tags=frozenset({"stream:r1", "src:e1"}),
            track_task_ownership=False,
        )
    )
    seed2.mark_active()
    seed2.set_release_disposition(
        aborted=False,
        cached_scalars={"kv": 2000},
        affinity_key="k0",
        cache_identity="cid0",
        wipe_units=False,
    )
    await alloc.release(seed2)

    warm2 = await alloc.acquire(
        AllocationRequest(
            requester="warm2",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(
                UnitDemand(
                    "slot",
                    pinned_unit=0,
                    affinity_key="k0",
                    reuse_eligible=lambda cid: cid == "cid0",
                ),
            ),
            scalar_demands=(ScalarDemand("kv", min_units=2000, desired_units=2000),),
            scope_tags=frozenset({"stream:r1", "src:e2"}),
            track_task_ownership=False,
        )
    )
    alloc.invalidate_scopes(
        scope_tags=frozenset({"src:e1"}),
        cause=InterruptionCause.AUTH_REVOCATION,
        signal_active=False,
    )
    with pytest.raises(LeaseAbortedError) as exc_auth:
        warm2.mark_active()
    assert exc_auth.value.cause == InterruptionCause.AUTH_REVOCATION
    await alloc.release(warm2)


async def test_rea5_02b_checkpoint2_selects_min_h4_cause_when_cancel_and_invalidation_cooccur() -> (
    None
):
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
            unit_demands=(UnitDemand("slot", pinned_unit=0, affinity_key="k0"),),
            scalar_demands=(ScalarDemand("kv", min_units=2000, desired_units=2000),),
            scope_tags=frozenset({"stream:r1", "src:secret"}),
            track_task_ownership=False,
        )
    )
    seed.mark_active()
    seed.set_release_disposition(
        aborted=False,
        cached_scalars={"kv": 2000},
        affinity_key="k0",
        cache_identity="cid0",
        wipe_units=False,
    )
    await alloc.release(seed)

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

    abort_ev = asyncio.Event()
    w_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="queued_warm",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=20,
                unit_demands=(
                    UnitDemand(
                        "slot",
                        pinned_unit=0,
                        affinity_key="k0",
                        reuse_eligible=lambda cid: cid == "cid0",
                    ),
                ),
                scalar_demands=(ScalarDemand("kv", min_units=3000, desired_units=3000),),
                scope_tags=frozenset({"stream:r1", "src:clean"}),
                abort_event=abort_ev,
            )
        )
    )
    await asyncio.sleep(0.01)

    blocker.set_release_disposition(aborted=False, cached_scalars={}, wipe_units=True)
    await alloc.release(blocker)
    # Trigger BOTH abort_event (USER_CANCEL=30) AND prior-scope PRIVACY_INVALIDATION (10)
    abort_ev.set()
    alloc.invalidate_scopes(
        scope_tags=frozenset({"src:secret"}),
        cause=InterruptionCause.PRIVACY_INVALIDATION,
        signal_active=False,
    )

    with pytest.raises(LeaseAbortedError) as exc_cp2:
        await w_task
    assert exc_cp2.value.cause == InterruptionCause.PRIVACY_INVALIDATION


# ---------------------------------------------------------------------------
# REA5-03: Direct _grace_fire() coverage (H4 precedence + hooks=None re-dispatch)
# ---------------------------------------------------------------------------


async def test_rea5_03a_grace_fire_directly_enforces_h4_precedence_over_abort_event() -> None:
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

    abort_ev = asyncio.Event()
    inv_flag = {"bad": False}

    def _val() -> InterruptionCause | None:
        return InterruptionCause.PRIVACY_INVALIDATION if inv_flag["bad"] else None

    req = AllocationRequest(
        requester="direct_grace_h4",
        scheduling_class=SchedulingClass.EXECUTIVE,
        base_priority=20,
        unit_demands=(UnitDemand("slot", pinned_unit=0),),
        scalar_demands=(ScalarDemand("kv", min_units=4000, desired_units=4000),),
        preempt_lower_priority=True,
        drain_grace_ms=20.0,
        validate_context=_val,
        abort_event=abort_ev,
    )
    now_m = time.monotonic()
    waiter = _AllocatorWaiter(
        waiter_id=uuid4().hex,
        request=req,
        seq=1,
        enqueued_at_mono=now_m,
        deadline_mono=now_m + 5.0,
        owner_task_id=None,
        ready_event=asyncio.Event(),
        invalidation_event=asyncio.Event(),
    )
    alloc._waiters.append(waiter)
    alloc._arm_grace_preemption(waiter, [gy])
    assert waiter.grace_task is not None

    # Flip BOTH abort_event (USER_CANCEL=30) and validate_context (PRIVACY_INVALIDATION=10)
    # BEFORE _grace_fire() finishes its sleep -> _grace_fire() itself runs and MUST pick H4 min!
    abort_ev.set()
    inv_flag["bad"] = True
    await asyncio.wait_for(waiter.grace_task, timeout=1.0)

    assert waiter.ready_event.is_set()
    assert isinstance(waiter.error, LeaseAbortedError)
    assert waiter.error.cause == InterruptionCause.PRIVACY_INVALIDATION
    assert not gy.preempt_event.is_set()
    await alloc.release(gy)


async def test_rea5_03b_grace_fire_hooks_none_sync_eviction_dispatches_waiter() -> None:
    alloc = _make_alloc(
        scalar_pools=[ScalarPoolSpec(resource_id="kv", capacity=10000)],
        unit_pools=[
            UnitPoolSpec(
                resource_id="slot",
                unit_ids=(0, 1),
                coupled_scalar_pool="kv",
                proven_inplace_peak_bound=True,
                hooks=None,
            )
        ],
    )

    # Slot 1 holds active graceful_yield (4,000 KV); Slot 0 holds cached KV (4,000 KV)
    gy = await alloc.acquire(
        AllocationRequest(
            requester="gy_victim",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=30,
            unit_demands=(UnitDemand("slot", pinned_unit=1),),
            scalar_demands=(ScalarDemand("kv", min_units=4000, desired_units=4000),),
            preempt_policy="graceful_yield",
            track_task_ownership=False,
        )
    )
    gy.mark_active()
    c0 = await alloc.acquire(
        AllocationRequest(
            requester="c0",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=30,
            unit_demands=(UnitDemand("slot", pinned_unit=0, affinity_key="old"),),
            scalar_demands=(ScalarDemand("kv", min_units=4000, desired_units=4000),),
            track_task_ownership=False,
        )
    )
    c0.mark_active()
    c0.set_release_disposition(
        aborted=False,
        cached_scalars={"kv": 4000},
        affinity_key="old",
        cache_identity="cid_old",
        wipe_units=False,
    )
    await alloc.release(c0)

    # Waiter pinned to Slot 0 (incompatible with "old", min=5,000) armed with grace timer
    req = AllocationRequest(
        requester="grace_sync_evict",
        scheduling_class=SchedulingClass.EXECUTIVE,
        base_priority=20,
        unit_demands=(
            UnitDemand(
                "slot",
                pinned_unit=0,
                affinity_key="new",
                reuse_eligible=lambda cid: cid == "cid_new",
            ),
        ),
        scalar_demands=(ScalarDemand("kv", min_units=5000, desired_units=5000),),
        preempt_lower_priority=True,
        drain_grace_ms=20.0,
    )
    now_m = time.monotonic()
    waiter = _AllocatorWaiter(
        waiter_id=uuid4().hex,
        request=req,
        seq=2,
        enqueued_at_mono=now_m,
        deadline_mono=now_m + 5.0,
        owner_task_id=None,
        ready_event=asyncio.Event(),
        invalidation_event=asyncio.Event(),
    )
    alloc._waiters.append(waiter)
    alloc._arm_grace_preemption(waiter, [gy])
    assert waiter.grace_task is not None

    # When _grace_fire() fires, idle_evicts=[("slot", 0)] completes synchronously (hooks=None),
    # freeing 4,000 -> 6,000 >= 5,000, and _grace_fire()'s `if sync_freed: self._dispatch_waiters()`
    # immediately admits `waiter` without deadlocking or even needing gy to exit!
    await asyncio.wait_for(waiter.grace_task, timeout=1.0)
    assert waiter.ready_event.is_set()
    assert waiter.lease is not None
    assert waiter.lease.assigned_unit("slot") == 0
    assert not gy.preempt_event.is_set()

    await alloc.release(waiter.lease)
    await alloc.release(gy)

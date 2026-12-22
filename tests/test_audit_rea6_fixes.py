"""
Regression tests for Fresh-Eyes Re-Audit 6 findings (`REA6-01`..`REA6-04`, `a1e2400..dd83259`).

Covers:
- REA6-01: Phantom post-restart `"releasing"` leases left in `_active_leases` are ignored by
  `_eligible_active_victims()`, `plan_budget()`, `_mark_lease_active()`, and `shrink_lease_scalar()`,
  preventing spurious `hard_abort`, spurious cache eviction, `prefer_full` stalls, and inflated
  budget headroom.
- REA6-02: `ResourceLease` owns its `abort_event` independently of external `request.abort_event`
  and tracks `_internal_abort_set` so `BACKEND_FAILURE` / `DEADLINE_EXCEEDED` are never clobbered
  to `USER_CANCEL` on the next event-loop tick or at Checkpoint 2, and external `abort_event` is
  never mutated by internal interruptions.
- REA6-03: `_higher_waiter_constraints()` protects a `prefer_full` higher waiter's `desired_units`
  against lower-priority backfillers during both active `hard_abort` AND transient `"releasing"` /
  `"evicting"` windows.
- REA6-04: `acquire()` merges `LeaseAbortedError` on `waiter.error` with Checkpoint 2 causes via
  `min(causes)` (`H4`), and `_validate_request()` merges `validate_context` and `abort_event` via
  `min(causes)`.
"""

from __future__ import annotations

import asyncio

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
    UnitId,
    UnitPoolSpec,
)

pytestmark = pytest.mark.asyncio


class _GatedConfirmHooks:
    """Hooks allowing a `confirm_unit_released` call to block across `handle_backend_restart`."""

    def __init__(self) -> None:
        self.confirm_started = asyncio.Event()
        self.confirm_release = asyncio.Event()
        self.evict_calls: list[tuple[UnitId, int]] = []

    async def confirm_unit_released(
        self, unit_id: UnitId, *, timeout_sec: float, backend_epoch: int
    ) -> tuple[bool, float]:
        if backend_epoch == 1 and unit_id == 0:
            self.confirm_started.set()
            await self.confirm_release.wait()
        return True, 0.5

    async def evict_cached_unit(
        self, unit_id: UnitId, *, timeout_sec: float, backend_epoch: int
    ) -> tuple[bool, float]:
        self.evict_calls.append((unit_id, backend_epoch))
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
# REA6-01: Phantom post-restart "releasing" leases ignored in planning & victims
# ---------------------------------------------------------------------------


async def test_rea6_01_phantom_post_restart_releasing_lease_does_not_inflate_budget_or_preempt() -> (
    None
):
    hooks = _GatedConfirmHooks()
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

    # 1. Pre-restart hard_abort lease `old_v` (6,000 KV on Slot 0) enters release(aborted=True)
    #    and suspends inside hooks.confirm_unit_released (still in _active_leases, _releasing=True).
    old_v = await alloc.acquire(
        AllocationRequest(
            requester="old_v",
            scheduling_class=SchedulingClass.CONSOLIDATION,
            base_priority=40,
            unit_demands=(UnitDemand("slot", pinned_unit=0),),
            scalar_demands=(ScalarDemand("kv", min_units=6000, desired_units=6000),),
            preempt_policy="hard_abort",
            track_task_ownership=False,
        )
    )
    old_v.mark_active()
    old_v.set_release_disposition(aborted=True, cached_scalars={}, wipe_units=True)
    rel_task = asyncio.create_task(alloc.release(old_v))
    await asyncio.wait_for(hooks.confirm_started.wait(), timeout=1.0)

    # 2. Backend restarts -> Slot 0 resets to "available" while `old_v` is still in release()!
    alloc.handle_backend_restart()
    assert alloc._unit_pools["slot"].units[0].state == "available"

    # 3. Post-restart live leases: Slot 0 non_preemptible (6,000), Slot 1 hard_abort (2,000),
    #    Slot 2 cached (1,000) -> true max achievable via hard_abort is 4,000 KV (NOT 8,000!).
    new_n = await alloc.acquire(
        AllocationRequest(
            requester="new_n",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot", pinned_unit=0),),
            scalar_demands=(ScalarDemand("kv", min_units=6000, desired_units=6000),),
            preempt_policy="non_preemptible",
            track_task_ownership=False,
        )
    )
    new_n.mark_active()
    v2 = await alloc.acquire(
        AllocationRequest(
            requester="v2_live",
            scheduling_class=SchedulingClass.CONSOLIDATION,
            base_priority=40,
            unit_demands=(UnitDemand("slot", pinned_unit=1),),
            scalar_demands=(ScalarDemand("kv", min_units=2000, desired_units=2000),),
            preempt_policy="hard_abort",
            track_task_ownership=False,
        )
    )
    v2.mark_active()
    c2_seed = await alloc.acquire(
        AllocationRequest(
            requester="c2_seed",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=30,
            unit_demands=(UnitDemand("slot", pinned_unit=2),),
            scalar_demands=(ScalarDemand("kv", min_units=1000, desired_units=1000),),
            track_task_ownership=False,
        )
    )
    c2_seed.mark_active()
    c2_seed.set_release_disposition(aborted=False, cached_scalars={"kv": 1000}, wipe_units=False)
    await alloc.release(c2_seed)
    hooks.evict_calls.clear()

    # Check 1: plan_budget must report 4,000 (1,000 free + 1,000 cached + 2,000 v2), NOT 8,000!
    plan = alloc.plan_budget(
        "kv",
        scheduling_class=SchedulingClass.EXECUTIVE,
        base_priority=20,
        min_units=1000,
    )
    assert plan.available_with_hard_preempt == 4000

    # Check 2: Infeasible request (min=9,000) MUST NOT phantom-subtract `old_v` and spuriously
    #          evict Slot 2 or signal hard_abort on live `v2`!
    infeas_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="infeas_9k",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=20,
                unit_demands=(UnitDemand("slot", pinned_unit=None),),
                scalar_demands=(ScalarDemand("kv", min_units=9000, desired_units=9000),),
                preempt_lower_priority=True,
                timeout_sec=0.05,
            )
        )
    )
    with pytest.raises(TimeoutError):
        await infeas_task
    assert hooks.evict_calls == [], f"Spuriously evicted live Slot 2: {hooks.evict_calls}"
    assert not v2.preempt_event.is_set(), "Spuriously hard_aborted live v2 via phantom old_v!"

    # Check 3: prefer_full (min=1,000, desired=8,000) recognizes 8,000 is unreachable and admits
    #          immediately elastically on Slot 2 (1,000 cached in-place + 1,000 free = 2,000)
    #          instead of stalling on phantom old_v or preempting live v2!
    pf = await alloc.acquire(
        AllocationRequest(
            requester="pf_elastic_fallback",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot", pinned_unit=None),),
            scalar_demands=(ScalarDemand("kv", min_units=1000, desired_units=8000),),
            allocation_preference="prefer_full",
            preempt_lower_priority=True,
            timeout_sec=0.2,
            track_task_ownership=False,
        )
    )
    assert pf.assigned_unit("slot") == 2
    assert pf.granted_scalar("kv") == 2000
    assert not v2.preempt_event.is_set()

    # Cleanup
    hooks.confirm_release.set()
    await rel_task
    await alloc.release(pf)
    await alloc.release(v2)
    await alloc.release(new_n)


# ---------------------------------------------------------------------------
# REA6-02: BACKEND_FAILURE / DEADLINE_EXCEEDED survive event-loop ticks & Checkpoint 2
# ---------------------------------------------------------------------------


async def test_rea6_02_internal_interruptions_never_clobbered_by_bridge_or_mutate_external_abort() -> (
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

    # 1. Active leases: BACKEND_FAILURE and DEADLINE_EXCEEDED stay intact after event-loop ticks
    ext1 = asyncio.Event()
    l1 = await alloc.acquire(
        AllocationRequest(
            requester="l1_bf",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot", pinned_unit=0),),
            scalar_demands=(ScalarDemand("kv", min_units=2000, desired_units=2000),),
            abort_event=ext1,
            track_task_ownership=False,
        )
    )
    l1.mark_active()
    l2 = await alloc.acquire(
        AllocationRequest(
            requester="l2_dl",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot", pinned_unit=1),),
            scalar_demands=(ScalarDemand("kv", min_units=2000, desired_units=2000),),
            abort_event=None,
            track_task_ownership=False,
        )
    )
    l2.mark_active()

    l1.record_interruption(InterruptionCause.BACKEND_FAILURE)
    l2.record_interruption(InterruptionCause.DEADLINE_EXCEEDED)
    await asyncio.sleep(0.01)  # Multiple event-loop ticks

    assert l1.interruption_cause() == InterruptionCause.BACKEND_FAILURE
    assert l2.interruption_cause() == InterruptionCause.DEADLINE_EXCEEDED
    assert not ext1.is_set(), "Internal BACKEND_FAILURE mutated caller's external abort_event!"
    assert l1.abort_event.is_set() and l1.interrupt_event.is_set()
    await alloc.release(l1)
    await alloc.release(l2)

    # 2. Warm-reused "reserved" lease + handle_backend_restart() + sleep(0) -> BACKEND_FAILURE
    seed = await alloc.acquire(
        AllocationRequest(
            requester="seed",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot", pinned_unit=0, affinity_key="k0"),),
            scalar_demands=(ScalarDemand("kv", min_units=2000, desired_units=2000),),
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

    ext_warm = asyncio.Event()
    warm = await alloc.acquire(
        AllocationRequest(
            requester="warm_bf",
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
            abort_event=ext_warm,
            track_task_ownership=False,
        )
    )
    alloc.handle_backend_restart()
    await asyncio.sleep(0)
    with pytest.raises(LeaseAbortedError) as exc_bf:
        warm.mark_active()
    assert exc_bf.value.cause == InterruptionCause.BACKEND_FAILURE
    assert not ext_warm.is_set()
    await alloc.release(warm)

    # 3. Queued Checkpoint 2 with external turn_abort + handle_backend_restart() -> BACKEND_FAILURE
    blocker = await alloc.acquire(
        AllocationRequest(
            requester="blocker",
            scheduling_class=SchedulingClass.PERCEPTION,
            base_priority=10,
            unit_demands=(UnitDemand("slot", pinned_unit=0),),
            scalar_demands=(ScalarDemand("kv", min_units=8000, desired_units=8000),),
            preempt_policy="non_preemptible",
            track_task_ownership=False,
        )
    )
    blocker.mark_active()

    turn_abort = asyncio.Event()
    w_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="queued_cp2_bf",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=20,
                unit_demands=(UnitDemand("slot", pinned_unit=0),),
                scalar_demands=(ScalarDemand("kv", min_units=4000, desired_units=4000),),
                abort_event=turn_abort,
            )
        )
    )
    await asyncio.sleep(0.01)

    blocker.set_release_disposition(aborted=False, cached_scalars={}, wipe_units=True)
    await alloc.release(blocker)
    alloc.handle_backend_restart()

    with pytest.raises(LeaseAbortedError) as exc_cp2:
        await w_task
    assert exc_cp2.value.cause == InterruptionCause.BACKEND_FAILURE
    assert not turn_abort.is_set()


# ---------------------------------------------------------------------------
# REA6-03: prefer_full desired_units protected during hard_abort & releasing windows
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("victim_in_release", [False, True])
async def test_rea6_03_backfiller_cannot_steal_prefer_full_desired_during_hard_abort_release(
    victim_in_release: bool,
) -> None:
    hooks = _GatedConfirmHooks()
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

    # Active CONSOLIDATION (hard_abort, prio=40, 3,000 KV on Slot 0) -> 7,000 KV currently free
    cons = await alloc.acquire(
        AllocationRequest(
            requester="cons_victim",
            scheduling_class=SchedulingClass.CONSOLIDATION,
            base_priority=40,
            unit_demands=(UnitDemand("slot", pinned_unit=0),),
            scalar_demands=(ScalarDemand("kv", min_units=3000, desired_units=3000),),
            preempt_policy="hard_abort",
            track_task_ownership=False,
        )
    )
    cons.mark_active()

    # H (EXECUTIVE prefer_full, prio=18, min=4,000, desired=8,000) declines elastic 4k,
    # queues, and signals hard_abort on CONSOLIDATION to reach 8,000!
    h_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="exec_prefer_full",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=18,
                unit_demands=(UnitDemand("slot", pinned_unit=None),),
                scalar_demands=(ScalarDemand("kv", min_units=4000, desired_units=8000),),
                allocation_preference="prefer_full",
                preempt_lower_priority=True,
                timeout_sec=1.0,
            )
        )
    )
    await asyncio.sleep(0.01)
    assert cons.preempt_event.is_set()
    assert not h_task.done()

    rel_task: asyncio.Task[object] | None = None
    if victim_in_release:
        # Victim has entered release() and is awaiting /slots confirmation ("releasing" state!)
        cons.set_release_disposition(aborted=True, cached_scalars={}, wipe_units=True)
        rel_task = asyncio.create_task(alloc.release(cons))
        await asyncio.wait_for(hooks.confirm_started.wait(), timeout=1.0)
        assert alloc._unit_pools["slot"].units[0].state == "releasing"

    # Lower-priority WORKER (graceful_yield, prio=30, min=2,500 — strictly between
    # cap_for_hw_full=2,000 and cap_for_hw=3,000) arrives while CONSOLIDATION is exiting;
    # MUST be blocked on BOTH active and releasing paths so H gets full 8,000!
    l_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="worker_stealer",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(UnitDemand("slot", pinned_unit=None),),
                scalar_demands=(ScalarDemand("kv", min_units=2500, desired_units=2500),),
                preempt_policy="graceful_yield",
                preempt_lower_priority=False,
                timeout_sec=1.0,
            )
        )
    )
    await asyncio.sleep(0.02)
    assert not l_task.done(), "Lower-priority backfiller stole prefer_full H's desired_units!"
    # Even if a concurrent dispatch pass runs while the victim is in `"releasing"` state,
    # H MUST keep waiting for full desired=8,000 rather than prematurely falling back to elastic 7k!
    alloc._dispatch_waiters()
    await asyncio.sleep(0.01)
    assert not h_task.done(), "prefer_full H prematurely degraded to elastic during victim release!"
    assert not l_task.done(), "Lower-priority backfiller stole prefer_full H's desired_units!"

    # Finish CONSOLIDATION release -> H MUST receive full desired=8,000 KV!
    hooks.confirm_release.set()
    if rel_task is not None:
        await rel_task
    else:
        cons.set_release_disposition(aborted=True, cached_scalars={}, wipe_units=True)
        await alloc.release(cons)

    hl = await asyncio.wait_for(h_task, timeout=1.0)
    assert hl.granted_scalar("kv") == 8000
    assert not l_task.done()

    await alloc.release(hl)
    ll = await asyncio.wait_for(l_task, timeout=1.0)
    await alloc.release(ll)


# ---------------------------------------------------------------------------
# REA6-04: H4 min(causes) parity in acquire() waiter.error & _validate_request()
# ---------------------------------------------------------------------------


async def test_rea6_04_waiter_error_and_validate_request_honor_h4_min_causes() -> None:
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

    # 1. _validate_request(): USER_CANCEL (30) beats DEADLINE_EXCEEDED (40) via min(causes)
    aborted_ev = asyncio.Event()
    aborted_ev.set()
    with pytest.raises(LeaseAbortedError) as exc_pre:
        await alloc.acquire(
            AllocationRequest(
                requester="pre_h4",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=20,
                unit_demands=(UnitDemand("slot", pinned_unit=0),),
                scalar_demands=(ScalarDemand("kv", min_units=2000, desired_units=2000),),
                validate_context=lambda: InterruptionCause.DEADLINE_EXCEEDED,
                abort_event=aborted_ev,
            )
        )
    assert exc_pre.value.cause == InterruptionCause.USER_CANCEL

    # 2. acquire() waiter.error (AUTH_REVOCATION=20) merged with validate_context (PRIVACY=10) -> PRIVACY!
    blocker = await alloc.acquire(
        AllocationRequest(
            requester="blocker",
            scheduling_class=SchedulingClass.PERCEPTION,
            base_priority=10,
            unit_demands=(UnitDemand("slot", pinned_unit=0),),
            scalar_demands=(ScalarDemand("kv", min_units=5000, desired_units=5000),),
            preempt_policy="non_preemptible",
            track_task_ownership=False,
        )
    )
    blocker.mark_active()

    priv_flag = {"bad": False}

    def _val() -> InterruptionCause | None:
        return InterruptionCause.PRIVACY_INVALIDATION if priv_flag["bad"] else None

    w_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="w_merge_err",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=20,
                unit_demands=(UnitDemand("slot", pinned_unit=0),),
                scalar_demands=(ScalarDemand("kv", min_units=2000, desired_units=2000),),
                scope_tags=frozenset({"stream:r1"}),
                validate_context=_val,
            )
        )
    )
    await asyncio.sleep(0.01)

    # invalidate_scopes sets waiter.error = LeaseAbortedError(AUTH_REVOCATION=20), then before
    # w_task resumes, validate_context flips to PRIVACY_INVALIDATION=10!
    alloc.invalidate_scopes(
        scope_tags=frozenset({"stream:r1"}),
        cause=InterruptionCause.AUTH_REVOCATION,
        cancel_queued=True,
    )
    priv_flag["bad"] = True

    with pytest.raises(LeaseAbortedError) as exc_merged:
        await w_task
    assert exc_merged.value.cause == InterruptionCause.PRIVACY_INVALIDATION
    await alloc.release(blocker)

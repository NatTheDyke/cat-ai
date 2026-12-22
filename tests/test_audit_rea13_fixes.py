"""
Regression tests for Fresh-Eyes Re-Audit 13 findings (`REA13-01`..`REA13-05`).

Verifies:
- `REA13-01`: Clean-baseline reconciliation admits reserve-bound higher-class idle caches on
  demanded unpinned pools as a physical `has_usable` unit escape hatch (ranked after
  non-reserve-bound caches and pruned if unused), avoiding spurious `hard_abort` (`H3`).
- `REA13-02`: Per-combo `combo_pins` filtering + fixed-point whole-plan backward pruning prevents
  conditional multi-pool soft-pinned caches from poisoning lower-`k` trials or leaving spurious
  active preemptions (`H3` / `P2-C3`).
- `REA13-03`: Monotone fixed-point `immutable_pins` in `_higher_waiter_constraints()` prevents
  caches/leases locked by immutable pins from falsely clearing reserves or starving callers
  across single-pool (`B2`), multi-pool (`k = 0`), and cross-pool pin chains.
- `REA13-04`: Complete-plan validator + clean-baseline solver + fixed-point whole-plan pruning
  eliminates Step-1/Step-2 `2`-for-`1` over-preemption, redundant Step-1/Step-2 idle evictions,
  and soft-pinned cache + higher-priority victim priority inversions (`H3` / `H2`).
- `REA13-05`: `later_warm_tentative` in `_evaluate_immediate_plan()` ranks unpinned warm
  candidates by reserve-adjusted headroom ahead of reserve-bound higher-class caches.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

import pytest

from cat_ai.runtime.resource_allocator import (
    AllocationRequest,
    ClassReserve,
    PriorityResourceAllocator,
    ScalarDemand,
    ScalarPoolSpec,
    SchedulingClass,
    UnitDemand,
    UnitPoolSpec,
)

pytestmark = pytest.mark.asyncio


@dataclass
class _TrackingHooks:
    """Backend hooks recording eviction calls with immediate async completion."""

    evict_calls: list[int | str] = field(default_factory=list)

    async def confirm_unit_released(
        self,
        unit_id: int | str,
        *,
        timeout_sec: float,
        backend_epoch: int,
    ) -> tuple[bool, float]:
        del unit_id, timeout_sec, backend_epoch
        return True, 0.5

    async def evict_cached_unit(
        self,
        unit_id: int | str,
        *,
        timeout_sec: float,
        backend_epoch: int,
    ) -> tuple[bool, float]:
        del timeout_sec, backend_epoch
        self.evict_calls.append(unit_id)
        return True, 0.5


# ---------------------------------------------------------------------------
# REA13-01: Reserve-bound higher-class cache physical `has_usable` escape hatch
# ---------------------------------------------------------------------------


async def test_rea13_01_reserve_bound_higher_class_cache_evicted_for_physical_unit_availability() -> (
    None
):
    """When the only `available` slot is pinned by an aged WORKER waiter (`slot:1`) and unit/scalar
    reserves already pass, evicting idle reserve-bound `PERCEPTION` `slot:0` (1k KV) MUST win at
    `k = 0` instead of spuriously `hard_abort`ing active `EXECUTIVE` `slot:2` (`H3`)."""
    hooks = _TrackingHooks()
    alloc = PriorityResourceAllocator(aging_interval_sec=0.05)
    alloc.register_scalar_pool(
        ScalarPoolSpec(
            resource_id="kv",
            capacity=24576,
            reserves=(
                ClassReserve(SchedulingClass.PERCEPTION, 2560),
                ClassReserve(SchedulingClass.EXECUTIVE, 5632),
            ),
        )
    )
    alloc.register_unit_pool(
        UnitPoolSpec(
            resource_id="slot",
            unit_ids=(0, 1, 2, 3),
            coupled_scalar_pool="kv",
            proven_inplace_peak_bound=False,
            hooks=hooks,
            reserves=(
                ClassReserve(SchedulingClass.PERCEPTION, 1),
                ClassReserve(SchedulingClass.EXECUTIVE, 1),
            ),
        )
    )

    # slot:0 cached PERCEPTION (1,000 KV — at/below both PERCEPTION reserves)
    p0 = await alloc.acquire(
        AllocationRequest(
            requester="p0_cache",
            scheduling_class=SchedulingClass.PERCEPTION,
            base_priority=10,
            unit_demands=(UnitDemand("slot", pinned_unit=0),),
            scalar_demands=(ScalarDemand("kv", min_units=1000, desired_units=1000),),
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    p0.mark_active()
    p0.set_release_disposition(aborted=False, cached_scalars={"kv": 1000}, wipe_units=False)
    await alloc.release(p0)
    hooks.evict_calls.clear()

    # slot:2 active EXECUTIVE (base=22, hard_abort, 6,000 KV)
    e2 = await alloc.acquire(
        AllocationRequest(
            requester="e2_hard",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=22,
            unit_demands=(UnitDemand("slot", pinned_unit=2),),
            scalar_demands=(ScalarDemand("kv", min_units=6000, desired_units=6000),),
            preempt_policy="hard_abort",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    e2.mark_active()

    # slot:3 active WORKER (base=35, graceful_yield, 10,000 KV); slot:1 stays available
    w3 = await alloc.acquire(
        AllocationRequest(
            requester="w3_graceful",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=35,
            unit_demands=(UnitDemand("slot", pinned_unit=3),),
            scalar_demands=(ScalarDemand("kv", min_units=10000, desired_units=10000),),
            preempt_policy="graceful_yield",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    w3.mark_active()

    # Aged WORKER waiter pinning slot:1 (`preempt_lower_priority=True`, `drain_grace_ms=5000`)
    hw_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="hw_pin1",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(UnitDemand("slot", pinned_unit=1),),
                scalar_demands=(ScalarDemand("kv", min_units=11000, desired_units=11000),),
                preempt_lower_priority=True,
                drain_grace_ms=5000,
                timeout_sec=1.0,
            )
        )
    )
    await asyncio.sleep(0.01)
    alloc._waiters[0].enqueued_at_mono -= 0.5  # aged to eff <= 20

    # Incoming EXECUTIVE (`prefer_full`, slot=None, kv=(2000, 4000)) MUST evict idle slot:0
    # and MUST NOT hard_abort active EXECUTIVE `e2`!
    ex_lease = await alloc.acquire(
        AllocationRequest(
            requester="exec_fg",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            allocation_preference="prefer_full",
            unit_demands=(UnitDemand("slot", pinned_unit=None),),
            scalar_demands=(ScalarDemand("kv", min_units=2000, desired_units=4000),),
            preempt_lower_priority=True,
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    assert ex_lease.assigned_unit("slot") == 0
    assert ex_lease.granted_scalar("kv") == 4000
    assert hooks.evict_calls == [0]
    assert not e2.preempt_event.is_set(), (
        "Spuriously hard_aborted active EXECUTIVE slot:2 instead of evicting idle slot:0!"
    )

    hw_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await hw_task
    await alloc.release(ex_lease)
    await alloc.release(w3)
    await alloc.release(e2)


# ---------------------------------------------------------------------------
# REA13-02: Multi-pool conditional soft-pin never poisons secondary pool
# ---------------------------------------------------------------------------


async def test_rea13_02_multi_pool_conditional_soft_pin_never_poisons_secondary_pool() -> None:
    """When `slot` requires `{evict slot:0, preempt slot:1}` and `aux` needs zero changes
    (`aux:0` soft-pinned WORKER cache, `aux:1` active EXECUTIVE `hard_abort`), per-combo
    `combo_pins` + fixed-point pruning MUST resolve at `k = 1` without touching `aux:0` or
    preempting `aux:1` (`H3`)."""
    hooks_s = _TrackingHooks()
    hooks_a = _TrackingHooks()
    alloc = PriorityResourceAllocator(aging_interval_sec=0.05)
    alloc.register_scalar_pool(
        ScalarPoolSpec(
            resource_id="kv",
            capacity=24576,
            reserves=(ClassReserve(SchedulingClass.EXECUTIVE, 5632),),
        )
    )
    alloc.register_scalar_pool(
        ScalarPoolSpec(
            resource_id="aux_kv",
            capacity=20000,
            reserves=(ClassReserve(SchedulingClass.EXECUTIVE, 5000),),
        )
    )
    alloc.register_unit_pool(
        UnitPoolSpec(
            resource_id="slot",
            unit_ids=(0, 1, 2, 3),
            coupled_scalar_pool="kv",
            proven_inplace_peak_bound=False,
            hooks=hooks_s,
            reserves=(ClassReserve(SchedulingClass.EXECUTIVE, 1),),
        )
    )
    alloc.register_unit_pool(
        UnitPoolSpec(
            resource_id="aux",
            unit_ids=(0, 1, 2),
            coupled_scalar_pool="aux_kv",
            proven_inplace_peak_bound=False,
            hooks=hooks_a,
            reserves=(ClassReserve(SchedulingClass.EXECUTIVE, 1),),
        )
    )
    alloc.register_unit_pool(UnitPoolSpec(resource_id="gate", unit_ids=(0,)))

    gate_hold = await alloc.acquire(
        AllocationRequest(
            requester="gate_hold",
            scheduling_class=SchedulingClass.PERCEPTION,
            base_priority=10,
            unit_demands=(UnitDemand("gate", pinned_unit=0),),
            preempt_policy="non_preemptible",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    gate_hold.mark_active()

    # slot:0 cached EXECUTIVE 6k; aux:0 cached WORKER 2k
    s0 = await alloc.acquire(
        AllocationRequest(
            requester="s0_exec_cache",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=22,
            unit_demands=(UnitDemand("slot", pinned_unit=0),),
            scalar_demands=(ScalarDemand("kv", min_units=6000, desired_units=6000),),
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    s0.mark_active()
    s0.set_release_disposition(aborted=False, cached_scalars={"kv": 6000}, wipe_units=False)
    await alloc.release(s0)

    a0 = await alloc.acquire(
        AllocationRequest(
            requester="a0_worker_cache",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=30,
            unit_demands=(UnitDemand("aux", pinned_unit=0),),
            scalar_demands=(ScalarDemand("aux_kv", min_units=2000, desired_units=2000),),
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    a0.mark_active()
    a0.set_release_disposition(aborted=False, cached_scalars={"aux_kv": 2000}, wipe_units=False)
    await alloc.release(a0)
    hooks_s.evict_calls.clear()
    hooks_a.evict_calls.clear()

    # slot:1 active EXECUTIVE hard_abort 6k; slot:2 active WORKER non_preemptible 4k
    s1 = await alloc.acquire(
        AllocationRequest(
            requester="s1_exec_hard",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=22,
            unit_demands=(UnitDemand("slot", pinned_unit=1),),
            scalar_demands=(ScalarDemand("kv", min_units=6000, desired_units=6000),),
            preempt_policy="hard_abort",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    s1.mark_active()

    s2 = await alloc.acquire(
        AllocationRequest(
            requester="s2_worker_np",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=30,
            unit_demands=(UnitDemand("slot", pinned_unit=2),),
            scalar_demands=(ScalarDemand("kv", min_units=4000, desired_units=4000),),
            preempt_policy="non_preemptible",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    s2.mark_active()

    # aux:1 active EXECUTIVE hard_abort 6k (NOT needed!)
    a1 = await alloc.acquire(
        AllocationRequest(
            requester="a1_exec_hard",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=22,
            unit_demands=(UnitDemand("aux", pinned_unit=1),),
            scalar_demands=(ScalarDemand("aux_kv", min_units=6000, desired_units=6000),),
            preempt_policy="hard_abort",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    a1.mark_active()

    # Aged WORKER waiters pinning slot:0, slot:1, aux:0 (blocked on gate:0, preempt=False)
    waiter_tasks = [
        asyncio.create_task(
            alloc.acquire(
                AllocationRequest(
                    requester="hw_s0",
                    scheduling_class=SchedulingClass.WORKER,
                    base_priority=30,
                    unit_demands=(
                        UnitDemand("slot", pinned_unit=0),
                        UnitDemand("gate", pinned_unit=0),
                    ),
                    scalar_demands=(ScalarDemand("kv", min_units=12000, desired_units=12000),),
                    preempt_lower_priority=False,
                    timeout_sec=1.0,
                )
            )
        ),
        asyncio.create_task(
            alloc.acquire(
                AllocationRequest(
                    requester="hw_s1",
                    scheduling_class=SchedulingClass.WORKER,
                    base_priority=30,
                    unit_demands=(
                        UnitDemand("slot", pinned_unit=1),
                        UnitDemand("gate", pinned_unit=0),
                    ),
                    scalar_demands=(ScalarDemand("kv", min_units=12000, desired_units=12000),),
                    preempt_lower_priority=False,
                    timeout_sec=1.0,
                )
            )
        ),
        asyncio.create_task(
            alloc.acquire(
                AllocationRequest(
                    requester="hw_aux",
                    scheduling_class=SchedulingClass.WORKER,
                    base_priority=30,
                    unit_demands=(
                        UnitDemand("aux", pinned_unit=0),
                        UnitDemand("gate", pinned_unit=0),
                    ),
                    scalar_demands=(ScalarDemand("aux_kv", min_units=10000, desired_units=10000),),
                    preempt_lower_priority=False,
                    timeout_sec=1.0,
                )
            )
        ),
    ]
    await asyncio.sleep(0.01)
    for w in alloc._waiters:
        w.enqueued_at_mono -= 100.0

    ex_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="exec_multi",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=20,
                unit_demands=(
                    UnitDemand("slot", pinned_unit=None),
                    UnitDemand("aux", pinned_unit=None),
                ),
                scalar_demands=(
                    ScalarDemand("kv", min_units=5000, desired_units=5000),
                    ScalarDemand("aux_kv", min_units=2000, desired_units=2000),
                ),
                preempt_lower_priority=True,
                timeout_sec=0.5,
                track_task_ownership=False,
            )
        )
    )
    await asyncio.sleep(0.02)
    assert hooks_s.evict_calls == [0]
    assert hooks_a.evict_calls == []
    assert s1.preempt_event.is_set()
    assert not a1.preempt_event.is_set(), (
        "Secondary-pool EXECUTIVE aux:1 was spuriously hard_aborted due to aux:0 soft-pin poisoning!"
    )
    assert alloc._unit_pools["aux"].units[0].state == "cached"

    s1.set_release_disposition(aborted=True, cached_scalars={}, wipe_units=True)
    await alloc.release(s1)
    ex_lease = await asyncio.wait_for(ex_task, timeout=0.5)
    assert ex_lease.granted_scalar("kv") == 5000
    assert ex_lease.granted_scalar("aux_kv") == 2000

    for t in waiter_tasks:
        t.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t
    await alloc.release(ex_lease)
    await alloc.release(a1)
    await alloc.release(s2)
    await alloc.release(gate_hold)


# ---------------------------------------------------------------------------
# REA13-03a: Single-pool immutable pin prevents B2 total starvation
# ---------------------------------------------------------------------------


async def test_rea13_03a_single_pool_immutable_pin_prevents_b2_total_starvation() -> None:
    """When active `EXECUTIVE` `slot:1` is pinned by a higher-priority `EXECUTIVE` waiter, it is
    immutably locked (not caller-preemptible); `slot:0`'s aged `WORKER` pin stays protected and
    unpinned `WORKER` `w2` (`slot:2`) is preempted cleanly instead of starving."""
    hooks = _TrackingHooks()
    alloc = PriorityResourceAllocator(aging_interval_sec=0.05)
    alloc.register_scalar_pool(
        ScalarPoolSpec(
            resource_id="kv",
            capacity=10000,
            reserves=(ClassReserve(SchedulingClass.EXECUTIVE, 5000),),
        )
    )
    alloc.register_unit_pool(
        UnitPoolSpec(
            resource_id="slot",
            unit_ids=(0, 1, 2, 3),
            coupled_scalar_pool="kv",
            proven_inplace_peak_bound=False,
            hooks=hooks,
            reserves=(ClassReserve(SchedulingClass.EXECUTIVE, 1),),
        )
    )
    alloc.register_unit_pool(UnitPoolSpec(resource_id="aux", unit_ids=(0,)))

    aux_hold = await alloc.acquire(
        AllocationRequest(
            requester="aux_hold",
            scheduling_class=SchedulingClass.PERCEPTION,
            base_priority=10,
            unit_demands=(UnitDemand("aux", pinned_unit=0),),
            preempt_policy="non_preemptible",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    aux_hold.mark_active()

    c0 = await alloc.acquire(
        AllocationRequest(
            requester="c0_worker",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=30,
            unit_demands=(UnitDemand("slot", pinned_unit=0),),
            scalar_demands=(ScalarDemand("kv", min_units=2000, desired_units=2000),),
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    c0.mark_active()
    c0.set_release_disposition(aborted=False, cached_scalars={"kv": 2000}, wipe_units=False)
    await alloc.release(c0)
    hooks.evict_calls.clear()

    e1 = await alloc.acquire(
        AllocationRequest(
            requester="e1_exec_hard",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=22,
            unit_demands=(UnitDemand("slot", pinned_unit=1),),
            scalar_demands=(ScalarDemand("kv", min_units=5000, desired_units=5000),),
            preempt_policy="hard_abort",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    e1.mark_active()

    w2 = await alloc.acquire(
        AllocationRequest(
            requester="w2_worker_hard",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=30,
            unit_demands=(UnitDemand("slot", pinned_unit=2),),
            scalar_demands=(ScalarDemand("kv", min_units=2000, desired_units=2000),),
            preempt_policy="hard_abort",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    w2.mark_active()

    hw_ex = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="hw_ex_pin1",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=18,
                unit_demands=(
                    UnitDemand("slot", pinned_unit=1),
                    UnitDemand("aux", pinned_unit=0),
                ),
                scalar_demands=(ScalarDemand("kv", min_units=5000, desired_units=5000),),
                preempt_lower_priority=False,
                timeout_sec=1.0,
            )
        )
    )
    hw_w = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="hw_w_pin0",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(
                    UnitDemand("slot", pinned_unit=0),
                    UnitDemand("aux", pinned_unit=0),
                ),
                scalar_demands=(ScalarDemand("kv", min_units=1000, desired_units=1000),),
                preempt_lower_priority=False,
                timeout_sec=1.0,
            )
        )
    )
    await asyncio.sleep(0.01)
    for w in alloc._waiters:
        w.enqueued_at_mono -= 100.0

    ex_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="exec_fg",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=20,
                unit_demands=(UnitDemand("slot", pinned_unit=None),),
                scalar_demands=(ScalarDemand("kv", min_units=2500, desired_units=2500),),
                preempt_lower_priority=True,
                timeout_sec=0.5,
                track_task_ownership=False,
            )
        )
    )
    await asyncio.sleep(0.02)
    assert hooks.evict_calls == []
    assert w2.preempt_event.is_set()
    assert not e1.preempt_event.is_set()
    assert alloc._unit_pools["slot"].units[0].state == "cached"

    w2.set_release_disposition(aborted=True, cached_scalars={}, wipe_units=True)
    await alloc.release(w2)
    ex_lease = await asyncio.wait_for(ex_task, timeout=0.5)
    assert ex_lease.granted_scalar("kv") == 2500

    for t in (hw_ex, hw_w):
        t.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t
    await alloc.release(ex_lease)
    await alloc.release(e1)
    await alloc.release(aux_hold)


# ---------------------------------------------------------------------------
# REA13-03b: Multi-pool immutable pin prevents k = 0 total starvation
# ---------------------------------------------------------------------------


async def test_rea13_03b_multi_pool_immutable_pin_prevents_k0_total_starvation() -> None:
    """When cached `EXECUTIVE` `aux:1` is locked by a higher-priority `EXECUTIVE` waiter, `aux:0`
    stays protected in `immutable_pins` and does not poison `k = 0` eviction of `{slot:0, slot:1}`."""
    hooks_s = _TrackingHooks()
    hooks_a = _TrackingHooks()
    alloc = PriorityResourceAllocator(aging_interval_sec=0.05)
    alloc.register_scalar_pool(
        ScalarPoolSpec(
            resource_id="kv",
            capacity=24576,
            reserves=(ClassReserve(SchedulingClass.EXECUTIVE, 5632),),
        )
    )
    alloc.register_scalar_pool(
        ScalarPoolSpec(
            resource_id="aux_kv",
            capacity=20000,
            reserves=(ClassReserve(SchedulingClass.EXECUTIVE, 5000),),
        )
    )
    alloc.register_unit_pool(
        UnitPoolSpec(
            resource_id="slot",
            unit_ids=(0, 1, 2),
            coupled_scalar_pool="kv",
            proven_inplace_peak_bound=False,
            hooks=hooks_s,
            reserves=(ClassReserve(SchedulingClass.EXECUTIVE, 1),),
        )
    )
    alloc.register_unit_pool(
        UnitPoolSpec(
            resource_id="aux",
            unit_ids=(0, 1, 2),
            coupled_scalar_pool="aux_kv",
            proven_inplace_peak_bound=False,
            hooks=hooks_a,
            reserves=(ClassReserve(SchedulingClass.EXECUTIVE, 1),),
        )
    )
    alloc.register_unit_pool(UnitPoolSpec(resource_id="gate", unit_ids=(0,)))

    gate_hold = await alloc.acquire(
        AllocationRequest(
            requester="gate_hold",
            scheduling_class=SchedulingClass.PERCEPTION,
            base_priority=10,
            unit_demands=(UnitDemand("gate", pinned_unit=0),),
            preempt_policy="non_preemptible",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    gate_hold.mark_active()

    for uid in (0, 1):
        s = await alloc.acquire(
            AllocationRequest(
                requester=f"s{uid}_exec_cache",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=22,
                unit_demands=(UnitDemand("slot", pinned_unit=uid),),
                scalar_demands=(ScalarDemand("kv", min_units=3000, desired_units=3000),),
                timeout_sec=0.5,
                track_task_ownership=False,
            )
        )
        s.mark_active()
        s.set_release_disposition(aborted=False, cached_scalars={"kv": 3000}, wipe_units=False)
        await alloc.release(s)

    for uid, kv in ((0, 8000), (1, 6000)):
        a = await alloc.acquire(
            AllocationRequest(
                requester=f"a{uid}_exec_cache",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=22,
                unit_demands=(UnitDemand("aux", pinned_unit=uid),),
                scalar_demands=(ScalarDemand("aux_kv", min_units=kv, desired_units=kv),),
                timeout_sec=0.5,
                track_task_ownership=False,
            )
        )
        a.mark_active()
        a.set_release_disposition(aborted=False, cached_scalars={"aux_kv": kv}, wipe_units=False)
        await alloc.release(a)
    hooks_s.evict_calls.clear()
    hooks_a.evict_calls.clear()

    waiter_tasks = [
        asyncio.create_task(
            alloc.acquire(
                AllocationRequest(
                    requester="hw_s0",
                    scheduling_class=SchedulingClass.WORKER,
                    base_priority=30,
                    unit_demands=(
                        UnitDemand("slot", pinned_unit=0),
                        UnitDemand("gate", pinned_unit=0),
                    ),
                    scalar_demands=(ScalarDemand("kv", min_units=18000, desired_units=18000),),
                    preempt_lower_priority=False,
                    timeout_sec=1.0,
                )
            )
        ),
        asyncio.create_task(
            alloc.acquire(
                AllocationRequest(
                    requester="hw_s1",
                    scheduling_class=SchedulingClass.WORKER,
                    base_priority=30,
                    unit_demands=(
                        UnitDemand("slot", pinned_unit=1),
                        UnitDemand("gate", pinned_unit=0),
                    ),
                    scalar_demands=(ScalarDemand("kv", min_units=18000, desired_units=18000),),
                    preempt_lower_priority=False,
                    timeout_sec=1.0,
                )
            )
        ),
        asyncio.create_task(
            alloc.acquire(
                AllocationRequest(
                    requester="hw_aux_w",
                    scheduling_class=SchedulingClass.WORKER,
                    base_priority=30,
                    unit_demands=(
                        UnitDemand("aux", pinned_unit=0),
                        UnitDemand("gate", pinned_unit=0),
                    ),
                    scalar_demands=(ScalarDemand("aux_kv", min_units=4000, desired_units=4000),),
                    preempt_lower_priority=False,
                    timeout_sec=1.0,
                )
            )
        ),
        asyncio.create_task(
            alloc.acquire(
                AllocationRequest(
                    requester="hw_ex_aux",
                    scheduling_class=SchedulingClass.EXECUTIVE,
                    base_priority=18,
                    unit_demands=(
                        UnitDemand("aux", pinned_unit=1),
                        UnitDemand("gate", pinned_unit=0),
                    ),
                    scalar_demands=(ScalarDemand("aux_kv", min_units=4000, desired_units=4000),),
                    preempt_lower_priority=False,
                    timeout_sec=1.0,
                )
            )
        ),
    ]
    await asyncio.sleep(0.01)
    for w in alloc._waiters:
        w.enqueued_at_mono -= 100.0

    ex_lease = await alloc.acquire(
        AllocationRequest(
            requester="exec_k0_multi",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(
                UnitDemand("slot", pinned_unit=None),
                UnitDemand("aux", pinned_unit=None),
            ),
            scalar_demands=(
                ScalarDemand("kv", min_units=5000, desired_units=5000),
                ScalarDemand("aux_kv", min_units=1000, desired_units=1000),
            ),
            preempt_lower_priority=True,
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    assert ex_lease.granted_scalar("kv") == 5000
    assert ex_lease.granted_scalar("aux_kv") == 1000
    assert set(hooks_s.evict_calls) == {0, 1}
    assert hooks_a.evict_calls == []

    for t in waiter_tasks:
        t.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t
    await alloc.release(ex_lease)
    await alloc.release(gate_hold)


# ---------------------------------------------------------------------------
# REA13-03c: Cross-pool immutable pin propagates via fixed point
# ---------------------------------------------------------------------------


async def test_rea13_03c_cross_pool_immutable_pin_propagates_fixed_point() -> None:
    """When active `EXECUTIVE` `e1` holds `(slot:1, aux:0)` and `aux:0` is pinned by an aged
    `WORKER` on reserve-free `aux`, fixed-point `immutable_pins` treats `e1` as non-preemptible
    so `slot`'s `EXECUTIVE` reserve remains satisfied and aged `WORKER`'s pin on `slot:0` stays
    protected."""
    hooks = _TrackingHooks()
    alloc = PriorityResourceAllocator(aging_interval_sec=0.05)
    alloc.register_scalar_pool(
        ScalarPoolSpec(
            resource_id="kv",
            capacity=10000,
            reserves=(ClassReserve(SchedulingClass.EXECUTIVE, 5000),),
        )
    )
    alloc.register_unit_pool(
        UnitPoolSpec(
            resource_id="slot",
            unit_ids=(0, 1, 2, 3),
            coupled_scalar_pool="kv",
            proven_inplace_peak_bound=False,
            hooks=hooks,
            reserves=(ClassReserve(SchedulingClass.EXECUTIVE, 1),),
        )
    )
    alloc.register_unit_pool(UnitPoolSpec(resource_id="aux", unit_ids=(0, 1)))

    c0 = await alloc.acquire(
        AllocationRequest(
            requester="c0_worker",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=30,
            unit_demands=(UnitDemand("slot", pinned_unit=0),),
            scalar_demands=(ScalarDemand("kv", min_units=2000, desired_units=2000),),
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    c0.mark_active()
    c0.set_release_disposition(aborted=False, cached_scalars={"kv": 2000}, wipe_units=False)
    await alloc.release(c0)
    hooks.evict_calls.clear()

    e1 = await alloc.acquire(
        AllocationRequest(
            requester="e1_cross_pool",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=22,
            unit_demands=(UnitDemand("slot", pinned_unit=1), UnitDemand("aux", pinned_unit=0)),
            scalar_demands=(ScalarDemand("kv", min_units=5000, desired_units=5000),),
            preempt_policy="hard_abort",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    e1.mark_active()

    w2 = await alloc.acquire(
        AllocationRequest(
            requester="w2_worker",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=30,
            unit_demands=(UnitDemand("slot", pinned_unit=2),),
            scalar_demands=(ScalarDemand("kv", min_units=2000, desired_units=2000),),
            preempt_policy="hard_abort",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    w2.mark_active()

    hw_aux = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="hw_aux_pin0",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(UnitDemand("aux", pinned_unit=0),),
                preempt_lower_priority=False,
                timeout_sec=1.0,
            )
        )
    )
    hw_slot = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="hw_slot_pin0",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(UnitDemand("slot", pinned_unit=0), UnitDemand("aux", pinned_unit=0)),
                scalar_demands=(ScalarDemand("kv", min_units=1000, desired_units=1000),),
                preempt_lower_priority=False,
                timeout_sec=1.0,
            )
        )
    )
    await asyncio.sleep(0.01)
    for w in alloc._waiters:
        w.enqueued_at_mono -= 100.0

    ex_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="exec_fg",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=20,
                unit_demands=(UnitDemand("slot", pinned_unit=None),),
                scalar_demands=(ScalarDemand("kv", min_units=2500, desired_units=2500),),
                preempt_lower_priority=True,
                timeout_sec=0.5,
                track_task_ownership=False,
            )
        )
    )
    await asyncio.sleep(0.02)
    assert hooks.evict_calls == []
    assert w2.preempt_event.is_set()
    assert not e1.preempt_event.is_set()
    assert alloc._unit_pools["slot"].units[0].state == "cached"

    w2.set_release_disposition(aborted=True, cached_scalars={}, wipe_units=True)
    await alloc.release(w2)
    ex_lease = await asyncio.wait_for(ex_task, timeout=0.5)
    assert ex_lease.granted_scalar("kv") == 2500

    for t in (hw_aux, hw_slot):
        t.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t
    await alloc.release(ex_lease)
    await alloc.release(e1)


# ---------------------------------------------------------------------------
# REA13-04a: Whole-plan pruning eliminates 2-for-1 hard_abort over-preemption
# ---------------------------------------------------------------------------


async def test_rea13_04a_whole_plan_pruning_eliminates_two_for_one_hard_abort_over_preemption() -> (
    None
):
    """Fuzzer Trial 30: when preempting `slot:2` (`EXECUTIVE`, 2k) alone satisfies Step 1, Step 2,
    and `_post_check`, the planner MUST NOT commit both `slot:3` (`WORKER`) and `slot:2` (`H3`)."""
    hooks = _TrackingHooks()
    alloc = PriorityResourceAllocator(aging_interval_sec=0.05)
    alloc.register_scalar_pool(
        ScalarPoolSpec(
            resource_id="kv",
            capacity=14000,
            reserves=(
                ClassReserve(SchedulingClass.PERCEPTION, 2000),
                ClassReserve(SchedulingClass.EXECUTIVE, 4000),
            ),
        )
    )
    alloc.register_unit_pool(
        UnitPoolSpec(
            resource_id="slot",
            unit_ids=(0, 1, 2, 3),
            coupled_scalar_pool="kv",
            proven_inplace_peak_bound=False,
            hooks=hooks,
            reserves=(
                ClassReserve(SchedulingClass.PERCEPTION, 1),
                ClassReserve(SchedulingClass.EXECUTIVE, 1),
            ),
        )
    )

    p0 = await alloc.acquire(
        AllocationRequest(
            requester="p0_cache",
            scheduling_class=SchedulingClass.PERCEPTION,
            base_priority=10,
            unit_demands=(UnitDemand("slot", pinned_unit=0),),
            scalar_demands=(ScalarDemand("kv", min_units=4000, desired_units=4000),),
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    p0.mark_active()
    p0.set_release_disposition(aborted=False, cached_scalars={"kv": 4000}, wipe_units=False)
    await alloc.release(p0)
    hooks.evict_calls.clear()

    w1 = await alloc.acquire(
        AllocationRequest(
            requester="w1_graceful",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=25,
            unit_demands=(UnitDemand("slot", pinned_unit=1),),
            scalar_demands=(ScalarDemand("kv", min_units=3000, desired_units=3000),),
            preempt_policy="graceful_yield",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    w1.mark_active()

    e2 = await alloc.acquire(
        AllocationRequest(
            requester="e2_exec_hard",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=22,
            unit_demands=(UnitDemand("slot", pinned_unit=2),),
            scalar_demands=(ScalarDemand("kv", min_units=2000, desired_units=2000),),
            preempt_policy="hard_abort",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    e2.mark_active()

    w3 = await alloc.acquire(
        AllocationRequest(
            requester="w3_worker_hard",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=25,
            unit_demands=(UnitDemand("slot", pinned_unit=3),),
            scalar_demands=(ScalarDemand("kv", min_units=1000, desired_units=1000),),
            preempt_policy="hard_abort",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    w3.mark_active()

    hw0 = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="hw_0",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(UnitDemand("slot", pinned_unit=None),),
                scalar_demands=(ScalarDemand("kv", min_units=6000, desired_units=6000),),
                preempt_lower_priority=True,
                timeout_sec=1.0,
            )
        )
    )
    hw1 = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="hw_1",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(UnitDemand("slot", pinned_unit=1),),
                scalar_demands=(ScalarDemand("kv", min_units=2000, desired_units=2000),),
                preempt_lower_priority=False,
                timeout_sec=1.0,
            )
        )
    )
    await asyncio.sleep(0.01)
    for w in alloc._waiters:
        w.enqueued_at_mono -= 100.0

    eff_now = alloc._waiters[0].enqueued_at_mono + 100.0
    req = AllocationRequest(
        requester="exec_fg",
        scheduling_class=SchedulingClass.EXECUTIVE,
        base_priority=20,
        unit_demands=(UnitDemand("slot", pinned_unit=None),),
        scalar_demands=(ScalarDemand("kv", min_units=3000, desired_units=3000),),
        preempt_lower_priority=True,
        timeout_sec=0.5,
        track_task_ownership=False,
    )
    feas, evicts, victims, _ = alloc._plan_reclaim_or_preempt(
        req,
        target_desired=False,
        include_hard_abort=True,
        include_graceful_yield=True,
        higher_waiters=alloc._waiters,
        now_mono=eff_now,
    )
    assert feas is True
    assert len(victims) == 1, (
        f"Expected strictly 1 active victim; got {[v.requester for v in victims]}"
    )
    assert victims[0].lease_id == e2.lease_id
    assert evicts == []

    for t in (hw0, hw1):
        t.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t
    await alloc.release(w3)
    await alloc.release(e2)
    await alloc.release(w1)


# ---------------------------------------------------------------------------
# REA13-04b: Clean baseline prevents soft-pin + higher-priority inversion
# ---------------------------------------------------------------------------


async def test_rea13_04b_clean_baseline_prevents_soft_pin_priority_inversion() -> None:
    """When unpinned active `WORKER` `w2` (`slot:2`, prio 30) alone satisfies all constraints,
    Step 2 MUST NOT bake soft-pinned `slot:0` into the plan and force higher-priority `EXECUTIVE`
    `e1` (`slot:1`, prio 22) to be `hard_abort`ed."""
    hooks = _TrackingHooks()
    alloc = PriorityResourceAllocator(aging_interval_sec=0.05)
    alloc.register_scalar_pool(
        ScalarPoolSpec(
            resource_id="kv",
            capacity=10000,
            reserves=(ClassReserve(SchedulingClass.EXECUTIVE, 5000),),
        )
    )
    alloc.register_unit_pool(
        UnitPoolSpec(
            resource_id="slot",
            unit_ids=(0, 1, 2, 3),
            coupled_scalar_pool="kv",
            proven_inplace_peak_bound=False,
            hooks=hooks,
            reserves=(ClassReserve(SchedulingClass.EXECUTIVE, 1),),
        )
    )
    alloc.register_unit_pool(UnitPoolSpec(resource_id="aux", unit_ids=(0,)))

    aux_hold = await alloc.acquire(
        AllocationRequest(
            requester="aux_hold",
            scheduling_class=SchedulingClass.PERCEPTION,
            base_priority=10,
            unit_demands=(UnitDemand("aux", pinned_unit=0),),
            preempt_policy="non_preemptible",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    aux_hold.mark_active()

    c0 = await alloc.acquire(
        AllocationRequest(
            requester="c0_worker",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=30,
            unit_demands=(UnitDemand("slot", pinned_unit=0),),
            scalar_demands=(ScalarDemand("kv", min_units=2000, desired_units=2000),),
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    c0.mark_active()
    c0.set_release_disposition(aborted=False, cached_scalars={"kv": 2000}, wipe_units=False)
    await alloc.release(c0)
    hooks.evict_calls.clear()

    e1 = await alloc.acquire(
        AllocationRequest(
            requester="e1_exec_hard",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=22,
            unit_demands=(UnitDemand("slot", pinned_unit=1),),
            scalar_demands=(ScalarDemand("kv", min_units=5000, desired_units=5000),),
            preempt_policy="hard_abort",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    e1.mark_active()

    w2 = await alloc.acquire(
        AllocationRequest(
            requester="w2_worker_hard",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=30,
            unit_demands=(UnitDemand("slot", pinned_unit=2),),
            scalar_demands=(ScalarDemand("kv", min_units=2000, desired_units=2000),),
            preempt_policy="hard_abort",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    w2.mark_active()

    hw = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="hw_pin0",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(UnitDemand("slot", pinned_unit=0), UnitDemand("aux", pinned_unit=0)),
                scalar_demands=(ScalarDemand("kv", min_units=1000, desired_units=1000),),
                preempt_lower_priority=False,
                timeout_sec=1.0,
            )
        )
    )
    await asyncio.sleep(0.01)
    alloc._waiters[0].enqueued_at_mono -= 100.0

    ex_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="exec_fg",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=20,
                unit_demands=(UnitDemand("slot", pinned_unit=None),),
                scalar_demands=(ScalarDemand("kv", min_units=2500, desired_units=2500),),
                preempt_lower_priority=True,
                timeout_sec=0.5,
                track_task_ownership=False,
            )
        )
    )
    await asyncio.sleep(0.02)
    assert hooks.evict_calls == [], f"Expected zero cache evictions; got {hooks.evict_calls}"
    assert w2.preempt_event.is_set()
    assert not e1.preempt_event.is_set(), (
        "Higher-priority active EXECUTIVE e1 was spuriously hard_aborted instead of WORKER w2!"
    )
    assert alloc._unit_pools["slot"].units[0].state == "cached"

    w2.set_release_disposition(aborted=True, cached_scalars={}, wipe_units=True)
    await alloc.release(w2)
    ex_lease = await asyncio.wait_for(ex_task, timeout=0.5)
    assert ex_lease.granted_scalar("kv") == 2500

    hw.cancel()
    with pytest.raises(asyncio.CancelledError):
        await hw
    await alloc.release(ex_lease)
    await alloc.release(e1)
    await alloc.release(aux_hold)


# ---------------------------------------------------------------------------
# REA13-05: `later_warm_tentative` ranks by reserve-adjusted headroom
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("slot_first", [True, False])
async def test_rea13_05_later_warm_tentative_prefers_non_reserve_bound_warm_candidate(
    slot_first: bool,
) -> None:
    """When dual unpinned warm pools each contain a larger reserve-bound `PERCEPTION` cache (1200
    <= 2560, net headroom 0) and a smaller `WORKER` cache (1000, net headroom +1000), immediate
    admission MUST pick `(slot:2, aux:2)` in both demand orders without timing out."""
    alloc = PriorityResourceAllocator(aging_interval_sec=0.05)
    for sid in ("kv", "aux_kv"):
        alloc.register_scalar_pool(
            ScalarPoolSpec(
                resource_id=sid,
                capacity=10000,
                reserves=(ClassReserve(SchedulingClass.PERCEPTION, 2560),),
            )
        )
    for up_id, sid in (("slot", "kv"), ("aux", "aux_kv")):
        alloc.register_unit_pool(
            UnitPoolSpec(
                resource_id=up_id,
                unit_ids=(0, 1, 2, 3),
                coupled_scalar_pool=sid,
                proven_inplace_peak_bound=True,
                reserves=(ClassReserve(SchedulingClass.PERCEPTION, 1),),
            )
        )

    active = []
    for up_id, sid in (("slot", "kv"), ("aux", "aux_kv")):
        # unit 0: cached PERCEPTION 1200 (reserve-bound -> 0 net headroom)
        p0 = await alloc.acquire(
            AllocationRequest(
                requester=f"{up_id}_p0",
                scheduling_class=SchedulingClass.PERCEPTION,
                base_priority=10,
                unit_demands=(UnitDemand(up_id, pinned_unit=0),),
                scalar_demands=(ScalarDemand(sid, min_units=1200, desired_units=1200),),
                timeout_sec=0.5,
                track_task_ownership=False,
            )
        )
        p0.mark_active()
        p0.set_release_disposition(aborted=False, cached_scalars={sid: 1200}, wipe_units=False)
        await alloc.release(p0)

        # unit 2: cached WORKER 1000 (+1000 net headroom)
        w2 = await alloc.acquire(
            AllocationRequest(
                requester=f"{up_id}_w2",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(UnitDemand(up_id, pinned_unit=2),),
                scalar_demands=(ScalarDemand(sid, min_units=1000, desired_units=1000),),
                timeout_sec=0.5,
                track_task_ownership=False,
            )
        )
        w2.mark_active()
        w2.set_release_disposition(aborted=False, cached_scalars={sid: 1000}, wipe_units=False)
        await alloc.release(w2)

        # units 1 & 3: active non_preemptible WORKER 3000 each
        for uid in (1, 3):
            a = await alloc.acquire(
                AllocationRequest(
                    requester=f"{up_id}_a{uid}",
                    scheduling_class=SchedulingClass.WORKER,
                    base_priority=30,
                    unit_demands=(UnitDemand(up_id, pinned_unit=uid),),
                    scalar_demands=(ScalarDemand(sid, min_units=3000, desired_units=3000),),
                    preempt_policy="non_preemptible",
                    timeout_sec=0.5,
                    track_task_ownership=False,
                )
            )
            a.mark_active()
            active.append(a)

    h_kv = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="h_kv",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(UnitDemand("slot", pinned_unit=1),),
                scalar_demands=(ScalarDemand("kv", min_units=3440, desired_units=3440),),
                preempt_lower_priority=False,
                timeout_sec=1.0,
            )
        )
    )
    h_aux = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="h_aux",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(UnitDemand("aux", pinned_unit=1),),
                scalar_demands=(ScalarDemand("aux_kv", min_units=3440, desired_units=3440),),
                preempt_lower_priority=False,
                timeout_sec=1.0,
            )
        )
    )
    await asyncio.sleep(0.01)
    for w in alloc._waiters:
        w.enqueued_at_mono -= 100.0

    u_slot = UnitDemand("slot", pinned_unit=None, reuse_eligible=lambda _: True)
    u_aux = UnitDemand("aux", pinned_unit=None, reuse_eligible=lambda _: True)
    uds = (u_slot, u_aux) if slot_first else (u_aux, u_slot)

    ex_lease = await alloc.acquire(
        AllocationRequest(
            requester="exec_dual_warm",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=22,
            unit_demands=uds,
            scalar_demands=(
                ScalarDemand("kv", min_units=1000, desired_units=1000),
                ScalarDemand("aux_kv", min_units=1000, desired_units=1000),
            ),
            preempt_lower_priority=False,
            timeout_sec=0.2,
            track_task_ownership=False,
        )
    )
    assert ex_lease.assigned_unit("slot") == 2
    assert ex_lease.assigned_unit("aux") == 2

    for t in (h_kv, h_aux):
        t.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t
    await alloc.release(ex_lease)
    for a in active:
        await alloc.release(a)

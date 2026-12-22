"""
Regression tests for Fresh-Eyes Re-Audit 11 findings (`REA11-01`..`REA11-05`).

Verifies:
- `REA11-01`: Symmetric `has_lower_cls_hw` gating prevents lower-class backfillers behind
  `H(preempt_lower_priority=False)` from skipping idle caches to spuriously `hard_abort` active
  leases (`H3`), and exact non-reserve-bound cache filtering allows above-reserve higher-class
  idle caches (`PERCEPTION`) to be evicted ahead of active `hard_abort` victims.
- `REA11-02`: Multi-pinned / mixed-pinned own-class reserve holders (2 pinned cached, 2 pinned
  active `EXECUTIVE_ASYNC`, or pinned cached + active `EXECUTIVE_ASYNC`) clear jointly in
  `_post_check()` reconciliation without starving higher-class callers.
- `REA11-03`: `WeakKeyDictionary` task ownership prevents recycled CPython `id(task)` heap
  addresses from raising false `NestedLeaseAcquisitionError` across 50 sequential short-lived
  tasks (while still rejecting true same-task nested blocking acquires).
- `REA11-04`: Backward greedy pruning removes unrelated idle caches (`Slot 3` `WORKER`) from
  Phase 3 combined cache+victim reconciliation so only strictly minimal evictions execute.
- `REA11-05`: Dual-unpinned multi-pool warm requests admit identically in both demand orders
  by deferring unpinned warm pools until another warm pool flips `constraints_satisfied`.
"""

from __future__ import annotations

import asyncio
import gc
from dataclasses import dataclass, field

import pytest

from cat_ai.runtime.resource_allocator import (
    AllocationRequest,
    ClassReserve,
    NestedLeaseAcquisitionError,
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


def _make_prod_alloc(
    *,
    n_slots: int = 4,
    proven_inplace_peak_bound: bool = False,
    hooks: _TrackingHooks | None = None,
) -> PriorityResourceAllocator:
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
            unit_ids=tuple(range(n_slots)),
            coupled_scalar_pool="kv",
            proven_inplace_peak_bound=proven_inplace_peak_bound,
            hooks=hooks,
            reserves=(
                ClassReserve(SchedulingClass.PERCEPTION, 1),
                ClassReserve(SchedulingClass.EXECUTIVE, 1),
            ),
        )
    )
    return alloc


# ---------------------------------------------------------------------------
# REA11-01a: Lower-class backfiller behind H(no-preempt) must NOT bypass cache to hard_abort
# ---------------------------------------------------------------------------


async def test_rea11_01a_lower_class_backfiller_does_not_skip_idle_cache_to_hard_abort() -> None:
    """Behind H(EXECUTIVE, preempt_lower_priority=False), lower-class WORKER backfiller MUST NOT
    skip idle cached Slot 0 to spuriously hard_abort active CONSOLIDATION on Slot 3 (`H3`)."""
    hooks = _TrackingHooks()
    alloc = PriorityResourceAllocator()
    alloc.register_scalar_pool(ScalarPoolSpec(resource_id="kv", capacity=13000))
    alloc.register_unit_pool(
        UnitPoolSpec(
            resource_id="slot",
            unit_ids=(0, 1, 2, 3),
            coupled_scalar_pool="kv",
            proven_inplace_peak_bound=True,
            hooks=hooks,
        )
    )

    # Slot 0 cached WORKER (4,000 KV)
    s0 = await alloc.acquire(
        AllocationRequest(
            requester="s0_cache",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=30,
            unit_demands=(UnitDemand("slot", pinned_unit=0),),
            scalar_demands=(ScalarDemand("kv", min_units=4000, desired_units=4000),),
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    s0.mark_active()
    s0.set_release_disposition(aborted=False, cached_scalars={"kv": 4000}, wipe_units=False)
    await alloc.release(s0)
    hooks.evict_calls.clear()

    # Slot 1 active non_preemptible EXECUTIVE (2,000 KV); Slot 2 available
    s1 = await alloc.acquire(
        AllocationRequest(
            requester="s1_exec",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot", pinned_unit=1),),
            scalar_demands=(ScalarDemand("kv", min_units=2000, desired_units=2000),),
            preempt_policy="non_preemptible",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    s1.mark_active()

    # Slot 3 active hard_abort CONSOLIDATION (base=40, 3,000 KV)
    s3 = await alloc.acquire(
        AllocationRequest(
            requester="s3_consol",
            scheduling_class=SchedulingClass.CONSOLIDATION,
            base_priority=40,
            unit_demands=(UnitDemand("slot", pinned_unit=3),),
            scalar_demands=(ScalarDemand("kv", min_units=3000, desired_units=3000),),
            preempt_policy="hard_abort",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    s3.mark_active()

    # H (EXECUTIVE, base=20, pinned Slot 1, min=6,000, preempt_lower_priority=False) queues
    h_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="h_exec",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=20,
                unit_demands=(UnitDemand("slot", pinned_unit=1),),
                scalar_demands=(ScalarDemand("kv", min_units=6000, desired_units=6000),),
                preempt_lower_priority=False,
                timeout_sec=1.0,
            )
        )
    )
    await asyncio.sleep(0.01)

    # Lower-class WORKER (base=30, unpinned, min=3,000, preempt_lower_priority=True):
    # MUST NOT bypass idle Slot 0 to spuriously hard_abort active CONSOLIDATION on Slot 3!
    with pytest.raises(TimeoutError):
        await alloc.acquire(
            AllocationRequest(
                requester="l_worker",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(UnitDemand("slot", pinned_unit=None),),
                scalar_demands=(ScalarDemand("kv", min_units=3000, desired_units=3000),),
                preempt_lower_priority=True,
                timeout_sec=0.05,
                track_task_ownership=False,
            )
        )
    assert not s3.preempt_event.is_set(), (
        "Lower-class backfiller skipped idle Slot 0 and spuriously hard_aborted active Slot 3!"
    )

    h_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await h_task
    await alloc.release(s3)
    await alloc.release(s1)


# ---------------------------------------------------------------------------
# REA11-01b: Above-reserve higher-class idle cache evicted ahead of active hard_abort
# ---------------------------------------------------------------------------


async def test_rea11_01b_above_reserve_higher_class_cache_evicted_before_active_victim() -> None:
    """When PERCEPTION's reserve is already satisfied by active Slot 0 (3,000 KV), idle cached
    PERCEPTION on Slot 1 (6,000 KV) is above reserve and MUST be evicted before active WORKER
    on Slot 3 (`H3`) — and prevents starvation when no active victim exists."""
    hooks = _TrackingHooks()
    alloc = _make_prod_alloc(n_slots=4, proven_inplace_peak_bound=False, hooks=hooks)

    # Slot 1 cached PERCEPTION (6,000 KV)
    p1 = await alloc.acquire(
        AllocationRequest(
            requester="p1_cache",
            scheduling_class=SchedulingClass.PERCEPTION,
            base_priority=10,
            unit_demands=(UnitDemand("slot", pinned_unit=1),),
            scalar_demands=(ScalarDemand("kv", min_units=6000, desired_units=6000),),
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    p1.mark_active()
    p1.set_release_disposition(aborted=False, cached_scalars={"kv": 6000}, wipe_units=False)
    await alloc.release(p1)
    hooks.evict_calls.clear()

    # Slot 0 active non_preemptible PERCEPTION (3,000 KV -> PERCEPTION reserve 1/2560 satisfied!)
    p0 = await alloc.acquire(
        AllocationRequest(
            requester="p0_active",
            scheduling_class=SchedulingClass.PERCEPTION,
            base_priority=10,
            unit_demands=(UnitDemand("slot", pinned_unit=0),),
            scalar_demands=(ScalarDemand("kv", min_units=3000, desired_units=3000),),
            preempt_policy="non_preemptible",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    p0.mark_active()

    # Slot 3 active hard_abort WORKER (6,000 KV); Slot 2 available
    w3 = await alloc.acquire(
        AllocationRequest(
            requester="w3_hard",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=25,
            unit_demands=(UnitDemand("slot", pinned_unit=3),),
            scalar_demands=(ScalarDemand("kv", min_units=6000, desired_units=6000),),
            preempt_policy="hard_abort",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    w3.mark_active()

    # Aged WORKER (preempt_lower_priority=False, min=9,000)
    w_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="w_aged",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(UnitDemand("slot", pinned_unit=None),),
                scalar_demands=(ScalarDemand("kv", min_units=9000, desired_units=9000),),
                preempt_lower_priority=False,
                timeout_sec=1.0,
            )
        )
    )
    await asyncio.sleep(0.01)
    alloc._waiters[0].enqueued_at_mono -= 100.0

    # EXECUTIVE (base=20, min=6,000): MUST evict above-reserve idle Slot 1 (NOT abort active w3!)
    ex_lease = await alloc.acquire(
        AllocationRequest(
            requester="exec_6k",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot", pinned_unit=None),),
            scalar_demands=(ScalarDemand("kv", min_units=6000, desired_units=6000),),
            preempt_lower_priority=True,
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    assert ex_lease.granted_scalar("kv") == 6000
    assert hooks.evict_calls == [1]
    assert not w3.preempt_event.is_set(), (
        "Spuriously hard_aborted active Slot 3 instead of evicting above-reserve PERCEPTION Slot 1!"
    )

    w_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await w_task
    await alloc.release(ex_lease)
    await alloc.release(w3)
    await alloc.release(p0)


# ---------------------------------------------------------------------------
# REA11-02: Multi-pinned & mixed-pinned own-class reserve holders clear jointly
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["mixed_pinned", "two_pinned_active", "two_pinned_cached"])
async def test_rea11_02_multi_and_mixed_pinned_reserve_holders_clear_jointly(mode: str) -> None:
    """Higher-class EXECUTIVE_FG (5,000 <= 5,632) must NOT starve when its clearable reserve
    holders are pinned by aged WORKER waiter(s) across mixed cached+active, 2x active, or 2x cached."""
    hooks = _TrackingHooks()
    alloc = _make_prod_alloc(n_slots=4, proven_inplace_peak_bound=False, hooks=hooks)

    held = []
    preemptibles = []

    if mode in ("mixed_pinned", "two_pinned_cached"):
        c1 = await alloc.acquire(
            AllocationRequest(
                requester="c1",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=20,
                unit_demands=(UnitDemand("slot", pinned_unit=1),),
                scalar_demands=(ScalarDemand("kv", min_units=6000, desired_units=6000),),
                timeout_sec=0.5,
                track_task_ownership=False,
            )
        )
        c1.mark_active()
        c1.set_release_disposition(aborted=False, cached_scalars={"kv": 6000}, wipe_units=False)
        await alloc.release(c1)

    if mode == "two_pinned_cached":
        c2 = await alloc.acquire(
            AllocationRequest(
                requester="c2",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=20,
                unit_demands=(UnitDemand("slot", pinned_unit=2),),
                scalar_demands=(ScalarDemand("kv", min_units=6000, desired_units=6000),),
                timeout_sec=0.5,
                track_task_ownership=False,
            )
        )
        c2.mark_active()
        c2.set_release_disposition(aborted=False, cached_scalars={"kv": 6000}, wipe_units=False)
        await alloc.release(c2)

    hooks.evict_calls.clear()

    p0 = await alloc.acquire(
        AllocationRequest(
            requester="p0",
            scheduling_class=SchedulingClass.PERCEPTION,
            base_priority=10,
            unit_demands=(UnitDemand("slot", pinned_unit=0),),
            scalar_demands=(ScalarDemand("kv", min_units=4000, desired_units=4000),),
            preempt_policy="non_preemptible",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    p0.mark_active()
    held.append(p0)

    if mode == "two_pinned_active":
        ea1 = await alloc.acquire(
            AllocationRequest(
                requester="ea1",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=22,
                unit_demands=(UnitDemand("slot", pinned_unit=1),),
                scalar_demands=(ScalarDemand("kv", min_units=6000, desired_units=6000),),
                preempt_policy="hard_abort",
                timeout_sec=0.5,
                track_task_ownership=False,
            )
        )
        ea1.mark_active()
        held.append(ea1)
        preemptibles.append(ea1)

    if mode in ("mixed_pinned", "two_pinned_active"):
        ea2 = await alloc.acquire(
            AllocationRequest(
                requester="ea2",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=22,
                unit_demands=(UnitDemand("slot", pinned_unit=2),),
                scalar_demands=(ScalarDemand("kv", min_units=6000, desired_units=6000),),
                preempt_policy="hard_abort",
                timeout_sec=0.5,
                track_task_ownership=False,
            )
        )
        ea2.mark_active()
        held.append(ea2)
        preemptibles.append(ea2)

    # Queue two aged WORKER waiters pinning Slot 1 and Slot 2 (or unpinned for mixed_pinned)
    w_tasks = [
        asyncio.create_task(
            alloc.acquire(
                AllocationRequest(
                    requester="w1",
                    scheduling_class=SchedulingClass.WORKER,
                    base_priority=30,
                    unit_demands=(UnitDemand("slot", pinned_unit=1),),
                    scalar_demands=(ScalarDemand("kv", min_units=16000, desired_units=16000),),
                    preempt_lower_priority=False,
                    timeout_sec=1.0,
                )
            )
        ),
        asyncio.create_task(
            alloc.acquire(
                AllocationRequest(
                    requester="w2",
                    scheduling_class=SchedulingClass.WORKER,
                    base_priority=30,
                    unit_demands=(
                        UnitDemand("slot", pinned_unit=None if mode == "mixed_pinned" else 2),
                    ),
                    scalar_demands=(ScalarDemand("kv", min_units=16000, desired_units=16000),),
                    preempt_lower_priority=False,
                    timeout_sec=1.0,
                )
            )
        ),
    ]
    await asyncio.sleep(0.01)
    assert len(alloc._waiters) == 2
    for w in alloc._waiters:
        w.enqueued_at_mono -= 100.0

    fg_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="exec_fg",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=20,
                unit_demands=(UnitDemand("slot", pinned_unit=None),),
                scalar_demands=(ScalarDemand("kv", min_units=5000, desired_units=5000),),
                preempt_lower_priority=True,
                timeout_sec=0.5,
                track_task_ownership=False,
            )
        )
    )
    for _ in range(5):
        await asyncio.sleep(0.01)
        for v in list(preemptibles):
            if v.preempt_event.is_set():
                v.set_release_disposition(aborted=True, cached_scalars={}, wipe_units=True)
                await alloc.release(v)
                preemptibles.remove(v)
                held.remove(v)
        if fg_task.done():
            break

    fg_lease = await asyncio.wait_for(fg_task, timeout=0.5)
    assert fg_lease.granted_scalar("kv") == 5000

    for wt in w_tasks:
        wt.cancel()
        with pytest.raises(asyncio.CancelledError):
            await wt
    await alloc.release(fg_lease)
    for h in held:
        await alloc.release(h)


# ---------------------------------------------------------------------------
# REA11-03: WeakKeyDictionary task ownership prevents id(task) recycling collisions
# ---------------------------------------------------------------------------


async def test_rea11_03_gc_recycled_task_addresses_never_raise_false_nested_acquire() -> None:
    """50 sequential short-lived tasks acquiring leases with `track_task_ownership=True` and
    returning them to caller must never hit false `NestedLeaseAcquisitionError` after GC,
    while true same-task nested acquire MUST still raise."""
    alloc = PriorityResourceAllocator()
    alloc.register_scalar_pool(ScalarPoolSpec(resource_id="kv", capacity=100000))

    async def _acquire_once(i: int):
        return await alloc.acquire(
            AllocationRequest(
                requester=f"t_{i}",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                scalar_demands=(ScalarDemand("kv", min_units=100, desired_units=100),),
                track_task_ownership=True,
                timeout_sec=0.5,
            )
        )

    # Warm up CPython's asyncio.Task freelist so subsequent sequential tasks reliably recycle
    # memory addresses (`REA12-05`).
    async def _noop() -> None:
        return None

    for _ in range(30):
        await asyncio.create_task(_noop())
    await asyncio.sleep(0)
    gc.collect()

    leases = []
    seen_task_ids: set[int] = set()
    for i in range(50):
        t = asyncio.create_task(_acquire_once(i))
        seen_task_ids.add(id(t))
        lease = await t
        del t
        leases.append(lease)
        await asyncio.sleep(0)
        gc.collect()  # Aggressively recycle completed asyncio.Task addresses!
    assert len(seen_task_ids) < 50, "Expected CPython Task address recycling during test!"

    # True same-task nested blocking acquire MUST still be rejected (`H5`)
    same_task_lease = await alloc.acquire(
        AllocationRequest(
            requester="same_outer",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=30,
            scalar_demands=(ScalarDemand("kv", min_units=100, desired_units=100),),
            track_task_ownership=True,
            timeout_sec=0.5,
        )
    )
    with pytest.raises(NestedLeaseAcquisitionError):
        await alloc.acquire(
            AllocationRequest(
                requester="same_inner",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                scalar_demands=(ScalarDemand("kv", min_units=100, desired_units=100),),
                track_task_ownership=True,
                timeout_sec=0.5,
            )
        )

    await alloc.release(same_task_lease)
    for l_item in leases:
        await alloc.release(l_item)
    gc.collect()
    assert not alloc._task_owned_leases


# ---------------------------------------------------------------------------
# REA11-04: Phase 3 backward greedy pruning avoids unrelated cache over-eviction
# ---------------------------------------------------------------------------


async def test_rea11_04_phase3_prunes_unrelated_worker_cache_over_eviction() -> None:
    """In Phase 3 combined cache+victim reconciliation, unrelated WORKER cache on Slot 3 MUST be
    pruned so only Slot 2 (EXECUTIVE cache) is evicted alongside preempting ea4 (`H3`)."""
    hooks = _TrackingHooks()
    alloc = _make_prod_alloc(n_slots=5, proven_inplace_peak_bound=False, hooks=hooks)

    c2 = await alloc.acquire(
        AllocationRequest(
            requester="c2_exec",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot", pinned_unit=2),),
            scalar_demands=(ScalarDemand("kv", min_units=6000, desired_units=6000),),
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    c2.mark_active()
    c2.set_release_disposition(aborted=False, cached_scalars={"kv": 6000}, wipe_units=False)
    await alloc.release(c2)

    c3 = await alloc.acquire(
        AllocationRequest(
            requester="c3_worker",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=30,
            unit_demands=(UnitDemand("slot", pinned_unit=3),),
            scalar_demands=(ScalarDemand("kv", min_units=2000, desired_units=2000),),
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    c3.mark_active()
    c3.set_release_disposition(aborted=False, cached_scalars={"kv": 2000}, wipe_units=False)
    await alloc.release(c3)
    hooks.evict_calls.clear()

    p0 = await alloc.acquire(
        AllocationRequest(
            requester="p0",
            scheduling_class=SchedulingClass.PERCEPTION,
            base_priority=10,
            unit_demands=(UnitDemand("slot", pinned_unit=0),),
            scalar_demands=(ScalarDemand("kv", min_units=3000, desired_units=3000),),
            preempt_policy="non_preemptible",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    p0.mark_active()

    ea4 = await alloc.acquire(
        AllocationRequest(
            requester="ea4",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=22,
            unit_demands=(UnitDemand("slot", pinned_unit=4),),
            scalar_demands=(ScalarDemand("kv", min_units=6000, desired_units=6000),),
            preempt_policy="hard_abort",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    ea4.mark_active()

    w_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="w_aged_pin_1",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(UnitDemand("slot", pinned_unit=1),),
                scalar_demands=(ScalarDemand("kv", min_units=16000, desired_units=16000),),
                preempt_lower_priority=False,
                timeout_sec=1.0,
            )
        )
    )
    await asyncio.sleep(0.01)
    alloc._waiters[0].enqueued_at_mono -= 100.0

    fg_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="fg_minimal_phase3",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=20,
                unit_demands=(UnitDemand("slot", pinned_unit=None),),
                scalar_demands=(ScalarDemand("kv", min_units=5000, desired_units=5000),),
                preempt_lower_priority=True,
                timeout_sec=0.5,
                track_task_ownership=False,
            )
        )
    )
    await asyncio.sleep(0.02)
    assert ea4.preempt_event.is_set()
    assert hooks.evict_calls == [2], (
        f"Phase 3 over-evicted unrelated WORKER cache Slot 3; got evicts={hooks.evict_calls}"
    )
    assert alloc._unit_pools["slot"].units[3].state == "cached"

    ea4.set_release_disposition(aborted=True, cached_scalars={}, wipe_units=True)
    await alloc.release(ea4)
    fg_lease = await asyncio.wait_for(fg_task, timeout=0.5)
    assert fg_lease.granted_scalar("kv") == 5000

    w_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await w_task
    await alloc.release(fg_lease)
    await alloc.release(p0)


# ---------------------------------------------------------------------------
# REA11-05: Dual-unpinned multi-pool warm ordering admits in both demand orders
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("slot_first", [True, False])
async def test_rea11_05_dual_unpinned_multi_pool_warm_admits_in_both_orders(
    slot_first: bool,
) -> None:
    """When BOTH `slot` and `aux` are unpinned (`slot:0` oversized cached 6k + `slot:2` available;
    `aux:0` warm 1k unlocking `H_aux`), immediate admission succeeds in BOTH demand orders."""
    hooks_s = _TrackingHooks()
    hooks_a = _TrackingHooks()
    alloc = PriorityResourceAllocator(aging_interval_sec=0.05)
    alloc.register_scalar_pool(ScalarPoolSpec(resource_id="kv", capacity=10000))
    alloc.register_scalar_pool(ScalarPoolSpec(resource_id="aux_kv", capacity=10000))
    alloc.register_unit_pool(
        UnitPoolSpec(
            resource_id="slot",
            unit_ids=(0, 1, 2),
            coupled_scalar_pool="kv",
            proven_inplace_peak_bound=True,
            hooks=hooks_s,
        )
    )
    alloc.register_unit_pool(
        UnitPoolSpec(
            resource_id="aux",
            unit_ids=(0, 1, 2),
            coupled_scalar_pool="aux_kv",
            proven_inplace_peak_bound=True,
            hooks=hooks_a,
        )
    )

    s0 = await alloc.acquire(
        AllocationRequest(
            requester="s0_6k",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot", pinned_unit=0),),
            scalar_demands=(ScalarDemand("kv", min_units=6000, desired_units=6000),),
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    s0.mark_active()
    s0.set_release_disposition(aborted=False, cached_scalars={"kv": 6000}, wipe_units=False)
    await alloc.release(s0)
    s1 = await alloc.acquire(
        AllocationRequest(
            requester="s1_2k",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=30,
            unit_demands=(UnitDemand("slot", pinned_unit=1),),
            scalar_demands=(ScalarDemand("kv", min_units=2000, desired_units=2000),),
            preempt_policy="non_preemptible",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    s1.mark_active()

    a0 = await alloc.acquire(
        AllocationRequest(
            requester="a0_1k",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=30,
            unit_demands=(UnitDemand("aux", pinned_unit=0),),
            scalar_demands=(ScalarDemand("aux_kv", min_units=1000, desired_units=1000),),
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    a0.mark_active()
    a0.set_release_disposition(aborted=False, cached_scalars={"aux_kv": 1000}, wipe_units=False)
    await alloc.release(a0)
    a1 = await alloc.acquire(
        AllocationRequest(
            requester="a1_4k",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=30,
            unit_demands=(UnitDemand("aux", pinned_unit=1),),
            scalar_demands=(ScalarDemand("aux_kv", min_units=4000, desired_units=4000),),
            preempt_policy="non_preemptible",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    a1.mark_active()
    a2 = await alloc.acquire(
        AllocationRequest(
            requester="a2_4k",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=30,
            unit_demands=(UnitDemand("aux", pinned_unit=2),),
            scalar_demands=(ScalarDemand("aux_kv", min_units=4000, desired_units=4000),),
            preempt_policy="non_preemptible",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    a2.mark_active()
    hooks_s.evict_calls.clear()
    hooks_a.evict_calls.clear()

    h_kv = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="h_kv",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(UnitDemand("slot", pinned_unit=1),),
                scalar_demands=(ScalarDemand("kv", min_units=5000, desired_units=5000),),
                preempt_lower_priority=True,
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
                scalar_demands=(ScalarDemand("aux_kv", min_units=5000, desired_units=5000),),
                preempt_lower_priority=False,
                timeout_sec=1.0,
            )
        )
    )
    await asyncio.sleep(0.01)
    for w in alloc._waiters:
        w.enqueued_at_mono -= 100.0

    # Both unit demands are UNPINNED (`pinned_unit=None`)!
    u_slot = UnitDemand("slot", pinned_unit=None)
    u_aux = UnitDemand("aux", pinned_unit=None, reuse_eligible=lambda _: True)
    uds = (u_slot, u_aux) if slot_first else (u_aux, u_slot)

    ex_lease = await alloc.acquire(
        AllocationRequest(
            requester="exec_dual_unpinned",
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
    assert ex_lease.assigned_unit("aux") == 0
    assert ex_lease.assigned_unit("slot") == 2
    assert hooks_s.evict_calls == []
    assert hooks_a.evict_calls == []

    for t in (h_kv, h_aux):
        t.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t
    await alloc.release(ex_lease)
    await alloc.release(s1)
    await alloc.release(a1)
    await alloc.release(a2)

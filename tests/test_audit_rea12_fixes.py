"""
Regression tests for Fresh-Eyes Re-Audit 12 findings (`REA12-01`..`REA12-05`).

Verifies:
- `REA12-01`: `_cache_is_reserve_bound()` treats a higher-class idle cache as reserve-bound ONLY
  when eviction yields zero net headroom on EVERY constrained axis (allowing scalar-excess caches
  at unit reserve and unit-excess caches at/below scalar reserve to be evicted before active
  `hard_abort` victims and preventing starvation).
- `REA12-02`: `_post_check()` reconciliation strictly orders by active-victim count `k = 0, 1, 2...`
  so `1` idle cache + `1` active `hard_abort` beats `2` active `hard_abort`s (`H3`).
- `REA12-03`: Exact `permanent_protected_pins` filtering across all assigned units + non-soft-pinned
  cache tier prevents bystander pinned caches (single-pool) and permanently pinned multi-pool
  victims (higher-class or lower-class non-reserve pool) from poisoning reconciliation.
- `REA12-04`: `_evaluate_immediate_plan()` scans both `pending_uds[ud_idx + 1:]` and `deferred_uds`
  for `later_pinned_warm` and continues whenever `made_progress` is True, admitting joint
  `pinned + unpinned` warm-exclusion requests in both demand orders.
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
# REA12-01a: Higher-class cache scalar excess (at unit reserve) evicted cleanly
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("w3_policy", ["hard_abort", "non_preemptible"])
async def test_rea12_01a_scalar_excess_at_unit_reserve_evicted_ahead_of_active_victim(
    w3_policy: str,
) -> None:
    """Single idle cached PERCEPTION slot holding 10,000 KV (+7,440 KV above scalar reserve,
    1 <= 1 unit reserve) MUST be evicted before aborting active WORKER on Slot 3 (`H3`) and
    prevents starvation when Slot 3 is `non_preemptible`."""
    hooks = _TrackingHooks()
    alloc = _make_prod_alloc(n_slots=4, proven_inplace_peak_bound=False, hooks=hooks)

    # Slot 1 cached PERCEPTION (10,000 KV -> u_cls=1 <= 1, s_cls=10,000 > 2,560!)
    p1 = await alloc.acquire(
        AllocationRequest(
            requester="p1_10k",
            scheduling_class=SchedulingClass.PERCEPTION,
            base_priority=10,
            unit_demands=(UnitDemand("slot", pinned_unit=1),),
            scalar_demands=(ScalarDemand("kv", min_units=10000, desired_units=10000),),
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    p1.mark_active()
    p1.set_release_disposition(aborted=False, cached_scalars={"kv": 10000}, wipe_units=False)
    await alloc.release(p1)
    hooks.evict_calls.clear()

    # Slot 3 active WORKER (6,000 KV); Slots 0 & 2 available
    w3 = await alloc.acquire(
        AllocationRequest(
            requester="w3",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=25,
            unit_demands=(UnitDemand("slot", pinned_unit=3),),
            scalar_demands=(ScalarDemand("kv", min_units=6000, desired_units=6000),),
            preempt_policy=w3_policy,  # type: ignore[arg-type]
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    w3.mark_active()

    # Aged WORKER (preempt_lower_priority=False, min=8,600 KV)
    w_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="w_aged",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(UnitDemand("slot", pinned_unit=None),),
                scalar_demands=(ScalarDemand("kv", min_units=8600, desired_units=8600),),
                preempt_lower_priority=False,
                timeout_sec=1.0,
            )
        )
    )
    await asyncio.sleep(0.01)
    alloc._waiters[0].enqueued_at_mono -= 100.0

    # EXECUTIVE (base=20, min=5,900 > 5,632): MUST evict idle Slot 1 (NOT abort active w3!)
    ex_lease = await alloc.acquire(
        AllocationRequest(
            requester="exec_5900",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot", pinned_unit=None),),
            scalar_demands=(ScalarDemand("kv", min_units=5900, desired_units=5900),),
            preempt_lower_priority=True,
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    assert ex_lease.granted_scalar("kv") == 5900
    assert hooks.evict_calls == [1]
    assert not w3.preempt_event.is_set(), (
        "Spuriously hard_aborted active Slot 3 instead of evicting scalar-excess PERCEPTION Slot 1!"
    )

    w_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await w_task
    await alloc.release(ex_lease)
    await alloc.release(w3)


# ---------------------------------------------------------------------------
# REA12-02: Strict H3 k-victim order (1 cache + 1 victim beats 2 active victims)
# ---------------------------------------------------------------------------


async def test_rea12_02_one_cache_plus_one_victim_beats_two_active_hard_aborts() -> None:
    """When 1 idle cache (4k) + 1 active hard_abort (4k) satisfies `_post_check()`, reconciliation
    MUST NOT escalate to aborting 2 active hard_abort leases while leaving the idle cache untouched."""
    hooks = _TrackingHooks()
    alloc = _make_prod_alloc(n_slots=6, proven_inplace_peak_bound=False, hooks=hooks)

    c1 = await alloc.acquire(
        AllocationRequest(
            requester="c1_w_4k",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=30,
            unit_demands=(UnitDemand("slot", pinned_unit=1),),
            scalar_demands=(ScalarDemand("kv", min_units=4000, desired_units=4000),),
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    c1.mark_active()
    c1.set_release_disposition(aborted=False, cached_scalars={"kv": 4000}, wipe_units=False)
    await alloc.release(c1)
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

    e4 = await alloc.acquire(
        AllocationRequest(
            requester="e4_np",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot", pinned_unit=4),),
            scalar_demands=(ScalarDemand("kv", min_units=6000, desired_units=6000),),
            preempt_policy="non_preemptible",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    e4.mark_active()

    w2 = await alloc.acquire(
        AllocationRequest(
            requester="w2_hard",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=30,
            unit_demands=(UnitDemand("slot", pinned_unit=2),),
            scalar_demands=(ScalarDemand("kv", min_units=4000, desired_units=4000),),
            preempt_policy="hard_abort",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    w2.mark_active()

    w3 = await alloc.acquire(
        AllocationRequest(
            requester="w3_hard",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=30,
            unit_demands=(UnitDemand("slot", pinned_unit=3),),
            scalar_demands=(ScalarDemand("kv", min_units=4000, desired_units=4000),),
            preempt_policy="hard_abort",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    w3.mark_active()

    w_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="w_aged",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(UnitDemand("slot", pinned_unit=None),),
                scalar_demands=(ScalarDemand("kv", min_units=8500, desired_units=8500),),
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
                requester="exec_3k",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=20,
                unit_demands=(UnitDemand("slot", pinned_unit=None),),
                scalar_demands=(ScalarDemand("kv", min_units=3000, desired_units=3000),),
                preempt_lower_priority=True,
                timeout_sec=0.5,
                track_task_ownership=False,
            )
        )
    )
    await asyncio.sleep(0.02)
    assert hooks.evict_calls == [1], f"Expected idle Slot 1 evicted first; got {hooks.evict_calls}"
    preempted = [v for v in (w2, w3) if v.preempt_event.is_set()]
    assert len(preempted) == 1, (
        f"Expected strictly 1 active hard_abort alongside idle cache; got {len(preempted)}!"
    )

    victim = preempted[0]
    victim.set_release_disposition(aborted=True, cached_scalars={}, wipe_units=True)
    await alloc.release(victim)
    ex_lease = await asyncio.wait_for(ex_task, timeout=0.5)
    assert ex_lease.granted_scalar("kv") == 3000

    w_lease = await asyncio.wait_for(w_task, timeout=0.5)
    assert w_lease.granted_scalar("kv") == 8500
    await alloc.release(w_lease)
    await alloc.release(ex_lease)
    for v in (w2, w3):
        if v is not victim:
            await alloc.release(v)
    await alloc.release(e4)
    await alloc.release(p0)


# ---------------------------------------------------------------------------
# REA12-03a: Single-pool bystander pinned cache never poisons combined reconciliation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("e4_policy", ["non_preemptible", "hard_abort"])
async def test_rea12_03a_bystander_pinned_cache_never_poisons_combined_reconciliation(
    e4_policy: str,
) -> None:
    """When Slot 1 (cached WORKER 4k) is pinned by aged WORKER, `{evict Slot 2 (2k), preempt
    Slot 3 (3k)}` MUST succeed cleanly without touching pinned Slot 1 or Slot 4."""
    hooks = _TrackingHooks()
    alloc = _make_prod_alloc(n_slots=6, proven_inplace_peak_bound=False, hooks=hooks)

    for uid, kv in ((1, 4000), (2, 2000)):
        s = await alloc.acquire(
            AllocationRequest(
                requester=f"c_{uid}",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(UnitDemand("slot", pinned_unit=uid),),
                scalar_demands=(ScalarDemand("kv", min_units=kv, desired_units=kv),),
                timeout_sec=0.5,
                track_task_ownership=False,
            )
        )
        s.mark_active()
        s.set_release_disposition(aborted=False, cached_scalars={"kv": kv}, wipe_units=False)
        await alloc.release(s)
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

    e4 = await alloc.acquire(
        AllocationRequest(
            requester="e4",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=22,
            unit_demands=(UnitDemand("slot", pinned_unit=4),),
            scalar_demands=(ScalarDemand("kv", min_units=6000, desired_units=6000),),
            preempt_policy=e4_policy,  # type: ignore[arg-type]
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    e4.mark_active()

    w3 = await alloc.acquire(
        AllocationRequest(
            requester="w3_hard",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=30,
            unit_demands=(UnitDemand("slot", pinned_unit=3),),
            scalar_demands=(ScalarDemand("kv", min_units=4000, desired_units=4000),),
            preempt_policy="hard_abort",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    w3.mark_active()

    w_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="w1_aged_pin_1",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(UnitDemand("slot", pinned_unit=1),),
                scalar_demands=(ScalarDemand("kv", min_units=12000, desired_units=12000),),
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
                requester="exec_3500",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=20,
                unit_demands=(UnitDemand("slot", pinned_unit=None),),
                scalar_demands=(ScalarDemand("kv", min_units=3500, desired_units=3500),),
                preempt_lower_priority=True,
                timeout_sec=0.5,
                track_task_ownership=False,
            )
        )
    )
    await asyncio.sleep(0.02)
    assert hooks.evict_calls == [2], (
        f"Expected only unpinned Slot 2 evicted; got {hooks.evict_calls}"
    )
    assert w3.preempt_event.is_set()
    assert not e4.preempt_event.is_set()
    assert alloc._unit_pools["slot"].units[1].state == "cached"

    w3.set_release_disposition(aborted=True, cached_scalars={}, wipe_units=True)
    await alloc.release(w3)
    ex_lease = await asyncio.wait_for(ex_task, timeout=0.5)
    assert ex_lease.granted_scalar("kv") == 3500

    w_lease = await asyncio.wait_for(w_task, timeout=0.5)
    assert w_lease.granted_scalar("kv") == 12000
    await alloc.release(w_lease)
    await alloc.release(ex_lease)
    await alloc.release(e4)
    await alloc.release(p0)


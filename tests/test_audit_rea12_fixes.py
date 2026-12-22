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
    aux_units: tuple[int, ...] | None = None,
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
    if aux_units is not None:
        alloc.register_unit_pool(UnitPoolSpec(resource_id="aux", unit_ids=aux_units))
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
# REA12-01b: Higher-class cache unit excess (scalar below reserve) evicted cleanly
# ---------------------------------------------------------------------------


async def test_rea12_01b_unit_excess_below_scalar_reserve_evicted_without_starving() -> None:
    """Two idle cached PERCEPTION slots (1,000 KV each -> 2 > 1 slots, 2,000 <= 2,560 KV) have
    unit excess; evicting one unblocks a 2nd EXECUTIVE behind aged WORKER(no-preempt)."""
    hooks = _TrackingHooks()
    alloc = _make_prod_alloc(
        n_slots=4, proven_inplace_peak_bound=False, hooks=hooks, aux_units=(0, 1)
    )

    for uid in (0, 1):
        p = await alloc.acquire(
            AllocationRequest(
                requester=f"p_cache_{uid}",
                scheduling_class=SchedulingClass.PERCEPTION,
                base_priority=10,
                unit_demands=(UnitDemand("slot", pinned_unit=uid),),
                scalar_demands=(ScalarDemand("kv", min_units=1000, desired_units=1000),),
                timeout_sec=0.5,
                track_task_ownership=False,
            )
        )
        p.mark_active()
        p.set_release_disposition(aborted=False, cached_scalars={"kv": 1000}, wipe_units=False)
        await alloc.release(p)
    hooks.evict_calls.clear()

    ex2 = await alloc.acquire(
        AllocationRequest(
            requester="ex2_np",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot", pinned_unit=2),),
            scalar_demands=(ScalarDemand("kv", min_units=6000, desired_units=6000),),
            preempt_policy="non_preemptible",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    ex2.mark_active()

    aux0 = await alloc.acquire(
        AllocationRequest(
            requester="aux0_np",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=30,
            unit_demands=(UnitDemand("aux", pinned_unit=0),),
            preempt_policy="non_preemptible",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    aux0.mark_active()

    # Aged WORKER queued on (slot=None, aux=0, kv=2,000, preempt_lower_priority=False)
    w_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="w_aged_aux0",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(
                    UnitDemand("slot", pinned_unit=None),
                    UnitDemand("aux", pinned_unit=0),
                ),
                scalar_demands=(ScalarDemand("kv", min_units=2000, desired_units=2000),),
                preempt_lower_priority=False,
                timeout_sec=1.0,
            )
        )
    )
    await asyncio.sleep(0.01)
    alloc._waiters[0].enqueued_at_mono -= 100.0

    # Incoming 2nd EXECUTIVE (slot=None, kv=2,000) evicts 1 unit-excess PERCEPTION cache & admits!
    ex_new = await alloc.acquire(
        AllocationRequest(
            requester="exec_second",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot", pinned_unit=None),),
            scalar_demands=(ScalarDemand("kv", min_units=2000, desired_units=2000),),
            preempt_lower_priority=True,
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    assert ex_new.granted_scalar("kv") == 2000
    assert len(hooks.evict_calls) == 1 and hooks.evict_calls[0] in (0, 1)

    w_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await w_task
    await alloc.release(ex_new)
    await alloc.release(aux0)
    await alloc.release(ex2)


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


# ---------------------------------------------------------------------------
# REA12-03b: Multi-pool permanently pinned victim never poisons reserve clearance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("aux_pin_cls", [SchedulingClass.EXECUTIVE, SchedulingClass.WORKER])
async def test_rea12_03b_multi_pool_permanent_pinned_victim_never_poisons_reserve_clearance(
    aux_pin_cls: SchedulingClass,
) -> None:
    """Multi-pool victim `v_bad` holding `(slot:4, aux:0)` where `aux:0` is permanently pinned
    (by either higher-class EXECUTIVE or lower-class WORKER on reserve-free `aux`) MUST NOT
    poison Phase 2 clearance of `ea1` & `ea2`."""
    alloc = _make_prod_alloc(n_slots=5, proven_inplace_peak_bound=False, aux_units=(0, 1))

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

    v_bad = await alloc.acquire(
        AllocationRequest(
            requester="v_bad_multi",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=30,
            unit_demands=(UnitDemand("slot", pinned_unit=4), UnitDemand("aux", pinned_unit=0)),
            scalar_demands=(ScalarDemand("kv", min_units=2000, desired_units=2000),),
            preempt_policy="hard_abort",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    v_bad.mark_active()

    w1 = asyncio.create_task(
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
    )
    w2 = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="w2",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(UnitDemand("slot", pinned_unit=2),),
                scalar_demands=(ScalarDemand("kv", min_units=16000, desired_units=16000),),
                preempt_lower_priority=False,
                timeout_sec=1.0,
            )
        )
    )
    h_aux = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="h_aux_pin",
                scheduling_class=aux_pin_cls,
                base_priority=18 if aux_pin_cls == SchedulingClass.EXECUTIVE else 30,
                unit_demands=(UnitDemand("aux", pinned_unit=0),),
                preempt_lower_priority=False,
                timeout_sec=1.0,
            )
        )
    )
    await asyncio.sleep(0.01)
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
    await asyncio.sleep(0.02)
    assert ea1.preempt_event.is_set() and ea2.preempt_event.is_set()
    assert not v_bad.preempt_event.is_set(), (
        f"Multi-pool permanently pinned victim v_bad was spuriously preempted (aux_pin={aux_pin_cls})!"
    )

    for ea in (ea1, ea2):
        ea.set_release_disposition(aborted=True, cached_scalars={}, wipe_units=True)
        await alloc.release(ea)
    fg_lease = await asyncio.wait_for(fg_task, timeout=0.5)
    assert fg_lease.granted_scalar("kv") == 5000

    for t in (w1, w2, h_aux):
        t.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t
    await alloc.release(fg_lease)
    await alloc.release(v_bad)
    await alloc.release(p0)


# ---------------------------------------------------------------------------
# REA12-04: Joint pinned + unpinned warm exclusions admit in both demand orders
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["pinned_first", "unpinned_first", "both_unpinned"])
async def test_rea12_04_joint_pinned_and_unpinned_warm_exclusions_admit_in_both_orders(
    mode: str,
) -> None:
    """When BOTH a pinned warm pool (`slot:0`) AND an unpinned warm pool (`aux:0`) must be
    excluded simultaneously to satisfy `H_kv` and `H_aux`, immediate admission succeeds in both
    demand orders with zero evictions."""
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

    # Both slot and aux have unit 0 cached (1k) and units 1 & 2 active non_preemptible (4k each)
    active = []
    for up_id, sid in (("slot", "kv"), ("aux", "aux_kv")):
        c0 = await alloc.acquire(
            AllocationRequest(
                requester=f"{up_id}_c0",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(UnitDemand(up_id, pinned_unit=0),),
                scalar_demands=(ScalarDemand(sid, min_units=1000, desired_units=1000),),
                timeout_sec=0.5,
                track_task_ownership=False,
            )
        )
        c0.mark_active()
        c0.set_release_disposition(aborted=False, cached_scalars={sid: 1000}, wipe_units=False)
        await alloc.release(c0)
        for uid in (1, 2):
            a = await alloc.acquire(
                AllocationRequest(
                    requester=f"{up_id}_a{uid}",
                    scheduling_class=SchedulingClass.WORKER,
                    base_priority=30,
                    unit_demands=(UnitDemand(up_id, pinned_unit=uid),),
                    scalar_demands=(ScalarDemand(sid, min_units=4000, desired_units=4000),),
                    preempt_policy="non_preemptible",
                    timeout_sec=0.5,
                    track_task_ownership=False,
                )
            )
            a.mark_active()
            active.append(a)
    hooks_s.evict_calls.clear()
    hooks_a.evict_calls.clear()

    # Aged WORKER H_kv on slot:1 (5k, no-preempt) AND H_aux on aux:1 (5k, no-preempt)
    h_kv = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="h_kv",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(UnitDemand("slot", pinned_unit=1),),
                scalar_demands=(ScalarDemand("kv", min_units=5000, desired_units=5000),),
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
                scalar_demands=(ScalarDemand("aux_kv", min_units=5000, desired_units=5000),),
                preempt_lower_priority=False,
                timeout_sec=1.0,
            )
        )
    )
    await asyncio.sleep(0.01)
    for w in alloc._waiters:
        w.enqueued_at_mono -= 100.0

    # Joint warm exclusions across `slot` and `aux` in every demand ordering / pin mode!
    u_slot = UnitDemand(
        "slot",
        pinned_unit=None if mode == "both_unpinned" else 0,
        reuse_eligible=lambda _: True,
    )
    u_aux = UnitDemand("aux", pinned_unit=None, reuse_eligible=lambda _: True)
    uds = (u_aux, u_slot) if mode == "unpinned_first" else (u_slot, u_aux)

    ex_lease = await alloc.acquire(
        AllocationRequest(
            requester="exec_joint_warm",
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
    assert ex_lease.assigned_unit("slot") == 0
    assert ex_lease.assigned_unit("aux") == 0
    assert hooks_s.evict_calls == []
    assert hooks_a.evict_calls == []

    for t in (h_kv, h_aux):
        t.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t
    await alloc.release(ex_lease)
    for a in active:
        await alloc.release(a)

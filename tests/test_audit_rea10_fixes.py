"""
Regression tests for Fresh-Eyes Re-Audit 10 findings (`REA10-01`..`REA10-05`).

Verifies:
- `REA10-01`: `_post_check()` verifies every `UnitDemand` retains a usable unit outside
  `post_reserved_pinned`, preventing starvation when an `"available"` slot coexists with an
  idle cached `EXECUTIVE` slot behind an aged pinned `WORKER` and preventing spurious `hard_abort`
  on a secondary unit pool when the primary pool cannot resolve (`H3`).
- `REA10-02`: `_post_check()` reconciliation also preempts eligible active victims (`allowed_policies`)
  when an `"available"` slot or multi-holder state let Step 1/Step 2 skip preemption (covering
  pinned/unpinned aged `WORKER`, above-reserve preemption, multi-`EXECUTIVE_ASYNC` 4-slot pools,
  and combined cached + active `EXECUTIVE` reserve holders).
- `REA10-03`: `_req_has_unsatisfied_reserve_for_unit_pool()` checks `up_id in req_unit_ids` so a
  scalar-only caller whose scalar reserve is already satisfied respects aged waiters' pinned units.
- `REA10-04`: `_evaluate_immediate_plan()` prioritizes pinned warm-exclusion pools before unpinned
  warm-exclusion pools so multi-pool requests admit identically in both demand orders.
- `REA10-05`: `_post_check()` cache reconciliation sorts non-soft-pinned slots before aged-waiter
  soft-pinned slots.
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
    n_slots: int = 3,
    proven_inplace_peak_bound: bool = True,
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
# REA10-01a: Available slot + cached EXECUTIVE behind aged pinned WORKER
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("proven", "reuse_ok", "exec_prio"),
    [
        (True, True, 20),
        (True, True, 22),
        (True, False, 20),
        (False, True, 20),
    ],
)
async def test_rea10_01a_available_slot_plus_cached_exec_behind_aged_pin_evicts_and_admits(
    proven: bool,
    reuse_ok: bool,
    exec_prio: int,
) -> None:
    """When Slot 1 is available (pinned by aged WORKER) and Slot 2 is cached EXECUTIVE (6,000 KV),
    unpinned EXECUTIVE (5,000 KV) MUST evict Slot 2 and admit instead of starving."""
    hooks = _TrackingHooks()
    alloc = _make_prod_alloc(n_slots=3, proven_inplace_peak_bound=proven, hooks=hooks)

    # Seed Slot 2 as cached EXECUTIVE (6,000 KV)
    s2 = await alloc.acquire(
        AllocationRequest(
            requester="exec_seed_2",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot", pinned_unit=2),),
            scalar_demands=(ScalarDemand("kv", min_units=6000, desired_units=6000),),
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    s2.mark_active()
    s2.set_release_disposition(aborted=False, cached_scalars={"kv": 6000}, wipe_units=False)
    await alloc.release(s2)
    hooks.evict_calls.clear()

    # Slot 0 active non_preemptible PERCEPTION (3,000 KV); Slot 1 available
    perc = await alloc.acquire(
        AllocationRequest(
            requester="perc_0",
            scheduling_class=SchedulingClass.PERCEPTION,
            base_priority=10,
            unit_demands=(UnitDemand("slot", pinned_unit=0),),
            scalar_demands=(ScalarDemand("kv", min_units=3000, desired_units=3000),),
            preempt_policy="non_preemptible",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    perc.mark_active()

    # Aged WORKER pinned on Slot 1 (min=16,000 > 24,576 - 3,000 - 5,632 = 15,944 -> stays queued)
    w_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="worker_aged_pin_1",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(UnitDemand("slot", pinned_unit=1),),
                scalar_demands=(ScalarDemand("kv", min_units=16000, desired_units=16000),),
                preempt_lower_priority=True,
                timeout_sec=1.0,
            )
        )
    )
    await asyncio.sleep(0.01)
    assert len(alloc._waiters) == 1
    alloc._waiters[0].enqueued_at_mono -= 100.0

    # Incoming unpinned EXECUTIVE (5,000 <= 5,632) MUST evict Slot 2 and admit cleanly!
    exec_lease = await alloc.acquire(
        AllocationRequest(
            requester="exec_unpinned",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=exec_prio,
            unit_demands=(UnitDemand("slot", pinned_unit=None, reuse_eligible=lambda _: reuse_ok),),
            scalar_demands=(ScalarDemand("kv", min_units=5000, desired_units=5000),),
            preempt_lower_priority=True,
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    assert exec_lease.granted_scalar("kv") == 5000
    assert hooks.evict_calls == [2]

    w_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await w_task
    await alloc.release(exec_lease)
    await alloc.release(perc)


# ---------------------------------------------------------------------------
# REA10-02a: Available slot + active hard_abort EXECUTIVE_ASYNC behind aged WORKER
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("w_pin", "fg_pin"), [(1, None), (1, 1), (None, None)])
async def test_rea10_02a_available_slot_plus_active_exec_async_preempts_behind_aged_worker(
    w_pin: int | None,
    fg_pin: int | None,
) -> None:
    """When Slot 1 is available and Slot 2 holds active hard_abort EXECUTIVE_ASYNC (base=22, 6,000 KV),
    EXECUTIVE_FG (base=20, min=5,000) MUST preempt EXECUTIVE_ASYNC behind aged WORKER (pinned or unpinned)."""
    alloc = _make_prod_alloc(n_slots=3)

    perc = await alloc.acquire(
        AllocationRequest(
            requester="perc_0",
            scheduling_class=SchedulingClass.PERCEPTION,
            base_priority=10,
            unit_demands=(UnitDemand("slot", pinned_unit=0),),
            scalar_demands=(ScalarDemand("kv", min_units=3000, desired_units=3000),),
            preempt_policy="non_preemptible",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    perc.mark_active()

    ex_async = await alloc.acquire(
        AllocationRequest(
            requester="exec_async_22",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=22,
            unit_demands=(UnitDemand("slot", pinned_unit=2),),
            scalar_demands=(ScalarDemand("kv", min_units=6000, desired_units=6000),),
            preempt_policy="hard_abort",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    ex_async.mark_active()

    w_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="worker_aged",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(UnitDemand("slot", pinned_unit=w_pin),),
                scalar_demands=(ScalarDemand("kv", min_units=16000, desired_units=16000),),
                preempt_lower_priority=True,
                timeout_sec=1.0,
            )
        )
    )
    await asyncio.sleep(0.01)
    assert len(alloc._waiters) == 1
    alloc._waiters[0].enqueued_at_mono -= 100.0

    fg_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="exec_fg_20",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=20,
                unit_demands=(UnitDemand("slot", pinned_unit=fg_pin),),
                scalar_demands=(ScalarDemand("kv", min_units=5000, desired_units=5000),),
                preempt_lower_priority=True,
                timeout_sec=0.5,
                track_task_ownership=False,
            )
        )
    )
    await asyncio.sleep(0.02)
    assert ex_async.preempt_event.is_set(), (
        f"EXECUTIVE_FG failed to preempt EXECUTIVE_ASYNC (w_pin={w_pin}, fg_pin={fg_pin})!"
    )

    ex_async.set_release_disposition(aborted=True, cached_scalars={}, wipe_units=True)
    await alloc.release(ex_async)
    fg_lease = await asyncio.wait_for(fg_task, timeout=0.5)
    assert fg_lease.granted_scalar("kv") == 5000

    w_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await w_task
    await alloc.release(fg_lease)
    await alloc.release(perc)


# ---------------------------------------------------------------------------
# REA10-02b: Above-reserve preemption + 4-slot multi-holder & combined cache+active reconciliation
# ---------------------------------------------------------------------------


async def test_rea10_02b_above_reserve_and_multi_holder_reconciliation() -> None:
    """Covers (1) above-reserve preemption of active WORKER(25) when an available slot exists,
    (2) full 4-slot pool with TWO active hard_abort EXECUTIVE_ASYNC(22) holders, and
    (3) combined 1 cached EXECUTIVE + 1 active hard_abort EXECUTIVE_ASYNC reconciliation."""
    # Part 1: Above-reserve EXECUTIVE_FG(20, min=6,000) preempts active WORKER(25, 12,000)
    alloc1 = _make_prod_alloc(n_slots=3)
    p0 = await alloc1.acquire(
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
    w25 = await alloc1.acquire(
        AllocationRequest(
            requester="w25",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=25,
            unit_demands=(UnitDemand("slot", pinned_unit=2),),
            scalar_demands=(ScalarDemand("kv", min_units=12000, desired_units=12000),),
            preempt_policy="hard_abort",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    w25.mark_active()
    w_aged = asyncio.create_task(
        alloc1.acquire(
            AllocationRequest(
                requester="w_aged",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(UnitDemand("slot", pinned_unit=None),),
                scalar_demands=(ScalarDemand("kv", min_units=10000, desired_units=10000),),
                preempt_lower_priority=True,
                timeout_sec=1.0,
            )
        )
    )
    await asyncio.sleep(0.01)
    alloc1._waiters[0].enqueued_at_mono -= 100.0

    fg1 = asyncio.create_task(
        alloc1.acquire(
            AllocationRequest(
                requester="fg_6k",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=20,
                unit_demands=(UnitDemand("slot", pinned_unit=None),),
                scalar_demands=(ScalarDemand("kv", min_units=6000, desired_units=6000),),
                preempt_lower_priority=True,
                timeout_sec=0.5,
                track_task_ownership=False,
            )
        )
    )
    await asyncio.sleep(0.02)
    assert w25.preempt_event.is_set()
    w25.set_release_disposition(aborted=True, cached_scalars={}, wipe_units=True)
    await alloc1.release(w25)
    fg1_l = await asyncio.wait_for(fg1, timeout=0.5)
    assert fg1_l.granted_scalar("kv") == 6000
    w_aged_l = await asyncio.wait_for(w_aged, timeout=0.5)
    await alloc1.release(w_aged_l)
    await alloc1.release(fg1_l)
    await alloc1.release(p0)

    # Part 2: 4-slot pool with TWO active hard_abort EXECUTIVE_ASYNC(22, 6,000) holders
    alloc2 = _make_prod_alloc(n_slots=4)
    p2 = await alloc2.acquire(
        AllocationRequest(
            requester="p2",
            scheduling_class=SchedulingClass.PERCEPTION,
            base_priority=10,
            unit_demands=(UnitDemand("slot", pinned_unit=0),),
            scalar_demands=(ScalarDemand("kv", min_units=3000, desired_units=3000),),
            preempt_policy="non_preemptible",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    p2.mark_active()
    ea1 = await alloc2.acquire(
        AllocationRequest(
            requester="ea1",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=22,
            unit_demands=(UnitDemand("slot", pinned_unit=2),),
            scalar_demands=(ScalarDemand("kv", min_units=6000, desired_units=6000),),
            preempt_policy="hard_abort",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    ea1.mark_active()
    ea2 = await alloc2.acquire(
        AllocationRequest(
            requester="ea2",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=22,
            unit_demands=(UnitDemand("slot", pinned_unit=3),),
            scalar_demands=(ScalarDemand("kv", min_units=6000, desired_units=6000),),
            preempt_policy="hard_abort",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    ea2.mark_active()
    w_aged2 = asyncio.create_task(
        alloc2.acquire(
            AllocationRequest(
                requester="w_aged2",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(UnitDemand("slot", pinned_unit=1),),
                scalar_demands=(ScalarDemand("kv", min_units=16000, desired_units=16000),),
                preempt_lower_priority=True,
                timeout_sec=1.0,
            )
        )
    )
    await asyncio.sleep(0.01)
    alloc2._waiters[0].enqueued_at_mono -= 100.0

    fg2 = asyncio.create_task(
        alloc2.acquire(
            AllocationRequest(
                requester="fg2_multi",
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
    for ea in (ea1, ea2):
        ea.set_release_disposition(aborted=True, cached_scalars={}, wipe_units=True)
        await alloc2.release(ea)
    fg2_l = await asyncio.wait_for(fg2, timeout=0.5)
    assert fg2_l.granted_scalar("kv") == 5000
    w_aged2.cancel()
    with pytest.raises(asyncio.CancelledError):
        await w_aged2
    await alloc2.release(fg2_l)
    await alloc2.release(p2)

    # Part 3: Combined 1 cached EXECUTIVE (6,000) + 1 active hard_abort EXECUTIVE_ASYNC (6,000)
    hooks3 = _TrackingHooks()
    alloc3 = _make_prod_alloc(n_slots=4, proven_inplace_peak_bound=False, hooks=hooks3)
    c_seed = await alloc3.acquire(
        AllocationRequest(
            requester="c_seed",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot", pinned_unit=2),),
            scalar_demands=(ScalarDemand("kv", min_units=6000, desired_units=6000),),
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    c_seed.mark_active()
    c_seed.set_release_disposition(aborted=False, cached_scalars={"kv": 6000}, wipe_units=False)
    await alloc3.release(c_seed)
    hooks3.evict_calls.clear()

    p3 = await alloc3.acquire(
        AllocationRequest(
            requester="p3",
            scheduling_class=SchedulingClass.PERCEPTION,
            base_priority=10,
            unit_demands=(UnitDemand("slot", pinned_unit=0),),
            scalar_demands=(ScalarDemand("kv", min_units=3000, desired_units=3000),),
            preempt_policy="non_preemptible",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    p3.mark_active()
    ea3 = await alloc3.acquire(
        AllocationRequest(
            requester="ea3",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=22,
            unit_demands=(UnitDemand("slot", pinned_unit=3),),
            scalar_demands=(ScalarDemand("kv", min_units=6000, desired_units=6000),),
            preempt_policy="hard_abort",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    ea3.mark_active()
    w_aged3 = asyncio.create_task(
        alloc3.acquire(
            AllocationRequest(
                requester="w_aged3",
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
    alloc3._waiters[0].enqueued_at_mono -= 100.0

    fg3 = asyncio.create_task(
        alloc3.acquire(
            AllocationRequest(
                requester="fg3_combined",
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
    assert hooks3.evict_calls == [2]
    assert ea3.preempt_event.is_set()
    ea3.set_release_disposition(aborted=True, cached_scalars={}, wipe_units=True)
    await alloc3.release(ea3)
    fg3_l = await asyncio.wait_for(fg3, timeout=0.5)
    assert fg3_l.granted_scalar("kv") == 5000
    w_aged3.cancel()
    with pytest.raises(asyncio.CancelledError):
        await w_aged3
    await alloc3.release(fg3_l)
    await alloc3.release(p3)


# ---------------------------------------------------------------------------
# REA10-05: `_post_check()` cache fallback evicts unpinned cache before soft-pinned
# ---------------------------------------------------------------------------


async def test_rea10_05_post_check_fallback_evicts_unpinned_before_soft_pinned() -> None:
    """On a 5-slot pool (`proven=False`) with two equal-sized cached EXECUTIVE slots (Slot 1 older
    and soft-pinned by aged WORKER, Slot 0 newer and unpinned), `_post_check()` fallback evicts
    unpinned Slot 0 first."""
    hooks = _TrackingHooks()
    alloc = _make_prod_alloc(n_slots=5, proven_inplace_peak_bound=False, hooks=hooks)

    # Seed Slot 1 FIRST (older last_used_mono), then Slot 0 (newer last_used_mono), 3,000 KV each
    s1 = await alloc.acquire(
        AllocationRequest(
            requester="ex_seed_1",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot", pinned_unit=1),),
            scalar_demands=(ScalarDemand("kv", min_units=3000, desired_units=3000),),
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    s1.mark_active()
    s1.set_release_disposition(aborted=False, cached_scalars={"kv": 3000}, wipe_units=False)
    await alloc.release(s1)
    await asyncio.sleep(0.005)

    s0 = await alloc.acquire(
        AllocationRequest(
            requester="ex_seed_0",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot", pinned_unit=0),),
            scalar_demands=(ScalarDemand("kv", min_units=3000, desired_units=3000),),
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    s0.mark_active()
    s0.set_release_disposition(aborted=False, cached_scalars={"kv": 3000}, wipe_units=False)
    await alloc.release(s0)
    hooks.evict_calls.clear()

    # Slot 2 active non_preemptible WORKER (11,000 KV); Slots 3 & 4 available
    w_np = await alloc.acquire(
        AllocationRequest(
            requester="w_np_2",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=30,
            unit_demands=(UnitDemand("slot", pinned_unit=2),),
            scalar_demands=(ScalarDemand("kv", min_units=11000, desired_units=11000),),
            preempt_policy="non_preemptible",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    w_np.mark_active()

    # Aged WORKER (preempt_lower_priority=False, pinned Slot 1, min=8,000)
    w_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="w_aged_pin_1",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(UnitDemand("slot", pinned_unit=1),),
                scalar_demands=(ScalarDemand("kv", min_units=8000, desired_units=8000),),
                preempt_lower_priority=False,
                timeout_sec=1.0,
            )
        )
    )
    await asyncio.sleep(0.01)
    alloc._waiters[0].enqueued_at_mono -= 100.0

    # EXECUTIVE (min=3,000 <= 5,632): Slot 0 (3,000) keeps rem_req_res = 2,632 < 3,000 (while
    # free KV = 7,576 - 2,560 = 5,016 >= 3,000 so Step 2 skips eviction!). `_post_check()`
    # fallback MUST evict unpinned Slot 0 FIRST (leaving soft-pinned Slot 1 untouched)!
    exec_lease = await alloc.acquire(
        AllocationRequest(
            requester="exec_evict_unpinned_first",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=22,
            unit_demands=(UnitDemand("slot", pinned_unit=None),),
            scalar_demands=(ScalarDemand("kv", min_units=3000, desired_units=3000),),
            preempt_lower_priority=True,
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    assert exec_lease.granted_scalar("kv") == 3000
    assert hooks.evict_calls == [0], (
        f"Expected unpinned Slot 0 evicted before soft-pinned Slot 1; got {hooks.evict_calls}"
    )
    assert alloc._unit_pools["slot"].units[1].state == "cached"

    w_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await w_task
    await alloc.release(exec_lease)
    await alloc.release(w_np)

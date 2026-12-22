"""
Regression tests for Fresh-Eyes Re-Audit 8 findings (`REA8-01`, `REA8-02`).

Verifies:
- `REA8-01`: An aged lower-class waiter with `pinned_unit` NEVER starves a strictly higher-class
  caller that still has an unsatisfied `ClassReserve` (either on an `available` slot or when
  preempting a lower-priority holder on that slot).
- `REA8-02`: In-place warm reuse behind a `preempt_lower_priority=False` higher waiter never
  double-counts the warm-reused cached slot (both for higher-class `ClassReserve` warm reuse
  and for non-aging pinned warm reuse), and when `proven_inplace_peak_bound=False` a higher-class
  caller cleanly cold-evicts its own cached `ClassReserve` without starving.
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
    proven_inplace_peak_bound: bool = True,
    hooks: _TrackingHooks | None = None,
    aging_interval_sec: float = 0.05,
) -> PriorityResourceAllocator:
    alloc = PriorityResourceAllocator(aging_interval_sec=aging_interval_sec)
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
            unit_ids=(0, 1, 2),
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
# REA8-01: Aged lower-class pinned waiter cannot starve higher-class reserve
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("exec_prio", [20, 22])
@pytest.mark.parametrize("exec_pinned", [None, 1])
async def test_rea8_01_aged_lower_class_pinned_waiter_cannot_starve_higher_class_reserve(
    exec_prio: int,
    exec_pinned: int | None,
) -> None:
    """Slot 1 sits available for EXECUTIVE's reserve; aged WORKER pinned on 1 must NOT starve it."""
    alloc = _make_prod_alloc()

    # Slot 0 active PERCEPTION (2,000 KV), Slot 2 active WORKER (non_preemptible, 5,000 KV),
    # Slot 1 available (sole slot protected by ClassReserve(EXECUTIVE, 1)).
    perc = await alloc.acquire(
        AllocationRequest(
            requester="perc_0",
            scheduling_class=SchedulingClass.PERCEPTION,
            base_priority=10,
            unit_demands=(UnitDemand("slot", pinned_unit=0),),
            scalar_demands=(ScalarDemand("kv", min_units=2000, desired_units=2000),),
            preempt_policy="non_preemptible",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    perc.mark_active()

    worker2 = await alloc.acquire(
        AllocationRequest(
            requester="worker_2",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=30,
            unit_demands=(UnitDemand("slot", pinned_unit=2),),
            scalar_demands=(ScalarDemand("kv", min_units=5000, desired_units=5000),),
            preempt_policy="non_preemptible",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    worker2.mark_active()

    # Queued WORKER pinned on Slot 1 cannot legally take Slot 1 (EXECUTIVE 1-slot reserve); ages to 20
    w_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="worker_pinned_1",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(UnitDemand("slot", pinned_unit=1),),
                scalar_demands=(ScalarDemand("kv", min_units=4000, desired_units=4000),),
                preempt_lower_priority=True,
                timeout_sec=1.0,
            )
        )
    )
    await asyncio.sleep(0.01)
    assert len(alloc._waiters) == 1
    alloc._waiters[0].enqueued_at_mono -= 100.0

    # EXECUTIVE (prio 20 or 22, pinned_unit=None or 1, 5,000 <= 5,632) MUST admit immediately!
    exec_lease = await alloc.acquire(
        AllocationRequest(
            requester="exec_reserve",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=exec_prio,
            unit_demands=(UnitDemand("slot", pinned_unit=exec_pinned),),
            scalar_demands=(ScalarDemand("kv", min_units=5000, desired_units=5000),),
            preempt_lower_priority=True,
            timeout_sec=0.2,
            track_task_ownership=False,
        )
    )
    assert exec_lease.assigned_unit("slot") == 1
    assert exec_lease.granted_scalar("kv") == 5000

    # Cleanup
    await alloc.release(exec_lease)
    await alloc.release(worker2)
    wl = await asyncio.wait_for(w_task, timeout=1.0)
    await alloc.release(wl)
    await alloc.release(perc)


async def test_rea8_01b_aged_lower_class_pinned_waiter_does_not_block_higher_class_preemption() -> (
    None
):
    """Aged WORKER (base=30, eff=20) pinned on Slot 1 cannot block EXECUTIVE (base=22) from
    preempting a base=25 hard_abort holder on Slot 1 to claim EXECUTIVE's unsatisfied reserve."""
    alloc = _make_prod_alloc()

    perc = await alloc.acquire(
        AllocationRequest(
            requester="perc_0",
            scheduling_class=SchedulingClass.PERCEPTION,
            base_priority=10,
            unit_demands=(UnitDemand("slot", pinned_unit=0),),
            scalar_demands=(ScalarDemand("kv", min_units=2000, desired_units=2000),),
            preempt_policy="non_preemptible",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    perc.mark_active()

    # Slot 1 holds active WORKER (base_priority=25, hard_abort) — aged WORKER (base=30) cannot preempt!
    mid_holder = await alloc.acquire(
        AllocationRequest(
            requester="worker_25",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=25,
            unit_demands=(UnitDemand("slot", pinned_unit=1),),
            scalar_demands=(ScalarDemand("kv", min_units=4000, desired_units=4000),),
            preempt_policy="hard_abort",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    mid_holder.mark_active()

    w_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="worker_30_pinned_1",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(UnitDemand("slot", pinned_unit=1),),
                scalar_demands=(ScalarDemand("kv", min_units=4000, desired_units=4000),),
                preempt_lower_priority=True,
                timeout_sec=1.0,
            )
        )
    )
    await asyncio.sleep(0.01)
    assert len(alloc._waiters) == 1
    alloc._waiters[0].enqueued_at_mono -= 100.0
    assert not mid_holder.preempt_event.is_set()

    # EXECUTIVE (base=22 < 25, pinned_unit=1) MUST preempt mid_holder despite aged WORKER!
    exec_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="exec_preempt_1",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=22,
                unit_demands=(UnitDemand("slot", pinned_unit=1),),
                scalar_demands=(ScalarDemand("kv", min_units=5000, desired_units=5000),),
                preempt_lower_priority=True,
                timeout_sec=1.0,
            )
        )
    )
    await asyncio.sleep(0.02)
    assert mid_holder.preempt_event.is_set(), (
        "Aged WORKER pinned on Slot 1 blocked EXECUTIVE from preempting lower-priority holder!"
    )

    # Releasing mid_holder lets aged WORKER take Slot 1 or EXECUTIVE take Slot 1; either way both complete
    await alloc.release(mid_holder)
    # Wait for whoever admitted first, release it, then the other admits
    done, pending = await asyncio.wait(
        {w_task, exec_task}, timeout=1.0, return_when=asyncio.FIRST_COMPLETED
    )
    assert done
    for t in done:
        await alloc.release(t.result())
    for t in pending:
        await alloc.release(await asyncio.wait_for(t, timeout=1.0))
    await alloc.release(perc)


# ---------------------------------------------------------------------------
# REA8-02a: Higher-class warm reuse of own cached ClassReserve behind non-preempting aged waiter
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("exec_prio", "exec_pinned", "exec_preempt"),
    [
        (20, 0, True),
        (22, 0, True),
        (22, None, False),
        (22, None, True),
    ],
)
async def test_rea8_02a_higher_class_warm_reuses_own_cached_reserve_behind_non_preempting_waiter(
    exec_prio: int,
    exec_pinned: int | None,
    exec_preempt: bool,
) -> None:
    """EXECUTIVE warm-reuses its own cached Slot 0 immediately (0 evictions) behind aged WORKER
    with `preempt_lower_priority=False`."""
    hooks = _TrackingHooks()
    alloc = _make_prod_alloc(proven_inplace_peak_bound=True, hooks=hooks)

    # Seed Slot 0 as cached EXECUTIVE (5,000 KV <= 5,632 reserve)
    seed = await alloc.acquire(
        AllocationRequest(
            requester="exec_seed",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot", pinned_unit=0),),
            scalar_demands=(ScalarDemand("kv", min_units=5000, desired_units=5000),),
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    seed.mark_active()
    seed.set_release_disposition(aborted=False, cached_scalars={"kv": 5000}, wipe_units=False)
    await alloc.release(seed)
    assert alloc._unit_pools["slot"].units[0].state == "cached"
    hooks.evict_calls.clear()

    # Slot 1 active non_preemptible WORKER (12,000 KV); Slot 2 available
    w_np = await alloc.acquire(
        AllocationRequest(
            requester="worker_np_1",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=30,
            unit_demands=(UnitDemand("slot", pinned_unit=1),),
            scalar_demands=(ScalarDemand("kv", min_units=12000, desired_units=12000),),
            preempt_policy="non_preemptible",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    w_np.mark_active()

    # Queued WORKER (preempt_lower_priority=False, min=8,000) ages to eff=20
    w_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="worker_non_preempt_aged",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(UnitDemand("slot", pinned_unit=None),),
                scalar_demands=(ScalarDemand("kv", min_units=8000, desired_units=8000),),
                preempt_lower_priority=False,
                timeout_sec=1.0,
            )
        )
    )
    await asyncio.sleep(0.01)
    assert len(alloc._waiters) == 1
    alloc._waiters[0].enqueued_at_mono -= 100.0

    # EXECUTIVE (min=5,000 <= 5,632) MUST warm-reuse Slot 0 immediately with ZERO cold evictions!
    exec_lease = await alloc.acquire(
        AllocationRequest(
            requester="exec_warm_reuse",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=exec_prio,
            unit_demands=(UnitDemand("slot", pinned_unit=exec_pinned),),
            scalar_demands=(ScalarDemand("kv", min_units=5000, desired_units=5000),),
            preempt_lower_priority=exec_preempt,
            timeout_sec=0.2,
            track_task_ownership=False,
        )
    )
    assert exec_lease.assigned_unit("slot") == 0
    assert exec_lease.granted_scalar("kv") == 5000
    assert hooks.evict_calls == [], f"Needlessly cold-evicted warm Slot 0: {hooks.evict_calls}"

    # Cleanup
    exec_lease.set_release_disposition(aborted=False, cached_scalars={}, wipe_units=True)
    await alloc.release(exec_lease)
    await alloc.release(w_np)
    wl = await asyncio.wait_for(w_task, timeout=1.0)
    await alloc.release(wl)


# ---------------------------------------------------------------------------
# REA8-02b: Non-aging pinned warm reuse (zero reserves) must not double-count
# ---------------------------------------------------------------------------


async def test_rea8_02b_non_aging_pinned_warm_reuse_no_double_counting() -> None:
    """Pinned warm-compatible backfill on Slot 0 behind non-preempting H admits immediately
    with zero evictions, matching cold-evict parity."""
    hooks = _TrackingHooks()
    alloc = PriorityResourceAllocator()
    alloc.register_scalar_pool(ScalarPoolSpec(resource_id="kv", capacity=10000))
    alloc.register_unit_pool(
        UnitPoolSpec(
            resource_id="slot",
            unit_ids=(0, 1, 2),
            coupled_scalar_pool="kv",
            proven_inplace_peak_bound=True,
            hooks=hooks,
        )
    )

    # Seed Slot 0 cached (1,000 KV)
    s0 = await alloc.acquire(
        AllocationRequest(
            requester="seed_0",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=30,
            unit_demands=(UnitDemand("slot", pinned_unit=0),),
            scalar_demands=(ScalarDemand("kv", min_units=1000, desired_units=1000),),
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    s0.mark_active()
    s0.set_release_disposition(aborted=False, cached_scalars={"kv": 1000}, wipe_units=False)
    await alloc.release(s0)
    hooks.evict_calls.clear()

    # Slots 1 & 2 active non_preemptible (4,000 KV each)
    s1 = await alloc.acquire(
        AllocationRequest(
            requester="act_1",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot", pinned_unit=1),),
            scalar_demands=(ScalarDemand("kv", min_units=4000, desired_units=4000),),
            preempt_policy="non_preemptible",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    s1.mark_active()
    s2 = await alloc.acquire(
        AllocationRequest(
            requester="act_2",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot", pinned_unit=2),),
            scalar_demands=(ScalarDemand("kv", min_units=4000, desired_units=4000),),
            preempt_policy="non_preemptible",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    s2.mark_active()

    # H (EXECUTIVE, prio=20, pinned_unit=1, min=5,000, preempt_lower_priority=False) queues
    h_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="h_no_preempt",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=20,
                unit_demands=(UnitDemand("slot", pinned_unit=1),),
                scalar_demands=(ScalarDemand("kv", min_units=5000, desired_units=5000),),
                preempt_lower_priority=False,
                timeout_sec=1.0,
            )
        )
    )
    await asyncio.sleep(0.01)

    # L (WORKER, prio=30, pinned_unit=0, min=1,000, warm-compatible): replaces Slot 0's 1,000 cached
    # KV in-place (leaving 10,000 - 4,000 - 1,000 = 5,000 for H on Slot 1!) -> admits immediately!
    l_lease = await alloc.acquire(
        AllocationRequest(
            requester="l_pinned_warm",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=30,
            unit_demands=(UnitDemand("slot", pinned_unit=0, reuse_eligible=lambda _: True),),
            scalar_demands=(ScalarDemand("kv", min_units=1000, desired_units=1000),),
            preempt_lower_priority=True,
            timeout_sec=0.2,
            track_task_ownership=False,
        )
    )
    assert l_lease.assigned_unit("slot") == 0
    assert l_lease.granted_scalar("kv") == 1000
    assert hooks.evict_calls == []

    # Releasing s1 admits H immediately with 5,000 KV on Slot 1 while L still holds Slot 0!
    s1.set_release_disposition(aborted=False, cached_scalars={}, wipe_units=True)
    await alloc.release(s1)
    hl = await asyncio.wait_for(h_task, timeout=1.0)
    assert hl.assigned_unit("slot") == 1
    assert hl.granted_scalar("kv") == 5000

    await alloc.release(hl)
    await alloc.release(l_lease)
    await alloc.release(s2)


# ---------------------------------------------------------------------------
# REA8-02c: Unproven in-place peak cold-evicts own cached ClassReserve cleanly
# ---------------------------------------------------------------------------


async def test_rea8_02c_unproven_inplace_peak_cold_evicts_own_cached_reserve_cleanly() -> None:
    """When `proven_inplace_peak_bound=False` disallows warm reuse on a 4-slot pool (where an
    extra free slot bypasses Step-1 eviction), EXECUTIVE cleanly cold-evicts its own cached Slot 0
    via `_post_check()` fallback behind non-preempting aged WORKER and admits without starving."""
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

    seed = await alloc.acquire(
        AllocationRequest(
            requester="exec_seed_unproven",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot", pinned_unit=0),),
            scalar_demands=(ScalarDemand("kv", min_units=5000, desired_units=5000),),
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    seed.mark_active()
    seed.set_release_disposition(aborted=False, cached_scalars={"kv": 5000}, wipe_units=False)
    await alloc.release(seed)
    hooks.evict_calls.clear()

    w_np = await alloc.acquire(
        AllocationRequest(
            requester="worker_np_1",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=30,
            unit_demands=(UnitDemand("slot", pinned_unit=1),),
            scalar_demands=(ScalarDemand("kv", min_units=12000, desired_units=12000),),
            preempt_policy="non_preemptible",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    w_np.mark_active()

    w_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="worker_non_preempt_aged",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(UnitDemand("slot", pinned_unit=None),),
                scalar_demands=(ScalarDemand("kv", min_units=8000, desired_units=8000),),
                preempt_lower_priority=False,
                timeout_sec=1.0,
            )
        )
    )
    await asyncio.sleep(0.01)
    assert len(alloc._waiters) == 1
    alloc._waiters[0].enqueued_at_mono -= 100.0

    # EXECUTIVE (unpinned, preempt_lower_priority=True) cold-evicts its own cached Slot 0 and admits!
    exec_lease = await alloc.acquire(
        AllocationRequest(
            requester="exec_cold_own_reserve",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=22,
            unit_demands=(UnitDemand("slot", pinned_unit=None),),
            scalar_demands=(ScalarDemand("kv", min_units=5000, desired_units=5000),),
            preempt_lower_priority=True,
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    assert exec_lease.granted_scalar("kv") == 5000
    assert 0 in hooks.evict_calls

    exec_lease.set_release_disposition(aborted=False, cached_scalars={}, wipe_units=True)
    await alloc.release(exec_lease)
    await alloc.release(w_np)
    wl = await asyncio.wait_for(w_task, timeout=1.0)
    await alloc.release(wl)

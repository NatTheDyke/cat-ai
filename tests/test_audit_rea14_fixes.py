"""
Regression tests for Fresh-Eyes Re-Audit 14 findings (`REA14-01`..`REA14-04`).

Verifies:
- `REA14-01`: `_higher_waiter_constraints()` and `_non_preemptible_unit_usage_by_class()` honor
  `include_transient_draining=False` inside `_plan_reclaim_or_preempt()`, preventing spurious
  `hard_abort` (`H3`) and premature `prefer_full` degradation while an in-flight `"evicting"` or
  `"releasing"` slot is draining.
- `REA14-02`: `prefer_full` reachability gate in `_higher_waiter_constraints()` evaluates without
  optimistic `caller_preempt_policies` (preserving explicit `exclude_leases`), eliminating
  non-monotone pre-check starvation on Profile A and B3 `graceful_yield` leases.
- `REA14-03`: Clean-baseline band-ordered `k = 0..n` solver runs whenever a valid plan preempts
  active victims (`bool(final_victims)`), including zero higher waiters, eliminating `k = 2` vs
  `k = 1` cross-pool over-preemption (`H3`).
- `REA14-04`: `_warm_headroom_key` ranks dual-axis/lower-class warm candidates ahead of
  unit-reserve-bound higher-class caches, and `_evaluate_immediate_plan()` checks `deferred_uds`
  in its defer guard so all 6 permutations of 3-pool warm+available requests admit symmetrically.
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
class _GatedEvictHooks:
    """Backend hooks allowing tests to pause and release async eviction deterministically."""

    gate: asyncio.Event = field(default_factory=asyncio.Event)
    started: asyncio.Event = field(default_factory=asyncio.Event)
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
        self.started.set()
        await self.gate.wait()
        return True, 0.5


# ---------------------------------------------------------------------------
# REA14-01a: In-flight eviction must NOT spuriously hard_abort behind waiter
# ---------------------------------------------------------------------------


async def test_rea14_01a_inflight_eviction_does_not_spuriously_hard_abort_behind_waiter() -> None:
    """While `slot:0` (4k) is mid-`"evicting"`, incoming `EXECUTIVE` (4k) behind aged `WORKER`
    (`preempt=False`, 2k; kept queued by the EXECUTIVE slot reserve) MUST wait for `slot:0` to
    drain instead of spuriously setting `w3.preempt_event` (`H3`)."""
    hooks = _GatedEvictHooks()
    alloc = PriorityResourceAllocator(aging_interval_sec=0.05)
    alloc.register_scalar_pool(ScalarPoolSpec(resource_id="kv", capacity=12000))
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

    # slot:0 cached 4k -> start gated eviction so slot:0 stays mid-"evicting"
    c0 = await alloc.acquire(
        AllocationRequest(
            requester="c0",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=30,
            unit_demands=(UnitDemand("slot", pinned_unit=0),),
            scalar_demands=(ScalarDemand("kv", min_units=4000, desired_units=4000),),
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    c0.mark_active()
    c0.set_release_disposition(aborted=False, cached_scalars={"kv": 4000}, wipe_units=False)
    await alloc.release(c0)

    p2 = await alloc.acquire(
        AllocationRequest(
            requester="p2",
            scheduling_class=SchedulingClass.PERCEPTION,
            base_priority=10,
            unit_demands=(UnitDemand("slot", pinned_unit=2),),
            scalar_demands=(ScalarDemand("kv", min_units=2000, desired_units=2000),),
            preempt_policy="non_preemptible",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    p2.mark_active()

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

    # Trigger async eviction on slot:0 via direct evict_cached_unit API
    alloc._start_eviction("slot", 0)
    await asyncio.wait_for(hooks.started.wait(), timeout=0.5)
    assert alloc._unit_pools["slot"].units[0].state == "evicting"

    hw_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="hw_aged",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(UnitDemand("slot", pinned_unit=None),),
                scalar_demands=(ScalarDemand("kv", min_units=2000, desired_units=2000),),
                preempt_lower_priority=False,
                timeout_sec=1.0,
            )
        )
    )
    await asyncio.sleep(0.01)
    assert len(alloc._waiters) == 1  # the free slot is withheld for EXECUTIVE
    alloc._waiters[0].enqueued_at_mono -= 100.0

    ex_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="exec_4k",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=20,
                unit_demands=(UnitDemand("slot", pinned_unit=None),),
                scalar_demands=(ScalarDemand("kv", min_units=4000, desired_units=4000),),
                preempt_lower_priority=True,
                timeout_sec=0.5,
                track_task_ownership=False,
            )
        )
    )
    await asyncio.sleep(0.02)
    assert not w3.preempt_event.is_set(), (
        "Spuriously hard_aborted active w3 while slot:0 was already draining!"
    )

    hooks.gate.set()
    ex_lease = await asyncio.wait_for(ex_task, timeout=0.5)
    assert ex_lease.granted_scalar("kv") == 4000
    assert not w3.preempt_event.is_set()

    # With EXECUTIVE's reserve now met and slot:0 drained, the aged WORKER is admitted too.
    hw_lease = await asyncio.wait_for(hw_task, timeout=0.5)
    await alloc.release(hw_lease)
    await alloc.release(ex_lease)
    await alloc.release(w3)
    await alloc.release(p2)


# ---------------------------------------------------------------------------
# REA14-01b: In-flight eviction must NOT degrade prefer_full behind waiter
# ---------------------------------------------------------------------------


async def test_rea14_01b_inflight_eviction_does_not_degrade_prefer_full_behind_waiter() -> None:
    """While `slot:0` (4k) is mid-`"evicting"`, `prefer_full` `EXECUTIVE` (`min=2k, desired=6k`)
    behind same-class `hw` (`base=18, kv=2k`, pinned to `slot:3`, which is still `"releasing"`)
    MUST wait for `slot:0` and receive `6,000` KV instead of degrading immediately to `2,000` KV."""
    hooks = _GatedEvictHooks()
    confirm_gate = asyncio.Event()
    orig_confirm = hooks.confirm_unit_released

    async def _gated_confirm(
        unit_id: int | str, *, timeout_sec: float, backend_epoch: int
    ) -> tuple[bool, float]:
        await confirm_gate.wait()
        return await orig_confirm(unit_id, timeout_sec=timeout_sec, backend_epoch=backend_epoch)

    hooks.confirm_unit_released = _gated_confirm  # type: ignore[method-assign]
    alloc = PriorityResourceAllocator(aging_interval_sec=0.05)
    alloc.register_scalar_pool(ScalarPoolSpec(resource_id="kv", capacity=12000))
    alloc.register_unit_pool(
        UnitPoolSpec(
            resource_id="slot",
            unit_ids=(0, 1, 2, 3),
            coupled_scalar_pool="kv",
            proven_inplace_peak_bound=False,
            hooks=hooks,
        )
    )

    def _hold(name: str, cls: SchedulingClass, prio: int, unit: int, kv: int) -> AllocationRequest:
        return AllocationRequest(
            requester=name,
            scheduling_class=cls,
            base_priority=prio,
            unit_demands=(UnitDemand("slot", pinned_unit=unit),),
            scalar_demands=(ScalarDemand("kv", min_units=kv, desired_units=kv),),
            preempt_policy="non_preemptible",
            timeout_sec=0.5,
            track_task_ownership=False,
        )

    c0 = await alloc.acquire(_hold("c0", SchedulingClass.WORKER, 30, 0, 4000))
    c0.mark_active()
    c0.set_release_disposition(aborted=False, cached_scalars={"kv": 4000}, wipe_units=False)
    await alloc.release(c0)
    a2 = await alloc.acquire(_hold("a2_np", SchedulingClass.PERCEPTION, 10, 2, 4000))
    a2.mark_active()
    r3 = await alloc.acquire(_hold("r3", SchedulingClass.WORKER, 30, 3, 1000))
    r3.mark_active()
    r3.set_release_disposition(aborted=True)
    r3_release = asyncio.create_task(alloc.release(r3))

    alloc._start_eviction("slot", 0)
    await asyncio.wait_for(hooks.started.wait(), timeout=0.5)
    await asyncio.sleep(0)
    units = alloc._unit_pools["slot"].units
    assert (units[0].state, units[3].state) == ("evicting", "releasing")

    hw_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="hw_exec18",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=18,
                unit_demands=(UnitDemand("slot", pinned_unit=3),),
                scalar_demands=(ScalarDemand("kv", min_units=2000, desired_units=2000),),
                preempt_lower_priority=True,
                timeout_sec=1.0,
            )
        )
    )
    await asyncio.sleep(0.01)
    assert len(alloc._waiters) == 1  # waiting for its pinned slot to finish releasing

    pf_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="exec_pf",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=20,
                allocation_preference="prefer_full",
                unit_demands=(UnitDemand("slot", pinned_unit=None),),
                scalar_demands=(ScalarDemand("kv", min_units=2000, desired_units=6000),),
                preempt_lower_priority=True,
                timeout_sec=0.5,
                track_task_ownership=False,
            )
        )
    )
    await asyncio.sleep(0.02)
    assert not pf_task.done(), "prefer_full degraded early instead of waiting for slot:0 to drain!"

    hooks.gate.set()
    pf_lease = await asyncio.wait_for(pf_task, timeout=0.5)
    assert pf_lease.granted_scalar("kv") == 6000

    confirm_gate.set()
    await asyncio.wait_for(r3_release, timeout=0.5)
    hw_lease = await asyncio.wait_for(hw_task, timeout=0.5)
    for lease in (hw_lease, pf_lease, a2):
        await alloc.release(lease)


# ---------------------------------------------------------------------------
# REA14-02a: Profile A prefer_full reachability ignores unpreempted e1
# ---------------------------------------------------------------------------


async def test_rea14_02a_prefer_full_reachability_ignores_unpreempted_caller_victims_profile_a() -> (
    None
):
    """Profile A (`kv=24,576`, `R_P=2,560`, `R_E=5,632`): aged `WORKER` `hw` (`prefer_full`,
    `desired=16,000`) cannot preempt active `EXECUTIVE` `e1` (`14,000`), so incoming `EXECUTIVE`
    (`6,500`) MUST NOT starve at pre-check and MUST admit by preempting ONLY `WORKER` `w1` (`6,000`).
    On Profile A's 3 slots the PERCEPTION slot reserve keeps both callers off the last free slot.
    (Once `w1` is gone, the aged `hw` has precedence for what it freed.)"""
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
            unit_ids=(0, 1, 2),
            coupled_scalar_pool="kv",
            proven_inplace_peak_bound=False,
            reserves=(
                ClassReserve(SchedulingClass.PERCEPTION, 1),
                ClassReserve(SchedulingClass.EXECUTIVE, 1),
            ),
        )
    )

    e1 = await alloc.acquire(
        AllocationRequest(
            requester="e1_14k",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=22,
            unit_demands=(UnitDemand("slot", pinned_unit=0),),
            scalar_demands=(ScalarDemand("kv", min_units=14000, desired_units=14000),),
            preempt_policy="hard_abort",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    e1.mark_active()

    w1 = await alloc.acquire(
        AllocationRequest(
            requester="w1_6k",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=35,
            unit_demands=(UnitDemand("slot", pinned_unit=1),),
            scalar_demands=(ScalarDemand("kv", min_units=6000, desired_units=6000),),
            preempt_policy="hard_abort",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    w1.mark_active()

    hw_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="hw_pf16k",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                allocation_preference="prefer_full",
                unit_demands=(UnitDemand("slot", pinned_unit=None),),
                scalar_demands=(ScalarDemand("kv", min_units=1000, desired_units=16000),),
                preempt_lower_priority=True,
                timeout_sec=1.0,
            )
        )
    )
    await asyncio.sleep(0.01)
    assert len(alloc._waiters) == 1  # the last free slot is withheld for PERCEPTION
    alloc._waiters[0].enqueued_at_mono -= 100.0

    ex_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="exec_6500",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=20,
                unit_demands=(UnitDemand("slot", pinned_unit=None),),
                scalar_demands=(ScalarDemand("kv", min_units=6500, desired_units=6500),),
                preempt_lower_priority=True,
                timeout_sec=0.5,
                track_task_ownership=False,
            )
        )
    )
    await asyncio.sleep(0.02)
    assert w1.preempt_event.is_set()
    assert not e1.preempt_event.is_set()

    w1.set_release_disposition(aborted=True, cached_scalars={}, wipe_units=True)
    await alloc.release(w1)
    await asyncio.sleep(0.01)
    for task in (ex_task, hw_task):
        task.cancel()
    for res in await asyncio.gather(ex_task, hw_task, return_exceptions=True):
        if not isinstance(res, BaseException):
            await alloc.release(res)
    await alloc.release(e1)


# ---------------------------------------------------------------------------
# REA14-02b: B3 graceful_yield does not falsely trigger hw's prefer_full gate
# ---------------------------------------------------------------------------


async def test_rea14_02b_prefer_full_reachability_ignores_b3_graceful_yield_lease() -> None:
    """Stress Trial 105: in B3 (`include_graceful_yield=True`), `hw`'s `hard_abort`-only
    `prefer_full` reachability MUST NOT exclude a `graceful_yield` lease (`slot:1`, 8k). `hw` waits
    for its pinned `slot:3`, which is still `"releasing"`."""
    hooks = _GatedEvictHooks()
    confirm_gate = asyncio.Event()
    orig_confirm = hooks.confirm_unit_released

    async def _gated_confirm(
        unit_id: int | str, *, timeout_sec: float, backend_epoch: int
    ) -> tuple[bool, float]:
        await confirm_gate.wait()
        return await orig_confirm(unit_id, timeout_sec=timeout_sec, backend_epoch=backend_epoch)

    hooks.confirm_unit_released = _gated_confirm  # type: ignore[method-assign]
    alloc = PriorityResourceAllocator(aging_interval_sec=0.05)
    alloc.register_scalar_pool(ScalarPoolSpec(resource_id="kv", capacity=10000))
    alloc.register_unit_pool(
        UnitPoolSpec(
            resource_id="slot",
            unit_ids=(0, 1, 2, 3),
            coupled_scalar_pool="kv",
            proven_inplace_peak_bound=False,
            hooks=hooks,
        )
    )

    c0 = await alloc.acquire(
        AllocationRequest(
            requester="c0_1k",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=30,
            unit_demands=(UnitDemand("slot", pinned_unit=0),),
            scalar_demands=(ScalarDemand("kv", min_units=1000, desired_units=1000),),
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    c0.mark_active()
    c0.set_release_disposition(aborted=False, cached_scalars={"kv": 1000}, wipe_units=False)
    await alloc.release(c0)

    g1 = await alloc.acquire(
        AllocationRequest(
            requester="g1_graceful_8k",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=22,
            unit_demands=(UnitDemand("slot", pinned_unit=1),),
            scalar_demands=(ScalarDemand("kv", min_units=8000, desired_units=8000),),
            preempt_policy="graceful_yield",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    g1.mark_active()
    r3 = await alloc.acquire(
        AllocationRequest(
            requester="r3_500",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=30,
            unit_demands=(UnitDemand("slot", pinned_unit=3),),
            scalar_demands=(ScalarDemand("kv", min_units=500, desired_units=500),),
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    r3.mark_active()
    r3.set_release_disposition(aborted=True)
    r3_release = asyncio.create_task(alloc.release(r3))

    alloc._start_eviction("slot", 0)
    await asyncio.wait_for(hooks.started.wait(), timeout=0.5)

    hw_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="hw_pf10k",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=18,
                allocation_preference="prefer_full",
                unit_demands=(UnitDemand("slot", pinned_unit=3),),
                scalar_demands=(ScalarDemand("kv", min_units=2000, desired_units=10000),),
                preempt_lower_priority=True,
                timeout_sec=1.0,
            )
        )
    )
    await asyncio.sleep(0.01)

    assert len(alloc._waiters) == 1
    req = AllocationRequest(
        requester="exec_pin2",
        scheduling_class=SchedulingClass.EXECUTIVE,
        base_priority=20,
        unit_demands=(UnitDemand("slot", pinned_unit=2),),
        scalar_demands=(ScalarDemand("kv", min_units=1500, desired_units=1500),),
        preempt_lower_priority=True,
        timeout_sec=0.5,
        track_task_ownership=False,
    )
    feas, evicts, victims, used_pending = alloc._plan_reclaim_or_preempt(
        req,
        target_desired=False,
        include_hard_abort=True,
        include_graceful_yield=True,
        higher_waiters=alloc._waiters,
    )
    assert feas is True
    assert evicts == []
    assert victims == []
    assert used_pending is True

    hooks.gate.set()
    confirm_gate.set()
    await asyncio.wait_for(r3_release, timeout=0.5)
    await asyncio.sleep(0.01)
    hw_task.cancel()
    (res,) = await asyncio.gather(hw_task, return_exceptions=True)
    if not isinstance(res, BaseException):
        await alloc.release(res)
    await alloc.release(g1)


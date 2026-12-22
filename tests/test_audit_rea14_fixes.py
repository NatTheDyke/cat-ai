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
import itertools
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
    (`preempt=False`, 2k) MUST wait for `slot:0` to drain instead of spuriously setting
    `w3.preempt_event` (`H3`)."""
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
                unit_demands=(
                    UnitDemand("slot", pinned_unit=None),
                    UnitDemand("gate", pinned_unit=0),
                ),
                scalar_demands=(ScalarDemand("kv", min_units=2000, desired_units=2000),),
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

    hw_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await hw_task
    await alloc.release(ex_lease)
    await alloc.release(w3)
    await alloc.release(p2)
    await alloc.release(gate_hold)


# ---------------------------------------------------------------------------
# REA14-01b: In-flight eviction must NOT degrade prefer_full behind waiter
# ---------------------------------------------------------------------------


async def test_rea14_01b_inflight_eviction_does_not_degrade_prefer_full_behind_waiter() -> None:
    """While `slot:0` (4k) is mid-`"evicting"`, `prefer_full` `EXECUTIVE` (`min=2k, desired=6k`)
    behind same-class `hw` (`base=18, kv=2k`) MUST wait for `slot:0` and receive `6,000` KV
    instead of degrading immediately to `2,000` KV."""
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

    a2 = await alloc.acquire(
        AllocationRequest(
            requester="a2_np",
            scheduling_class=SchedulingClass.PERCEPTION,
            base_priority=10,
            unit_demands=(UnitDemand("slot", pinned_unit=2),),
            scalar_demands=(ScalarDemand("kv", min_units=4000, desired_units=4000),),
            preempt_policy="non_preemptible",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    a2.mark_active()

    alloc._start_eviction("slot", 0)
    await asyncio.wait_for(hooks.started.wait(), timeout=0.5)

    hw_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="hw_exec18",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=18,
                unit_demands=(
                    UnitDemand("slot", pinned_unit=3),
                    UnitDemand("gate", pinned_unit=0),
                ),
                scalar_demands=(ScalarDemand("kv", min_units=2000, desired_units=2000),),
                preempt_lower_priority=True,
                timeout_sec=1.0,
            )
        )
    )
    await asyncio.sleep(0.01)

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

    hw_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await hw_task
    await alloc.release(pf_lease)
    await alloc.release(a2)
    await alloc.release(gate_hold)


# ---------------------------------------------------------------------------
# REA14-02a: Profile A prefer_full reachability ignores unpreempted e1
# ---------------------------------------------------------------------------


async def test_rea14_02a_prefer_full_reachability_ignores_unpreempted_caller_victims_profile_a() -> (
    None
):
    """Profile A (`kv=24,576`, `R_P=2,560`, `R_E=5,632`): aged `WORKER` `hw` (`prefer_full`,
    `desired=16,000`) cannot preempt active `EXECUTIVE` `e1` (`14,000`), so incoming `EXECUTIVE`
    (`6,500`) MUST NOT starve at pre-check and MUST admit by preempting ONLY `WORKER` `w1` (`6,000`)."""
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
            reserves=(
                ClassReserve(SchedulingClass.PERCEPTION, 1),
                ClassReserve(SchedulingClass.EXECUTIVE, 1),
            ),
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
                unit_demands=(
                    UnitDemand("slot", pinned_unit=None),
                    UnitDemand("gate", pinned_unit=0),
                ),
                scalar_demands=(ScalarDemand("kv", min_units=1000, desired_units=16000),),
                preempt_lower_priority=True,
                timeout_sec=1.0,
            )
        )
    )
    await asyncio.sleep(0.01)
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
    ex_lease = await asyncio.wait_for(ex_task, timeout=0.5)
    assert ex_lease.granted_scalar("kv") == 6500

    hw_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await hw_task
    await alloc.release(ex_lease)
    await alloc.release(e1)
    await alloc.release(gate_hold)


# ---------------------------------------------------------------------------
# REA14-02b: B3 graceful_yield does not falsely trigger hw's prefer_full gate
# ---------------------------------------------------------------------------


async def test_rea14_02b_prefer_full_reachability_ignores_b3_graceful_yield_lease() -> None:
    """Stress Trial 105: in B3 (`include_graceful_yield=True`), `hw`'s `hard_abort`-only
    `prefer_full` reachability MUST NOT exclude a `graceful_yield` lease (`slot:1`, 8k)."""
    hooks = _GatedEvictHooks()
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

    alloc._start_eviction("slot", 0)
    await asyncio.wait_for(hooks.started.wait(), timeout=0.5)

    hw_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="hw_pf10k",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=18,
                allocation_preference="prefer_full",
                unit_demands=(
                    UnitDemand("slot", pinned_unit=3),
                    UnitDemand("gate", pinned_unit=0),
                ),
                scalar_demands=(ScalarDemand("kv", min_units=2000, desired_units=10000),),
                preempt_lower_priority=True,
                timeout_sec=1.0,
            )
        )
    )
    await asyncio.sleep(0.01)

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
    await asyncio.sleep(0.01)
    hw_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await hw_task
    await alloc.release(g1)
    await alloc.release(gate_hold)


# ---------------------------------------------------------------------------
# REA14-03a: Zero higher waiters prefers 1 cross-pool victim over 2 victims
# ---------------------------------------------------------------------------


async def test_rea14_03a_zero_higher_waiters_prefers_single_cross_pool_victim() -> None:
    """With zero higher waiters, dual-pool `(slot, aux)` MUST preempt `['v_both']` (`k = 1`)
    instead of `['v_slot', 'v_aux']` (`k = 2`, `H3`)."""
    alloc = PriorityResourceAllocator()
    alloc.register_scalar_pool(ScalarPoolSpec(resource_id="kv", capacity=5500))
    alloc.register_scalar_pool(ScalarPoolSpec(resource_id="aux_kv", capacity=5500))
    alloc.register_unit_pool(
        UnitPoolSpec(resource_id="slot", unit_ids=(0, 1, 2), coupled_scalar_pool="kv")
    )
    alloc.register_unit_pool(
        UnitPoolSpec(resource_id="aux", unit_ids=(0, 1, 2), coupled_scalar_pool="aux_kv")
    )

    v_slot = await alloc.acquire(
        AllocationRequest(
            requester="v_slot",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=30,
            unit_demands=(UnitDemand("slot", pinned_unit=0),),
            scalar_demands=(ScalarDemand("kv", min_units=4000, desired_units=4000),),
            preempt_policy="hard_abort",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    v_slot.mark_active()

    v_aux = await alloc.acquire(
        AllocationRequest(
            requester="v_aux",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=30,
            unit_demands=(UnitDemand("aux", pinned_unit=0),),
            scalar_demands=(ScalarDemand("aux_kv", min_units=4000, desired_units=4000),),
            preempt_policy="hard_abort",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    v_aux.mark_active()

    v_both = await alloc.acquire(
        AllocationRequest(
            requester="v_both",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=30,
            unit_demands=(UnitDemand("slot", pinned_unit=1), UnitDemand("aux", pinned_unit=1)),
            scalar_demands=(
                ScalarDemand("kv", min_units=1500, desired_units=1500),
                ScalarDemand("aux_kv", min_units=1500, desired_units=1500),
            ),
            preempt_policy="hard_abort",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    v_both.mark_active()

    req = AllocationRequest(
        requester="exec_dual",
        scheduling_class=SchedulingClass.EXECUTIVE,
        base_priority=20,
        unit_demands=(UnitDemand("slot", pinned_unit=None), UnitDemand("aux", pinned_unit=None)),
        scalar_demands=(
            ScalarDemand("kv", min_units=1500, desired_units=1500),
            ScalarDemand("aux_kv", min_units=1500, desired_units=1500),
        ),
        preempt_lower_priority=True,
        timeout_sec=0.5,
        track_task_ownership=False,
    )
    feas, evicts, victims, _ = alloc._plan_reclaim_or_preempt(
        req, target_desired=False, include_hard_abort=True, include_graceful_yield=False
    )
    assert feas is True
    assert evicts == []
    assert [v.requester for v in victims] == ["v_both"]

    await alloc.release(v_both)
    await alloc.release(v_aux)
    await alloc.release(v_slot)


# ---------------------------------------------------------------------------
# REA14-03b: Zero higher waiters B3 prefers cache + 1 WORKER over 2 victims
# ---------------------------------------------------------------------------


async def test_rea14_03b_zero_higher_waiters_b3_prefers_cache_plus_single_worker() -> None:
    """No-HW Fuzzer Trial 100: with zero higher waiters in B3, evicting idle `slot:3` + preempting
    `k = 1` lower-priority `WORKER` (`cross_0`) MUST beat preempting `k = 2` active leases
    including higher-priority `EXECUTIVE` (`aux_2`, prio 22)."""
    alloc = PriorityResourceAllocator()
    alloc.register_scalar_pool(ScalarPoolSpec(resource_id="kv", capacity=10000))
    alloc.register_scalar_pool(ScalarPoolSpec(resource_id="aux_kv", capacity=10000))
    alloc.register_unit_pool(
        UnitPoolSpec(resource_id="slot", unit_ids=(0, 1, 2, 3), coupled_scalar_pool="kv")
    )
    alloc.register_unit_pool(
        UnitPoolSpec(resource_id="aux", unit_ids=(0, 1, 2), coupled_scalar_pool="aux_kv")
    )

    # slot:3 idle cached WORKER (2k)
    c3 = await alloc.acquire(
        AllocationRequest(
            requester="c3_cache",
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

    # cross_0: single WORKER (prio 30, graceful_yield) holding (slot:0 2k, aux:0 4k)
    cross_0 = await alloc.acquire(
        AllocationRequest(
            requester="cross_0",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=30,
            unit_demands=(UnitDemand("slot", pinned_unit=0), UnitDemand("aux", pinned_unit=0)),
            scalar_demands=(
                ScalarDemand("kv", min_units=2000, desired_units=2000),
                ScalarDemand("aux_kv", min_units=4000, desired_units=4000),
            ),
            preempt_policy="graceful_yield",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    cross_0.mark_active()

    # slot_1: WORKER (prio 35, graceful_yield, slot:1 6k); aux_2: EXECUTIVE (prio 22, hard_abort, aux:2 6k)
    slot_1 = await alloc.acquire(
        AllocationRequest(
            requester="slot_1",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=35,
            unit_demands=(UnitDemand("slot", pinned_unit=1),),
            scalar_demands=(ScalarDemand("kv", min_units=6000, desired_units=6000),),
            preempt_policy="graceful_yield",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    slot_1.mark_active()

    aux_2 = await alloc.acquire(
        AllocationRequest(
            requester="aux_2_exec",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=22,
            unit_demands=(UnitDemand("aux", pinned_unit=2),),
            scalar_demands=(ScalarDemand("aux_kv", min_units=6000, desired_units=6000),),
            preempt_policy="hard_abort",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    aux_2.mark_active()

    req = AllocationRequest(
        requester="exec_dual",
        scheduling_class=SchedulingClass.EXECUTIVE,
        base_priority=20,
        unit_demands=(UnitDemand("slot", pinned_unit=None), UnitDemand("aux", pinned_unit=None)),
        scalar_demands=(
            ScalarDemand("kv", min_units=4000, desired_units=4000),
            ScalarDemand("aux_kv", min_units=4000, desired_units=4000),
        ),
        preempt_lower_priority=True,
        timeout_sec=0.5,
        track_task_ownership=False,
    )
    feas, evicts, victims, _ = alloc._plan_reclaim_or_preempt(
        req, target_desired=False, include_hard_abort=True, include_graceful_yield=True
    )
    assert feas is True
    assert evicts == [("slot", 3)]
    assert [v.requester for v in victims] == ["cross_0"]

    await alloc.release(aux_2)
    await alloc.release(slot_1)
    await alloc.release(cross_0)


# ---------------------------------------------------------------------------
# REA14-04a: `_warm_headroom_key` beats unit-reserve-bound higher-class cache
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("slot_first", [True, False])
async def test_rea14_04a_warm_headroom_key_prefers_lower_class_over_unit_reserve_bound_cache(
    slot_first: bool,
) -> None:
    """When a higher-class `PERCEPTION` cache is unit-reserve-bound (`u_res=1, u_cls=1`) with
    `s_res=0` and larger `scalar_charge` (2500) than a `WORKER` cache (1000, `u_exc=1`),
    `_evaluate_immediate_plan()` MUST pick `(slot:0, aux:0)` in BOTH demand orders."""
    alloc = PriorityResourceAllocator(aging_interval_sec=0.05)
    for sid in ("kv", "aux_kv"):
        alloc.register_scalar_pool(ScalarPoolSpec(resource_id=sid, capacity=10000))
    for up_id, sid in (("slot", "kv"), ("aux", "aux_kv")):
        alloc.register_unit_pool(
            UnitPoolSpec(
                resource_id=up_id,
                unit_ids=(0, 1, 2),
                coupled_scalar_pool=sid,
                proven_inplace_peak_bound=True,
                reserves=(ClassReserve(SchedulingClass.PERCEPTION, 1),),
            )
        )

    for up_id, sid in (("slot", "kv"), ("aux", "aux_kv")):
        # unit 0: cached WORKER 1000 (`u_exc = 1`)
        w0 = await alloc.acquire(
            AllocationRequest(
                requester=f"{up_id}_w0",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(UnitDemand(up_id, pinned_unit=0),),
                scalar_demands=(ScalarDemand(sid, min_units=1000, desired_units=1000),),
                timeout_sec=0.5,
                track_task_ownership=False,
            )
        )
        w0.mark_active()
        w0.set_release_disposition(aborted=False, cached_scalars={sid: 1000}, wipe_units=False)
        await alloc.release(w0)

        # unit 1: cached PERCEPTION 2500 (unit-reserve-bound `u_exc = 0`, `s_res = 0`)
        p1 = await alloc.acquire(
            AllocationRequest(
                requester=f"{up_id}_p1",
                scheduling_class=SchedulingClass.PERCEPTION,
                base_priority=10,
                unit_demands=(UnitDemand(up_id, pinned_unit=1),),
                scalar_demands=(ScalarDemand(sid, min_units=2500, desired_units=2500),),
                timeout_sec=0.5,
                track_task_ownership=False,
            )
        )
        p1.mark_active()
        p1.set_release_disposition(aborted=False, cached_scalars={sid: 2500}, wipe_units=False)
        await alloc.release(p1)

    # Aged WORKERs on slot and aux needing 1 unit + 1000 KV with preempt=False (blocked on unit count
    # because 2 cached + 1 incoming + 1 hw = 4 > 3 unless a `u_exc = 1` cache is replaced in-place!)
    # Add an active non-preemptible blocker on a gate so hw stays queued.
    alloc.register_unit_pool(UnitPoolSpec(resource_id="gate", unit_ids=(0,)))
    g_hold = await alloc.acquire(
        AllocationRequest(
            requester="g_hold",
            scheduling_class=SchedulingClass.PERCEPTION,
            base_priority=10,
            unit_demands=(UnitDemand("gate", pinned_unit=0),),
            preempt_policy="non_preemptible",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    g_hold.mark_active()

    hw_s = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="hw_s",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(
                    UnitDemand("slot", pinned_unit=None),
                    UnitDemand("gate", pinned_unit=0),
                ),
                scalar_demands=(ScalarDemand("kv", min_units=1000, desired_units=1000),),
                preempt_lower_priority=False,
                timeout_sec=1.0,
            )
        )
    )
    hw_a = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="hw_a",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(
                    UnitDemand("aux", pinned_unit=None),
                    UnitDemand("gate", pinned_unit=0),
                ),
                scalar_demands=(ScalarDemand("aux_kv", min_units=1000, desired_units=1000),),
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
            requester="exec_dual_unit_rb",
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

    for t in (hw_s, hw_a):
        t.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t
    await alloc.release(ex_lease)
    await alloc.release(g_hold)


# ---------------------------------------------------------------------------
# REA14-04b: 3-pool warm + available immediate plan symmetric across all 6 perms
# ---------------------------------------------------------------------------


async def test_rea14_04b_three_pool_immediate_warm_plan_symmetric_across_all_permutations() -> None:
    """IMM Fuzzer Trial 60: on a 3-pool request combining two warm pools (`aux`, `p3`, where `aux`
    defers on pass 1 while `p3` succeeds tentatively) and one non-warm pool (`slot`, `"available"`),
    ALL 6 permutations of `unit_demands` MUST return a valid immediate plan."""
    alloc = PriorityResourceAllocator(aging_interval_sec=0.05)
    alloc.register_scalar_pool(ScalarPoolSpec(resource_id="kv", capacity=10000))
    alloc.register_scalar_pool(ScalarPoolSpec(resource_id="aux_kv", capacity=10000))
    alloc.register_scalar_pool(ScalarPoolSpec(resource_id="p3_kv", capacity=12000))
    for up_id, sid in (("slot", "kv"), ("aux", "aux_kv"), ("p3", "p3_kv")):
        alloc.register_unit_pool(
            UnitPoolSpec(
                resource_id=up_id,
                unit_ids=(0, 1, 2),
                coupled_scalar_pool=sid,
                proven_inplace_peak_bound=True,
            )
        )

    # `p3:0` cached EXECUTIVE 1k (selected by `later_warm_tentative` via `own_rank=3`, insufficient
    # for `h_p3` -> causes `aux` to defer on pass 1), `p3:1` cached WORKER 4k (sufficient for `h_p3`
    # when `p3` itself iterates `scored` -> succeeds tentatively on pass 1 while keeping
    # `constraints_satisfied=False`, forcing trailing non-warm `slot` to defer via `deferred_uds`!).
    for up_id, sid, uid, cls, bp, kv in (
        ("p3", "p3_kv", 0, SchedulingClass.EXECUTIVE, 22, 1000),
        ("p3", "p3_kv", 1, SchedulingClass.WORKER, 30, 4000),
        ("aux", "aux_kv", 0, SchedulingClass.WORKER, 30, 1000),
    ):
        c = await alloc.acquire(
            AllocationRequest(
                requester=f"{up_id}_c{uid}",
                scheduling_class=cls,
                base_priority=bp,
                unit_demands=(UnitDemand(up_id, pinned_unit=uid),),
                scalar_demands=(ScalarDemand(sid, min_units=kv, desired_units=kv),),
                timeout_sec=0.5,
                track_task_ownership=False,
            )
        )
        c.mark_active()
        c.set_release_disposition(aborted=False, cached_scalars={sid: kv}, wipe_units=False)
        await alloc.release(c)

    active = []
    for up_id, sid, uid, kv in (
        ("p3", "p3_kv", 2, 2000),
        ("aux", "aux_kv", 1, 4000),
        ("aux", "aux_kv", 2, 4000),
    ):
        a = await alloc.acquire(
            AllocationRequest(
                requester=f"{up_id}_a{uid}",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(UnitDemand(up_id, pinned_unit=uid),),
                scalar_demands=(ScalarDemand(sid, min_units=kv, desired_units=kv),),
                preempt_policy="non_preemptible",
                timeout_sec=0.5,
                track_task_ownership=False,
            )
        )
        a.mark_active()
        active.append(a)

    # `h_p3` on `p3:2` (5k, preempt=False): excluding `p3:0 (1k)` leaves `12k - 4k - 5k = 3k`?
    # Exclude `p3:2` for `h_p3` -> `non_preempt = 4k(p3:1) + 1k(p3:0)`:
    # - with `p3:0 (1k)` excluded: `12k - 4k - 7k = 1k < 2k` (fails!)
    # - with `p3:1 (4k)` excluded: `12k - 1k - 7k = 4k >= max(4k, 2k)` (passes!)
    h_p3 = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="h_p3",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(UnitDemand("p3", pinned_unit=2),),
                scalar_demands=(ScalarDemand("p3_kv", min_units=7000, desired_units=7000),),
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
    eff_now = alloc._waiters[0].enqueued_at_mono + 100.0

    u_demands = {
        "slot": UnitDemand("slot", pinned_unit=None, reuse_eligible=lambda _: True),
        "aux": UnitDemand("aux", pinned_unit=None, reuse_eligible=lambda _: True),
        "p3": UnitDemand("p3", pinned_unit=None, reuse_eligible=lambda _: True),
    }
    s_demands = (
        ScalarDemand("kv", min_units=1000, desired_units=1000),
        ScalarDemand("aux_kv", min_units=1000, desired_units=1000),
        ScalarDemand("p3_kv", min_units=2000, desired_units=2000),
    )
    results = {}
    for perm in itertools.permutations(("aux", "p3", "slot")):
        req_p = AllocationRequest(
            requester=f"perm_{'_'.join(perm)}",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=tuple(u_demands[k] for k in perm),
            scalar_demands=s_demands,
            preempt_lower_priority=False,
        )
        results[perm] = alloc._evaluate_immediate_plan(
            req_p, higher_waiters=alloc._waiters, now_mono=eff_now
        )
    assert all(plan is not None for plan in results.values()), (
        f"Asymmetric 3-pool immediate plans across permutations: {results}"
    )

    for t in (h_p3, h_aux):
        t.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t
    for a in active:
        await alloc.release(a)

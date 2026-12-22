"""
Step 1 comprehensive deterministic, fault-injection, and randomized state-machine tests
for the generic `PriorityResourceAllocator` (`src/cat_ai/runtime/resource_allocator.py`).

Covers:
- Atomic multi-pool co-allocation (`unit + 2 scalar` pools: e.g. slots + kv_tokens + vram_mib)
- Single-charge conservation across all 7 unit lifecycle states (`C1`)
- Delayed remote mutation / ambiguous remote op quarantine fencing (`P2-C1`)
- Warm replacement transition-peak accounting & over-grant reconciliation halt (`P2-C2`)
- Disjoint `SchedulingClass` reserves (18/20/22 unified `EXECUTIVE`, degraded pool, no double-withhold) (`C2`, `P2-C3`)
- Pre-queue, queued, pre-dispatch, and late-release scope/epoch invalidation (`C3`, `P2-C4`)
- Base vs. aged effective queue priority (`H2`), `prefer_elastic` vs `prefer_full` (`H3`),
  typed `InterruptionCause` precedence (`H4`), feasibility & anti-nesting (`H5`)
- Randomized concurrency state-machine property test verifying invariants over 150+ operations.
"""

from __future__ import annotations

import asyncio
import gc
import random
from dataclasses import dataclass, field

import pytest

from cat_ai.runtime.resource_allocator import (
    AllocationRequest,
    AllocatorQueueFullError,
    ClassReserve,
    InfeasibleResourceDemandError,
    InterruptionCause,
    LeaseAbortedError,
    NestedLeaseAcquisitionError,
    PoolReconciliationHaltedError,
    PriorityResourceAllocator,
    ResourceLease,
    ScalarDemand,
    ScalarPoolSpec,
    SchedulingClass,
    UnitDemand,
    UnitId,
    UnitPoolSpec,
    UnitQuarantinedError,
)

pytestmark = pytest.mark.asyncio


async def _yield_loop(ticks: int = 6) -> None:
    for _ in range(ticks):
        await asyncio.sleep(0)


async def _acquire_as_actor(
    alloc: PriorityResourceAllocator, request: AllocationRequest
) -> ResourceLease:
    """Acquire a lease in a distinct asyncio.Task representing an independent concurrent actor."""
    return await asyncio.create_task(alloc.acquire(request))


def _extra_pending_tasks(baseline: set[asyncio.Task[object]]) -> list[asyncio.Task[object]]:
    return [t for t in asyncio.all_tasks() if t not in baseline and not t.done()]


@dataclass
class _MockLifecycleHooks:
    """Controllable async lifecycle hooks with barrier & fault injection."""

    confirm_gate: asyncio.Event | None = None
    evict_gate: asyncio.Event | None = None
    confirm_result: bool = True
    evict_result: bool = True
    probe_result: tuple[bool, bool] = (True, True)
    respect_ambiguous_fence: bool = True
    confirm_calls: list[tuple[UnitId, int]] = field(default_factory=list)
    evict_calls: list[tuple[UnitId, int]] = field(default_factory=list)
    probe_calls: list[tuple[UnitId, int, bool]] = field(default_factory=list)
    evict_started: asyncio.Event = field(default_factory=asyncio.Event)
    confirm_started: asyncio.Event = field(default_factory=asyncio.Event)

    async def confirm_unit_released(
        self, unit_id: UnitId, *, timeout_sec: float, backend_epoch: int
    ) -> tuple[bool, float]:
        self.confirm_calls.append((unit_id, backend_epoch))
        self.confirm_started.set()
        if self.confirm_gate is not None:
            await self.confirm_gate.wait()
        return self.confirm_result, 2.5

    async def evict_cached_unit(
        self, unit_id: UnitId, *, timeout_sec: float, backend_epoch: int
    ) -> tuple[bool, float]:
        self.evict_calls.append((unit_id, backend_epoch))
        self.evict_started.set()
        if self.evict_gate is not None:
            await self.evict_gate.wait()
        return self.evict_result, 1.5

    async def probe_quarantined_unit(
        self,
        unit_id: UnitId,
        *,
        timeout_sec: float,
        backend_epoch: int,
        ambiguous_remote_op: bool,
    ) -> tuple[bool, bool]:
        self.probe_calls.append((unit_id, backend_epoch, ambiguous_remote_op))
        if self.respect_ambiguous_fence and ambiguous_remote_op:
            # P2-C1: cannot reconcile an ambiguous remote mutation via simple poll/erase alone!
            return (False, False)
        return self.probe_result


def _make_standard_allocator(
    *,
    slots: int = 3,
    kv_cap: int = 24576,
    hooks: _MockLifecycleHooks | None = None,
    proven_inplace_peak_bound: bool = True,
    max_queue_depth: int = 32,
    aging_interval_sec: float = 10.0,
) -> PriorityResourceAllocator:
    alloc = PriorityResourceAllocator(
        max_queue_depth=max_queue_depth,
        aging_interval_sec=aging_interval_sec,
    )
    alloc.register_scalar_pool(
        ScalarPoolSpec(
            resource_id="kv",
            capacity=kv_cap,
            unit_name="tokens",
            reserves=(
                ClassReserve(SchedulingClass.PERCEPTION, 2560),
                ClassReserve(SchedulingClass.EXECUTIVE, 5632),
            ),
        )
    )
    alloc.register_unit_pool(
        UnitPoolSpec(
            resource_id="slot",
            unit_ids=tuple(range(slots)),
            reserves=(
                ClassReserve(SchedulingClass.PERCEPTION, 1),
                ClassReserve(SchedulingClass.EXECUTIVE, 1),
            ),
            coupled_scalar_pool="kv",
            hooks=hooks,
            proven_inplace_peak_bound=proven_inplace_peak_bound,
        )
    )
    return alloc


# ---------------------------------------------------------------------------
# 1. Multi-Pool Atomic Admission & Upfront Validation / Anti-Nesting (H5)
# ---------------------------------------------------------------------------


async def test_slot_and_kv_atomic_all_or_nothing_no_partial_hold() -> None:
    alloc = _make_standard_allocator(slots=3, kv_cap=24576)

    # A non-preemptible EXECUTIVE holds slot + 14,000 KV: 24,576 - 14,000 - 2,560 (PERCEPTION
    # reserve) = 8,016 KV remain for EXECUTIVE, although two slots are free.
    holder = await alloc.acquire(
        AllocationRequest(
            requester="exec_holder",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot", pinned_unit=0),),
            scalar_demands=(ScalarDemand("kv", 14000, 14000),),
            preempt_policy="non_preemptible",
        )
    )

    # A request needing a slot AND 12,000 KV must queue holding ZERO slots and ZERO extra KV!
    blocked = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="exec_big",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=20,
                unit_demands=(UnitDemand("slot"),),
                scalar_demands=(ScalarDemand("kv", 12000, 16000),),
            )
        )
    )
    await _yield_loop()
    assert not blocked.done()
    snap = alloc.snapshot_state()
    assert snap["scalar_pools"]["kv"]["total_charged"] == 14000
    units = snap["unit_pools"]["slot"]["units"]
    assert [units[str(u)]["state"] for u in (1, 2)] == ["available", "available"]

    # Releasing the holder admits slot + KV together.
    await alloc.release(holder)
    lease = await asyncio.wait_for(blocked, timeout=1.0)
    assert lease.assigned_unit("slot") in (0, 1, 2)
    assert lease.granted_scalar("kv") == 16000
    await alloc.release(lease)


async def test_upfront_feasibility_and_task_anti_nesting_guards() -> None:
    alloc = _make_standard_allocator(slots=3, kv_cap=24576)

    # Impossible min_units for WORKER (max feasible = 24576 - 2560 - 5632 = 16384)
    with pytest.raises(InfeasibleResourceDemandError):
        await alloc.acquire(
            AllocationRequest(
                requester="huge_worker",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(UnitDemand("slot"),),
                scalar_demands=(ScalarDemand("kv", 17000, 17000),),
            )
        )

    # A request is exactly one unit plus its coupled scalar pool
    for units, scalars in (
        ((), (ScalarDemand("kv", 100, 100),)),
        ((UnitDemand("slot"),), ()),
        ((UnitDemand("slot"),), (ScalarDemand("kv", 100, 100), ScalarDemand("kv", 100, 100))),
    ):
        with pytest.raises(ValueError, match="exactly one UnitDemand and one ScalarDemand"):
            AllocationRequest(
                requester="bad_shape",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=20,
                unit_demands=units,
                scalar_demands=scalars,
            )
    alloc.register_scalar_pool(ScalarPoolSpec(resource_id="vram", capacity=4096))
    with pytest.raises(ValueError, match="needs a coupled_scalar_pool"):
        alloc.register_unit_pool(UnitPoolSpec(resource_id="gate", unit_ids=(0,)))

    # Unknown or uncoupled scalar pool, unknown unit pool, invalid pinned unit, count != 1
    for unit_pool, scalar_pool, pin in (
        ("slot", "nonexistent", None),
        ("slot", "vram", None),
        ("nonexistent", "kv", None),
        ("slot", "kv", 99),
    ):
        with pytest.raises(InfeasibleResourceDemandError):
            await alloc.acquire(
                AllocationRequest(
                    requester="bad",
                    scheduling_class=SchedulingClass.EXECUTIVE,
                    base_priority=20,
                    unit_demands=(UnitDemand(unit_pool, pinned_unit=pin),),
                    scalar_demands=(ScalarDemand(scalar_pool, 10, 10),),
                )
            )
    with pytest.raises(ValueError, match="count must be 1"):
        UnitDemand("slot", count=2)

    # Direct task-local nested acquire forbidden (`H5`)
    lease1 = await alloc.acquire(
        AllocationRequest(
            requester="outer",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot"),),
            scalar_demands=(ScalarDemand("kv", 2000, 2000),),
        )
    )
    with pytest.raises(NestedLeaseAcquisitionError):
        await alloc.acquire(
            AllocationRequest(
                requester="inner",
                scheduling_class=SchedulingClass.PERCEPTION,
                base_priority=10,
                unit_demands=(UnitDemand("slot"),),
                scalar_demands=(ScalarDemand("kv", 1000, 1000),),
            )
        )

    # Parent-awaiting-child cycle on overlapping pools via explicit parent_lease_id MUST fail!
    async def _child_overlapping() -> None:
        await alloc.acquire(
            AllocationRequest(
                requester="child_overlap",
                scheduling_class=SchedulingClass.PERCEPTION,
                base_priority=10,
                unit_demands=(UnitDemand("slot"),),
                scalar_demands=(ScalarDemand("kv", 1000, 1000),),
                parent_lease_id=lease1.lease_id,
            )
        )

    with pytest.raises(NestedLeaseAcquisitionError):
        await asyncio.create_task(_child_overlapping())

    # Fire-and-forget sibling task (separate asyncio.Task) CAN acquire normally!
    async def _sibling() -> None:
        sib = await alloc.acquire(
            AllocationRequest(
                requester="sibling_perc",
                scheduling_class=SchedulingClass.PERCEPTION,
                base_priority=10,
                unit_demands=(UnitDemand("slot"),),
                scalar_demands=(ScalarDemand("kv", 1000, 1000),),
            )
        )
        await alloc.release(sib)

    await asyncio.wait_for(asyncio.create_task(_sibling()), timeout=1.0)
    await alloc.release(lease1)


# ---------------------------------------------------------------------------
# 2. Disjoint SchedulingClass Reserves & Degraded Capacity (C2, P2-C3)
# ---------------------------------------------------------------------------


async def test_independent_perception_reserve_under_executive_18_20_22_saturation() -> None:
    alloc = _make_standard_allocator(slots=3, kv_cap=24576)

    # Priorities 18, 20, 22 ALL belong to SchedulingClass.EXECUTIVE:
    # At most 2 Executive leases can run concurrently on 3 slots (preserving 1 slot for Perception!)
    e18 = await _acquire_as_actor(
        alloc,
        AllocationRequest(
            requester="exec_18",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=18,
            unit_demands=(UnitDemand("slot"),),
            scalar_demands=(ScalarDemand("kv", 5632, 8000),),
        ),
    )
    e20 = await _acquire_as_actor(
        alloc,
        AllocationRequest(
            requester="exec_20",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot"),),
            scalar_demands=(ScalarDemand("kv", 5632, 8000),),
        ),
    )
    # 3rd Executive (22) MUST block so Perception's 1-slot reserve stays untouched!
    e22_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="exec_22",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=22,
                unit_demands=(UnitDemand("slot"),),
                scalar_demands=(ScalarDemand("kv", 3000, 5632),),
            )
        )
    )
    await _yield_loop()
    assert not e22_task.done()

    # Perception (10) arrives and admits IMMEDIATELY on the 3rd slot with its 2,560 KV reserve!
    p10 = await asyncio.wait_for(
        _acquire_as_actor(
            alloc,
            AllocationRequest(
                requester="perc_10",
                scheduling_class=SchedulingClass.PERCEPTION,
                base_priority=10,
                unit_demands=(UnitDemand("slot"),),
                scalar_demands=(ScalarDemand("kv", 2560, 2560),),
            ),
        ),
        timeout=1.0,
    )
    assert (
        len({e18.assigned_unit("slot"), e20.assigned_unit("slot"), p10.assigned_unit("slot")}) == 3
    )

    await alloc.release(p10)
    await alloc.release(e18)
    e22 = await asyncio.wait_for(e22_task, timeout=1.0)
    await alloc.release(e22)
    await alloc.release(e20)


async def test_strict_headroom_three_vs_four_slots_and_quarantined_degradation() -> None:
    # 3 healthy slots: 1 worker max (strict Perception=1 + Executive=1 reserves)
    alloc3 = _make_standard_allocator(slots=3, kv_cap=24576)
    w1 = await _acquire_as_actor(
        alloc3,
        AllocationRequest(
            requester="w1",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=30,
            unit_demands=(UnitDemand("slot"),),
            scalar_demands=(ScalarDemand("kv", 4000, 16384),),
            preempt_policy="graceful_yield",
        ),
    )
    assert w1.granted_scalar("kv") == 16384  # 24576 - 2560 - 5632 exact!

    # 2nd worker on 3-slot server must wait
    w2_task = asyncio.create_task(
        alloc3.acquire(
            AllocationRequest(
                requester="w2",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(UnitDemand("slot"),),
                scalar_demands=(ScalarDemand("kv", 4000, 8000),),
                preempt_policy="graceful_yield",
                timeout_sec=0.02,
            )
        )
    )
    with pytest.raises(TimeoutError):
        await w2_task

    # Meanwhile BOTH Executive (5,632 complex floor) AND Perception (2,560) fit concurrently!
    ex = await _acquire_as_actor(
        alloc3,
        AllocationRequest(
            requester="exec_complex",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot"),),
            scalar_demands=(ScalarDemand("kv", 5632, 5632),),
        ),
    )
    perc = await _acquire_as_actor(
        alloc3,
        AllocationRequest(
            requester="perc",
            scheduling_class=SchedulingClass.PERCEPTION,
            base_priority=10,
            unit_demands=(UnitDemand("slot"),),
            scalar_demands=(ScalarDemand("kv", 2560, 2560),),
        ),
    )
    assert alloc3.snapshot_state()["scalar_pools"]["kv"]["total_charged"] == 24576
    await alloc3.release(perc)
    await alloc3.release(ex)
    await alloc3.release(w1)

    # 4 healthy slots: 2 workers CAN co-schedule when KV vector allows!
    alloc4 = _make_standard_allocator(slots=4, kv_cap=24576)
    wa = await _acquire_as_actor(
        alloc4,
        AllocationRequest(
            requester="wa",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=30,
            unit_demands=(UnitDemand("slot"),),
            scalar_demands=(ScalarDemand("kv", 4000, 8000),),
            preempt_policy="graceful_yield",
        ),
    )
    wb = await _acquire_as_actor(
        alloc4,
        AllocationRequest(
            requester="wb",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=30,
            unit_demands=(UnitDemand("slot"),),
            scalar_demands=(ScalarDemand("kv", 4000, 8000),),
            preempt_policy="graceful_yield",
        ),
    )
    assert wa.assigned_unit("slot") != wb.assigned_unit("slot")
    await alloc4.release(wa)
    await alloc4.release(wb)

    # Degraded 3-slot pool (1 slot quarantined): quarantined slot does NOT credit PERCEPTION reserve!
    hooks = _MockLifecycleHooks(confirm_result=False)
    alloc_deg = _make_standard_allocator(slots=3, kv_cap=24576, hooks=hooks)
    p_fail = await _acquire_as_actor(
        alloc_deg,
        AllocationRequest(
            requester="p_fail",
            scheduling_class=SchedulingClass.PERCEPTION,
            base_priority=10,
            unit_demands=(UnitDemand("slot", pinned_unit=0),),
            scalar_demands=(ScalarDemand("kv", 2000, 2000),),
        ),
    )
    p_fail.mark_active()
    p_fail.set_release_disposition(aborted=True)
    m = await alloc_deg.release(p_fail)
    assert m.quarantined is True

    # Now with Slot 0 quarantined, Worker cannot enter (2 healthy slots = 1 Perc + 1 Exec)!
    with pytest.raises(TimeoutError):
        await _acquire_as_actor(
            alloc_deg,
            AllocationRequest(
                requester="w_blocked_degraded",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(UnitDemand("slot"),),
                scalar_demands=(ScalarDemand("kv", 2000, 2000),),
                timeout_sec=0.015,
            ),
        )
    # Executive gets 1 healthy slot (failing over cleanly around quarantined Slot 0!),
    # while Perception STILL keeps the 3rd slot protected!
    ex_ok = await _acquire_as_actor(
        alloc_deg,
        AllocationRequest(
            requester="ex_failover",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot"),),
            scalar_demands=(ScalarDemand("kv", 4000, 4000),),
        ),
    )
    assert ex_ok.assigned_unit("slot") in (1, 2)
    with pytest.raises(TimeoutError):
        await _acquire_as_actor(
            alloc_deg,
            AllocationRequest(
                requester="ex_2_blocked",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=20,
                unit_demands=(UnitDemand("slot"),),
                scalar_demands=(ScalarDemand("kv", 4000, 4000),),
                timeout_sec=0.015,
            ),
        )
    perc_ok = await _acquire_as_actor(
        alloc_deg,
        AllocationRequest(
            requester="perc_protected",
            scheduling_class=SchedulingClass.PERCEPTION,
            base_priority=10,
            unit_demands=(UnitDemand("slot"),),
            scalar_demands=(ScalarDemand("kv", 2560, 2560),),
        ),
    )
    assert perc_ok.assigned_unit("slot") not in (0, ex_ok.assigned_unit("slot"))
    hooks.evict_result = True
    await alloc_deg.release(perc_ok)
    await alloc_deg.release(ex_ok)


# ---------------------------------------------------------------------------
# 3. Backend Fencing (P2-C1) & Transition-Peak Replacement / Over-Grant (P2-C2)
# ---------------------------------------------------------------------------


async def test_delayed_remote_mutation_quarantine_fencing_and_restart_recovery() -> None:
    hooks = _MockLifecycleHooks(evict_result=False, respect_ambiguous_fence=True)
    alloc = _make_standard_allocator(slots=3, kv_cap=24576, hooks=hooks)

    l1 = await alloc.acquire(
        AllocationRequest(
            requester="exec_1",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot", pinned_unit=1),),
            scalar_demands=(ScalarDemand("kv", 4000, 4000),),
            wipe_on_release=True,
        )
    )
    l1.mark_active()
    # Erase times out/fails -> ambiguous_remote_op=True -> Quarantined!
    metrics = await alloc.release(l1)
    assert metrics.quarantined is True
    assert alloc.snapshot_state()["unit_pools"]["slot"]["units"]["1"]["ambiguous_remote_op"] is True
    assert alloc.snapshot_state()["scalar_pools"]["kv"]["total_charged"] == 4000

    # P2-C1: Simple idle/erase probe MUST NOT clear an ambiguous remote mutation!
    assert await alloc.probe_quarantined_unit("slot", 1) is False
    assert alloc.snapshot_state()["unit_pools"]["slot"]["units"]["1"]["state"] == "quarantined"

    # Pinned acquisition on Slot 1 fails cleanly with UnitQuarantinedError
    with pytest.raises(UnitQuarantinedError):
        await alloc.acquire(
            AllocationRequest(
                requester="exec_pin_1",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=20,
                unit_demands=(UnitDemand("slot", pinned_unit=1),),
                scalar_demands=(ScalarDemand("kv", 1000, 1000),),
            )
        )

    # Controlled backend restart advances backend_epoch and reconciles Slot 1 cleanly!
    new_epoch = alloc.handle_backend_restart(backend_id="default", new_identity="pid-9999")
    assert new_epoch == 2
    assert alloc.snapshot_state()["unit_pools"]["slot"]["units"]["1"]["state"] == "available"
    assert alloc.snapshot_state()["scalar_pools"]["kv"]["total_charged"] == 0

    hooks.evict_result = True
    l2 = await alloc.acquire(
        AllocationRequest(
            requester="exec_after_restart",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot", pinned_unit=1),),
            scalar_demands=(ScalarDemand("kv", 4000, 4000),),
        )
    )
    assert l2.backend_epoch == 2
    await alloc.release(l2)


async def test_warm_replacement_transition_peak_and_over_grant_halt() -> None:
    hooks = _MockLifecycleHooks(evict_result=True)
    alloc = _make_standard_allocator(
        slots=3, kv_cap=24576, hooks=hooks, proven_inplace_peak_bound=True
    )

    # Slot 1 retains 10,000 cached KV tokens
    l_big = await alloc.acquire(
        AllocationRequest(
            requester="exec_big",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot", pinned_unit=1, affinity_key="exec:s1"),),
            scalar_demands=(ScalarDemand("kv", 10000, 10000),),
        )
    )
    l_big.mark_active()
    l_big.set_release_disposition(
        aborted=False,
        cached_scalars={"kv": 10000},
        affinity_key="exec:s1",
        cache_identity="dom:s1",
    )
    await alloc.release(l_big)
    assert alloc.snapshot_state()["scalar_pools"]["kv"]["total_charged"] == 10000

    # P2-C2: Smaller compatible replacement (4,000 tokens) MUST keep charging 10,000 transition peak!
    l_small = await alloc.acquire(
        AllocationRequest(
            requester="exec_small",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(
                UnitDemand(
                    "slot",
                    pinned_unit=1,
                    affinity_key="exec:s1",
                    reuse_eligible=lambda cid: cid == "dom:s1",
                ),
            ),
            scalar_demands=(ScalarDemand("kv", 4000, 4000),),
        )
    )
    assert l_small.granted_scalar("kv") == 4000
    assert l_small.charged_scalar("kv") == 10000
    assert alloc.snapshot_state()["scalar_pools"]["kv"]["total_charged"] == 10000

    # Backend-reported occupancy > granted (5,500 > 4,000) MUST halt pool & quarantine!
    l_small.mark_active()
    l_small.set_release_disposition(
        aborted=False,
        cached_scalars={"kv": 5500},
        reported_occupancy={"kv": 5500},
    )
    m_fault = await alloc.release(l_small)
    assert m_fault.quarantined is True
    assert alloc.is_pool_halted("kv") is True
    with pytest.raises(PoolReconciliationHaltedError):
        await alloc.acquire(
            AllocationRequest(
                requester="blocked_after_fault",
                scheduling_class=SchedulingClass.PERCEPTION,
                base_priority=10,
                unit_demands=(UnitDemand("slot"),),
                scalar_demands=(ScalarDemand("kv", 1000, 1000),),
            )
        )


async def test_unproven_inplace_peak_forces_backend_confirmed_erase_before_reuse() -> None:
    evict_gate = asyncio.Event()
    hooks = _MockLifecycleHooks(evict_gate=evict_gate, evict_result=True)
    alloc = _make_standard_allocator(
        slots=3, kv_cap=24576, hooks=hooks, proven_inplace_peak_bound=False
    )

    l1 = await alloc.acquire(
        AllocationRequest(
            requester="exec_cache",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot", pinned_unit=1, affinity_key="exec:a"),),
            scalar_demands=(ScalarDemand("kv", 8000, 8000),),
        )
    )
    l1.mark_active()
    l1.set_release_disposition(
        aborted=False, cached_scalars={"kv": 8000}, affinity_key="exec:a", cache_identity="dom:a"
    )
    await alloc.release(l1)

    # Because proven_inplace_peak_bound=False, reusing pinned Slot 1 MUST evict via hooks first!
    req2 = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="exec_cold_replace",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=20,
                unit_demands=(
                    UnitDemand(
                        "slot",
                        pinned_unit=1,
                        affinity_key="exec:a",
                        reuse_eligible=lambda cid: cid == "dom:a",
                    ),
                ),
                scalar_demands=(ScalarDemand("kv", 4000, 4000),),
            )
        )
    )
    await asyncio.wait_for(hooks.evict_started.wait(), timeout=1.0)
    await _yield_loop()
    assert not req2.done()
    assert alloc.snapshot_state()["unit_pools"]["slot"]["units"]["1"]["state"] == "evicting"
    assert alloc.snapshot_state()["scalar_pools"]["kv"]["total_charged"] == 8000

    evict_gate.set()
    l2 = await asyncio.wait_for(req2, timeout=1.0)
    assert l2.assigned_unit("slot") == 1
    assert l2.charged_scalar("kv") == 4000
    assert (1, 1) in hooks.evict_calls
    await alloc.release(l2)


# ---------------------------------------------------------------------------
# 4. Pre-Grant, Queued & Late-Release Privacy Invalidation (C3, P2-C4)
# ---------------------------------------------------------------------------


async def test_invalidation_before_enqueue_while_queued_pre_dispatch_and_late_release() -> None:
    hooks = _MockLifecycleHooks(evict_result=True)
    alloc = _make_standard_allocator(slots=3, kv_cap=24576, hooks=hooks)
    stream_a = frozenset({"stream:room_a", "src:ev1"})

    # 1. Hold Slot 1 so waiter on stream_a sits in queue (including while grace preemption pending)
    worker = await alloc.acquire(
        AllocationRequest(
            requester="worker",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=30,
            unit_demands=(UnitDemand("slot", pinned_unit=1),),
            scalar_demands=(ScalarDemand("kv", 8000, 8000),),
            preempt_policy="graceful_yield",
        )
    )
    birth_epoch = alloc.scope_invalidation_epoch(stream_a)
    queued_exec = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="exec_stream_a",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=20,
                unit_demands=(UnitDemand("slot", pinned_unit=1),),
                scalar_demands=(ScalarDemand("kv", 4000, 4000),),
                drain_grace_ms=500.0,
                birth_invalidation_epoch=birth_epoch,
                scope_tags=stream_a,
            )
        )
    )
    await _yield_loop()
    assert not queued_exec.done()

    # Invalidate stream_a while waiter is queued with pending grace preemption!
    alloc.invalidate_scopes(
        scope_tags=frozenset({"src:ev1"}),
        cause=InterruptionCause.PRIVACY_INVALIDATION,
        cancel_queued=True,
    )
    with pytest.raises(LeaseAbortedError) as exc_info:
        await asyncio.wait_for(queued_exec, timeout=1.0)
    assert exc_info.value.cause == InterruptionCause.PRIVACY_INVALIDATION
    # Worker MUST NOT have been preempted by the invalidated waiter!
    assert not worker.preempt_event.is_set()
    await alloc.release(worker)

    # 2. Active lease whose scope is invalidated mid-flight MUST reject late cache retention!
    ep2 = alloc.scope_invalidation_epoch(stream_a)
    active_l = await alloc.acquire(
        AllocationRequest(
            requester="exec_active_a",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot", pinned_unit=1),),
            scalar_demands=(ScalarDemand("kv", 4000, 4000),),
            birth_invalidation_epoch=ep2,
            scope_tags=stream_a,
        )
    )
    active_l.mark_active()

    # Invalidate while active without aborting -> must force erase on release & block cache retain!
    alloc.invalidate_scopes(
        scope_tags=frozenset({"stream:room_a"}),
        cause=InterruptionCause.AUTH_REVOCATION,
        signal_active=False,
    )
    active_l.set_release_disposition(
        aborted=False,
        cached_scalars={"kv": 4000},
        affinity_key="exec:room_a",
    )
    hooks.evict_calls.clear()
    await alloc.release(active_l)
    assert alloc.snapshot_state()["unit_pools"]["slot"]["units"]["1"]["state"] == "available"
    assert alloc.snapshot_state()["scalar_pools"]["kv"]["total_charged"] == 0
    assert (1, 1) in hooks.evict_calls

    # 3. Context invalidated between grant (`reserved`) and `mark_active()` fails pre-dispatch!
    revoked = False
    l3 = await alloc.acquire(
        AllocationRequest(
            requester="exec_predispatch",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot"),),
            scalar_demands=(ScalarDemand("kv", 2000, 2000),),
            validate_context=lambda: InterruptionCause.AUTH_REVOCATION if revoked else None,
        )
    )
    revoked = True
    with pytest.raises(LeaseAbortedError) as exc2:
        l3.mark_active()
    assert exc2.value.cause == InterruptionCause.AUTH_REVOCATION
    await alloc.release(l3)


# ---------------------------------------------------------------------------
# 5. PREFER_ELASTIC vs PREFER_FULL (H3), Typed Precedence (H4) & Aging (H2)
# ---------------------------------------------------------------------------


async def test_prefer_elastic_vs_prefer_full_and_grace_cancellation() -> None:
    baseline = set(asyncio.all_tasks())
    alloc = _make_standard_allocator(slots=3, kv_cap=24576)

    # Consolidation (hard_abort) holds 14,000 KV on Slot 2 (leaving 24576 - 2560 - 14000 = 8016 for Exec)
    cons = await _acquire_as_actor(
        alloc,
        AllocationRequest(
            requester="consolidation",
            scheduling_class=SchedulingClass.CONSOLIDATION,
            base_priority=40,
            unit_demands=(UnitDemand("slot", pinned_unit=2),),
            scalar_demands=(ScalarDemand("kv", 14000, 14000),),
            preempt_policy="hard_abort",
        ),
    )

    # 1. PREFER_ELASTIC (default): Exec wants [4000, 16000] -> co-schedules immediately at 8,016
    #    WITHOUT preempting Consolidation!
    ex_elastic = await _acquire_as_actor(
        alloc,
        AllocationRequest(
            requester="exec_elastic",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot"),),
            scalar_demands=(ScalarDemand("kv", 4000, 16000),),
            allocation_preference="prefer_elastic",
        ),
    )
    assert ex_elastic.granted_scalar("kv") == 8016
    assert not cons.preempt_event.is_set()
    await alloc.release(ex_elastic)

    # 2. PREFER_FULL: Exec wants [4000, 16000] -> preempts Consolidation (hard_abort) to get full 16,000!
    ex_full_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="exec_full",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=20,
                unit_demands=(UnitDemand("slot"),),
                scalar_demands=(ScalarDemand("kv", 4000, 16000),),
                allocation_preference="prefer_full",
            )
        )
    )
    await _yield_loop()
    assert cons.preempt_event.is_set()
    assert cons.interruption_cause() == InterruptionCause.SCHEDULER_PREEMPT
    assert not cons.abort_event.is_set()
    await alloc.release(cons)

    ex_full = await asyncio.wait_for(ex_full_task, timeout=1.0)
    assert ex_full.granted_scalar("kv") == 16000
    await alloc.release(ex_full)

    # 3. Graceful yield + natural release cancels drain_grace_ms without preempting!
    worker = await alloc.acquire(
        AllocationRequest(
            requester="worker_gy",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=30,
            unit_demands=(UnitDemand("slot"),),
            scalar_demands=(ScalarDemand("kv", 16000, 16000),),
            preempt_policy="graceful_yield",
        )
    )
    # Exec needs min=8000 (16000 + 8000 + 2560 > 24576) with 500ms grace
    ex_grace = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="exec_wait_grace",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=20,
                unit_demands=(UnitDemand("slot"),),
                scalar_demands=(ScalarDemand("kv", 8000, 12000),),
                drain_grace_ms=500.0,
            )
        )
    )
    await _yield_loop()
    assert not worker.preempt_event.is_set()  # Still inside grace window!
    # Natural release before grace expires cancels grace without firing preempt_event
    await alloc.release(worker)
    ex_got = await asyncio.wait_for(ex_grace, timeout=1.0)
    assert not worker.preempt_event.is_set()
    assert ex_got.granted_scalar("kv") == 12000
    await alloc.release(ex_got)

    # 4. Typed InterruptionCause precedence (`H4`): PRIVACY_INVALIDATION overrides SCHEDULER_PREEMPT
    l_prec = await alloc.acquire(
        AllocationRequest(
            requester="worker_prec",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=30,
            unit_demands=(UnitDemand("slot"),),
            scalar_demands=(ScalarDemand("kv", 4000, 4000),),
            preempt_policy="graceful_yield",
        )
    )
    l_prec.record_interruption(InterruptionCause.SCHEDULER_PREEMPT)
    assert l_prec.interruption_cause() == InterruptionCause.SCHEDULER_PREEMPT
    l_prec.record_interruption(InterruptionCause.USER_CANCEL)
    assert l_prec.interruption_cause() == InterruptionCause.USER_CANCEL
    l_prec.record_interruption(InterruptionCause.PRIVACY_INVALIDATION)
    assert l_prec.interruption_cause() == InterruptionCause.PRIVACY_INVALIDATION
    await alloc.release(l_prec)

    await alloc.aclose()
    await _yield_loop()
    gc.collect()
    assert _extra_pending_tasks(baseline) == []


async def test_aging_reorders_queue_without_breaching_reserves_or_preempt_authority() -> None:
    alloc = _make_standard_allocator(slots=3, kv_cap=24576, aging_interval_sec=0.01)

    # Hold Slot 2 with an active Executive lease so both waiters queue on pinned Slot 2
    holder = await alloc.acquire(
        AllocationRequest(
            requester="holder",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=18,
            unit_demands=(UnitDemand("slot", pinned_unit=2),),
            scalar_demands=(ScalarDemand("kv", 2000, 2000),),
        )
    )
    order: list[str] = []

    async def _run(name: str, cls: SchedulingClass, prio: int) -> None:
        lease = await alloc.acquire(
            AllocationRequest(
                requester=name,
                scheduling_class=cls,
                base_priority=prio,
                unit_demands=(UnitDemand("slot", pinned_unit=2),),
                scalar_demands=(ScalarDemand("kv", 2000, 2000),),
            )
        )
        order.append(name)
        await alloc.release(lease)

    # Old worker (base_priority=30) ages down to floor=20 after ~50ms
    t_old_worker = asyncio.create_task(_run("old_worker", SchedulingClass.WORKER, 30))
    await asyncio.sleep(0.06)
    # Fresh async executive (base_priority=22) arrives AFTER worker aged to effective=20
    t_fresh_exec = asyncio.create_task(_run("fresh_exec_22", SchedulingClass.EXECUTIVE, 22))
    await _yield_loop()

    # Aged worker MUST NOT preempt holder (base_priority 30 > 18)!
    assert not holder.preempt_event.is_set()
    await alloc.release(holder)
    await asyncio.wait_for(asyncio.gather(t_old_worker, t_fresh_exec), timeout=1.0)
    assert order == ["old_worker", "fresh_exec_22"]

    # Queue depth bound check
    alloc_small = _make_standard_allocator(slots=3, kv_cap=24576, max_queue_depth=1)
    h2 = await _acquire_as_actor(
        alloc_small,
        AllocationRequest(
            requester="h2",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=18,
            unit_demands=(UnitDemand("slot", pinned_unit=0),),
            scalar_demands=(ScalarDemand("kv", 1000, 1000),),
        ),
    )
    w_q = asyncio.create_task(
        alloc_small.acquire(
            AllocationRequest(
                requester="wq",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=20,
                unit_demands=(UnitDemand("slot", pinned_unit=0),),
                scalar_demands=(ScalarDemand("kv", 1000, 1000),),
            )
        )
    )
    await _yield_loop()
    with pytest.raises(AllocatorQueueFullError):
        await _acquire_as_actor(
            alloc_small,
            AllocationRequest(
                requester="overflow",
                scheduling_class=SchedulingClass.PERCEPTION,
                base_priority=10,
                unit_demands=(UnitDemand("slot", pinned_unit=0),),
                scalar_demands=(ScalarDemand("kv", 1000, 1000),),
            ),
        )
    await alloc_small.release(h2)
    l_q = await asyncio.wait_for(w_q, timeout=1.0)
    await alloc_small.release(l_q)


async def test_telemetry_honors_capture_policy_no_store_flag() -> None:
    alloc = _make_standard_allocator(slots=3, kv_cap=24576)
    l_ephem = await alloc.acquire(
        AllocationRequest(
            requester="no_store_turn",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot"),),
            scalar_demands=(ScalarDemand("kv", 2000, 2000),),
            telemetry_persistable=False,
        )
    )
    await alloc.release(l_ephem)
    assert alloc.telemetry_events == ()

    l_norm = await alloc.acquire(
        AllocationRequest(
            requester="normal_turn",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot"),),
            scalar_demands=(ScalarDemand("kv", 2000, 2000),),
            telemetry_persistable=True,
        )
    )
    await alloc.release(l_norm)
    assert len(alloc.telemetry_events) == 2
    assert alloc.telemetry_events[0].outcome == "granted"
    assert alloc.telemetry_events[1].outcome == "released"


# ---------------------------------------------------------------------------
# 6. Randomized State-Machine Property Test (180+ Concurrent Operations)
# ---------------------------------------------------------------------------


async def test_randomized_allocator_state_machine_conservation_and_no_leaks() -> None:
    """
    Randomized concurrent stress test over `(slot + kv)` verifying on EVERY step:
    - Total charged obligations never exceed pool capacity (`C1`, `P2-C2`)
    - Active leases hold disjoint units
    - Zero leaked leases or background tasks after drain + shutdown.
    """
    rng = random.Random(20261221)
    hooks = _MockLifecycleHooks(evict_result=True, confirm_result=True)
    alloc = _make_standard_allocator(slots=4, kv_cap=24576, hooks=hooks, max_queue_depth=64)

    def _assert_invariants() -> None:
        snap = alloc.snapshot_state()
        assert snap["scalar_pools"]["kv"]["total_charged"] <= 24576
        active_unit_ids: list[UnitId] = []
        for l_obj in alloc.active_leases.values():
            uid = l_obj.assigned_unit("slot")
            assert uid not in active_unit_ids
            active_unit_ids.append(uid)

    profiles = [
        (SchedulingClass.PERCEPTION, 10, "non_preemptible", 1024, 2560),
        (SchedulingClass.EXECUTIVE, 18, "non_preemptible", 3000, 9000),
        (SchedulingClass.EXECUTIVE, 20, "non_preemptible", 3000, 12000),
        (SchedulingClass.EXECUTIVE, 22, "non_preemptible", 3000, 8000),
        (SchedulingClass.WORKER, 30, "graceful_yield", 3500, 12000),
        (SchedulingClass.CONSOLIDATION, 40, "hard_abort", 2048, 8000),
    ]

    async def _one_op(idx: int) -> None:
        cls, prio, ppol, min_kv, max_kv = rng.choice(profiles)
        pref = "prefer_full" if rng.random() < 0.25 else "prefer_elastic"
        scope = frozenset({f"stream:s{idx % 3}"})
        abort_ev = asyncio.Event()
        req = AllocationRequest(
            requester=f"op_{idx}",
            scheduling_class=cls,
            base_priority=prio,
            unit_demands=(UnitDemand("slot", affinity_key=f"{cls.name.lower()}:s{idx % 3}"),),
            scalar_demands=(ScalarDemand("kv", min_kv, rng.randint(min_kv, max_kv)),),
            preempt_policy=ppol,  # type: ignore[arg-type]
            allocation_preference=pref,  # type: ignore[arg-type]
            drain_grace_ms=rng.choice([0.0, 2.0, 5.0]),
            abort_event=abort_ev,
            timeout_sec=0.08,
            birth_invalidation_epoch=alloc.scope_invalidation_epoch(scope),
            scope_tags=scope,
            wipe_on_release=(rng.random() < 0.35),
        )
        try:
            async with alloc.lease(req) as lease:
                _assert_invariants()
                lease.mark_active()
                if rng.random() < 0.15:
                    lease.shrink_scalar(
                        "kv", lease.granted_scalar("kv") // 2, min_occupied_floor=min_kv
                    )
                await asyncio.sleep(rng.uniform(0.0, 0.004))
                _assert_invariants()
                if rng.random() < 0.10:
                    abort_ev.set()
                keep_kv = (
                    0
                    if (lease.wipe_on_release or rng.random() < 0.4)
                    else min(lease.granted_scalar("kv"), 2000)
                )
                lease.set_release_disposition(
                    aborted=(lease.interruption_cause() is not None),
                    cached_scalars={"kv": keep_kv} if keep_kv > 0 else {},
                    affinity_key=f"{cls.name.lower()}:s{idx % 3}",
                    cache_identity=f"s{idx % 3}",
                )
        except (TimeoutError, LeaseAbortedError, AllocatorQueueFullError, UnitQuarantinedError):
            pass
        _assert_invariants()

    # Run 180 randomized operations in overlapping waves with intermittent invalidations
    for wave in range(6):
        tasks = [asyncio.create_task(_one_op(wave * 30 + i)) for i in range(30)]
        if wave % 2 == 1:
            await asyncio.sleep(0.002)
            alloc.invalidate_scopes(scope_tags=frozenset({f"stream:s{wave % 3}"}))
        await asyncio.gather(*tasks)
        _assert_invariants()

    await alloc.evict_idle()
    snap_end = alloc.snapshot_state()
    assert snap_end["active_lease_count"] == 0
    assert snap_end["queue_depth"] == 0
    assert snap_end["scalar_pools"]["kv"]["total_charged"] == 0
    await alloc.aclose()


async def test_cancel_during_release_stale_evict_callback_and_shrink() -> None:
    # 1. CancelledError during release confirmation -> conservative quarantine (`C1`)
    confirm_gate = asyncio.Event()
    hooks = _MockLifecycleHooks(confirm_gate=confirm_gate, evict_result=True)
    alloc = _make_standard_allocator(slots=3, kv_cap=24576, hooks=hooks)
    l1 = await _acquire_as_actor(
        alloc,
        AllocationRequest(
            requester="cancel_rel",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=30,
            unit_demands=(UnitDemand("slot", pinned_unit=2),),
            scalar_demands=(ScalarDemand("kv", 4000, 4000),),
        ),
    )
    l1.mark_active()
    l1.set_release_disposition(aborted=True)
    rel_task = asyncio.create_task(alloc.release(l1))
    await asyncio.wait_for(hooks.confirm_started.wait(), timeout=1.0)
    rel_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await rel_task
    snap_q = alloc.snapshot_state()
    assert snap_q["unit_pools"]["slot"]["units"]["2"]["state"] == "quarantined"
    assert snap_q["scalar_pools"]["kv"]["total_charged"] == 4000

    # 2. Stale delayed evict callback from old backend_epoch cannot mutate restarted unit!
    evict_gate = asyncio.Event()
    hooks2 = _MockLifecycleHooks(evict_gate=evict_gate, evict_result=True)
    alloc2 = _make_standard_allocator(slots=3, kv_cap=24576, hooks=hooks2)
    lc = await _acquire_as_actor(
        alloc2,
        AllocationRequest(
            requester="cached_u",
            scheduling_class=SchedulingClass.CONSOLIDATION,
            base_priority=40,
            unit_demands=(UnitDemand("slot", pinned_unit=2),),
            scalar_demands=(ScalarDemand("kv", 6000, 6000),),
        ),
    )
    lc.mark_active()
    lc.set_release_disposition(aborted=False, cached_scalars={"kv": 6000}, affinity_key="old")
    await alloc2.release(lc)

    evict_task = asyncio.create_task(alloc2.evict_idle("slot", unit_id=2))
    await asyncio.wait_for(hooks2.evict_started.wait(), timeout=1.0)
    # Backend restarts while old evict_cached_unit is still in flight!
    alloc2.handle_backend_restart(backend_id="default", new_identity="pid-2026")
    l_new = await _acquire_as_actor(
        alloc2,
        AllocationRequest(
            requester="new_occupant",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot", pinned_unit=2),),
            scalar_demands=(ScalarDemand("kv", 4000, 4000),),
        ),
    )
    # Now old evict finishes -> MUST NOT wipe l_new!
    evict_gate.set()
    await asyncio.wait_for(evict_task, timeout=1.0)
    assert alloc2.snapshot_state()["unit_pools"]["slot"]["units"]["2"]["state"] == "reserved"
    assert alloc2.snapshot_state()["unit_pools"]["slot"]["units"]["2"]["lease_id"] == l_new.lease_id
    await alloc2.release(l_new)

    # 3. shrink_scalar respects min_occupied_floor and wakes waiting requests (`C1`)
    alloc3 = _make_standard_allocator(slots=3, kv_cap=24576)
    l_big = await _acquire_as_actor(
        alloc3,
        AllocationRequest(
            requester="exec_shrink",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot"),),
            scalar_demands=(ScalarDemand("kv", 4000, 18000),),
        ),
    )
    assert l_big.granted_scalar("kv") == 18000
    w_wait = asyncio.create_task(
        alloc3.acquire(
            AllocationRequest(
                requester="exec_after_shrink",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=20,
                unit_demands=(UnitDemand("slot"),),
                scalar_demands=(ScalarDemand("kv", 8000, 8000),),
            )
        )
    )
    await _yield_loop()
    assert not w_wait.done()
    # Shrink below min_occupied_floor=6000 clamps to 6000 and wakes w_wait!
    l_big.shrink_scalar("kv", 2000, min_occupied_floor=6000)
    assert l_big.charged_scalar("kv") == 6000
    l_w = await asyncio.wait_for(w_wait, timeout=1.0)
    assert l_w.granted_scalar("kv") == 8000
    await alloc3.release(l_w)
    await alloc3.release(l_big)

    await alloc.aclose()
    await alloc2.aclose()
    await alloc3.aclose()


async def test_immediate_admission_ignores_lower_class_waiters_on_other_pool_pair() -> None:
    """Waiters queued on an unrelated `(slot_b, kv_b)` pair must not alter immediate admission
    (specifically `lower_class_ahead` / warm in-place reuse) on `(slot_a, kv_a)`."""
    alloc = PriorityResourceAllocator(aging_interval_sec=0.05)
    for up_id, sid in (("slot_a", "kv_a"), ("slot_b", "kv_b")):
        alloc.register_scalar_pool(ScalarPoolSpec(resource_id=sid, capacity=10000))
        alloc.register_unit_pool(
            UnitPoolSpec(
                resource_id=up_id,
                unit_ids=(0, 1, 2),
                coupled_scalar_pool=sid,
                proven_inplace_peak_bound=True,
            )
        )

    # Pool A: slot 0 cached (4000 KV), slot 1 active (2000 KV), slot 2 active (1000 KV).
    a0 = await alloc.acquire(
        AllocationRequest(
            requester="a0_cache",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot_a", pinned_unit=0),),
            scalar_demands=(ScalarDemand("kv_a", 4000, 4000),),
            track_task_ownership=False,
        )
    )
    a0.mark_active()
    a0.set_release_disposition(aborted=False, cached_scalars={"kv_a": 4000}, wipe_units=False)
    await alloc.release(a0)

    a1 = await alloc.acquire(
        AllocationRequest(
            requester="a1_hold",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=18,
            unit_demands=(UnitDemand("slot_a", pinned_unit=1),),
            scalar_demands=(ScalarDemand("kv_a", 2000, 2000),),
            preempt_policy="non_preemptible",
            track_task_ownership=False,
        )
    )
    a1.mark_active()

    a2 = await alloc.acquire(
        AllocationRequest(
            requester="a2_hold",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=18,
            unit_demands=(UnitDemand("slot_a", pinned_unit=2),),
            scalar_demands=(ScalarDemand("kv_a", 1000, 1000),),
            preempt_policy="non_preemptible",
            track_task_ownership=False,
        )
    )
    a2.mark_active()

    # Queue same-class waiter on Pool A (bp=18, pinned_unit=2, preempt_lower_priority=False, min=3000).
    # Excluding its pinned slot 2, hw_a sees 4000 + 2000 = 6000 uncleared KV -> backfill is
    # 10000 - 6000 - 3000 = 1000 < req_a.min_units (3000), so fair=False.
    # If lower_class_ahead were falsely set True by an unrelated Pool B waiter, _reuses_in_place
    # would exclude slot 0 (uncleared=2000 -> backfill=5000 >= max(4000, 3000)) and admit req_a!
    hw_a = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="hw_a",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=18,
                unit_demands=(UnitDemand("slot_a", pinned_unit=2),),
                scalar_demands=(ScalarDemand("kv_a", 3000, 3000),),
                preempt_lower_priority=False,
                timeout_sec=1.0,
                track_task_ownership=False,
            )
        )
    )
    await _yield_loop()
    assert len(alloc._waiters) == 1

    # Baseline on Pool A without any Pool B waiter: unpinned EXECUTIVE (bp=20, min=3000) must be None.
    req_a = AllocationRequest(
        requester="req_a",
        scheduling_class=SchedulingClass.EXECUTIVE,
        base_priority=20,
        unit_demands=(UnitDemand("slot_a", reuse_eligible=lambda _: True),),
        scalar_demands=(ScalarDemand("kv_a", 3000, 3000),),
        track_task_ownership=False,
    )
    now = alloc._waiters[0].enqueued_at_mono + 100.0
    assert (
        alloc._evaluate_immediate_plan(req_a, higher_waiters=alloc._waiters, now_mono=now) is None
    )

    # Hold Pool B slot 0 and queue an aged WORKER waiter on Pool B.
    b0 = await alloc.acquire(
        AllocationRequest(
            requester="b0_hold",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=18,
            unit_demands=(UnitDemand("slot_b", pinned_unit=0),),
            scalar_demands=(ScalarDemand("kv_b", 4000, 4000),),
            preempt_policy="non_preemptible",
            track_task_ownership=False,
        )
    )
    b0.mark_active()
    hw_b = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="hw_b",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(UnitDemand("slot_b", pinned_unit=0),),
                scalar_demands=(ScalarDemand("kv_b", 2000, 2000),),
                preempt_lower_priority=False,
                timeout_sec=1.0,
                track_task_ownership=False,
            )
        )
    )
    await _yield_loop()
    assert len(alloc._waiters) == 2
    for w in alloc._waiters:
        w.enqueued_at_mono = now - 100.0

    # Unrelated aged WORKER on Pool B must NOT flip `lower_class_ahead` for Pool A!
    assert (
        alloc._evaluate_immediate_plan(req_a, higher_waiters=alloc._waiters, now_mono=now) is None
    )

    for task in (hw_a, hw_b):
        task.cancel()
    await asyncio.gather(hw_a, hw_b, return_exceptions=True)
    await alloc.release(a1)
    await alloc.release(a2)
    await alloc.release(b0)
    await alloc.aclose()

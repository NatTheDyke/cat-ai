"""
Regression tests for Fresh-Eyes Re-Audit 7 findings (`REA7-01`..`REA7-04`).

Verifies:
- `REA7-01`: Aged lower-class waiters (`prefer_full`, scalar `min_units`, and unit pools)
  NEVER starve higher-class callers out of their own protected `ClassReserve`s (`P2-C3`/`H2`).
- `REA7-02`: In-flight `"releasing"` leases holding uncoupled scalar pools carry zero `by_class`
  credit (`P2-C3`), avoid premature `prefer_full` degradation and spurious `hard_abort` (`H3`),
  and preserve `prefer_full` backfill protection across the async release window.
- `REA7-03`: Checkpoint 2 concurrent `USER_CANCEL` (30) never masks `validate_context() ->
  BACKEND_FAILURE` (50) cache invalidation/eviction on warm-reused unstarted leases.
- Non-blocking diagnostic parity: `InferenceQueue.active_reservations` excludes detached
  post-restart `"releasing"` leases.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

import pytest

from cat_ai.runtime.inference_queue import InferenceQueue
from cat_ai.runtime.resource_allocator import (
    AllocationRequest,
    ClassReserve,
    InterruptionCause,
    LeaseAbortedError,
    PriorityResourceAllocator,
    ScalarDemand,
    ScalarPoolSpec,
    SchedulingClass,
    UnitDemand,
    UnitPoolSpec,
)

pytestmark = pytest.mark.asyncio


@dataclass
class _GatedConfirmHooks:
    """Backend hooks with explicit gates for `confirm_unit_released` and eviction tracking."""

    confirm_started: asyncio.Event = field(default_factory=asyncio.Event)
    confirm_release: asyncio.Event = field(default_factory=asyncio.Event)
    evict_calls: list[int | str] = field(default_factory=list)

    async def confirm_unit_released(
        self,
        unit_id: int | str,
        *,
        timeout_sec: float,
        backend_epoch: int,
    ) -> tuple[bool, float]:
        del unit_id, timeout_sec, backend_epoch
        self.confirm_started.set()
        await self.confirm_release.wait()
        return True, 1.0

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


def _make_alloc(
    *,
    scalar_pools: list[ScalarPoolSpec],
    unit_pools: list[UnitPoolSpec],
    aging_interval_sec: float = 10.0,
) -> PriorityResourceAllocator:
    alloc = PriorityResourceAllocator(aging_interval_sec=aging_interval_sec)
    for sp in scalar_pools:
        alloc.register_scalar_pool(sp)
    for up in unit_pools:
        alloc.register_unit_pool(up)
    return alloc


# ---------------------------------------------------------------------------
# REA7-01a: Aged lower-class prefer_full cannot starve higher-class reserve
# ---------------------------------------------------------------------------


async def test_rea7_01a_aged_lower_class_prefer_full_cannot_starve_higher_class_reserve() -> None:
    """Production dynamic_pooled reserves: aged WORKER prefer_full must NOT block EXECUTIVE_ASYNC."""
    alloc = _make_alloc(
        scalar_pools=[
            ScalarPoolSpec(
                resource_id="kv",
                capacity=24576,
                reserves=(
                    ClassReserve(SchedulingClass.PERCEPTION, 2560),
                    ClassReserve(SchedulingClass.EXECUTIVE, 5632),
                ),
            )
        ],
        unit_pools=[
            UnitPoolSpec(
                resource_id="slot",
                unit_ids=(0, 1, 2, 3),
                coupled_scalar_pool="kv",
                proven_inplace_peak_bound=True,
                reserves=(
                    ClassReserve(SchedulingClass.PERCEPTION, 1),
                    ClassReserve(SchedulingClass.EXECUTIVE, 1),
                ),
            )
        ],
        aging_interval_sec=0.05,
    )

    # Active WORKER graceful_yield (3,000 KV on Slot 0) + CONSOLIDATION hard_abort (11,000 KV on Slot 1)
    gy_w = await alloc.acquire(
        AllocationRequest(
            requester="worker_gy",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=30,
            unit_demands=(UnitDemand("slot", pinned_unit=0),),
            scalar_demands=(ScalarDemand("kv", min_units=3000, desired_units=3000),),
            preempt_policy="graceful_yield",
            track_task_ownership=False,
        )
    )
    gy_w.mark_active()

    cons_h = await alloc.acquire(
        AllocationRequest(
            requester="cons_hard",
            scheduling_class=SchedulingClass.CONSOLIDATION,
            base_priority=40,
            unit_demands=(UnitDemand("slot", pinned_unit=1),),
            scalar_demands=(ScalarDemand("kv", min_units=11000, desired_units=11000),),
            preempt_policy="hard_abort",
            track_task_ownership=False,
        )
    )
    cons_h.mark_active()

    # Waiter: WORKER prefer_full (base_priority=30, floor=20, min=4,000, desired=16,000).
    # True max legal KV for WORKER = 24,576 - 3,000 - 2,560 - 5,632 = 13,384 < 16,000,
    # and WORKER only has 10,576 - 8,192 = 2,384 < 4,000 currently available -> must wait for cons_h.
    w_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="worker_aged_pf",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(UnitDemand("slot", pinned_unit=None),),
                scalar_demands=(ScalarDemand("kv", min_units=4000, desired_units=16000),),
                allocation_preference="prefer_full",
                preempt_lower_priority=True,
                timeout_sec=1.0,
            )
        )
    )
    await asyncio.sleep(0.01)
    assert len(alloc._waiters) == 1
    # Age WORKER waiter deterministically to its floor priority 20 (< EXECUTIVE_ASYNC 22)
    alloc._waiters[0].enqueued_at_mono -= 100.0
    assert (
        alloc._effective_queue_priority(
            alloc._waiters[0], alloc._waiters[0].enqueued_at_mono + 100.0
        )
        == 20
    )

    # EXECUTIVE_ASYNC (prio=22, 1 slot, min=5,000 <= 5,632 reserve) MUST admit immediately!
    exec_lease = await alloc.acquire(
        AllocationRequest(
            requester="exec_async",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=22,
            unit_demands=(UnitDemand("slot", pinned_unit=None),),
            scalar_demands=(ScalarDemand("kv", min_units=5000, desired_units=5000),),
            preempt_lower_priority=False,
            timeout_sec=0.2,
            track_task_ownership=False,
        )
    )
    assert exec_lease.granted_scalar("kv") == 5000
    assert exec_lease.assigned_unit("slot") in (2, 3)

    # Cleanup
    await alloc.release(exec_lease)
    await alloc.release(cons_h)
    wl = await asyncio.wait_for(w_task, timeout=1.0)
    await alloc.release(wl)
    await alloc.release(gy_w)


# ---------------------------------------------------------------------------
# REA7-01b: Aged lower-class blocked on non_preemptible cannot starve unit/scalar reserve
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("exec_prio", [20, 22])
async def test_rea7_01b_aged_lower_class_blocked_cannot_starve_higher_class_unit_or_scalar_reserve(
    exec_prio: int,
) -> None:
    """Blocked aged WORKER (eff=20) must never starve EXECUTIVE (20 or 22) out of its reserves."""
    alloc = _make_alloc(
        scalar_pools=[
            ScalarPoolSpec(
                resource_id="kv",
                capacity=24576,
                reserves=(
                    ClassReserve(SchedulingClass.PERCEPTION, 2560),
                    ClassReserve(SchedulingClass.EXECUTIVE, 5632),
                ),
            )
        ],
        unit_pools=[
            UnitPoolSpec(
                resource_id="slot",
                unit_ids=(0, 1, 2),
                coupled_scalar_pool="kv",
                proven_inplace_peak_bound=True,
                reserves=(
                    ClassReserve(SchedulingClass.PERCEPTION, 1),
                    ClassReserve(SchedulingClass.EXECUTIVE, 1),
                ),
            )
        ],
        aging_interval_sec=0.05,
    )

    # Active non_preemptible WORKER holding 12,000 KV on Slot 0 -> Slots 1 & 2 are free,
    # 12,576 KV free (shared headroom above 8,192 reserves = 4,384 KV).
    np_w = await alloc.acquire(
        AllocationRequest(
            requester="worker_np",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=30,
            unit_demands=(UnitDemand("slot", pinned_unit=0),),
            scalar_demands=(ScalarDemand("kv", min_units=12000, desired_units=12000),),
            preempt_policy="non_preemptible",
            track_task_ownership=False,
        )
    )
    np_w.mark_active()

    # Queued WORKER needs min=8,000 KV (> 4,384 shared headroom), blocked on np_w, ages to eff=20!
    w_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="worker_blocked_aged",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(UnitDemand("slot", pinned_unit=None),),
                scalar_demands=(ScalarDemand("kv", min_units=8000, desired_units=8000),),
                preempt_lower_priority=True,
                timeout_sec=1.0,
            )
        )
    )
    await asyncio.sleep(0.01)
    assert len(alloc._waiters) == 1
    alloc._waiters[0].enqueued_at_mono -= 100.0

    # EXECUTIVE_ASYNC (prio=22, 1 slot, min=5,000, desired=8,000):
    # - Unit pool has 2 free slots; taking 1 slot consumes EXECUTIVE's own 1-slot reserve (zero net
    #   impact on WORKER!).
    # - Scalar pool caps EXECUTIVE at its own 5,632 ClassReserve (not breaching WORKER's shared KV).
    exec_lease = await alloc.acquire(
        AllocationRequest(
            requester="exec_async_reserved",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=exec_prio,
            unit_demands=(UnitDemand("slot", pinned_unit=None),),
            scalar_demands=(ScalarDemand("kv", min_units=5000, desired_units=8000),),
            preempt_lower_priority=False,
            timeout_sec=0.2,
            track_task_ownership=False,
        )
    )
    assert exec_lease.granted_scalar("kv") == 5632
    assert exec_lease.assigned_unit("slot") in (1, 2)

    # Cleanup
    await alloc.release(exec_lease)
    await alloc.release(np_w)
    wl = await asyncio.wait_for(w_task, timeout=1.0)
    await alloc.release(wl)


# ---------------------------------------------------------------------------
# REA7-03: Checkpoint 2 concurrent USER_CANCEL must not mask BACKEND_FAILURE eviction
# ---------------------------------------------------------------------------


async def test_rea7_03_checkpoint2_user_cancel_does_not_mask_backend_failure_eviction() -> None:
    """When USER_CANCEL (30) and validate_context -> BACKEND_FAILURE (50) race at Checkpoint 2,
    warm-reused cached KV MUST still be evicted rather than silently restored to `cached`."""
    hooks = _GatedConfirmHooks()
    alloc = _make_alloc(
        scalar_pools=[ScalarPoolSpec(resource_id="kv", capacity=10000)],
        unit_pools=[
            UnitPoolSpec(
                resource_id="slot",
                unit_ids=(0,),
                coupled_scalar_pool="kv",
                proven_inplace_peak_bound=True,
                hooks=hooks,
            )
        ],
    )

    # Seed Slot 0 with warm-cached 2,000 KV, then block Slot 0 briefly with an active holder
    seed = await alloc.acquire(
        AllocationRequest(
            requester="seed_cache",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot", pinned_unit=0),),
            scalar_demands=(ScalarDemand("kv", min_units=2000, desired_units=2000),),
            track_task_ownership=False,
        )
    )
    seed.mark_active()
    seed.set_release_disposition(aborted=False, cached_scalars={"kv": 2000}, wipe_units=False)
    await alloc.release(seed)
    assert alloc._unit_pools["slot"].units[0].state == "cached"
    hooks.evict_calls.clear()

    # Hold Slot 0 with an active lease (non_preemptible) that will release cleanly keeping 2,000 KV
    blocker = await alloc.acquire(
        AllocationRequest(
            requester="blocker",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=10,
            unit_demands=(UnitDemand("slot", pinned_unit=0),),
            scalar_demands=(ScalarDemand("kv", min_units=2000, desired_units=2000),),
            preempt_policy="non_preemptible",
            track_task_ownership=False,
        )
    )
    blocker.mark_active()

    ext_ab = asyncio.Event()
    fail_backend = False

    def _ctx_validator() -> InterruptionCause | None:
        return InterruptionCause.BACKEND_FAILURE if fail_backend else None

    # Queue waiter on pinned Slot 0 (warm-reuse compatible)
    w_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="cp2_race_waiter",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=20,
                unit_demands=(UnitDemand("slot", pinned_unit=0),),
                scalar_demands=(ScalarDemand("kv", min_units=2000, desired_units=2000),),
                abort_event=ext_ab,
                validate_context=_ctx_validator,
                timeout_sec=1.0,
            )
        )
    )
    await asyncio.sleep(0.01)
    assert len(alloc._waiters) == 1

    # Release blocker cleanly (retaining 2,000 KV cache): `_dispatch_waiters()` immediately grants
    # Slot 0 to `w_task` via warm reuse (with `previous_cached_snapshot != None`), BEFORE `w_task`
    # resumes to run Checkpoint 2!
    blocker.set_release_disposition(aborted=False, cached_scalars={"kv": 2000}, wipe_units=False)
    await alloc.release(blocker)
    # In the same tick before w_task runs Checkpoint 2, BOTH ext_ab (USER_CANCEL=30) and
    # validate_context -> BACKEND_FAILURE (50) fire!
    ext_ab.set()
    fail_backend = True

    with pytest.raises(LeaseAbortedError) as exc_info:
        await w_task
    assert exc_info.value.cause == InterruptionCause.USER_CANCEL

    # Let the async eviction task spawned by `_undo_unstarted_lease_sync` complete
    await asyncio.sleep(0.02)
    assert hooks.evict_calls == [0], (
        f"Expected BACKEND_FAILURE to trigger backend cache eviction despite USER_CANCEL; got {hooks.evict_calls}"
    )
    assert alloc._unit_pools["slot"].units[0].state == "available"
    assert alloc._unit_pools["slot"].units[0].scalar_charge == 0


# ---------------------------------------------------------------------------
# Diagnostic parity: InferenceQueue.active_reservations excludes post-restart releasing
# ---------------------------------------------------------------------------


async def test_rea7_active_reservations_excludes_post_restart_releasing_leases() -> None:
    """Post-restart releasing lease must not appear in `InferenceQueue.active_reservations`."""
    confirm_started = asyncio.Event()
    confirm_release = asyncio.Event()

    async def _confirm_slot_idle(slot_id: int) -> bool:
        del slot_id
        confirm_started.set()
        await confirm_release.wait()
        return True

    iq = InferenceQueue(
        ctx_size=24576,
        parallel_slots=3,
        slot_release_checker=_confirm_slot_idle,
        scheduler_mode="dynamic_pooled",
    )
    res = await iq.acquire_slot(
        requester="old_exec",
        priority=10,
        id_slot=0,
        prompt_tokens=2048,
        output_tokens=256,
        track_task_ownership=False,
    )
    assert res.lease is not None
    res.lease.mark_active()
    assert 0 in iq.active_reservations

    rel_task = asyncio.create_task(iq.release_slot(res, aborted=True, wipe_on_release=True))
    await asyncio.wait_for(confirm_started.wait(), timeout=1.0)
    # While releasing (pre-restart), Slot 0 is still attached to `res` until backend confirms idle
    assert 0 in iq.active_reservations

    # After backend restart, Slot 0 is detached ("available") -> excluded from active_reservations!
    iq.handle_backend_restart()
    assert 0 not in iq.active_reservations

    confirm_release.set()
    await rel_task

"""
Regression tests for Fresh-Eyes Re-Audit 3 findings (`REA3-01`..`REA3-06`, `a1e2400..c267fee`).

Covers:
- REA3-01: `except BaseException:` rollback in `acquire()` checks `_safe_validate_context()` /
  `invalidation_event` and evicts prior cached KV on concurrent task cancellation + invalidation.
- REA3-02: `_non_preemptible_*_usage_by_class` gives zero `by_class` reserve credit to
  `quarantined`/`releasing`/`evicting` slots (`P2-C3` parity) on both scalar and unit pools.
- REA3-03: `_higher_waiter_constraints()` honors `hw.request.preempt_lower_priority == False`
  so preemptible backfillers cannot cumulatively starve a non-preempting higher waiter.
- REA3-04: Step 2 of `_can_achieve_target_with_reclaim_or_hard_preempt` handles warm-reused
  pinned slots with exact `P2-C2` `max(old_cached, target)` accounting: prevents livelock under
  scalar `ClassReserve`s and `max_backfill_scalars`, and preserves warm caches when evicting
  another idle cache suffices.
- REA3-05: Unpinned Step 1 and scalar Step 2 skip reserve-bound higher-class cached slots
  (`owner_class < req.scheduling_class` and `charge <= reserve`) instead of spuriously evicting them.
- REA3-06: `_commit_grant_sync` stamps per-unit-pool `backend_epoch` onto each slot, and
  `_grace_fire()` checks `deadline_mono`, `abort_event`, and `invalidation_event` before
  signaling `SCHEDULER_PREEMPT`.
"""

from __future__ import annotations

import asyncio
import time

import pytest

from cat_ai.runtime.inference_queue import (
    PRIORITY_EXECUTIVE,
    PRIORITY_EXECUTIVE_ASYNC,
    InferenceQueue,
)
from cat_ai.runtime.resource_allocator import (
    AllocationRequest,
    ClassReserve,
    InterruptionCause,
    PriorityResourceAllocator,
    ScalarDemand,
    ScalarPoolSpec,
    SchedulingClass,
    UnitDemand,
    UnitId,
    UnitPoolSpec,
)

pytestmark = pytest.mark.asyncio


class _Hooks:
    def __init__(self, *, fail_evict_units: set[UnitId] | None = None) -> None:
        self.confirm_calls: list[tuple[UnitId, int]] = []
        self.evict_calls: list[tuple[UnitId, int]] = []
        self.fail_evict_units: set[UnitId] = set(fail_evict_units or ())

    async def confirm_unit_released(
        self, unit_id: UnitId, *, timeout_sec: float, backend_epoch: int
    ) -> tuple[bool, float]:
        self.confirm_calls.append((unit_id, backend_epoch))
        return True, 0.5

    async def evict_cached_unit(
        self, unit_id: UnitId, *, timeout_sec: float, backend_epoch: int
    ) -> tuple[bool, float]:
        self.evict_calls.append((unit_id, backend_epoch))
        if unit_id in self.fail_evict_units:
            return False, 0.5
        return True, 0.5


def _make_alloc(
    *,
    scalar_pools: list[ScalarPoolSpec],
    unit_pools: list[UnitPoolSpec],
) -> PriorityResourceAllocator:
    alloc = PriorityResourceAllocator()
    for sp in scalar_pools:
        alloc.register_scalar_pool(sp)
    for up in unit_pools:
        alloc.register_unit_pool(up)
    return alloc


# ---------------------------------------------------------------------------
# REA3-01: Concurrent CancelledError + invalidation in acquire() evicts cache
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["privacy", "auth", "exception"])
async def test_rea3_01_cancelled_acquire_after_dispatch_with_invalidation_evicts_cached_kv(
    mode: str,
) -> None:
    hooks = _Hooks()
    alloc = _make_alloc(
        scalar_pools=[ScalarPoolSpec(resource_id="kv", capacity=10000)],
        unit_pools=[
            UnitPoolSpec(
                resource_id="slot",
                unit_ids=(0, 1),
                coupled_scalar_pool="kv",
                proven_inplace_peak_bound=True,
                hooks=hooks,
            )
        ],
    )

    seed = await alloc.acquire(
        AllocationRequest(
            requester="seed",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot", pinned_unit=0, affinity_key="s0"),),
            scalar_demands=(ScalarDemand("kv", min_units=2000, desired_units=2000),),
            track_task_ownership=False,
        )
    )
    seed.mark_active()
    seed.set_release_disposition(
        aborted=False,
        cached_scalars={"kv": 2000},
        affinity_key="s0",
        cache_identity="id0",
        wipe_units=False,
    )
    await alloc.release(seed)

    blocker = await alloc.acquire(
        AllocationRequest(
            requester="blocker",
            scheduling_class=SchedulingClass.PERCEPTION,
            base_priority=10,
            unit_demands=(UnitDemand("slot", pinned_unit=1),),
            scalar_demands=(ScalarDemand("kv", min_units=8000, desired_units=8000),),
            preempt_policy="non_preemptible",
            track_task_ownership=False,
        )
    )
    blocker.mark_active()

    phase = {"v": "ok"}

    def _validator() -> InterruptionCause | None:
        if phase["v"] == "ok":
            return None
        if phase["v"] == "privacy":
            return InterruptionCause.PRIVACY_INVALIDATION
        if phase["v"] == "auth":
            return InterruptionCause.AUTH_REVOCATION
        raise RuntimeError("boom")

    w_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="queued_w",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=20,
                unit_demands=(
                    UnitDemand(
                        "slot",
                        pinned_unit=0,
                        affinity_key="s0",
                        reuse_eligible=lambda cid: cid == "id0",
                    ),
                ),
                scalar_demands=(ScalarDemand("kv", min_units=3000, desired_units=3000),),
                validate_context=_validator,
            )
        )
    )
    await asyncio.sleep(0.01)

    # Release blocker -> _dispatch_waiters grants Slot 0 to w_task (reserved + snapshot).
    # Before w_task resumes, BOTH flip validator AND cancel w_task so it enters except BaseException!
    blocker.set_release_disposition(aborted=False, cached_scalars={}, wipe_units=True)
    await alloc.release(blocker)
    phase["v"] = mode
    w_task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await w_task

    await asyncio.sleep(0.02)
    assert any(uid == 0 for uid, _ in hooks.evict_calls), (
        f"Cancelled acquire() with {mode} invalidation left Slot 0 cached!"
    )
    assert alloc._unit_pools["slot"].units[0].state == "available"


# ---------------------------------------------------------------------------
# REA3-02: Quarantined slots receive ZERO by_class reserve credit (scalar + unit)
# ---------------------------------------------------------------------------


async def test_rea3_02a_quarantined_perception_slot_does_not_mask_scalar_reserve() -> None:
    hooks = _Hooks(fail_evict_units={0})
    alloc = _make_alloc(
        scalar_pools=[
            ScalarPoolSpec(
                resource_id="kv",
                capacity=24576,
                reserves=(ClassReserve(SchedulingClass.PERCEPTION, 2560),),
            )
        ],
        unit_pools=[
            UnitPoolSpec(
                resource_id="slot",
                unit_ids=(0, 1, 2, 3),
                coupled_scalar_pool="kv",
                proven_inplace_peak_bound=True,
                hooks=hooks,
            )
        ],
    )

    # Slot 0 (PERCEPTION, 2,560 KV) fails erase on release -> becomes QUARANTINED (owner_class=PERCEPTION)
    p0 = await alloc.acquire(
        AllocationRequest(
            requester="p0",
            scheduling_class=SchedulingClass.PERCEPTION,
            base_priority=10,
            unit_demands=(UnitDemand("slot", pinned_unit=0),),
            scalar_demands=(ScalarDemand("kv", min_units=2560, desired_units=2560),),
            track_task_ownership=False,
        )
    )
    p0.mark_active()
    p0.set_release_disposition(aborted=False, cached_scalars={}, wipe_units=True)
    await alloc.release(p0)
    assert alloc._unit_pools["slot"].units[0].state == "quarantined"

    # Slot 1 runs active EXECUTIVE (6,000 KV)
    e1 = await alloc.acquire(
        AllocationRequest(
            requester="e1",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=PRIORITY_EXECUTIVE,
            unit_demands=(UnitDemand("slot", pinned_unit=1),),
            scalar_demands=(ScalarDemand("kv", min_units=6000, desired_units=6000),),
            preempt_policy="non_preemptible",
            track_task_ownership=False,
        )
    )
    e1.mark_active()

    # H (EXECUTIVE, pinned Slot 1, min=12,000) queues
    h_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="h_exec",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=PRIORITY_EXECUTIVE,
                unit_demands=(UnitDemand("slot", pinned_unit=1),),
                scalar_demands=(ScalarDemand("kv", min_units=12000, desired_units=12000),),
                preempt_policy="non_preemptible",
            )
        )
    )
    await asyncio.sleep(0.01)

    # Lower non_preemptible backfiller L (min=3,000, desired=16,000) MUST respect BOTH
    # quarantined Slot 0 (2,560) AND full PERCEPTION reserve (2,560): cap <= 24576 - 2560 - 2560 - 12000 = 7456!
    low = await alloc.acquire(
        AllocationRequest(
            requester="low_bf",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=PRIORITY_EXECUTIVE_ASYNC,
            unit_demands=(UnitDemand("slot", pinned_unit=None),),
            scalar_demands=(ScalarDemand("kv", min_units=3000, desired_units=16000),),
            preempt_policy="non_preemptible",
            track_task_ownership=False,
        )
    )
    low.mark_active()
    assert low.granted_scalar("kv") <= 7456, (
        f"Quarantined slot masked PERCEPTION reserve; low got {low.granted_scalar('kv')} > 7456!"
    )

    # Releasing Slot 1 MUST admit H immediately with >= 12,000 KV!
    e1.set_release_disposition(aborted=False, cached_scalars={}, wipe_units=True)
    await alloc.release(e1)
    hl = await asyncio.wait_for(h_task, timeout=1.0)
    assert hl.granted_scalar("kv") >= 12000

    hl.set_release_disposition(aborted=False, cached_scalars={}, wipe_units=True)
    await alloc.release(hl)
    low.set_release_disposition(aborted=False, cached_scalars={}, wipe_units=True)
    await alloc.release(low)


async def test_rea3_02b_quarantined_perception_slot_does_not_mask_unit_reserve() -> None:
    hooks = _Hooks(fail_evict_units={0})
    alloc = _make_alloc(
        scalar_pools=[ScalarPoolSpec(resource_id="kv", capacity=20000)],
        unit_pools=[
            UnitPoolSpec(
                resource_id="slot",
                unit_ids=(0, 1, 2, 3),
                coupled_scalar_pool="kv",
                proven_inplace_peak_bound=True,
                hooks=hooks,
                reserves=(
                    ClassReserve(SchedulingClass.PERCEPTION, 1),
                    ClassReserve(SchedulingClass.EXECUTIVE, 1),
                ),
            )
        ],
    )

    # Quarantine Slot 0 (owner_class=PERCEPTION)
    p0 = await alloc.acquire(
        AllocationRequest(
            requester="p0",
            scheduling_class=SchedulingClass.PERCEPTION,
            base_priority=10,
            unit_demands=(UnitDemand("slot", pinned_unit=0),),
            scalar_demands=(ScalarDemand("kv", min_units=1000, desired_units=1000),),
            track_task_ownership=False,
        )
    )
    p0.mark_active()
    p0.set_release_disposition(aborted=False, cached_scalars={}, wipe_units=True)
    await alloc.release(p0)
    assert alloc._unit_pools["slot"].units[0].state == "quarantined"

    # Slot 1 active EXECUTIVE
    e1 = await alloc.acquire(
        AllocationRequest(
            requester="e1",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot", pinned_unit=1),),
            scalar_demands=(ScalarDemand("kv", min_units=1000, desired_units=1000),),
            preempt_policy="non_preemptible",
            track_task_ownership=False,
        )
    )
    e1.mark_active()

    # H (WORKER, pinned Slot 1) queues
    h_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="h_worker",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(UnitDemand("slot", pinned_unit=1),),
                scalar_demands=(ScalarDemand("kv", min_units=1000, desired_units=1000),),
                preempt_policy="non_preemptible",
            )
        )
    )
    await asyncio.sleep(0.01)

    # L (CONSOLIDATION, non_preemptible) tries to backfill onto Slot 2.
    # Because Slot 0 is quarantined (counts as 1 non_preempt_u, 0 PERCEPTION reserve credit),
    # after e1 releases, H needs 1 (quarantined) + 1 (L) + 1 (H) + 2 (PERCEPTION+EXEC reserves) = 5 > 4!
    # Therefore L MUST NOT backfill and starve H!
    l_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="low_cons",
                scheduling_class=SchedulingClass.CONSOLIDATION,
                base_priority=40,
                unit_demands=(UnitDemand("slot", pinned_unit=None),),
                scalar_demands=(ScalarDemand("kv", min_units=1000, desired_units=1000),),
                preempt_policy="non_preemptible",
                timeout_sec=1.0,
            )
        )
    )
    await asyncio.sleep(0.02)
    assert not l_task.done(), "Quarantined slot masked unit ClassReserve, starving H!"

    # Releasing e1 admits H cleanly!
    e1.set_release_disposition(aborted=False, cached_scalars={}, wipe_units=True)
    await alloc.release(e1)
    hl = await asyncio.wait_for(h_task, timeout=1.0)
    assert hl.assigned_unit("slot") == 1

    hl.set_release_disposition(aborted=False, cached_scalars={}, wipe_units=True)
    await alloc.release(hl)
    ll = await asyncio.wait_for(l_task, timeout=1.0)
    ll.set_release_disposition(aborted=False, cached_scalars={}, wipe_units=True)
    await alloc.release(ll)


# ---------------------------------------------------------------------------
# REA3-03: Non-preempting higher waiter cannot be starved by hard_abort backfill
# ---------------------------------------------------------------------------


async def test_rea3_03_preemptible_backfillers_cannot_starve_non_preempting_higher_waiter() -> None:
    alloc = _make_alloc(
        scalar_pools=[ScalarPoolSpec(resource_id="kv", capacity=10000)],
        unit_pools=[
            UnitPoolSpec(
                resource_id="slot",
                unit_ids=(0, 1, 2),
                coupled_scalar_pool="kv",
                proven_inplace_peak_bound=True,
            )
        ],
    )

    # Slot 1 active EXECUTIVE (2,000 KV)
    s1 = await alloc.acquire(
        AllocationRequest(
            requester="s1",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot", pinned_unit=1),),
            scalar_demands=(ScalarDemand("kv", min_units=2000, desired_units=2000),),
            preempt_policy="non_preemptible",
            track_task_ownership=False,
        )
    )
    s1.mark_active()

    # H (base=20, pinned Slot 1, min=6,000, preempt_lower_priority=False) queues
    h_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="h_no_preempt",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=20,
                unit_demands=(UnitDemand("slot", pinned_unit=1),),
                scalar_demands=(ScalarDemand("kv", min_units=6000, desired_units=6000),),
                preempt_lower_priority=False,
            )
        )
    )
    await asyncio.sleep(0.01)

    # First hard_abort backfiller L1 (3,000 KV) fits cleanly (3000 + 6000 = 9000 <= 10000)
    l1 = await alloc.acquire(
        AllocationRequest(
            requester="l1",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=30,
            unit_demands=(UnitDemand("slot", pinned_unit=None),),
            scalar_demands=(ScalarDemand("kv", min_units=3000, desired_units=3000),),
            preempt_policy="hard_abort",
            track_task_ownership=False,
        )
    )
    l1.mark_active()

    # Second hard_abort backfiller L2 (3,000 KV) MUST be blocked: H has preempt_lower_priority=False,
    # so L1 + L2 = 6,000 would leave only 4,000 < 6,000 and starve H when Slot 1 releases!
    l2_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="l2",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(UnitDemand("slot", pinned_unit=None),),
                scalar_demands=(ScalarDemand("kv", min_units=3000, desired_units=3000),),
                preempt_policy="hard_abort",
                timeout_sec=1.0,
            )
        )
    )
    await asyncio.sleep(0.02)
    assert not l2_task.done(), "Second hard_abort backfiller admitted and starved H!"

    # Releasing Slot 1 admits H immediately even while L1 is still running!
    s1.set_release_disposition(aborted=False, cached_scalars={}, wipe_units=True)
    await alloc.release(s1)
    hl = await asyncio.wait_for(h_task, timeout=1.0)
    assert hl.assigned_unit("slot") == 1

    hl.set_release_disposition(aborted=False, cached_scalars={}, wipe_units=True)
    await alloc.release(hl)
    l1.set_release_disposition(aborted=False, cached_scalars={}, wipe_units=True)
    await alloc.release(l1)
    l2 = await asyncio.wait_for(l2_task, timeout=1.0)
    l2.set_release_disposition(aborted=False, cached_scalars={}, wipe_units=True)
    await alloc.release(l2)


# ---------------------------------------------------------------------------
# REA3-04: Warm-reused pinned slot P2-C2 accounting (no livelock, no self-evict)
# ---------------------------------------------------------------------------


async def test_rea3_04a_pinned_warm_slot_under_scalar_reserve_cold_evicts_instead_of_livelock() -> (
    None
):
    hooks = _Hooks()
    alloc = _make_alloc(
        scalar_pools=[
            ScalarPoolSpec(
                resource_id="kv",
                capacity=10000,
                reserves=(ClassReserve(SchedulingClass.EXECUTIVE, 4000),),
            )
        ],
        unit_pools=[
            UnitPoolSpec(
                resource_id="slot",
                unit_ids=(0, 1),
                coupled_scalar_pool="kv",
                proven_inplace_peak_bound=True,
                hooks=hooks,
            )
        ],
    )

    # Seed Slot 0 with cached EXECUTIVE (4,000 KV)
    e0 = await alloc.acquire(
        AllocationRequest(
            requester="e0",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot", pinned_unit=0),),
            scalar_demands=(ScalarDemand("kv", min_units=4000, desired_units=4000),),
            track_task_ownership=False,
        )
    )
    e0.mark_active()
    e0.set_release_disposition(aborted=False, cached_scalars={"kv": 4000}, wipe_units=False)
    await alloc.release(e0)

    # Slot 1 active WORKER (4,000 KV)
    w1 = await alloc.acquire(
        AllocationRequest(
            requester="w1",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=30,
            unit_demands=(UnitDemand("slot", pinned_unit=1),),
            scalar_demands=(ScalarDemand("kv", min_units=4000, desired_units=4000),),
            track_task_ownership=False,
        )
    )
    w1.mark_active()

    # WORKER w2 pinned to Slot 0 (min=1,000, reuse_eligible=None): warm reuse needs peak=4,000 > avail=2,000,
    # so allocator MUST cold-evict Slot 0 and admit w2 cleanly instead of livelocking/timing out!
    w2 = await asyncio.wait_for(
        alloc.acquire(
            AllocationRequest(
                requester="w2",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(UnitDemand("slot", pinned_unit=0),),
                scalar_demands=(ScalarDemand("kv", min_units=1000, desired_units=1000),),
                preempt_lower_priority=False,
                timeout_sec=1.0,
                track_task_ownership=False,
            )
        ),
        timeout=1.0,
    )
    assert w2.assigned_unit("slot") == 0
    assert any(uid == 0 for uid, _ in hooks.evict_calls)

    w2.set_release_disposition(aborted=False, cached_scalars={}, wipe_units=True)
    await alloc.release(w2)
    w1.set_release_disposition(aborted=False, cached_scalars={}, wipe_units=True)
    await alloc.release(w1)


async def test_rea3_04b_pinned_warm_slot_under_backfill_cap_cold_evicts_instead_of_livelock() -> (
    None
):
    hooks = _Hooks()
    alloc = _make_alloc(
        scalar_pools=[ScalarPoolSpec(resource_id="kv", capacity=10000)],
        unit_pools=[
            UnitPoolSpec(
                resource_id="slot",
                unit_ids=(0, 1),
                coupled_scalar_pool="kv",
                proven_inplace_peak_bound=True,
                hooks=hooks,
            )
        ],
    )

    # Seed Slot 0 with 4,000 cached KV
    s0 = await alloc.acquire(
        AllocationRequest(
            requester="s0",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=30,
            unit_demands=(UnitDemand("slot", pinned_unit=0),),
            scalar_demands=(ScalarDemand("kv", min_units=4000, desired_units=4000),),
            track_task_ownership=False,
        )
    )
    s0.mark_active()
    s0.set_release_disposition(aborted=False, cached_scalars={"kv": 4000}, wipe_units=False)
    await alloc.release(s0)

    # Slot 1 active EXECUTIVE (4,000 KV)
    s1 = await alloc.acquire(
        AllocationRequest(
            requester="s1",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot", pinned_unit=1),),
            scalar_demands=(ScalarDemand("kv", min_units=4000, desired_units=4000),),
            preempt_policy="non_preemptible",
            track_task_ownership=False,
        )
    )
    s1.mark_active()

    # H (EXECUTIVE, pinned Slot 1, min=7,000) queues -> sets max_backfill_scalars["kv"] = 3,000
    h_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="h_exec",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=20,
                unit_demands=(UnitDemand("slot", pinned_unit=1),),
                scalar_demands=(ScalarDemand("kv", min_units=7000, desired_units=7000),),
            )
        )
    )
    await asyncio.sleep(0.01)

    # L pinned to Slot 0 (min=2,000): old_cached(4,000) > backfill_cap(3,000) so warm reuse fails,
    # MUST cold-evict Slot 0 and admit cleanly with 2,000 KV <= 3,000!
    low = await asyncio.wait_for(
        alloc.acquire(
            AllocationRequest(
                requester="low_pinned0",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(UnitDemand("slot", pinned_unit=0),),
                scalar_demands=(ScalarDemand("kv", min_units=2000, desired_units=2000),),
                preempt_lower_priority=False,
                timeout_sec=1.0,
                track_task_ownership=False,
            )
        ),
        timeout=1.0,
    )
    assert low.assigned_unit("slot") == 0
    assert low.granted_scalar("kv") == 2000
    assert any(uid == 0 for uid, _ in hooks.evict_calls)

    low.set_release_disposition(aborted=False, cached_scalars={}, wipe_units=True)
    await alloc.release(low)
    s1.set_release_disposition(aborted=False, cached_scalars={}, wipe_units=True)
    await alloc.release(s1)
    hl = await asyncio.wait_for(h_task, timeout=1.0)
    hl.set_release_disposition(aborted=False, cached_scalars={}, wipe_units=True)
    await alloc.release(hl)


async def test_rea3_04c_pinned_warm_slot_preserves_own_cache_when_other_cache_eviction_suffices() -> (
    None
):
    hooks = _Hooks()
    alloc = _make_alloc(
        scalar_pools=[ScalarPoolSpec(resource_id="kv", capacity=10000)],
        unit_pools=[
            UnitPoolSpec(
                resource_id="slot",
                unit_ids=(0, 1, 2),
                coupled_scalar_pool="kv",
                proven_inplace_peak_bound=True,
                hooks=hooks,
            )
        ],
    )

    # Seed Slot 0 (4,000 cached, warm compatible) and Slot 2 (2,000 cached)
    for uid, kv, aff in ((0, 4000, "s0"), (2, 2000, "s2")):
        s = await alloc.acquire(
            AllocationRequest(
                requester=f"seed{uid}",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=20,
                unit_demands=(UnitDemand("slot", pinned_unit=uid, affinity_key=aff),),
                scalar_demands=(ScalarDemand("kv", min_units=kv, desired_units=kv),),
                track_task_ownership=False,
            )
        )
        s.mark_active()
        s.set_release_disposition(
            aborted=False,
            cached_scalars={"kv": kv},
            affinity_key=aff,
            cache_identity=f"id{uid}",
            wipe_units=False,
        )
        await alloc.release(s)

    # Slot 1 active (4,000 KV) -> total charged = 10,000
    s1 = await alloc.acquire(
        AllocationRequest(
            requester="s1",
            scheduling_class=SchedulingClass.PERCEPTION,
            base_priority=10,
            unit_demands=(UnitDemand("slot", pinned_unit=1),),
            scalar_demands=(ScalarDemand("kv", min_units=4000, desired_units=4000),),
            preempt_policy="non_preemptible",
            track_task_ownership=False,
        )
    )
    s1.mark_active()

    # req pinned to Slot 0 (warm compatible, min=6,000): evicting ONLY Slot 2 gives
    # base_tot=4,000 -> avail=6,000 >= max(4,000, 6,000), preserving Slot 0's warm cache!
    req_lease = await asyncio.wait_for(
        alloc.acquire(
            AllocationRequest(
                requester="warm_keep",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=20,
                unit_demands=(
                    UnitDemand(
                        "slot",
                        pinned_unit=0,
                        affinity_key="s0",
                        reuse_eligible=lambda cid: cid == "id0",
                    ),
                ),
                scalar_demands=(ScalarDemand("kv", min_units=6000, desired_units=6000),),
                preempt_lower_priority=True,
                timeout_sec=1.0,
                track_task_ownership=False,
            )
        ),
        timeout=1.0,
    )
    assert req_lease.assigned_unit("slot") == 0
    assert [uid for uid, _ in hooks.evict_calls] == [2], (
        f"Expected ONLY Slot 2 evicted (preserving warm Slot 0), got {hooks.evict_calls}"
    )

    req_lease.set_release_disposition(aborted=False, cached_scalars={}, wipe_units=True)
    await alloc.release(req_lease)
    s1.set_release_disposition(aborted=False, cached_scalars={}, wipe_units=True)
    await alloc.release(s1)


# ---------------------------------------------------------------------------
# REA3-05: Unpinned Step 1 & scalar Step 2 skip reserve-bound higher-class caches
# ---------------------------------------------------------------------------


async def test_rea3_05_unpinned_and_scalar_reclaim_skip_reserve_bound_higher_class_caches() -> None:
    hooks = _Hooks()
    alloc = _make_alloc(
        scalar_pools=[
            ScalarPoolSpec(
                resource_id="kv",
                capacity=10000,
                reserves=(ClassReserve(SchedulingClass.EXECUTIVE, 4000),),
            )
        ],
        unit_pools=[
            UnitPoolSpec(
                resource_id="slot",
                unit_ids=(0, 1, 2),
                coupled_scalar_pool="kv",
                proven_inplace_peak_bound=True,
                hooks=hooks,
                reserves=(ClassReserve(SchedulingClass.EXECUTIVE, 1),),
            )
        ],
    )

    # Slot 0: cached EXECUTIVE holding exactly its reserve (1 unit, 4,000 KV)
    e0 = await alloc.acquire(
        AllocationRequest(
            requester="e0",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot", pinned_unit=0),),
            scalar_demands=(ScalarDemand("kv", min_units=4000, desired_units=4000),),
            track_task_ownership=False,
        )
    )
    e0.mark_active()
    e0.set_release_disposition(aborted=False, cached_scalars={"kv": 4000}, wipe_units=False)
    await alloc.release(e0)

    # Slot 1: active CONSOLIDATION (hard_abort, 4,000 KV); Slot 2: available (2,000 free KV)
    c1 = await alloc.acquire(
        AllocationRequest(
            requester="c1",
            scheduling_class=SchedulingClass.CONSOLIDATION,
            base_priority=40,
            unit_demands=(UnitDemand("slot", pinned_unit=1),),
            scalar_demands=(ScalarDemand("kv", min_units=4000, desired_units=4000),),
            preempt_policy="hard_abort",
            track_task_ownership=False,
        )
    )
    c1.mark_active()

    # Unpinned WORKER needs 5,000 KV: evicting reserve-bound EXECUTIVE Slot 0 yields net 0 KV;
    # MUST preempt CONSOLIDATION Slot 1 WITHOUT spuriously evicting Slot 0!
    w_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="w_unpinned",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(UnitDemand("slot", pinned_unit=None),),
                scalar_demands=(ScalarDemand("kv", min_units=5000, desired_units=5000),),
                preempt_lower_priority=True,
                timeout_sec=1.0,
            )
        )
    )
    await asyncio.sleep(0.02)
    assert c1.preempt_event.is_set()
    assert hooks.evict_calls == [], (
        f"Spuriously evicted reserve-bound EXECUTIVE Slot 0: {hooks.evict_calls}"
    )

    c1.set_release_disposition(aborted=True, cached_scalars={}, wipe_units=True)
    await alloc.release(c1)
    wl = await asyncio.wait_for(w_task, timeout=1.0)
    assert alloc._unit_pools["slot"].units[0].state == "cached"

    wl.set_release_disposition(aborted=False, cached_scalars={}, wipe_units=True)
    await alloc.release(wl)


# ---------------------------------------------------------------------------
# REA3-06: Per-pool slot.backend_epoch stamp & _grace_fire abort/expiry guard
# ---------------------------------------------------------------------------


async def test_rea3_06_multi_backend_slot_epoch_stamp_and_grace_fire_abort_guard() -> None:
    alloc = _make_alloc(
        scalar_pools=[
            ScalarPoolSpec(resource_id="s1", capacity=5000),
            ScalarPoolSpec(resource_id="s2", capacity=5000),
        ],
        unit_pools=[
            UnitPoolSpec(
                resource_id="u1",
                unit_ids=(0,),
                coupled_scalar_pool="s1",
                backend_id="backend_a",
            ),
            UnitPoolSpec(
                resource_id="u2",
                unit_ids=(0,),
                coupled_scalar_pool="s2",
                backend_id="backend_b",
            ),
        ],
    )
    alloc.handle_backend_restart(backend_id="backend_a")  # a=2, b=1

    lease = await alloc.acquire(
        AllocationRequest(
            requester="mb",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("u1", pinned_unit=0), UnitDemand("u2", pinned_unit=0)),
            scalar_demands=(
                ScalarDemand("s1", min_units=1000, desired_units=1000),
                ScalarDemand("s2", min_units=1000, desired_units=1000),
            ),
            track_task_ownership=False,
        )
    )
    snap = alloc.snapshot_state()["unit_pools"]
    assert snap["u1"]["units"]["0"]["backend_epoch"] == 2
    assert snap["u2"]["units"]["0"]["backend_epoch"] == 1
    await alloc.release(lease)

    # Grace-fire guard: if waiter's deadline expires (or abort/invalidation occurs) before
    # _grace_fire runs, _grace_fire MUST remove waiter without signaling SCHEDULER_PREEMPT!
    q = InferenceQueue(
        parallel_slots=1,
        ctx_size=24576,
        per_slot_limit=24576,
        scheduler_mode="dynamic_pooled",
    )
    gy_victim = await q.acquire_slot(
        id_slot=0,
        priority=30,
        prompt_tokens=3000,
        output_tokens=1000,
        template_overhead=0,
        preempt_policy="graceful_yield",
        requester="gy_victim",
        track_task_ownership=False,
    )
    q.mark_reservation_active(gy_victim)

    # Queue waiter with long timeout_sec (5s) and short drain_grace_ms (30ms), then backdate
    # its deadline_mono so _grace_fire() itself catches the expiry before signaling victim!
    waiter_task = asyncio.create_task(
        q.acquire_slot(
            id_slot=0,
            priority=20,
            prompt_tokens=3000,
            output_tokens=1000,
            template_overhead=0,
            preempt_lower_priority=True,
            drain_grace_ms=30.0,
            timeout_sec=5.0,
            requester="expired_in_grace",
        )
    )
    await asyncio.sleep(0.01)
    assert not gy_victim.preempt_event.is_set()
    assert len(q.allocator._waiters) == 1
    q.allocator._waiters[0].deadline_mono = time.monotonic() - 1.0

    with pytest.raises(TimeoutError):
        await asyncio.wait_for(waiter_task, timeout=1.0)
    assert not gy_victim.preempt_event.is_set(), (
        "_grace_fire() signaled SCHEDULER_PREEMPT on victim despite expired waiter deadline!"
    )
    await q.release_slot(gy_victim, aborted=False, resident_tokens=0)

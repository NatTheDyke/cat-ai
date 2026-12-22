"""
Regression tests for Fresh-Eyes Re-Audit 9 findings (`REA9-01`..`REA9-03`).

Verifies:
- `REA9-01`: `_req_has_unsatisfied_reserve_for_unit_pool()` excludes evictable idle caches when
  `caller_can_evict_cached=True` and caller-preemptible leases when `caller_preempt_policies` is
  set (with `_post_check()` verifying actual post-simulation reserve satisfaction), eliminating
  higher-class reserve starvation, spurious `hard_abort` on active lower-priority leases, and
  blocked intra-class preemption behind aged pinned lower-class waiters (while preferring
  unpinned slots over soft-pinned slots whenever both exist).
- `REA9-02`: `_evaluate_immediate_plan()` evaluates warm-exclusion unit demands first and clears
  `constraints_satisfied` cleanly so multi-unit-pool requests combining a warm-cached pool and an
  `"available"` second pool admit immediately in either demand order.
- `REA9-03`: `_req_has_unsatisfied_reserve_for_unit_pool()` counts live non-releasing uncoupled
  scalar charges toward `req_used_s` so an already-satisfied scalar reserve does not override an
  aged waiter's pinned unit.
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
    slot_reserves: tuple[ClassReserve, ...] | None = None,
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
    res_u = (
        slot_reserves
        if slot_reserves is not None
        else (
            ClassReserve(SchedulingClass.PERCEPTION, 1),
            ClassReserve(SchedulingClass.EXECUTIVE, 1),
        )
    )
    alloc.register_unit_pool(
        UnitPoolSpec(
            resource_id="slot",
            unit_ids=tuple(range(n_slots)),
            coupled_scalar_pool="kv",
            proven_inplace_peak_bound=proven_inplace_peak_bound,
            hooks=hooks,
            reserves=res_u,
        )
    )
    return alloc


# ---------------------------------------------------------------------------
# REA9-01a: Aged pinned waiter cannot starve higher-class caller over own cached reserve
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("n_slots", "proven", "seed_kv", "reuse_ok", "exec_prio"),
    [
        (3, True, 6000, True, 20),
        (3, True, 5632, False, 22),
        (3, False, 6000, True, 20),
        (4, True, 7000, True, 20),
    ],
)
async def test_rea9_01a_aged_pinned_waiter_cannot_starve_higher_class_over_own_cached_reserve(
    n_slots: int,
    proven: bool,
    seed_kv: int,
    reuse_ok: bool,
    exec_prio: int,
) -> None:
    """Unpinned EXECUTIVE cleanly cold-evicts its own cached reserve Slot 1 behind an aged pinned
    WORKER waiter across 3/4-slot, proven/unproven, and reuse/miss configurations."""
    hooks = _TrackingHooks()
    alloc = _make_prod_alloc(
        n_slots=n_slots,
        proven_inplace_peak_bound=proven,
        hooks=hooks,
    )

    # Seed Slot 1 as idle cached EXECUTIVE (`seed_kv`)
    seed = await alloc.acquire(
        AllocationRequest(
            requester="exec_prior_turn",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot", pinned_unit=1),),
            scalar_demands=(ScalarDemand("kv", min_units=seed_kv, desired_units=seed_kv),),
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    seed.mark_active()
    seed.set_release_disposition(aborted=False, cached_scalars={"kv": seed_kv}, wipe_units=False)
    await alloc.release(seed)
    hooks.evict_calls.clear()

    # Slot 0 active PERCEPTION (2,000 KV); Slot 2 active non_preemptible WORKER (12,000 KV)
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

    w_np = await alloc.acquire(
        AllocationRequest(
            requester="worker_np_2",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=30,
            unit_demands=(UnitDemand("slot", pinned_unit=2),),
            scalar_demands=(ScalarDemand("kv", min_units=12000, desired_units=12000),),
            preempt_policy="non_preemptible",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    w_np.mark_active()

    # Queued WORKER pinned on Slot 1 ages to floor eff=20
    w_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="worker_aged_pin_1",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(UnitDemand("slot", pinned_unit=1),),
                scalar_demands=(ScalarDemand("kv", min_units=8000, desired_units=8000),),
                preempt_lower_priority=True,
                timeout_sec=1.0,
            )
        )
    )
    await asyncio.sleep(0.01)
    assert len(alloc._waiters) == 1
    alloc._waiters[0].enqueued_at_mono -= 100.0

    # Incoming unpinned EXECUTIVE (5,000 <= 5,632 reserve) MUST cold-evict Slot 1 and admit!
    exec_lease = await alloc.acquire(
        AllocationRequest(
            requester="exec_incoming",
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
    assert 1 in hooks.evict_calls

    exec_lease.set_release_disposition(aborted=False, cached_scalars={}, wipe_units=True)
    await alloc.release(exec_lease)
    await alloc.release(w_np)
    wl = await asyncio.wait_for(w_task, timeout=1.0)
    await alloc.release(wl)
    await alloc.release(perc)


# ---------------------------------------------------------------------------
# REA9-01b: No spurious hard_abort on active WORKER when own cached Slot 1 suffices
# ---------------------------------------------------------------------------


async def test_rea9_01b_aged_pinned_waiter_causes_zero_spurious_hard_abort_over_own_cache() -> None:
    """Foreground EXECUTIVE must evict its own idle cached Slot 1 rather than spuriously
    hard_aborting active Slot 2 when an aged WORKER pins Slot 1."""
    hooks = _TrackingHooks()
    alloc = _make_prod_alloc(n_slots=3, proven_inplace_peak_bound=True, hooks=hooks)

    seed = await alloc.acquire(
        AllocationRequest(
            requester="exec_seed",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot", pinned_unit=1),),
            scalar_demands=(ScalarDemand("kv", min_units=6000, desired_units=6000),),
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    seed.mark_active()
    seed.set_release_disposition(aborted=False, cached_scalars={"kv": 6000}, wipe_units=False)
    await alloc.release(seed)
    hooks.evict_calls.clear()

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

    # Slot 2 is active hard_abort WORKER (base=25, 12,000 KV) — MUST NOT be spuriously aborted!
    w2 = await alloc.acquire(
        AllocationRequest(
            requester="worker_active_hard",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=25,
            unit_demands=(UnitDemand("slot", pinned_unit=2),),
            scalar_demands=(ScalarDemand("kv", min_units=12000, desired_units=12000),),
            preempt_policy="hard_abort",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    w2.mark_active()

    w_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="worker_aged_pin_1",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(UnitDemand("slot", pinned_unit=1),),
                scalar_demands=(ScalarDemand("kv", min_units=8000, desired_units=8000),),
                preempt_lower_priority=True,
                timeout_sec=1.0,
            )
        )
    )
    await asyncio.sleep(0.01)
    assert len(alloc._waiters) == 1
    alloc._waiters[0].enqueued_at_mono -= 100.0

    exec_lease = await alloc.acquire(
        AllocationRequest(
            requester="exec_fg_no_spurious_abort",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot", pinned_unit=None, reuse_eligible=lambda _: False),),
            scalar_demands=(ScalarDemand("kv", min_units=5000, desired_units=5000),),
            preempt_lower_priority=True,
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    assert exec_lease.assigned_unit("slot") == 1
    assert exec_lease.granted_scalar("kv") == 5000
    assert hooks.evict_calls == [1]
    assert not w2.preempt_event.is_set(), (
        "Spuriously hard_aborted active Slot 2 instead of evicting own idle cached Slot 1!"
    )

    exec_lease.set_release_disposition(aborted=False, cached_scalars={}, wipe_units=True)
    await alloc.release(exec_lease)
    await alloc.release(w2)
    wl = await asyncio.wait_for(w_task, timeout=1.0)
    await alloc.release(wl)
    await alloc.release(perc)


# ---------------------------------------------------------------------------
# REA9-01c: Higher-priority same-class preemption behind aged pinned waiter
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fg_pinned", [None, 1])
async def test_rea9_01c_higher_priority_same_class_preempts_reserve_holder_behind_aged_pin(
    fg_pinned: int | None,
) -> None:
    """EXECUTIVE_FG (base=20) must be able to preempt EXECUTIVE_ASYNC (base=22, hard_abort) on
    Slot 1 to claim EXECUTIVE's reserve even while aged WORKER (base=30, eff=20) pins Slot 1."""
    alloc = _make_prod_alloc(n_slots=3)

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

    w_np = await alloc.acquire(
        AllocationRequest(
            requester="worker_np_2",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=30,
            unit_demands=(UnitDemand("slot", pinned_unit=2),),
            scalar_demands=(ScalarDemand("kv", min_units=12000, desired_units=12000),),
            preempt_policy="non_preemptible",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    w_np.mark_active()

    ex_async = await alloc.acquire(
        AllocationRequest(
            requester="exec_async_22",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=22,
            unit_demands=(UnitDemand("slot", pinned_unit=1),),
            scalar_demands=(ScalarDemand("kv", min_units=5632, desired_units=5632),),
            preempt_policy="hard_abort",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    ex_async.mark_active()

    w_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="worker_aged_pin_1",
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
    assert not ex_async.preempt_event.is_set()

    fg_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="exec_fg_20",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=20,
                unit_demands=(UnitDemand("slot", pinned_unit=fg_pinned),),
                scalar_demands=(ScalarDemand("kv", min_units=5000, desired_units=5000),),
                preempt_lower_priority=True,
                timeout_sec=1.0,
            )
        )
    )
    await asyncio.sleep(0.02)
    assert ex_async.preempt_event.is_set(), (
        "Aged WORKER pinned on Slot 1 blocked EXECUTIVE_FG from preempting EXECUTIVE_ASYNC!"
    )

    ex_async.set_release_disposition(aborted=True, cached_scalars={}, wipe_units=True)
    await alloc.release(ex_async)
    fg_lease = await asyncio.wait_for(fg_task, timeout=1.0)
    assert fg_lease.assigned_unit("slot") == 1
    assert fg_lease.granted_scalar("kv") == 5000

    await alloc.release(fg_lease)
    await alloc.release(w_np)
    wl = await asyncio.wait_for(w_task, timeout=1.0)
    await alloc.release(wl)
    await alloc.release(perc)


# ---------------------------------------------------------------------------
# REA9-01d: Soft-pin tie-breaker evicts unpinned own cache before aged waiter's pin
# ---------------------------------------------------------------------------


async def test_rea9_01d_soft_pin_preference_evicts_unpinned_own_cache_first() -> None:
    """When both an unpinned cached EXECUTIVE slot and an aged-WORKER-pinned cached WORKER slot
    exist, unpinned EXECUTIVE evicts its own unpinned Slot 0 and leaves Slot 1 untouched."""
    hooks = _TrackingHooks()
    alloc = _make_prod_alloc(n_slots=4, proven_inplace_peak_bound=True, hooks=hooks)

    s0 = await alloc.acquire(
        AllocationRequest(
            requester="exec_cache_0",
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
            requester="worker_cache_1",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=30,
            unit_demands=(UnitDemand("slot", pinned_unit=1),),
            scalar_demands=(ScalarDemand("kv", min_units=4000, desired_units=4000),),
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    s1.mark_active()
    s1.set_release_disposition(aborted=False, cached_scalars={"kv": 4000}, wipe_units=False)
    await alloc.release(s1)
    hooks.evict_calls.clear()

    w_np = await alloc.acquire(
        AllocationRequest(
            requester="worker_np_2",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=30,
            unit_demands=(UnitDemand("slot", pinned_unit=2),),
            scalar_demands=(ScalarDemand("kv", min_units=12000, desired_units=12000),),
            preempt_policy="non_preemptible",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    w_np.mark_active()

    perc = await alloc.acquire(
        AllocationRequest(
            requester="perc_3",
            scheduling_class=SchedulingClass.PERCEPTION,
            base_priority=10,
            unit_demands=(UnitDemand("slot", pinned_unit=3),),
            scalar_demands=(ScalarDemand("kv", min_units=2000, desired_units=2000),),
            preempt_policy="non_preemptible",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    perc.mark_active()

    w_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="worker_aged_pin_1",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(UnitDemand("slot", pinned_unit=1),),
                scalar_demands=(ScalarDemand("kv", min_units=8000, desired_units=8000),),
                preempt_lower_priority=True,
                timeout_sec=1.0,
            )
        )
    )
    await asyncio.sleep(0.01)
    alloc._waiters[0].enqueued_at_mono -= 100.0

    exec_lease = await alloc.acquire(
        AllocationRequest(
            requester="exec_unpinned_evict_0",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(UnitDemand("slot", pinned_unit=None, reuse_eligible=lambda _: False),),
            scalar_demands=(ScalarDemand("kv", min_units=5000, desired_units=5000),),
            preempt_lower_priority=True,
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    assert exec_lease.assigned_unit("slot") == 0
    assert hooks.evict_calls == [0]
    assert alloc._unit_pools["slot"].units[1].state == "cached"

    exec_lease.set_release_disposition(aborted=False, cached_scalars={}, wipe_units=True)
    await alloc.release(exec_lease)
    await alloc.release(w_np)
    wl = await asyncio.wait_for(w_task, timeout=1.0)
    await alloc.release(wl)
    await alloc.release(perc)


# ---------------------------------------------------------------------------
# REA9-02: Multi-unit-pool request combining warm-cached pool + available pool
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("slot_first", [True, False])
async def test_rea9_02_multi_unit_pool_warm_plus_available_admits_in_both_orders(
    slot_first: bool,
) -> None:
    """Multi-unit-pool request combining pinned warm-cached `slot:0` and `"available"` `aux`
    admits immediately in both demand orders with zero evictions and zero starvation of `H`."""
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
    alloc.register_unit_pool(UnitPoolSpec(resource_id="aux", unit_ids=(0, 1)))

    # Seed slot:0 cached (1,000 KV)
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

    # H (EXECUTIVE, pinned slot:1, min=5,000, preempt_lower_priority=False) queues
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

    u_slot = UnitDemand("slot", pinned_unit=0, reuse_eligible=lambda _: True)
    u_aux = UnitDemand("aux", pinned_unit=None)
    unit_demands = (u_slot, u_aux) if slot_first else (u_aux, u_slot)

    l_lease = await alloc.acquire(
        AllocationRequest(
            requester="l_multi_pool_warm",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=30,
            unit_demands=unit_demands,
            scalar_demands=(ScalarDemand("kv", min_units=1000, desired_units=1000),),
            preempt_lower_priority=False,
            timeout_sec=0.2,
            track_task_ownership=False,
        )
    )
    assert l_lease.assigned_unit("slot") == 0
    assert l_lease.assigned_unit("aux") in (0, 1)
    assert l_lease.granted_scalar("kv") == 1000
    assert hooks.evict_calls == []

    # Release s1 -> H still admits immediately with 5,000 KV on slot:1!
    s1.set_release_disposition(aborted=False, cached_scalars={}, wipe_units=True)
    await alloc.release(s1)
    hl = await asyncio.wait_for(h_task, timeout=1.0)
    assert hl.assigned_unit("slot") == 1
    assert hl.granted_scalar("kv") == 5000

    await alloc.release(hl)
    await alloc.release(l_lease)
    await alloc.release(s2)


# ---------------------------------------------------------------------------
# REA9-03: Uncoupled scalar charge satisfies coupled scalar reserve for pin check
# ---------------------------------------------------------------------------


async def test_rea9_03_uncoupled_scalar_charge_satisfies_reserve_for_pin_protection() -> None:
    """When an active uncoupled EXECUTIVE lease already satisfies EXECUTIVE's KV ClassReserve
    (and slot has no unit reserve), incoming EXECUTIVE (base=22 > eff=20) must respect aged
    WORKER's pin on Slot 1 and NOT preempt the holder on Slot 1."""
    alloc = _make_prod_alloc(n_slots=3, slot_reserves=())

    # Active uncoupled EXECUTIVE lease fully satisfies ClassReserve(EXECUTIVE, 5632)
    u_exec = await alloc.acquire(
        AllocationRequest(
            requester="exec_uncoupled_res",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(),
            scalar_demands=(ScalarDemand("kv", min_units=5632, desired_units=5632),),
            preempt_policy="non_preemptible",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    u_exec.mark_active()

    # Slot 1 holds active hard_abort WORKER (base=25)
    s1_hold = await alloc.acquire(
        AllocationRequest(
            requester="worker_25_hold_1",
            scheduling_class=SchedulingClass.WORKER,
            base_priority=25,
            unit_demands=(UnitDemand("slot", pinned_unit=1),),
            scalar_demands=(ScalarDemand("kv", min_units=2000, desired_units=2000),),
            preempt_policy="hard_abort",
            timeout_sec=0.5,
            track_task_ownership=False,
        )
    )
    s1_hold.mark_active()

    # Aged WORKER (base=30, eff=20, pinned_unit=1) queues behind s1_hold
    w_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="worker_30_aged_pin_1",
                scheduling_class=SchedulingClass.WORKER,
                base_priority=30,
                unit_demands=(UnitDemand("slot", pinned_unit=1),),
                scalar_demands=(ScalarDemand("kv", min_units=2000, desired_units=2000),),
                preempt_lower_priority=True,
                timeout_sec=1.0,
            )
        )
    )
    await asyncio.sleep(0.01)
    assert len(alloc._waiters) == 1
    alloc._waiters[0].enqueued_at_mono -= 100.0

    # Incoming EXECUTIVE (base=22 > eff=20, pinned_unit=1): reserve is ALREADY satisfied by u_exec,
    # so aged WORKER's pin on Slot 1 MUST be respected (no preemption of s1_hold)!
    ex_task = asyncio.create_task(
        alloc.acquire(
            AllocationRequest(
                requester="exec_22_after_aged_pin",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=22,
                unit_demands=(UnitDemand("slot", pinned_unit=1),),
                scalar_demands=(ScalarDemand("kv", min_units=2000, desired_units=2000),),
                preempt_lower_priority=True,
                timeout_sec=1.0,
            )
        )
    )
    await asyncio.sleep(0.02)
    assert not s1_hold.preempt_event.is_set(), (
        "Uncoupled EXECUTIVE charge satisfied KV reserve, yet EXECUTIVE overrode aged WORKER's pin!"
    )

    # Release s1_hold -> aged WORKER (eff=20) acquires Slot 1 before EXECUTIVE (base=22)!
    order: list[str] = []

    async def _track(name: str, task: asyncio.Task[object]) -> None:
        lease = await asyncio.wait_for(task, timeout=1.0)
        order.append(name)
        await alloc.release(lease)  # type: ignore[arg-type]

    t1 = asyncio.create_task(_track("aged_worker", w_task))
    t2 = asyncio.create_task(_track("exec_22", ex_task))
    await alloc.release(s1_hold)
    await asyncio.gather(t1, t2)
    assert order == ["aged_worker", "exec_22"]
    await alloc.release(u_exec)

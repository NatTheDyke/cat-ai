"""
Deterministic brute-force oracle tests for `PriorityResourceAllocator`.

Compares `_plan_reclaim_or_preempt()` and `_evaluate_immediate_plan()` against an independent
exhaustive subset-enumeration ground-truth oracle across four seeded domains:
1. Single-pool & dual-pool reconciliation with `ClassReserve`s, aged `WORKER`/`EXECUTIVE` waiters,
   `prefer_elastic`/`prefer_full`, and `hard_abort`/`graceful_yield` (verifying validity, strict
   subset minimality, strict `H3` minimum victim count `k`, and zero higher-class starvation).
2. Zero-higher-waiter dual-pool + cross-pool leases (`H3` minimum `k` and subset minimality).
3. Cross-pool leases with explicit `pinned_unit` demands (`proven_inplace_peak_bound` True/False).
4. Three-pool immediate warm-reuse permutation symmetry across all 6 demand orderings.

Zero production code hooks; intended as a permanent regression safety net for any future
allocator refactor (see `docs/POSTMORTEM_ALLOCATOR_AUDIT_LOOP.md §6`).
"""

from __future__ import annotations

import asyncio
import itertools
import random
from collections.abc import Sequence

import pytest

from cat_ai.runtime.resource_allocator import (
    AllocationRequest,
    ClassReserve,
    InfeasibleResourceDemandError,
    PriorityResourceAllocator,
    ResourceId,
    ResourceLease,
    ScalarDemand,
    ScalarPoolSpec,
    SchedulingClass,
    UnitDemand,
    UnitId,
    UnitPoolSpec,
)

_SETUP_ACQUIRE_ERRORS = (TimeoutError, InfeasibleResourceDemandError)

pytestmark = pytest.mark.asyncio


def _ground_truth_unpinned_plan_valid(
    alloc: PriorityResourceAllocator,
    req: AllocationRequest,
    *,
    eff_now: float | None,
    target_desired: bool,
    ev_keys: frozenset[tuple[ResourceId, UnitId]],
    victims: Sequence[ResourceLease],
) -> bool:
    """Independent ground-truth validity predicate for unpinned reclaim/preemption plans."""
    v_ids = frozenset(lv.lease_id for lv in victims)
    ppin: dict[ResourceId, set[UnitId]] = {}
    pbf: dict[ResourceId, int] = {}
    if alloc._waiters and eff_now is not None:
        pok, ppin, pbf = alloc._higher_waiter_constraints(
            req,
            alloc._waiters,
            eff_now,
            caller_preempt_policies=frozenset(),
            caller_can_evict_cached=False,
            include_transient_draining=False,
            exclude_leases=v_ids,
            exclude_cached_units=ev_keys,
        )
        if not pok:
            return False
        if any(uid in ppin.get(up, ()) for up, uid in ev_keys):
            return False
        if any(uid in ppin.get(up, ()) for lv in victims for up, uid in lv._assigned_units.items()):
            return False

    u_tot: dict[ResourceId, int] = {}
    u_cls: dict[ResourceId, dict[SchedulingClass, int]] = {}
    for ud in req.unit_demands:
        t, c = alloc._unit_charges(ud.resource_id)
        u_tot[ud.resource_id] = t
        u_cls[ud.resource_id] = dict(c)

    s_tot: dict[ResourceId, int] = {}
    s_cls: dict[ResourceId, dict[SchedulingClass, int]] = {}
    for sd in req.scalar_demands:
        t, c = alloc._scalar_charges(sd.resource_id)
        s_tot[sd.resource_id] = t
        s_cls[sd.resource_id] = dict(c)

    for eu, euid in ev_keys:
        up = alloc._unit_pools[eu]
        sl = up.units[euid]
        if eu in u_tot:
            u_tot[eu] -= 1
            if sl.owner_class is not None:
                u_cls[eu][sl.owner_class] = max(0, u_cls[eu].get(sl.owner_class, 0) - 1)
        csid = up.spec.coupled_scalar_pool
        if csid is not None and csid in s_tot and sl.scalar_charge > 0:
            s_tot[csid] -= sl.scalar_charge
            if sl.owner_class is not None:
                s_cls[csid][sl.owner_class] = max(
                    0, s_cls[csid].get(sl.owner_class, 0) - sl.scalar_charge
                )

    for lv in victims:
        for eu in lv._assigned_units:
            if eu in u_tot:
                u_tot[eu] -= 1
                u_cls[eu][lv.scheduling_class] = max(0, u_cls[eu].get(lv.scheduling_class, 0) - 1)
        for sid, ch in lv._charged_scalars.items():
            if sid in s_tot and ch > 0:
                s_tot[sid] -= ch
                s_cls[sid][lv.scheduling_class] = max(
                    0, s_cls[sid].get(lv.scheduling_class, 0) - ch
                )

    for ud in req.unit_demands:
        up = alloc._unit_pools[ud.resource_id]
        excl = ppin.get(ud.resource_id, ())
        has_u = any(
            s.unit_id not in excl
            and (s.state == "available" or (ud.resource_id, s.unit_id) in ev_keys)
            for s in up.units.values()
        ) or any(
            ud.resource_id in lv._assigned_units and lv._assigned_units[ud.resource_id] not in excl
            for lv in victims
        )
        if not has_u:
            return False
        pc = dict(u_cls[ud.resource_id])
        pc[req.scheduling_class] = pc.get(req.scheduling_class, 0) + 1
        if not alloc._check_post_grant_reserves(
            capacity=len(up.units),
            reserves=up.reserves_by_class,
            total_post=u_tot[ud.resource_id] + 1,
            class_post=pc,
            caller_class=req.scheduling_class,
        ):
            return False

    for sd in req.scalar_demands:
        sp = alloc._scalar_pools[sd.resource_id]
        tgt = sd.desired_units if target_desired else sd.min_units
        if sd.resource_id in pbf and tgt > pbf[sd.resource_id]:
            return False
        pc = dict(s_cls[sd.resource_id])
        pc[req.scheduling_class] = pc.get(req.scheduling_class, 0) + tgt
        if not alloc._check_post_grant_reserves(
            capacity=sp.spec.capacity,
            reserves=sp.reserves_by_class,
            total_post=s_tot[sd.resource_id] + tgt,
            class_post=pc,
            caller_class=req.scheduling_class,
        ):
            return False
    return True


async def _cleanup_tasks_and_leases(
    alloc: PriorityResourceAllocator,
    tasks: Sequence[asyncio.Task[ResourceLease]],
    active: Sequence[ResourceLease],
) -> None:
    for t in tasks:
        t.cancel()
    results = await asyncio.gather(*tasks, return_exceptions=True)
    for res in results:
        if isinstance(res, ResourceLease) and not res._released:
            await alloc.release(res)
    for lease in active:
        if not lease._released:
            await alloc.release(lease)


async def test_oracle_single_and_dual_pool_reconciliation() -> None:
    """150 seeded single/dual-pool trials verifying validity, strict subset minimality,
    strict `H3` minimum active-victim count `k`, and zero higher-class false starvation."""
    rng = random.Random(131313)
    tested = 0
    for trial in range(150):
        multi = rng.choice([False, True])
        alloc = PriorityResourceAllocator(aging_interval_sec=0.05)
        alloc.register_scalar_pool(
            ScalarPoolSpec(
                resource_id="kv",
                capacity=14000,
                reserves=(
                    ClassReserve(SchedulingClass.PERCEPTION, 2000),
                    ClassReserve(SchedulingClass.EXECUTIVE, 4000),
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
        if multi:
            alloc.register_scalar_pool(
                ScalarPoolSpec(
                    resource_id="aux_kv",
                    capacity=10000,
                    reserves=(ClassReserve(SchedulingClass.EXECUTIVE, 3000),),
                )
            )
            alloc.register_unit_pool(
                UnitPoolSpec(
                    resource_id="aux",
                    unit_ids=(0, 1, 2),
                    coupled_scalar_pool="aux_kv",
                    proven_inplace_peak_bound=False,
                    reserves=(ClassReserve(SchedulingClass.EXECUTIVE, 1),),
                )
            )

        active: list[ResourceLease] = []
        pools = [("slot", "kv", 4)] + ([("aux", "aux_kv", 3)] if multi else [])
        for up_id, sid, nu in pools:
            for uid in range(nu):
                mode = rng.choice(["avail", "cached", "active", "active"])
                if mode == "avail":
                    continue
                cls = rng.choice(
                    [SchedulingClass.PERCEPTION, SchedulingClass.EXECUTIVE, SchedulingClass.WORKER]
                )
                if up_id == "aux" and cls == SchedulingClass.PERCEPTION:
                    cls = SchedulingClass.EXECUTIVE
                bp = {
                    SchedulingClass.PERCEPTION: 10,
                    SchedulingClass.EXECUTIVE: rng.choice([20, 22]),
                    SchedulingClass.WORKER: rng.choice([25, 30]),
                }[cls]
                kv = rng.choice([1000, 2000, 3000, 4000])
                pol = rng.choice(["non_preemptible", "hard_abort", "graceful_yield"])
                try:
                    lease = await alloc.acquire(
                        AllocationRequest(
                            requester=f"{up_id}_{uid}",
                            scheduling_class=cls,
                            base_priority=bp,
                            unit_demands=(UnitDemand(up_id, pinned_unit=uid),),
                            scalar_demands=(ScalarDemand(sid, min_units=kv, desired_units=kv),),
                            preempt_policy=pol,  # type: ignore[arg-type]
                            timeout_sec=0.05,
                            track_task_ownership=False,
                        )
                    )
                except _SETUP_ACQUIRE_ERRORS:
                    continue
                lease.mark_active()
                if mode == "cached":
                    lease.set_release_disposition(
                        aborted=False, cached_scalars={sid: kv}, wipe_units=False
                    )
                    await alloc.release(lease)
                else:
                    active.append(lease)

        wt: list[asyncio.Task[ResourceLease]] = []
        for wi in range(rng.choice([1, 2, 3])):
            w_cls = rng.choice(
                [SchedulingClass.WORKER, SchedulingClass.WORKER, SchedulingClass.EXECUTIVE]
            )
            w_bp = 30 if w_cls == SchedulingClass.WORKER else 18
            up_id, sid, nu = rng.choice(pools)
            w_pin = rng.choice([None, *range(nu)])
            w_kv = rng.choice([3000, 5000, 7000])
            w_pre = rng.choice([False, False, True])
            wt.append(
                asyncio.create_task(
                    alloc.acquire(
                        AllocationRequest(
                            requester=f"hw{wi}",
                            scheduling_class=w_cls,
                            base_priority=w_bp,
                            unit_demands=(UnitDemand(up_id, pinned_unit=w_pin),),
                            scalar_demands=(ScalarDemand(sid, min_units=w_kv, desired_units=w_kv),),
                            preempt_lower_priority=w_pre,
                            timeout_sec=0.2,
                            track_task_ownership=False,
                        )
                    )
                )
            )
        await asyncio.sleep(0.002)
        for w in alloc._waiters:
            w.enqueued_at_mono -= 100.0

        if alloc._waiters:
            tested += 1
            eff_now = alloc._waiters[0].enqueued_at_mono + 100.0
            uds = tuple(UnitDemand(up_id, pinned_unit=None) for up_id, _, _ in pools)
            sds = tuple(
                ScalarDemand(sid, min_units=rng.choice([1500, 2500, 3500]), desired_units=4500)
                for _, sid, _ in pools
            )
            req = AllocationRequest(
                requester="fg",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=20,
                allocation_preference=rng.choice(["prefer_elastic", "prefer_full"]),  # type: ignore[arg-type]
                unit_demands=uds,
                scalar_demands=sds,
                preempt_lower_priority=True,
                timeout_sec=0.05,
                track_task_ownership=False,
            )
            inc_gy = rng.choice([False, True])
            tgt_des = rng.choice([False, True])
            pols = {"hard_abort"} | ({"graceful_yield"} if inc_gy else set())
            has_lower = any(
                alloc._effective_queue_priority(hw, eff_now) <= 20
                and req.scheduling_class < hw.request.scheduling_class
                for hw in alloc._waiters
            )
            imm = alloc._evaluate_immediate_plan(
                req, require_desired=tgt_des, higher_waiters=alloc._waiters, now_mono=eff_now
            )
            if imm is None:
                ok, evicts, victims, _ = alloc._plan_reclaim_or_preempt(
                    req,
                    target_desired=tgt_des,
                    include_hard_abort=True,
                    include_graceful_yield=inc_gy,
                    higher_waiters=alloc._waiters,
                    now_mono=eff_now,
                )
                ev_keys = frozenset(evicts)
                all_c = [
                    (up_id, s.unit_id)
                    for up_id, _, _ in pools
                    for s in alloc._unit_pools[up_id].units.values()
                    if s.state == "cached"
                ]
                all_v = [
                    lv
                    for lv in alloc._active_leases.values()
                    if alloc._lease_is_live_holder(lv)
                    and lv.preempt_policy in pols
                    and lv.base_priority > req.base_priority
                ]
                if ok:
                    assert _ground_truth_unpinned_plan_valid(
                        alloc,
                        req,
                        eff_now=eff_now,
                        target_desired=tgt_des,
                        ev_keys=ev_keys,
                        victims=victims,
                    ), f"Trial {trial}: invalid plan returned"
                    for i in range(len(victims)):
                        assert not _ground_truth_unpinned_plan_valid(
                            alloc,
                            req,
                            eff_now=eff_now,
                            target_desired=tgt_des,
                            ev_keys=ev_keys,
                            victims=victims[:i] + victims[i + 1 :],
                        ), f"Trial {trial}: redundant victim {victims[i].requester}"
                    for ev in evicts:
                        assert not _ground_truth_unpinned_plan_valid(
                            alloc,
                            req,
                            eff_now=eff_now,
                            target_desired=tgt_des,
                            ev_keys=ev_keys - {ev},
                            victims=victims,
                        ), f"Trial {trial}: redundant cache eviction {ev}"
                    if len(victims) >= 1 and has_lower and len(all_c) <= 4 and len(all_v) <= 4:
                        for k_sm in range(len(victims)):
                            for vc in itertools.combinations(all_v, k_sm):
                                for rc in range(len(all_c) + 1):
                                    for cc in itertools.combinations(all_c, rc):
                                        assert not _ground_truth_unpinned_plan_valid(
                                            alloc,
                                            req,
                                            eff_now=eff_now,
                                            target_desired=tgt_des,
                                            ev_keys=frozenset(cc),
                                            victims=vc,
                                        ), (
                                            f"Trial {trial}: H3 over-preempted got k={len(victims)} "
                                            f"when k={k_sm} exists"
                                        )
                elif has_lower and len(all_c) <= 4 and len(all_v) <= 4:
                    for kv_n in range(len(all_v) + 1):
                        for vc in itertools.combinations(all_v, kv_n):
                            for rc in range(len(all_c) + 1):
                                for cc in itertools.combinations(all_c, rc):
                                    assert not _ground_truth_unpinned_plan_valid(
                                        alloc,
                                        req,
                                        eff_now=eff_now,
                                        target_desired=tgt_des,
                                        ev_keys=frozenset(cc),
                                        victims=vc,
                                    ), f"Trial {trial}: higher-class false starvation"

        await _cleanup_tasks_and_leases(alloc, wt, active)
    assert tested >= 100


async def test_oracle_zero_waiter_cross_pool_h3_minimality() -> None:
    """100 seeded zero-waiter dual-pool + cross-pool trials verifying validity, subset minimality,
    and strict `H3` minimum active-victim count `k` (`REA14-03`)."""
    rng = random.Random(141414)
    tested = 0
    for trial in range(100):
        alloc = PriorityResourceAllocator()
        alloc.register_scalar_pool(
            ScalarPoolSpec(
                resource_id="kv",
                capacity=10000,
                reserves=(
                    ClassReserve(SchedulingClass.PERCEPTION, 2000),
                    ClassReserve(SchedulingClass.EXECUTIVE, 3000),
                ),
            )
        )
        alloc.register_scalar_pool(
            ScalarPoolSpec(
                resource_id="aux_kv",
                capacity=10000,
                reserves=(ClassReserve(SchedulingClass.EXECUTIVE, 3000),),
            )
        )
        alloc.register_unit_pool(
            UnitPoolSpec(
                resource_id="slot",
                unit_ids=(0, 1, 2, 3),
                coupled_scalar_pool="kv",
                reserves=(
                    ClassReserve(SchedulingClass.PERCEPTION, 1),
                    ClassReserve(SchedulingClass.EXECUTIVE, 1),
                ),
            )
        )
        alloc.register_unit_pool(
            UnitPoolSpec(
                resource_id="aux",
                unit_ids=(0, 1, 2),
                coupled_scalar_pool="aux_kv",
                reserves=(ClassReserve(SchedulingClass.EXECUTIVE, 1),),
            )
        )
        active: list[ResourceLease] = []
        used_s: set[int] = set()
        used_a: set[int] = set()
        for ci in range(rng.choice([0, 1, 2])):
            fs = [u for u in range(4) if u not in used_s]
            fa = [u for u in range(3) if u not in used_a]
            if not fs or not fa:
                break
            su, au = rng.choice(fs), rng.choice(fa)
            cls = rng.choice([SchedulingClass.EXECUTIVE, SchedulingClass.WORKER])
            bp = 22 if cls == SchedulingClass.EXECUTIVE else rng.choice([25, 30, 35])
            kv1, kv2 = rng.choice([1500, 2000, 3000]), rng.choice([1500, 2000, 3000])
            pol = rng.choice(["hard_abort", "graceful_yield", "non_preemptible"])
            try:
                lease = await alloc.acquire(
                    AllocationRequest(
                        requester=f"cross_{ci}",
                        scheduling_class=cls,
                        base_priority=bp,
                        unit_demands=(
                            UnitDemand("slot", pinned_unit=su),
                            UnitDemand("aux", pinned_unit=au),
                        ),
                        scalar_demands=(
                            ScalarDemand("kv", min_units=kv1, desired_units=kv1),
                            ScalarDemand("aux_kv", min_units=kv2, desired_units=kv2),
                        ),
                        preempt_policy=pol,  # type: ignore[arg-type]
                        timeout_sec=0.05,
                        track_task_ownership=False,
                    )
                )
                lease.mark_active()
                active.append(lease)
                used_s.add(su)
                used_a.add(au)
            except _SETUP_ACQUIRE_ERRORS:
                continue
        for up_id, sid, used, nu in (("slot", "kv", used_s, 4), ("aux", "aux_kv", used_a, 3)):
            for uid in range(nu):
                if uid in used:
                    continue
                mode = rng.choice(["avail", "cached", "active"])
                if mode == "avail":
                    continue
                cls = rng.choice(
                    [
                        SchedulingClass.PERCEPTION
                        if up_id == "slot"
                        else SchedulingClass.EXECUTIVE,
                        SchedulingClass.EXECUTIVE,
                        SchedulingClass.WORKER,
                    ]
                )
                bp = {
                    SchedulingClass.PERCEPTION: 10,
                    SchedulingClass.EXECUTIVE: 22,
                    SchedulingClass.WORKER: rng.choice([25, 30, 35]),
                }[cls]
                kv = rng.choice([1000, 2000, 3000, 4000])
                pol = rng.choice(["hard_abort", "graceful_yield", "non_preemptible"])
                try:
                    lease = await alloc.acquire(
                        AllocationRequest(
                            requester=f"{up_id}_{uid}",
                            scheduling_class=cls,
                            base_priority=bp,
                            unit_demands=(UnitDemand(up_id, pinned_unit=uid),),
                            scalar_demands=(ScalarDemand(sid, min_units=kv, desired_units=kv),),
                            preempt_policy=pol,  # type: ignore[arg-type]
                            timeout_sec=0.05,
                            track_task_ownership=False,
                        )
                    )
                    lease.mark_active()
                    if mode == "cached":
                        lease.set_release_disposition(
                            aborted=False, cached_scalars={sid: kv}, wipe_units=False
                        )
                        await alloc.release(lease)
                    else:
                        active.append(lease)
                except _SETUP_ACQUIRE_ERRORS:
                    continue

        req = AllocationRequest(
            requester="fg",
            scheduling_class=SchedulingClass.EXECUTIVE,
            base_priority=20,
            unit_demands=(
                UnitDemand("slot", pinned_unit=None),
                UnitDemand("aux", pinned_unit=None),
            ),
            scalar_demands=(
                ScalarDemand("kv", min_units=rng.choice([2000, 3000, 4000]), desired_units=4000),
                ScalarDemand(
                    "aux_kv", min_units=rng.choice([2000, 3000, 4000]), desired_units=4000
                ),
            ),
            preempt_lower_priority=True,
            timeout_sec=0.05,
            track_task_ownership=False,
        )
        if alloc._evaluate_immediate_plan(req) is None:
            tested += 1
            inc_gy = rng.choice([False, True])
            ok, evicts, victims, _ = alloc._plan_reclaim_or_preempt(
                req, target_desired=False, include_hard_abort=True, include_graceful_yield=inc_gy
            )
            pols = {"hard_abort"} | ({"graceful_yield"} if inc_gy else set())
            all_c = [
                (up, s.unit_id)
                for up in ("slot", "aux")
                for s in alloc._unit_pools[up].units.values()
                if s.state == "cached"
            ]
            all_v = [
                lv
                for lv in alloc._active_leases.values()
                if alloc._lease_is_live_holder(lv)
                and lv.preempt_policy in pols
                and lv.base_priority > 20
            ]
            if ok:
                ev_keys = frozenset(evicts)
                assert _ground_truth_unpinned_plan_valid(
                    alloc,
                    req,
                    eff_now=None,
                    target_desired=False,
                    ev_keys=ev_keys,
                    victims=victims,
                ), f"Trial {trial}: invalid zero-waiter plan"
                if len(victims) >= 1 and len(all_c) <= 4 and len(all_v) <= 5:
                    for ks in range(len(victims)):
                        for vc in itertools.combinations(all_v, ks):
                            for rc in range(len(all_c) + 1):
                                for cc in itertools.combinations(all_c, rc):
                                    assert not _ground_truth_unpinned_plan_valid(
                                        alloc,
                                        req,
                                        eff_now=None,
                                        target_desired=False,
                                        ev_keys=frozenset(cc),
                                        victims=vc,
                                    ), (
                                        f"Trial {trial}: zero-waiter H3 over-preempted "
                                        f"k={len(victims)} vs k={ks}"
                                    )
        await _cleanup_tasks_and_leases(alloc, (), active)
    assert tested >= 50


async def test_oracle_cross_pool_and_pinned_safety() -> None:
    """100 seeded cross-pool + explicit pinned-unit trials verifying zero pin/backfill breaches."""
    rng = random.Random(20261222)
    tested = 0
    for trial in range(100):
        alloc = PriorityResourceAllocator(aging_interval_sec=0.05)
        alloc.register_scalar_pool(
            ScalarPoolSpec(
                resource_id="kv",
                capacity=14000,
                reserves=(
                    ClassReserve(SchedulingClass.PERCEPTION, 2000),
                    ClassReserve(SchedulingClass.EXECUTIVE, 4000),
                ),
            )
        )
        alloc.register_unit_pool(
            UnitPoolSpec(
                resource_id="slot",
                unit_ids=(0, 1, 2, 3),
                coupled_scalar_pool="kv",
                proven_inplace_peak_bound=rng.choice([False, True]),
                reserves=(
                    ClassReserve(SchedulingClass.PERCEPTION, 1),
                    ClassReserve(SchedulingClass.EXECUTIVE, 1),
                ),
            )
        )
        alloc.register_unit_pool(UnitPoolSpec(resource_id="aux", unit_ids=(0, 1, 2)))
        active: list[ResourceLease] = []
        used_aux: set[int] = set()
        for uid in range(4):
            mode = rng.choice(["avail", "cached", "active", "active"])
            if mode == "avail":
                continue
            cls = rng.choice(
                [SchedulingClass.PERCEPTION, SchedulingClass.EXECUTIVE, SchedulingClass.WORKER]
            )
            bp = {
                SchedulingClass.PERCEPTION: 10,
                SchedulingClass.EXECUTIVE: rng.choice([20, 22]),
                SchedulingClass.WORKER: rng.choice([25, 30]),
            }[cls]
            kv = rng.choice([1000, 2000, 3000, 4000])
            pol = rng.choice(["non_preemptible", "hard_abort", "graceful_yield"])
            uds = [UnitDemand("slot", pinned_unit=uid)]
            au = None
            if mode == "active" and rng.random() < 0.5:
                free_a = [a for a in (0, 1, 2) if a not in used_aux]
                if free_a:
                    au = rng.choice(free_a)
                    uds.append(UnitDemand("aux", pinned_unit=au))
            try:
                lease = await alloc.acquire(
                    AllocationRequest(
                        requester=f"l{uid}",
                        scheduling_class=cls,
                        base_priority=bp,
                        unit_demands=tuple(uds),
                        scalar_demands=(ScalarDemand("kv", min_units=kv, desired_units=kv),),
                        preempt_policy=pol,  # type: ignore[arg-type]
                        timeout_sec=0.05,
                        track_task_ownership=False,
                    )
                )
            except _SETUP_ACQUIRE_ERRORS:
                continue
            lease.mark_active()
            if mode == "cached":
                lease.set_release_disposition(
                    aborted=False, cached_scalars={"kv": kv}, wipe_units=False
                )
                await alloc.release(lease)
            else:
                active.append(lease)
                if au is not None:
                    used_aux.add(au)

        wt: list[asyncio.Task[ResourceLease]] = []
        for wi in range(rng.choice([1, 2, 3])):
            w_cls = rng.choice(
                [SchedulingClass.WORKER, SchedulingClass.WORKER, SchedulingClass.EXECUTIVE]
            )
            w_bp = 30 if w_cls == SchedulingClass.WORKER else 18
            w_uds = [UnitDemand("slot", pinned_unit=rng.choice([None, 0, 1, 2, 3]))]
            if rng.random() < 0.5:
                w_uds.append(UnitDemand("aux", pinned_unit=rng.choice([0, 1, 2])))
            wt.append(
                asyncio.create_task(
                    alloc.acquire(
                        AllocationRequest(
                            requester=f"hw{wi}",
                            scheduling_class=w_cls,
                            base_priority=w_bp,
                            unit_demands=tuple(w_uds),
                            scalar_demands=(
                                ScalarDemand(
                                    "kv",
                                    min_units=rng.choice([3000, 5000, 7000]),
                                    desired_units=7000,
                                ),
                            ),
                            preempt_lower_priority=rng.choice([False, True]),
                            timeout_sec=0.2,
                            track_task_ownership=False,
                        )
                    )
                )
            )
        await asyncio.sleep(0.002)
        for w in alloc._waiters:
            w.enqueued_at_mono -= 100.0
        if alloc._waiters:
            tested += 1
            eff_now = alloc._waiters[0].enqueued_at_mono + 100.0
            req_pin = rng.choice([None, None, 0, 1, 2, 3])
            req_kv = rng.choice([1500, 2500, 3500])
            req = AllocationRequest(
                requester="fg",
                scheduling_class=SchedulingClass.EXECUTIVE,
                base_priority=20,
                unit_demands=(
                    UnitDemand("slot", pinned_unit=req_pin, reuse_eligible=lambda _: True),
                ),
                scalar_demands=(ScalarDemand("kv", min_units=req_kv, desired_units=req_kv),),
                preempt_lower_priority=True,
                timeout_sec=0.05,
                track_task_ownership=False,
            )
            if (
                alloc._evaluate_immediate_plan(req, higher_waiters=alloc._waiters, now_mono=eff_now)
                is None
            ):
                ok, evicts, victims, _ = alloc._plan_reclaim_or_preempt(
                    req,
                    target_desired=False,
                    include_hard_abort=True,
                    include_graceful_yield=rng.choice([False, True]),
                    higher_waiters=alloc._waiters,
                    now_mono=eff_now,
                )
                if ok:
                    ev_keys = frozenset(evicts)
                    v_ids = frozenset(lv.lease_id for lv in victims)
                    warm_u: set[tuple[ResourceId, UnitId]] = set()
                    if req_pin is not None:
                        ps = alloc._unit_pools["slot"].units[req_pin]
                        if (
                            ps.state == "cached"
                            and ("slot", req_pin) not in ev_keys
                            and (
                                alloc._unit_pools["slot"].spec.proven_inplace_peak_bound
                                or ps.scalar_charge == 0
                            )
                        ):
                            warm_u.add(("slot", req_pin))
                    pok, ppin, pbf = alloc._higher_waiter_constraints(
                        req,
                        alloc._waiters,
                        eff_now,
                        caller_preempt_policies=frozenset(),
                        caller_can_evict_cached=False,
                        include_transient_draining=False,
                        exclude_leases=v_ids,
                        exclude_cached_units=ev_keys | frozenset(warm_u),
                    )
                    assert pok, f"Trial {trial}: post_ok False"
                    assert not any(uid in ppin.get(up, ()) for up, uid in ev_keys), (
                        f"Trial {trial}: evicted pinned unit"
                    )
                    assert not any(
                        uid in ppin.get(up, ())
                        for lv in victims
                        for up, uid in lv._assigned_units.items()
                    ), f"Trial {trial}: preempted pinned victim"
                    assert not ("kv" in pbf and req_kv > pbf["kv"]), (
                        f"Trial {trial}: backfill exceeded"
                    )
        await _cleanup_tasks_and_leases(alloc, wt, active)
    assert tested >= 60


async def test_oracle_three_pool_immediate_warm_permutation_symmetry() -> None:
    """100 seeded 3-pool warm trials verifying all 6 demand orderings agree (`REA14-04`)."""
    rng = random.Random(303030)
    tested = 0
    for trial in range(100):
        alloc = PriorityResourceAllocator(aging_interval_sec=0.05)
        for sid in ("kv", "aux_kv", "p3_kv"):
            alloc.register_scalar_pool(
                ScalarPoolSpec(
                    resource_id=sid,
                    capacity=10000,
                    reserves=(ClassReserve(SchedulingClass.PERCEPTION, rng.choice([0, 2000])),),
                )
            )
        for up_id, sid in (("slot", "kv"), ("aux", "aux_kv"), ("p3", "p3_kv")):
            alloc.register_unit_pool(
                UnitPoolSpec(
                    resource_id=up_id,
                    unit_ids=(0, 1, 2),
                    coupled_scalar_pool=sid,
                    proven_inplace_peak_bound=True,
                    reserves=(ClassReserve(SchedulingClass.PERCEPTION, rng.choice([0, 1])),),
                )
            )
        active: list[ResourceLease] = []
        for up_id, sid in (("slot", "kv"), ("aux", "aux_kv"), ("p3", "p3_kv")):
            for uid in (0, 1, 2):
                mode = rng.choice(["avail", "cached", "active"])
                if mode == "avail":
                    continue
                cls = rng.choice(
                    [SchedulingClass.PERCEPTION, SchedulingClass.EXECUTIVE, SchedulingClass.WORKER]
                )
                bp = {
                    SchedulingClass.PERCEPTION: 10,
                    SchedulingClass.EXECUTIVE: 22,
                    SchedulingClass.WORKER: 30,
                }[cls]
                kv = rng.choice([1000, 2000, 3000, 4000])
                try:
                    lease = await alloc.acquire(
                        AllocationRequest(
                            requester=f"{up_id}_{uid}",
                            scheduling_class=cls,
                            base_priority=bp,
                            unit_demands=(UnitDemand(up_id, pinned_unit=uid),),
                            scalar_demands=(ScalarDemand(sid, min_units=kv, desired_units=kv),),
                            preempt_policy="non_preemptible",
                            timeout_sec=0.05,
                            track_task_ownership=False,
                        )
                    )
                    lease.mark_active()
                    if mode == "cached":
                        lease.set_release_disposition(
                            aborted=False, cached_scalars={sid: kv}, wipe_units=False
                        )
                        await alloc.release(lease)
                    else:
                        active.append(lease)
                except _SETUP_ACQUIRE_ERRORS:
                    continue
        wt: list[asyncio.Task[ResourceLease]] = []
        for up_id, sid in (("slot", "kv"), ("aux", "aux_kv"), ("p3", "p3_kv")):
            if rng.random() < 0.7:
                wt.append(
                    asyncio.create_task(
                        alloc.acquire(
                            AllocationRequest(
                                requester=f"h_{up_id}",
                                scheduling_class=SchedulingClass.WORKER,
                                base_priority=30,
                                unit_demands=(
                                    UnitDemand(up_id, pinned_unit=rng.choice([None, 0, 1, 2])),
                                ),
                                scalar_demands=(
                                    ScalarDemand(
                                        sid,
                                        min_units=rng.choice([3000, 4000, 5000]),
                                        desired_units=5000,
                                    ),
                                ),
                                preempt_lower_priority=False,
                                timeout_sec=0.2,
                                track_task_ownership=False,
                            )
                        )
                    )
                )
        await asyncio.sleep(0.002)
        for w in alloc._waiters:
            w.enqueued_at_mono -= 100.0
        if alloc._waiters:
            tested += 1
            eff_now = alloc._waiters[0].enqueued_at_mono + 100.0
            uds = {
                up: UnitDemand(
                    up, pinned_unit=rng.choice([None, None, 0, 1]), reuse_eligible=lambda _: True
                )
                for up in ("slot", "aux", "p3")
            }
            sds = (
                ScalarDemand("kv", min_units=1000, desired_units=1000),
                ScalarDemand("aux_kv", min_units=1000, desired_units=1000),
                ScalarDemand("p3_kv", min_units=1000, desired_units=1000),
            )
            outcomes = {
                alloc._evaluate_immediate_plan(
                    AllocationRequest(
                        requester="p",
                        scheduling_class=SchedulingClass.EXECUTIVE,
                        base_priority=20,
                        unit_demands=tuple(uds[k] for k in perm),
                        scalar_demands=sds,
                        preempt_lower_priority=False,
                    ),
                    higher_waiters=alloc._waiters,
                    now_mono=eff_now,
                )
                is not None
                for perm in itertools.permutations(("slot", "aux", "p3"))
            }
            assert len(outcomes) == 1, f"Trial {trial}: asymmetric 3-pool warm outcomes"
        await _cleanup_tasks_and_leases(alloc, wt, active)
    assert tested >= 50

"""
Production-shape brute-force oracle for `PriorityResourceAllocator`'s planners.

`InferenceQueue` uses exactly one shape: one 3-slot unit pool coupled to one KV token pool, with
the `config/models.yaml` class reserves (Perception 2560 tokens / 1 slot, Executive 5632 / 1),
and every request asks for one slot (optionally pinned) plus one elastic KV demand. In that
shape a reclaim/preemption plan is a pair (cached slots to evict, active slots to preempt), so
there are at most 2**3 * 2**3 = 64 plans and every one of them can be checked.

The ground truth is frozen in `tests/golden/resource_allocator_prod_oracle.json`: per seeded
scenario, a 64-bit mask with bit `mask_of(evicts, victims)` set iff that plan is valid under the
semantics signed off at Re-Audit 15 (`_plan_valid_today`, an independent port of the
Re-Audit 15 planner's pure validator, using the allocator's own fairness and reserve helpers at
generation time). Because the mask is frozen, a rewrite of those helpers or of the planners
cannot move the ground truth; replay depends only on the two planner entry points.

Each case also freezes `_evaluate_immediate_plan`'s decision (slot, KV granted, KV charged) toward
`min_units` and toward `desired_units`, as characterized at generation time.

Regenerate (and review the diff) only when the scheduling semantics change on purpose:
`ALLOC_ORACLE_UPDATE_GOLDEN=1 pytest tests/test_resource_allocator_prod_oracle.py`.

Slots are generated available, cached, active, draining (`evicting` / `releasing`, held there by
gated lifecycle hooks) or quarantined; requests may or may not be allowed to preempt
(`preempt_lower_priority`). Pools are mostly `proven_inplace_peak_bound=True`, as in the
`config/models.yaml` profiles, so warm caches are reused in place; requests carry production-style
affinity keys and a `preferred_unit`.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import os
import random
from pathlib import Path
from typing import Any

from cat_ai.runtime.resource_allocator import (
    AllocationRequest,
    ClassReserve,
    InfeasibleResourceDemandError,
    PriorityResourceAllocator,
    ResourceLease,
    ScalarDemand,
    ScalarPoolSpec,
    SchedulingClass,
    UnitDemand,
    UnitPoolSpec,
)

GOLDEN = Path(__file__).parent / "golden" / "resource_allocator_prod_oracle.json"
UPDATE = os.environ.get("ALLOC_ORACLE_UPDATE_GOLDEN") == "1"
SEED = 20261222
N_SCENARIOS = 600
SLOTS = (0, 1, 2)
BASE = 1_000_000.0  # monotonic "now" for aging: waiter ages are fixed relative to it
CLS = {
    "P": SchedulingClass.PERCEPTION,
    "E": SchedulingClass.EXECUTIVE,
    "W": SchedulingClass.WORKER,
    "C": SchedulingClass.CONSOLIDATION,
}

Scenario = dict[str, Any]


class _GatedHooks:
    """Backend hooks that confirm at once, except for a unit whose gate is closed."""

    def __init__(self) -> None:
        self.gates: dict[Any, asyncio.Event] = {}

    async def _wait(self, unit_id: Any) -> tuple[bool, float]:
        gate = self.gates.get(unit_id)
        if gate is not None:
            await gate.wait()
        return True, 0.0

    async def confirm_unit_released(
        self, unit_id: Any, *, timeout_sec: float, backend_epoch: int
    ) -> tuple[bool, float]:
        return await self._wait(unit_id)

    async def evict_cached_unit(
        self, unit_id: Any, *, timeout_sec: float, backend_epoch: int
    ) -> tuple[bool, float]:
        return await self._wait(unit_id)

    async def probe_quarantined_unit(
        self, unit_id: Any, *, timeout_sec: float, backend_epoch: int, ambiguous_remote_op: bool
    ) -> tuple[bool, bool]:
        return True, True


class Built:
    def __init__(self, alloc: PriorityResourceAllocator, hooks: _GatedHooks) -> None:
        self.alloc = alloc
        self.hooks = hooks
        self.leases: dict[int, ResourceLease] = {}
        self.waiter_tasks: list[asyncio.Task[Any]] = []
        self.drain_tasks: list[asyncio.Task[Any]] = []
        self.sc: Scenario = {}


# --- scenarios ---------------------------------------------------------------------------------


def _gen_scenario(rng: random.Random) -> Scenario:
    ctx = rng.choice([24576, 24576, 131072])  # profile_a_4090_moe, profile_a_4090_glimmer

    def tok(n: int) -> int:
        return n * ctx // 24576

    slots = []
    for _ in SLOTS:
        cls = rng.choice("PEEWWC")
        slots.append(
            {
                "mode": rng.choice(
                    ["avail"] * 2
                    + ["cached"] * 2
                    + ["active"] * 4
                    + ["evicting", "releasing", "quarantined"]
                ),
                "cls": cls,
                "bp": {"P": 10, "E": rng.choice([18, 20, 22]), "W": 30, "C": 40}[cls],
                "kv": tok(rng.choice([1024, 2048, 4096, 6144, 8192, 12288])),
                "pol": rng.choice(
                    ["non_preemptible", "hard_abort", "hard_abort", "graceful_yield"]
                ),
                "compat": rng.random() < 0.5,
                "aff": rng.choice(
                    [None, "executive:static", "slot0:s1:rev1:pub", "slot0:s2:rev1:pub"]
                ),
            }
        )
    waiters = []
    for _ in range(rng.choice([0, 0, 1, 1, 2, 3])):
        cls = rng.choice("PEEWW")
        waiters.append(
            {
                "cls": cls,
                "bp": {"P": 10, "E": rng.choice([18, 20, 22]), "W": 30}[cls],
                "pin": rng.choice([None, None, 0, 1, 2]),
                "kv": tok(rng.choice([2048, 4096, 8192, 16384])),
                "pre": rng.random() < 0.6,
                "age": rng.choice([0.0, 25.0, 100.0]),
                "pref": rng.choice(["prefer_elastic", "prefer_elastic", "prefer_full"]),
                "extra": tok(rng.choice([0, 4096, 12288])),
            }
        )
    rcls = rng.choice("PEEEW")
    pre = rng.random() < 0.8
    return {
        "ctx": ctx,
        # `config/models.yaml` profiles set it (verified live); the default is False.
        "proven": rng.random() < 0.75,
        "slots": slots,
        "waiters": waiters,
        "req": {
            "cls": rcls,
            "bp": {"P": 10, "E": rng.choice([18, 20, 22]), "W": 30}[rcls],
            "pin": rng.choice([None, None, None, 0, 1, 2]),
            "min": tok(rng.choice([1024, 2048, 4096, 8192])),
            "extra": tok(rng.choice([0, 2048, 8192])),
            "pref": rng.choice(["prefer_elastic", "prefer_full"]),
            "slot_pref": rng.choice([None, None, 0, 1, 2]),
            "aff": rng.choice([None, "executive:static", "slot0:s1:rev1:pub", "slot0:s1:rev2:pub"]),
            "gy": rng.random() < 0.5,
            # A caller that may not preempt is only ever planned toward `min_units`.
            "desired": pre and rng.random() < 0.5,
            "pre": pre,
        },
    }


def _allocator(ctx: int, hooks: _GatedHooks, proven: bool) -> PriorityResourceAllocator:
    alloc = PriorityResourceAllocator(aging_interval_sec=10.0)
    alloc.register_scalar_pool(
        ScalarPoolSpec(
            resource_id="kv",
            capacity=ctx,
            reserves=(
                ClassReserve(SchedulingClass.PERCEPTION, 2560),
                ClassReserve(SchedulingClass.EXECUTIVE, 5632),
            ),
        )
    )
    alloc.register_unit_pool(
        UnitPoolSpec(
            resource_id="slot",
            unit_ids=SLOTS,
            coupled_scalar_pool="kv",
            proven_inplace_peak_bound=proven,
            hooks=hooks,
            release_timeout_sec=30.0,
            reserves=(
                ClassReserve(SchedulingClass.PERCEPTION, 1),
                ClassReserve(SchedulingClass.EXECUTIVE, 1),
            ),
        )
    )
    return alloc


def _request(sc: Scenario) -> AllocationRequest:
    r = sc["req"]
    compat = {f"id{u}" for u, s in enumerate(sc["slots"]) if s["compat"]}
    return AllocationRequest(
        requester="fg",
        scheduling_class=CLS[r["cls"]],
        base_priority=r["bp"],
        unit_demands=(
            UnitDemand(
                "slot",
                pinned_unit=r["pin"],
                preferred_unit=r["slot_pref"],
                affinity_key=r["aff"],
                reuse_eligible=lambda ident: ident in compat,
            ),
        ),
        scalar_demands=(
            ScalarDemand("kv", min_units=r["min"], desired_units=r["min"] + r["extra"]),
        ),
        allocation_preference=r["pref"],
        preempt_lower_priority=r["pre"],
        timeout_sec=0.05,
        track_task_ownership=False,
    )


async def _teardown(built: Built) -> None:
    alloc = built.alloc
    for gate in built.hooks.gates.values():
        gate.set()
    await asyncio.gather(*built.drain_tasks, return_exceptions=True)
    for t in built.waiter_tasks:
        t.cancel()
    for res in await asyncio.gather(*built.waiter_tasks, return_exceptions=True):
        if isinstance(res, ResourceLease) and not res.is_released:
            await alloc.release(res)
    for lease in built.leases.values():
        if not lease.is_released:
            await alloc.release(lease)
    await alloc.aclose()


async def _hold(built: Built, u: int) -> int:
    """Acquire slot `u` for `s{u}` and return the KV it charged."""
    s = built.sc["slots"][u]
    lease = await built.alloc.acquire(
        AllocationRequest(
            requester=f"s{u}",
            scheduling_class=CLS[s["cls"]],
            base_priority=s["bp"],
            unit_demands=(UnitDemand("slot", pinned_unit=u),),
            scalar_demands=(ScalarDemand("kv", min_units=s["kv"], desired_units=s["kv"]),),
            preempt_policy=s["pol"],
            timeout_sec=0.05,
            track_task_ownership=False,
        )
    )
    lease.mark_active()
    built.leases[u] = lease
    return s["kv"]


async def _cache(built: Built, u: int) -> None:
    lease = built.leases.pop(u)
    kv = built.sc["slots"][u]["kv"]
    lease.set_release_disposition(
        aborted=False,
        cached_scalars={"kv": kv},
        cache_identity=f"id{u}",
        affinity_key=built.sc["slots"][u]["aff"],
        wipe_units=False,
    )
    await built.alloc.release(lease)


async def _build(sc: Scenario) -> Built | None:
    """Materialize `sc` through the public API; None if the allocator would not admit it."""
    hooks = _GatedHooks()
    built = Built(_allocator(sc["ctx"], hooks, sc["proven"]), hooks)
    built.sc = sc
    alloc = built.alloc
    try:
        for u, s in enumerate(sc["slots"]):
            if s["mode"] in ("avail", "quarantined"):
                continue
            await _hold(built, u)
    except (TimeoutError, InfeasibleResourceDemandError):
        await _teardown(built)
        return None
    for u, s in enumerate(sc["slots"]):  # cache only once every slot is held
        if s["mode"] in ("cached", "evicting"):
            await _cache(built, u)
    for u, s in enumerate(sc["slots"]):
        if s["mode"] == "quarantined" and not alloc.quarantine_unit(
            "slot", u, charged_scalar=s["kv"]
        ):
            await _teardown(built)
            return None
        if s["mode"] == "evicting":
            hooks.gates[u] = asyncio.Event()
            built.drain_tasks.append(asyncio.create_task(alloc.evict_idle("slot", unit_id=u)))
        elif s["mode"] == "releasing":
            hooks.gates[u] = asyncio.Event()
            built.drain_tasks.append(asyncio.create_task(alloc.release(built.leases.pop(u))))
    for _ in range(3):
        await asyncio.sleep(0)
    states = [alloc._unit_pools["slot"].units[u].state for u in SLOTS]
    want = [{"avail": "available"}.get(s["mode"], s["mode"]) for s in sc["slots"]]
    if states != want:  # the allocator reclaimed a slot while the scenario was being built
        await _teardown(built)
        return None
    for i, w in enumerate(sc["waiters"]):
        built.waiter_tasks.append(
            asyncio.create_task(
                alloc.acquire(
                    AllocationRequest(
                        requester=f"w{i}",
                        scheduling_class=CLS[w["cls"]],
                        base_priority=w["bp"],
                        unit_demands=(UnitDemand("slot", pinned_unit=w["pin"]),),
                        scalar_demands=(
                            ScalarDemand(
                                "kv", min_units=w["kv"], desired_units=w["kv"] + w["extra"]
                            ),
                        ),
                        allocation_preference=w["pref"],
                        preempt_lower_priority=w["pre"],
                        timeout_sec=5.0,
                        track_task_ownership=False,
                    )
                )
            )
        )
        await asyncio.sleep(0)
        await asyncio.sleep(0)
    await asyncio.sleep(0.001)
    if len(alloc._waiters) != len(sc["waiters"]) or any(t.done() for t in built.waiter_tasks):
        await _teardown(built)
        return None
    if [alloc._unit_pools["slot"].units[u].state for u in SLOTS] != want:
        await _teardown(built)  # a waiter reclaimed or preempted a slot while queueing
        return None
    for waiter in alloc._waiters:
        waiter.enqueued_at_mono = BASE - sc["waiters"][int(waiter.request.requester[1:])]["age"]
    return built


# --- plans --------------------------------------------------------------------------------------


def mask_of(evicts: frozenset[int], victims: frozenset[int]) -> int:
    """Index of a plan in the 64-plan space: bits 0-2 evicted slots, bits 3-5 preempted slots."""
    return sum(1 << u for u in evicts) | sum(1 << (3 + u) for u in victims)


def _victim_count(plan: int) -> int:
    return (plan >> 3).bit_count()


def _plan_valid_today(
    alloc: PriorityResourceAllocator,
    req: AllocationRequest,
    leases: dict[int, ResourceLease],
    *,
    target_desired: bool,
    evicts: frozenset[int],
    victims: frozenset[int],
) -> bool:
    """Generation only: port of the Re-Audit 15 plan validator for the production shape."""
    up = alloc._unit_pools["slot"]
    sp = alloc._scalar_pools["kv"]
    draining = {u for u in SLOTS if up.units[u].state in ("evicting", "releasing")}
    ud = req.unit_demands[0]
    sd = req.scalar_demands[0]
    victim_leases = [leases[u] for u in victims]
    v_ids = frozenset(lv.lease_id for lv in victim_leases)
    warm: int | None = None
    if ud.pinned_unit is not None:
        ps = up.units[ud.pinned_unit]
        if ps.state in ("quarantined", "releasing", "evicting"):
            return False
        if ps.state == "cached":
            eligible = alloc._unit_is_cache_compatible(ps, ud, req) and (
                up.spec.proven_inplace_peak_bound or ps.scalar_charge == 0
            )
            if ud.pinned_unit not in evicts:
                if not eligible:
                    return False
                warm = ud.pinned_unit
        elif ps.state in ("reserved", "active") and ps.lease_id not in v_ids:
            return False
    warm_keys = frozenset({("slot", warm)} if warm is not None else ())
    pins: set[Any] = set()
    backfill: dict[str, int] = {}
    if alloc._waiters:
        ok, pinned, backfill = alloc._higher_waiter_constraints(
            req,
            alloc._waiters,
            BASE,
            include_transient_draining=False,
            exclude_leases=v_ids,
            exclude_cached_units=frozenset(("slot", u) for u in evicts) | warm_keys,
        )
        pins = pinned.get("slot", set())
        if not ok or pins & (set(evicts) | set(victims) | ({warm} - {None})):
            return False
    u_tot, u_cls0 = alloc._unit_charges("slot")
    s_tot, s_cls0 = alloc._scalar_charges("kv")
    u_cls, s_cls = dict(u_cls0), dict(s_cls0)
    for u in draining:  # counted as freed once their drain completes (no class credit)
        u_tot -= 1
        s_tot -= up.units[u].scalar_charge
    for u in evicts:
        sl = up.units[u]
        u_tot -= 1
        if sl.owner_class is not None:
            u_cls[sl.owner_class] = max(0, u_cls.get(sl.owner_class, 0) - 1)
            s_cls[sl.owner_class] = max(0, s_cls.get(sl.owner_class, 0) - sl.scalar_charge)
        s_tot -= sl.scalar_charge
    for lv in victim_leases:
        ch = lv.charged_scalar("kv")
        u_tot -= 1
        u_cls[lv.scheduling_class] = max(0, u_cls.get(lv.scheduling_class, 0) - 1)
        s_tot -= ch
        s_cls[lv.scheduling_class] = max(0, s_cls.get(lv.scheduling_class, 0) - ch)
    post_c = dict(u_cls)
    if ud.pinned_unit is not None:
        if ud.pinned_unit in pins:
            return False
        post_tot = u_tot + (0 if warm is not None else 1)
        if warm is not None and (oc := up.units[warm].owner_class) is not None:
            post_c[oc] = max(0, post_c.get(oc, 0) - 1)
    else:
        usable = any(
            s.unit_id not in pins
            and (s.state == "available" or s.unit_id in evicts or s.unit_id in draining)
            for s in up.units.values()
        ) or any(u not in pins for u in victims)
        if not usable:
            return False
        post_tot = u_tot + 1
    post_c[req.scheduling_class] = post_c.get(req.scheduling_class, 0) + 1
    if not alloc._check_post_grant_reserves(
        capacity=len(up.units),
        reserves=up.reserves_by_class,
        total_post=post_tot,
        class_post=post_c,
        caller_class=req.scheduling_class,
    ):
        return False
    target = sd.desired_units if target_desired else sd.min_units
    need, base_tot, base_cls = target, s_tot, s_cls
    if warm is not None and (ws := up.units[warm]).scalar_charge > 0:
        need = max(ws.scalar_charge, target)
        base_tot = s_tot - ws.scalar_charge
        base_cls = dict(s_cls)
        if ws.owner_class is not None:
            base_cls[ws.owner_class] = max(0, base_cls.get(ws.owner_class, 0) - ws.scalar_charge)
    withheld = sum(
        max(0, r - base_cls.get(b, 0))
        for b, r in sp.reserves_by_class.items()
        if b < req.scheduling_class
    )
    available = max(sp.spec.capacity - withheld - base_tot, 0)
    if "kv" in backfill:
        available = min(available, backfill["kv"])
    return available >= need


def _valid_mask_today(sc: Scenario, built: Built, req: AllocationRequest) -> int:
    alloc, leases = built.alloc, built.leases
    policies = {"hard_abort"} | ({"graceful_yield"} if sc["req"]["gy"] else set())
    cached = [u for u in SLOTS if alloc._unit_pools["slot"].units[u].state == "cached"]
    preemptible = [
        u
        for u, lv in leases.items()
        if alloc._lease_is_live_holder(lv)
        and lv.preempt_policy in policies
        and lv.base_priority > req.base_priority
    ]
    if not sc["req"]["pre"]:  # may only cold-evict its own pinned cache
        cached = [u for u in cached if u == sc["req"]["pin"]]
        preemptible = []
    out = 0
    for ev in itertools.chain.from_iterable(
        itertools.combinations(cached, r) for r in range(len(cached) + 1)
    ):
        for vic in itertools.chain.from_iterable(
            itertools.combinations(preemptible, r) for r in range(len(preemptible) + 1)
        ):
            ev_s, vic_s = frozenset(ev), frozenset(vic)
            if _plan_valid_today(
                alloc,
                req,
                leases,
                target_desired=sc["req"]["desired"],
                evicts=ev_s,
                victims=vic_s,
            ):
                out |= 1 << mask_of(ev_s, vic_s)
    return out


def _immediate_today(built: Built, sc: Scenario) -> list[list[int] | None]:
    """`_evaluate_immediate_plan`'s decision toward `min_units` and toward `desired_units`:
    `[slot, granted, charged]`, or None when `req` cannot be admitted at once."""
    out: list[list[int] | None] = []
    for desired in (False, True):
        plan = built.alloc._evaluate_immediate_plan(
            _request(sc),
            require_desired=desired,
            higher_waiters=built.alloc._waiters,
            now_mono=BASE,
        )
        out.append(None if plan is None else [plan[0]["slot"], plan[1]["kv"], plan[2]["kv"]])
    return out


# --- golden -------------------------------------------------------------------------------------


async def _regenerate() -> None:
    rng = random.Random(SEED)
    cases = []
    while len(cases) < N_SCENARIOS:
        sc = _gen_scenario(rng)
        built = await _build(sc)
        if built is None:
            continue
        try:
            cases.append(
                {
                    "scenario": sc,
                    "valid": _valid_mask_today(sc, built, _request(sc)),
                    "immediate": _immediate_today(built, sc),
                }
            )
        finally:
            await _teardown(built)
    GOLDEN.write_text(
        json.dumps({"seed": SEED, "cases": cases}, separators=(",", ":"), sort_keys=True) + "\n"
    )


async def _cases() -> list[dict[str, Any]]:
    if UPDATE:
        await _regenerate()
    return list(json.loads(GOLDEN.read_text())["cases"])


async def _plan_of(built: Built, sc: Scenario) -> tuple[str, int | None]:
    """Run the planners as `_dispatch_waiters` would: ("immediate", plan) or ("reclaim", plan|None)."""
    alloc, leases = built.alloc, built.leases
    req = _request(sc)
    desired = sc["req"]["desired"]
    immediate = alloc._evaluate_immediate_plan(
        req, require_desired=desired, higher_waiters=alloc._waiters, now_mono=BASE
    )
    if immediate is not None:
        assigned, granted, _ = immediate
        unit = assigned["slot"]
        target = req.scalar_demands[0].desired_units if desired else req.scalar_demands[0].min_units
        assert target <= granted["kv"] <= req.scalar_demands[0].desired_units
        was_free = alloc._unit_pools["slot"].units[unit].state == "available"
        return "immediate", (0 if was_free or req.unit_demands[0].pinned_unit is not None else None)
    pre = sc["req"]["pre"]
    ok, evicts, victims, _ = alloc._plan_reclaim_or_preempt(
        req,
        target_desired=desired,
        include_hard_abort=pre,
        include_graceful_yield=pre and sc["req"]["gy"],
        higher_waiters=alloc._waiters,
        now_mono=BASE,
    )
    if not ok:
        return "reclaim", None
    victim_slots = frozenset(u for u, lv in leases.items() if lv in victims)
    return "reclaim", mask_of(frozenset(u for _, u in evicts), victim_slots)


async def _replay() -> list[tuple[Scenario, int, str, int | None]]:
    out = []
    for case in await _cases():
        sc = case["scenario"]
        built = await _build(sc)
        assert built is not None, f"scenario no longer materializes: {json.dumps(sc)}"
        try:
            kind, plan = await _plan_of(built, sc)
        finally:
            await _teardown(built)
        out.append((sc, case["valid"], kind, plan))
    return out


def test_golden_covers_every_outcome() -> None:
    cases = json.loads(GOLDEN.read_text())["cases"]
    assert len(cases) == N_SCENARIOS
    masks = [c["valid"] for c in cases]
    assert sum(1 for m in masks if m == 0) >= 50  # infeasible
    assert sum(1 for m in masks if m & 1) >= 50  # feasible with no eviction or preemption
    assert sum(1 for m in masks if m and not m & 1) >= 30  # feasible only by reclaim
    assert (
        sum(1 for m in masks if m and min(_victim_count(p) for p in range(64) if m >> p & 1)) >= 5
    )
    modes = [s["mode"] for c in cases for s in c["scenario"]["slots"]]
    for mode in ("evicting", "releasing", "quarantined"):
        assert modes.count(mode) >= 40, mode
    assert sum(1 for c in cases if not c["scenario"]["req"]["pre"]) >= 50
    assert sum(1 for c in cases if c["scenario"]["proven"]) >= 400
    immediate = [r for c in cases for r in c["immediate"] if r is not None]
    assert len(immediate) >= 150
    assert sum(1 for r in immediate if r[2] > r[1]) >= 10  # warm reuse charged at its peak
    drained = [
        c["valid"]
        for c in cases
        if any(s["mode"] in ("evicting", "releasing") for s in c["scenario"]["slots"])
    ]
    assert sum(1 for m in drained if m) >= 30  # feasible once a drain completes


def _check_immediate_invariants(
    built: Built, sc: Scenario, *, desired: bool, decision: list[int] | None
) -> None:
    """Independent safety check on an immediate admission decision (reserves, peak, pins, backfill)."""
    if decision is None:
        return
    u, granted, charged = decision
    alloc = built.alloc
    req = _request(sc)
    ud = req.unit_demands[0]
    sd = req.scalar_demands[0]
    up = alloc._unit_pools["slot"]
    sp = alloc._scalar_pools["kv"]
    assert u in SLOTS
    assert ud.pinned_unit is None or u == ud.pinned_unit
    slot = up.units[u]
    assert slot.state in ("available", "cached")
    warm = slot.state == "cached"
    old = slot.scalar_charge if warm else 0
    if warm:
        assert alloc._unit_is_cache_compatible(slot, ud, req)
        assert old == 0 or up.spec.proven_inplace_peak_bound
    target = sd.desired_units if desired else sd.min_units
    assert target <= granted <= sd.desired_units
    assert charged == max(old, granted)

    u_tot, u_cls0 = alloc._unit_charges("slot")
    u_cls = dict(u_cls0)
    if warm and slot.owner_class is not None:
        u_cls[slot.owner_class] = max(0, u_cls.get(slot.owner_class, 0) - 1)
    u_cls[req.scheduling_class] = u_cls.get(req.scheduling_class, 0) + 1
    assert alloc._check_post_grant_reserves(
        capacity=len(up.units),
        reserves=up.reserves_by_class,
        total_post=u_tot if warm else u_tot + 1,
        class_post=u_cls,
        caller_class=req.scheduling_class,
    )

    s_tot, s_cls0 = alloc._scalar_charges("kv")
    s_cls = dict(s_cls0)
    if warm and slot.owner_class is not None and old > 0:
        s_cls[slot.owner_class] = max(0, s_cls.get(slot.owner_class, 0) - old)
    s_cls[req.scheduling_class] = s_cls.get(req.scheduling_class, 0) + charged
    assert alloc._check_post_grant_reserves(
        capacity=sp.spec.capacity,
        reserves=sp.reserves_by_class,
        total_post=(s_tot - old) + charged,
        class_post=s_cls,
        caller_class=req.scheduling_class,
    )

    if alloc._waiters:
        excl = frozenset({("slot", u)}) if warm else frozenset()
        ok, pins, backfill = alloc._higher_waiter_constraints(
            req, alloc._waiters, BASE, exclude_cached_units=excl
        )
        assert ok
        assert u not in pins.get("slot", ())
        if "kv" in backfill:
            assert charged <= backfill["kv"]


async def test_immediate_plan_matches_golden() -> None:
    """Immediate admission is frozen as characterized at generation and satisfies safety invariants."""
    changed = []
    for case in await _cases():
        sc = case["scenario"]
        built = await _build(sc)
        assert built is not None, f"scenario no longer materializes: {json.dumps(sc)}"
        try:
            now = _immediate_today(built, sc)
            for desired, decision in zip((False, True), now, strict=True):
                _check_immediate_invariants(built, sc, desired=desired, decision=decision)
        finally:
            await _teardown(built)
        if now != case["immediate"]:
            changed.append((case["immediate"], now, sc))
    assert not changed, "\n".join(
        f"{was} -> {now}: {json.dumps(sc)}" for was, now, sc in changed[:5]
    )


def _victim_rank(sc: Scenario, u: int) -> tuple[int, int]:
    """Preemption preference: a `hard_abort` victim before a `graceful_yield` one (it stops at
    once), then the least important (highest `base_priority` number)."""
    slot = sc["slots"][u]
    return (0 if slot["pol"] == "hard_abort" else 1, -slot["bp"])


def _dominated(sc: Scenario, valid: int, plan: int) -> bool:
    """True iff another valid plan with as many victims has victims at least as preferable,
    victim by victim, and strictly more preferable for at least one."""
    mine = sorted(_victim_rank(sc, u) for u in SLOTS if plan >> (3 + u) & 1)
    for other_plan in range(64):
        if not valid >> other_plan & 1 or _victim_count(other_plan) != len(mine):
            continue
        other = sorted(_victim_rank(sc, u) for u in SLOTS if other_plan >> (3 + u) & 1)
        if other != mine and all(o <= m for o, m in zip(other, mine, strict=True)):
            return True
    return False


async def test_planned_reclaim_is_valid_minimal_and_preempts_least() -> None:
    bad = []
    for sc, valid, kind, plan in await _replay():
        if plan is None:
            continue
        if kind == "immediate":
            if not valid & 1:
                bad.append(("immediate admission without a valid empty plan", sc))
            continue
        if not valid >> plan & 1:
            bad.append(("invalid plan", sc))
        elif any(valid >> (plan & ~(1 << b)) & 1 for b in range(6) if plan >> b & 1):
            bad.append(("redundant eviction or victim", sc))
        elif _victim_count(plan) > min(_victim_count(p) for p in range(64) if valid >> p & 1):
            bad.append(("more victims than needed", sc))
        elif _dominated(sc, valid, plan):
            bad.append(("a more preferable victim was available", sc))
    assert not bad, "\n".join(f"{why}: {json.dumps(sc)}" for why, sc in bad[:5])


async def test_planner_finds_a_plan_whenever_one_exists() -> None:
    missed = [
        sc
        for sc, valid, kind, plan in await _replay()
        if kind == "reclaim" and plan is None and valid
    ]
    assert not missed, f"{len(missed)} missed, e.g. {json.dumps(missed[0])}"

# Post-Mortem: The `PriorityResourceAllocator` 16-Pass Audit Loop (`AUD`–`REA15`)

> **Date:** December 22, 2026  
> **Scope:** `a1e2400..5859a22` (Initial Audit + Fresh-Eyes Re-Audits 1–15, ending in `EXIT RECOMMENDED` on `1725b11` / `5859a22`)  
> **Signed-Off Baseline:** `origin/main` @ `5859a22` (`1058 passed`, `ruff` clean, `0` Critical / `0` High / `0` Medium)  
> **Related Docs:** [OUTSTANDING_ISSUES.md](OUTSTANDING_ISSUES.md) · [REMAINING_WORK.md](REMAINING_WORK.md) · [ARCHITECTURE.md](ARCHITECTURE.md)

---

## 1. Executive Summary

Between `07dda2b` and `5859a22`, the pre-Phase-3 fresh-eyes audit ran **16 consecutive passes** (Initial Audit + Re-Audits 1–15), producing **15 code-fix commits**, **15 new test files (`13,183` lines)**, and growing [`src/cat_ai/runtime/resource_allocator.py`](../src/cat_ai/runtime/resource_allocator.py) from **`3,020` to `5,313` lines (+76%)**.

While the final state is verified rock-solid (`0` breaches across `3,550+` adversarial oracle/stress trials), **Passes 7–14 degraded into a classic review-testing loop**. The audit split cleanly into three distinct phases:

1. **Passes 0–2 (`AUD`–`REA2`) — High-Value System Integration Fixes:** Caught real `High` and privacy/occupancy bugs across 10 production files ([`deliberation.py`](../src/cat_ai/runtime/deliberation.py), [`perception_turn.py`](../src/cat_ai/runtime/perception_turn.py), [`planner.py`](../src/cat_ai/executive/planner.py), [`consolidator.py`](../src/cat_ai/memory/consolidator.py), [`inference_queue.py`](../src/cat_ai/runtime/inference_queue.py), [`resource_allocator.py`](../src/cat_ai/runtime/resource_allocator.py)). Every file outside `resource_allocator.py` has been clean since Pass 2.
2. **Passes 3–6 (`REA3`–`REA6`) — Genuine Concurrency & Privacy Hardening:** Localized to `resource_allocator.py`, catching real single-pool concurrency hazards (task-cancellation KV restoration, warm-reused inherited `scope_tags`, phantom post-restart `"releasing"` leases, external `abort_event` aliasing, `prefer_full` backfill theft).
3. **Passes 7–14 (`REA7`–`REA14`) — The Heuristic-Patching Loop:** Eight consecutive passes (+`1,160` lines in `resource_allocator.py`) almost entirely chasing interacting edge cases inside three planning methods (`_higher_waiter_constraints`, `_evaluate_immediate_plan`, `_plan_reclaim_or_preempt`) — mostly triggered by synthetic multi-pool + aged-waiter combinations unreachable on `cat-ai`'s real 3-slot `llama-server` workload.

> [!IMPORTANT]
> **Core Diagnosis:** We tried to solve a small, coupled constraint-satisfaction problem using **stacked greedy heuristics plus reactive post-hoc patching**, inside an audit loop with **no architectural circuit breaker**, and only introduced a brute-force subset oracle in Pass 13 instead of Pass 3.

---

## 2. Empirical Timeline & Line-Count Growth

```mermaid
xychart-beta
    title "resource_allocator.py Line Count Across Audit Passes"
    x-axis ["Base", "A0", "R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "R9", "R10", "R11", "R12", "R13", "R14"]
    y-axis "Lines of Code" 2800 --> 5500
    line [3020, 3092, 3247, 3500, 3813, 4038, 4049, 4153, 4211, 4408, 4569, 4755, 4847, 4929, 5270, 5313]
```

| Phase | Commits | Passes | Prod Files Touched | `resource_allocator.py` Delta | Dominant Bug Class |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **A. System Integration** | `af3feba`..`c267fee` | Audit 0 – Re-Audit 2 | 10 files | `3,020 → 3,500` (+480) | Missing KV occupancy reporting, HTTP timeout cleanup, privacy wipe bypasses, fail-closed `validate_context` |
| **B. Async Lifecycle** | `2002fce`..`f0c0a45` | Re-Audit 3 – Re-Audit 6 | 1 file (`resource_allocator.py`) | `3,500 → 4,153` (+653) | Cancellation safety, inherited warm `scope_tags`, `"evicting"`/`"releasing"` races, `abort_event` isolation, `H4` cause order |
| **C. Heuristic Patch Loop** | `a076c22`..`1725b11` | Re-Audit 7 – Re-Audit 14 | 1 file *(+3 format/filter lines in `a076c22`)* | `4,153 → 5,313` (+1,160) | Coupled pin/reserve/backfill/`prefer_full`/warm-exclusion heuristic interactions *(+ 1 real CPython `id(task)` GC bug, `REA11-03`)* |

### The Fix-Induced Causal Chain in Phase C

Each local heuristic patch in Passes 6–12 closed its reported reproducer while introducing or exposing the next layer's mismatch:

```mermaid
flowchart TD
    R6["REA6-03: prefer_full backfill guard"] --> R7["REA7-01: Aged lower-class starves ClassReserve"]
    R7 --> R8["REA8-01/02: Aged pin blocks reserve & warm double-counting"]
    R8 --> R9["REA9-01/02: Cached/preemptible reserve holders & warm_only_mode"]
    R9 --> R10["REA10-01/02: _post_check needs unit usability & victim reconciliation"]
    R10 --> R11["REA11-01/02/04: Asymmetric gating, multi-pin clearance, over-eviction"]
    R11 --> R12["REA12-01/02/03: Axis-excess cache filter, k-victim order, bystander pins"]
    R12 --> R13["REA13-01..04: Reserve-bound has_usable, monolithic tiers, immutable pins, baked Step 1/2"]
    R13 --> Redesign["9b08570 + 1725b11: Pure validator + clean-baseline search + brute-force oracle"]
    Redesign --> Exit["Re-Audit 15: EXIT RECOMMENDED (0C / 0H / 0M / 1L)"]
```

Notice the inflection point: the loop did **not** converge through smaller patches. It only converged once `9b08570` (`REA13`) stopped patching `_post_check()` on top of Step 1/2 and replaced reconciliation with a single pure `_evaluate_candidate_plan()` predicate + clean-baseline bounded search (`math.comb(n, k) <= 64`) + fixed-point pruning, verified against a brute-force subset oracle.

---

## 3. Five Root Causes of the Loop

### RC1 — Solving a Coupled Constraint Problem with Layered Greedy Heuristics
`_plan_reclaim_or_preempt()` evolved into a two-stage design where:
1. An **optimistic pre-check** estimated what *might* become legal if the caller cleared every evictable cache and preemptible lease;
2. **Greedy Step 1 & Step 2** eagerly mutated `idle_to_evict` and `leases_to_preempt` per pool;
3. A **reactive `_post_check()`** tried to verify the final plan with zero optimism and then tack on `extra_evicts` / `extra_leases` when the optimistic estimate disagreed with reality.

Because Step 1/2's tentative choices stayed baked into the plan, fixing any mismatch in `_post_check()` could not undo a suboptimal or soft-pinned Step 1/2 choice — producing `REA10-01`, `REA10-02`, `REA11-02`, `REA12-02`, `REA12-03`, and `REA13-04`. The same pattern persists on a smaller scale in `_evaluate_immediate_plan()`'s `ordered_uds` + `later_warm_tentative` + `_warm_headroom_key` + `deferred_uds` stack (`REA9-02`, `REA10-04`, `REA11-05`, `REA12-04`, `REA13-05`, `REA14-04`, `REA15-01`).

### RC2 — Over-Generalizing Ahead of Real Runtime Requirements (YAGNI Breach)
`cat-ai`'s real `llama-server` scheduler (`InferenceQueue`) manages **one coupled pool (`slot` + `kv`) with 3 slots**. Because `PriorityResourceAllocator` was designed up front as a generic N-pool vector allocator, auditors properly tested it as a generic N-pool vector allocator. Roughly half of the findings in Passes 8–15 (multi-pool warm ordering, cross-pool immutable pin chains, secondary-pool soft-pin poisoning, 3-pool 6-permutation symmetry, `k = 2` vs `k = 1` cross-pool victims) only occur with 2–3 simultaneous coupled pools under aged waiters. We paid the engineering complexity of an N-pool SMT solver for a 1-pool runtime.

### RC3 — Non-Monotone Interactions Between Five Scheduling Rules
Five independently reasonable requirements interacted non-monotonically:
- `H2` priority aging (`effective_queue_priority` vs immutable `base_priority`),
- `P2-C3` disjoint `ClassReserve`s that override aged lower-class waiters' pins,
- `REA4-02` non-starvation for `preempt_lower_priority=False` waiters (making idle caches behave like non-preemptible blocks),
- `H3` `prefer_full` reachability thresholds (`REA14-02`, where clearing one lease can discontinuously *tighten* another waiter's backfill ceiling),
- Asynchronous `"evicting"` / `"releasing"` draining states (`REA4-03`, `REA14-01`).

In a hand-rolled greedy planner, every pairwise boundary between these five rules had to be discovered empirically one pass at a time.

### RC4 — Adversarial Audit Loop Without a Circuit Breaker
Fresh-eyes read-only auditors are deliberately incentivized to find any violation of the stated exit bar (`0` invariant-touching Mediums). Without a **circuit breaker** on the fixing side, each `HOLD` triggered an automatic minimal local patch + immediate next audit pass — optimizing for "close today's 3 reproducers" rather than stepping back at Pass 8 or Pass 9 to ask *"why is this one file still generating 3 invariant Mediums every single pass?"*

### RC5 — Late Adoption of a Brute-Force Oracle
For `n <= 6` slots, checking **every** subset of idle caches and active victims takes milliseconds in Python. Yet for Passes 3–12 we wrote bespoke unit tests for individual counterexamples instead of testing `_plan_reclaim_or_preempt()` against a 50-line brute-force subset oracle. Once we introduced brute-force oracle fuzzing in Passes 13–14, every remaining mismatch (`REA13-04`, `REA14-02`, `REA14-03`, `REA14-04`) surfaced in seconds instead of trickling out over more audit passes.

---

## 4. What Worked Well (Keep Doing This)

- **Passes 0–6 paid for themselves many times over:** `AUD-01..06`, `REA-01..05`, `REA3-01`, `REA4-01`, `REA4-05`, `REA6-01`, `REA6-02`, and `REA11-03` (`WeakKeyDictionary` for CPython `id(task)` GC recycling) were real, subtle security/concurrency bugs that ordinary unit tests missed.
- **Pre-fix non-triviality verification:** Running every new regression suite against the parent commit in an isolated `/tmp` archive caught weak tests early (`test_rea8_02c`, `test_rea11_03` / `REA12-05`) and proved every fix actually closed its defect.
- **Zero boundary drift across 16 passes:** Pure security/runtime separation, turn-lane isolation, worker toolset isolation, zero test hooks in `src/cat_ai/`, and `pytest -W error` stayed 100% green throughout (`1058 passed`).

---

## 5. Process & Engineering Guardrails for Phase 3+

1. **The 3-Pass Circuit Breaker (Hard Rule):** If **3 consecutive audit passes** localize findings to the same module or algorithm, **stop patching**. Pause, notify the user, diagnose the underlying representation/architecture flaw, and decide whether to redesign, simplify scope, or accept a bounded invariant before running another audit pass.
2. **Pure Validator + Bounded Search Over Greedy-Plus-Patch:** Whenever a scheduler, router, or policy engine operates over a small discrete set (e.g., `<= 8` slots, channels, or speakers), define **one pure ground-truth validity function** first and search cleanly over candidates (with a simple fallback only above the small bound) rather than mutating greedy state and patching afterward.
3. **Oracle-First Verification:** For any stateful allocator or policy module, write a randomized brute-force oracle test **during initial implementation** (before the first audit) to catch whole classes of edge cases in one shot.
4. **Scope Generality to Real Workloads (YAGNI):** Keep interfaces extensible (e.g., `PriorityResourceAllocator`'s `UnitPoolSpec`/`ScalarPoolSpec` abstractions), but do not build complex multi-pool optimization heuristics until a second real pool exists. Failing closed cleanly on unexercised multi-pool edge cases is better than adding 1,000 lines of heuristic code.
5. **Calibrate Audit Severity Against Production Reachability:** Distinguish defects reachable on the actual shipped runtime topology (`Profile A/B`) from synthetic multi-pool heuristic-completeness gaps so non-blocking edge cases go to backlog instead of blocking milestone exit.

---

## 6. Deferred Cleanup Note for [`resource_allocator.py`](../src/cat_ai/runtime/resource_allocator.py)

The current implementation is **signed off (`EXIT RECOMMENDED`) and intentionally left untouched** so we do not invalidate Pass 15's verification for zero immediate runtime gain. If/when Phase 3+ introduces a second managed resource pool or modifies scheduling semantics, two cleanups are ready with the full `tests/test_audit_rea*.py` suite + deterministic brute-force oracle ([`tests/test_resource_allocator_oracle.py`](../tests/test_resource_allocator_oracle.py)) as a safety net:
- Collapse greedy Step 1 / Step 2 (`L2445–L2851`) directly into the clean-baseline solver in `_plan_reclaim_or_preempt()` (~450–500 lines removed).
- Replace `later_warm_tentative` / `_warm_headroom_key` in `_evaluate_immediate_plan()` with a bounded warm-candidate backtrack (`prod <= 64`, closing `REA15-01` and simplifying ~100 lines).

### 6.1 Completed cleanup (2026-12-22): narrow to the production shape, then rewrite the planners

The cleanup was completed without waiting for a second pool (approved option C), closing `REA15-01` by construction:

1. **Production-shape oracle.** [`tests/test_resource_allocator_prod_oracle.py`](../tests/test_resource_allocator_prod_oracle.py) builds 600 seeded scenarios on the real `InferenceQueue` shape: 3 slots, Profile A and glimmer contexts, production reserves and priorities, `evicting` / `releasing` / `quarantined` slots, and `preempt_lower_priority=False` callers. It brute-forces every evict/preempt plan and checks the planner's plan is valid, minimal, takes the fewest victims, and never preempts a more important lease when a less important one would do. On today's code it finds 3 incomplete cases, all at the same early return in `_plan_reclaim_or_preempt` (`not step_valid and not has_lower_cls_hw`): a request waits although a valid plan exists. That is a delay, not a safety issue. The test pins them as `KNOWN_MISSES`. Replayed on the parents of the REA7–REA14 fixes, the oracle fails every one of them.
2. **Narrowed API.** `AllocationRequest` now requires exactly one `UnitDemand` and one `ScalarDemand`, every unit pool needs `coupled_scalar_pool`, and the scalar demand must name the unit pool's coupled pool. Tests that only exercised other shapes were deleted (22 functions: REA01, REA2-03b/06a/06b, REA7-02, REA9-02/03, REA10-01b/03/04, REA11-05, REA12-03b/04, REA13-02/03b/03c/05, REA14-03a/03b/04a/04b, plus the two cross-pool tests of the first oracle). Tests that used an uncoupled `gate` / `aux` pool only to keep a waiter queued were rewritten to keep it queued by a production mechanism (a slot still `releasing`, a held pinned slot, a KV shortfall, a slot reserve). Each rewritten test passes today and fails on its pre-fix parent: REA14-01a/01b/02a/02b and REA13-03a/04b were reachable in production. REA12-01b was deleted: in the production shape an aged waiter that the freed slot cannot help cannot arise, so the bug was not reachable.
3. **Planner rewrite.** `_plan_reclaim_or_preempt` (1,250 lines of greedy steps, a clean-baseline solver and fixed-point pruning) is now about 120 lines plus a 120-line pure validator, `_reclaim_plan_is_valid`. It enumerates every plan (at most 2³ on 3 slots, capped at `_MAX_RECLAIM_PLANS`) in an explicit total order (fewest victims; `hard_abort` and least important victims first; keep the caller's own warm cache; fewest evictions; same-class, larger, least recently used caches first) and returns the first valid one. A caller that may not preempt is limited to its own pinned cache inside the planner rather than by a second filter in the dispatcher. The oracle's three known misses are gone. The golden file was regenerated because two scenarios no longer build once queued waiters stop missing plans: the 598 scenarios in both files kept identical masks. Dead multi-unit and multi-pool code went with it: uncoupled scalar charges, the multi-unit late-race sweep in `release()`, and three helpers nothing called. Three tests changed expectations where the old planner had missed a valid plan (REA4-02a, REA11-01a: the backfiller now evicts the idle cache and gets in), and REA9-01e was added. The other two planners followed, each checked by a differential fuzz against the previous code (zero differences over 168,000 immediate-plan calls and 125,000 fairness calls):

4. **Immediate admission.** `_evaluate_immediate_plan` (420 lines of multi-demand deferral, tentative warm slots and a final re-check) is now about 110 lines for one slot: candidates sorted by soft pin then `_score_immediate_unit_candidate`, and the first one that keeps the unit reserves, the warm transition peak and the KV reserves within the backfill bound wins. The production oracle now also freezes its decisions (slot, grant, charge) for every scenario. While building that it emerged that the oracle had assumed `proven_inplace_peak_bound=False`, while both `config/models.yaml` profiles set it to `True` (verified live), so warm reuse, the main production path, was never exercised; the generator now varies it (75 % proven), along with `preferred_unit` and production-style affinity keys, and the golden file was regenerated with the pre-rewrite code. REA9-01f covers the soft-pin preference among free slots.
5. **Fairness & dead-parameter removal.** `_higher_waiter_constraints` (350 lines) and `_req_lacks_own_reserve` were simplified for the one-slot-per-request shape: the immutable-pin fixed point is a single check, the scalar-only FIFO block was unreachable, and the nested demand loops collapse. Once `_plan_reclaim_or_preempt` validated concrete `(evicts, victims)` plans instead of speculative caller-optimism prefixes, the unused `caller_preempt_policies`, `caller_can_evict_cached`, `caller_immutable_pins`, and `caller_priority` parameters were removed from `_higher_waiter_constraints`, `_req_lacks_own_reserve`, `_lease_is_non_preemptible_for`, and `_non_preemptible_{scalar,unit}_usage_by_class`, and `_evaluate_immediate_plan` gained the missing pool filter on `ahead` so waiters on an unrelated `(slot, kv)` pool pair cannot leak into `lower_class_ahead`.

`resource_allocator.py` is down from 5,331 lines to 3,684.

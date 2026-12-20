# Phase 2 Refactor — C0 Baseline Record & Branch-Difference Inventory

**Plan:** [phase2_runtime_refactor_plan.md](phase2_runtime_refactor_plan.md), step C0 (tests only)  
**Status:** In progress. This inventory and the tests listed in §5 are done; residual gaps are listed in §6, and §8 records the C8 starting point (updated for C1–C7).  
**Line numbers** refer to the baseline revision below, not to later locations.

## 1. Baseline record

| Item | Value |
| :--- | :--- |
| Revision | `a41093902c46015ff007570c36d73126d8cb5e5d` (`main`, clean) |
| Interpreter / platform | CPython 3.14.10, Linux x86_64, SQLite 3.55.0 |
| Key dependencies | pydantic 2.14.4, httpx 0.29.0, httpcore 1.0.9, aiosqlite 0.22.1, sqlite-vec 0.1.9, fastembed 0.10.0, pytest 9.2.0, pytest-asyncio 1.5.0, ruff 0.17.8 |
| Baseline suite | `462 passed` under `.venv/bin/pytest -W error -q`; `ruff check src tests` clean |
| With C0 tests | `523 passed, 13 xfailed` (all xfails strict); `ruff check src tests` clean |
| Line coverage (statements) | `engine.py` 1625/2012 (81%) at baseline → 1642/2012 after C0 part 1 (not re-measured since; branch coverage below is the tracked figure); `privacy.py` 899/1015 (89%) |
| Branch coverage before C0 (the 462 pre-C0 tests; `tools/branch_coverage.py --ignore-glob='tests/test_c0_*'`) | `engine.py` 1789/2984 (60.0%; 63.7% excluding compiler-generated `__annotate__`); `privacy.py` 752/1118 (67.3%; 70.0%). An earlier draft of this row gave 1827 for `engine.py`, measured after some C0 tests had been added. |
| Branch coverage at C0 close (`tools/branch_coverage.py`) | `engine.py` 1881/2984 (63.0%; 66.5% excluding `__annotate__`); `privacy.py` 765/1118 (68.4%; 71.2%). Untaken arms: `_handle_worker_completed` 259 → 212, `_handle_perception_and_executive` 215 → 190, `sweep_expired_retention` 223 → 210 |

Line coverage overstates protection of the guard paths: most untaken branch arms are individual disjuncts of fail-closed `or` chains (`aborted or turn_abort.is_set() or any_parent_fenced(...)`). Before C0, the largest gaps were `_handle_worker_completed` (259 untaken arms), `_handle_perception_and_executive` (215) and `sweep_expired_retention` (223).

## 2. Duplicated regions

| Region | Copies (baseline lines) |
| :--- | :--- |
| **A. Post-deliberation block** (observe-only → escalate/recall deferral → commitment isolation → `_apply_goal_ops` → watch proposals) | A1 Pass 1 `engine.py:2512–2631`; A2 after thinking escalation `2680–2783`; A3 after recall escalation `2924–3026` |
| **B. Second-pass orchestration** (deliberate → abort/fence check → trace → block A) | B1 thinking escalation `2633–2783`; B2 recall escalation `2787–3026` |
| **C. Commitment / dispatch / receipt** | C1 foreground `ExecuteToolsOutput` `3056–3252`; C2 foreground tool-free reply `3367–3414`; C3 worker re-entry tools `5305–5501`; C4 worker re-entry tool-free reply `5503–5567` |
| **D. Entity read filter** `_can_read_entity` (nested closure) | D1 `engine.py:2427`; D2 `5094` |

## 3. Reachability finding: goal-bearing branches of A2/A3

Pass 1 defers goal creation for `escalate_think` / `request_more_memory` (H4). B1 runs only when the current output is `EscalateThinkOutput`, and B2 only when it is `RequestMoreMemoryOutput`. So in the normal flow, **`active_goal` is always `None` and `goal_created_here` is `False` inside A2 and A3**, which makes every branch there that reads them unreachable:

- A2/A3 observe-only: `active_goal_id=active_goal.goal_id if active_goal is not None else None` always yields `None`; the "complete goal created here" block (`2698–2705`, `2942–2949`) never runs.
- B1/B2 fence sets `esc_fence_ids` / `mem_fence_ids` reduce to `broad_source_ids`; `existing_goal=active_goal` passes `None`.

**Exception — new defect R-ISO1.** `_isolate_durable_commitment_if_needed` (`3571–3648`) returns the restricted re-deliberation's output **without re-dispatching its stance**. If the restricted pass returns:

- `observe_only`: A1 continues into `_apply_goal_ops` and creates a goal, contradicting A1's own rule "Never create a new GoalRecord on ObserveOnlyOutput". No later branch completes it, so an **orphaned `active` goal** (with summary) stays in RAM and SQLite and appears in later `active_goals_block`s.
- `escalate_think` / `request_more_memory`: a goal is created **before** the second pass (contrary to H4), and A2/A3's goal-bearing branches become reachable. With a deeper `observe_only`, the goal is created and then marked `completed`.

Both cases are reproduced as strict xfails (`test_r_iso1_*` in `tests/test_c0_known_defects.py`). The duplicate `if clean_res.aborted:` branch at `3638–3641` returns the same value on both arms (harmless). **Disposition:** recorded in plan §4; **fixed in C2** by dispatching the restricted pass's stance through the same block A as a fresh Pass-1 output. With the fix, the goal-bearing branches of A2/A3 (observe-only completion, `existing_goal=active_goal`, the B1/B2 goal fence IDs) are again unreachable except through concurrent status races, so C5+ extraction can treat `active_goal` as `None` on entry to A2/A3 (keep the defensive code until the shared helper lands).

**New defect R-WK1: stranded `awaiting_worker` goals.** The goal moves to `awaiting_worker` by CAS before the ack is emitted (`3279`). Three fail-closed exits then drop the work but leave the goal's status unchanged:

- an audience-revision change between the ack emit and job submission: the pre-submit re-check at `3329` returns without submitting;
- an audience-revision change while the worker runs: `_handle_worker_completed` returns at `4944`;
- an audience-revision change during the re-entry executive call: `_goal_still_active_for_reentry()` aborts.

In each case the goal stays `awaiting_worker` with no active job. No code path moves a goal out of `awaiting_worker` without a `worker_completed` event: no sweep, no timeout, and no restart recovery (`goal_overdue` is declared in `schemas/perception.py` but has no producer). The person heard "On it." and nothing follows. The goal also stays in `ACTIVE_GOAL_STATUSES`, so it keeps appearing in `active_goals_block`. Cancellation and purge on the same paths do end the goal correctly (`cancelled`). Pinned as baseline by `test_c0_ack_roster_change_before_submit_strands_goal` and `test_c0_worker_roster_change_during_{job,reentry}_strands_goal` (reversed in C3 as `..._releases_goal`). **Disposition:** recorded in plan §4; fixed in C3 per decision D-I: CAS back to `active` with a version bump at each exit and on load, no notification this phase (private owner notice deferred to `REMAINING_WORK.md` §4). C3 reverses the three pins into regressions.

## 4. Difference table

Classification: **I** intentional · **U** unobservable (dead or no effect; safe to merge) · **D** suspected defect · **A** architect decision required.

### 4.1 Block A copies (A1 / A2 / A3)

| Dimension | A1 | A2 | A3 | Class | Evidence / note |
| :--- | :--- | :--- | :--- | :---: | :--- |
| `safe_default_summary` update in escalate/recall branch | yes | yes | **no** | U | The A3 value only feeds the fallback clarify, which never reads it. Pinned: `esc_then_respond` / `esc_then_rmm_then_respond` keep "C0 esc summary"; `rmm_then_respond` keeps "C0 rmm summary". |
| Observe-only `active_goal_id` | `None` | goal-or-`None` | goal-or-`None` | U (R-ISO1 aside) | §3. |
| Observe-only completes a goal created this turn | n/a | yes | yes | U (R-ISO1 aside) | §3. |
| `commitment_ephemeral` before isolation | computed with `broad_is_ephemeral` | inherited from A1 | inherited | I | Recomputed after isolation in all copies with `broad_is_ephemeral and not commitment_isolated`. |
| `_apply_goal_ops(existing_goal=...)` | omitted | `active_goal` | `active_goal` | U | Always `None` outside R-ISO1. |
| Isolation `budget` argument | `budget` | `deep_budget` | `reentry_budget` | I | Restricted pass reuses the active pass's thinking budget. |
| Fence set after isolation | `broad_source_ids` | `esc_fence_ids` | `mem_fence_ids` | U | Equal to `broad_source_ids` outside R-ISO1; A3's `broad_source_ids` are the *recomputed* post-recall IDs. |
| Inputs to isolation (`broad_bundle`, `commitment_bundle`) | Pass-1 bundles | Pass-1 bundles | **rebuilt** post-recall bundles | I | Recall adds fragments; the bundles must be rebuilt. |

### 4.2 Second-pass copies (B1 thinking / B2 recall)

| Dimension | B1 | B2 | Class | Note |
| :--- | :--- | :--- | :---: | :--- |
| Context bundles | reused | rebuilt (`purpose="executive_reentry_memory"`), then label permitted/not-expired check | I | B2's new fragments need fresh labels, taint and exposure IDs. |
| Taint recomputation | no | yes (`compute_turn_taint` + labelled taint) | I | B1 adds no inputs. |
| Audience-revision checks | none before deliberation (relies on stream abort via `configure_stream`) | before and after `escalate_recall` | A | B1 depends on `_abort_stream_turns` firing on every revision bump; B2 checks explicitly. A merged helper should keep the explicit check (fail-closed either way). |
| Thinking budget | `thinking_budgets["complex"]` (768) | `select_thinking_budget(..., is_reentry=True)` | I | |
| `recalled_snippets` cap | `[:8]` | `[:14]` | I | B2 adds up to 6 fragments. |
| `extra_note` | "Deeper pass requested (...)" | none | I | |
| Trace stage / payload | `executive_escalated_think`; **no** `context_tainted` / `taint_sources` | `executive_reentry_memory`; includes both | D (minor) | Trace schema drift; harmless to enforcement. Decide in C8 whether B1's trace gains the fields (trace content change, not a merge prerequisite). |
| Pass-1 trace extra field `input_trimmed` | — | — | D (minor) | Only `executive_plan` records `input_trimmed`. Same C8 trace-schema decision. |
| Chaining | B1 may be followed by B2 (escalate → request_more_memory → final) | B2 never followed by B1 | I | One turn can make three executive calls (plus restricted passes); each escalation kind is still single-step. Plan wording "one-step escalation" should say "one step per kind". Pinned: `esc_then_rmm_then_*`. |
| Repeated escalation after the second pass | fallback clarify | fallback clarify | I | Pinned: `esc_then_esc_fallback`, `rmm_then_rmm_fallback`, `rmm_then_esc_fallback`, `esc_then_rmm_then_rmm_fallback`. |

### 4.3 Commitment / dispatch / receipt (foreground C1–C2 vs worker C3–C4)

| Dimension | Foreground | Worker re-entry | Class | Note |
| :--- | :--- | :--- | :---: | :--- |
| Goal operations | `_apply_goal_ops`, cancel handles, watch proposals, isolation | none | I | A worker cannot create, continue or cancel goals. |
| Stances handled | all eight | `observe_only`, `execute_tools`, else tool-free | A | `ack_and_work` / `escalate_think` / `request_more_memory` on re-entry fall into the tool-free branch: a streamable reply is emitted, no new worker is dispatched, the goal returns to `active`, and with no reply the worker `summary` is used. A coding worker's `verbatim_block` is delivered with every re-entry reply (including an empty `escalate_think` reply) but is **dropped silently on `observe_only`**, which also marks the goal `completed`. Pinned in `test_c0_worker_reentry_characterization.py`. Confirm intended before C10 shares handlers. |
| Per-call liveness check | `refresh_goal_from_store` only when not `commitment_ephemeral`; status + version | `_goal_still_active_for_reentry()` every call | I | Ephemeral foreground goals have no store row to refresh. |
| Tool-call label | writes: `commitment_label`; reads: broad label | `combine(effective_label, resume_bundle)` for all | I | Workers are untrusted re-entry. |
| Pre-emit re-check (`turn_abort`, fences, audience revision) | **missing** on C1 receipt (L1-P3); C2 checks abort + fence but not revision before emit | present on C3 and C4 | D | L1-P3 (C1); revision is also checked inside `OutputCoordinator.emit`, which R-OUT1 shows is checked only once per emission (C1). |
| Efference label | C1: `receipt_label` if isolated else `_compute_efference_label`; C2: `_compute_efference_label` | `combine(effective_label, resume_bundle)` | D | Foreground uses the lexical-overlap rule (R-IF2, D-G). |
| Goal status after tools | completed if any SUCCEEDED and none UNKNOWN; **cancelled only if `goal_created_here`** and all DENIED/FAILED/CANCELLED; no explicit `awaiting_confirmation` | `awaiting_confirmation` on open confirmations; else completed / cancelled (regardless of origin) / active | A | Foreground `awaiting_confirmation` is set by `MCPRegistry` → `GoalManager.register_confirmation` (`goals.py:1256`), not by the engine; the cancel rule is asymmetric. Record in C8 before sharing. |
| Receipt context | isolated receipt history/recall when `commitment_isolated` | worker block + window | I | |

### 4.4 Entity read filter (D1 / D2)

Both closures call `self.policy.can_read_resource(entity_id, permission_tier=..., speaker_person_id=...)`; D1 computes `_effective_read_tier(...)` for the current speaker, D2 for the goal owner's resolved identity. **I**: centralize in C5 with the tier as an explicit argument, without broadening either. *Done in C5:* both use `SecurityPolicyEngine.entity_read_filter(permission_tier=..., speaker_person_id=...)`, and the tier now comes from `policy.audience_capped_read_tier`.

## 5. C0 tests added (tests only, no `src/` changes)

| File | Contents |
| :--- | :--- |
| `tests/test_c0_known_defects.py` | 13 strict xfails asserting correct behavior: R-ISO1 (×2), L1-P3, R-OUT1, R-IF1, R-IF2, M1-P3, H1-P3 D1/D2 owner guard (×2), D1/D2 sweep (×2), D3, D4. Each was run with `--runxfail` to confirm it fails at its defect assertion, not in setup. (All but M1-P3 are regressions now; D3 since C3, after its recall query stopped carrying the canary into the clean turn's own parse.) |
| `tests/test_c0_facade_contract.py` | `CognitiveEngine.__init__` signature, public methods, public component attributes, shared-instance wiring, single bus subscriptions, and private members existing tests use (compat delegates). |
| `tests/test_c0_turn_characterization.py` | 15 stance / second-pass scenarios with pinned ordered effects and golden prompts; 6 fail-closed guard exits (purge during Pass 1, during the deep pass, during and after `escalate_recall`; roster change during the deep pass and during `escalate_recall`). |
| `tests/test_c0_worker_reentry_characterization.py` | Foreground `ack_and_work` → `CodingWorker` (jailed fixture repo) → `worker_completed` re-entry, for 8 re-entry outcomes (respond, clarify, ask_confirm, observe_only, execute_tools + receipt, escalate with and without `verbatim_block`, ack_and_work), with pinned effects, `verbatim_block` delivery and golden prompts; 6 guard exits (cancel, purge and roster change, each during the worker job and during the re-entry call); claim rejection: 9 mismatched `worker_completed` variants (unknown, malformed or missing job ID; wrong or unsupported worker; wrong goal version, goal or stream; missing goal) are rejected without an executive call and without consuming the job, then the genuine event re-enters once and a duplicate is rejected. |
| `tests/test_c0_foreground_guard_characterization.py` | `ExecuteToolsOutput` batch: unguarded, and cancel or purge between calls (the second call does not run and no receipt is requested); `AckAndWorkOutput` cancel or roster change between ack and submit; `_apply_goal_ops` `continue` by owner (target completed, summary kept), by non-owner (new goal owned by the speaker) and with an unknown handle (new goal); label narrowing on `continue`: under NO_STORE the persisted goal becomes RAM-only and its row is removed (with `respond`, nothing remains), and under PRIVATE_ONLY with the owner as sole audience the goal's visibility narrows durably to `private:alice` with no DM redirect. |
| `tests/test_c0_audience_matrix.py` | One clean owner turn under `private_dm`, `complete_member_list`, `partial_unknown`, NO_STORE, PRIVATE_ONLY in a shared room (redirect to `dm:alice`) and successful restricted-commitment isolation. `execute_tools` (reminder + receipt) runs under all six; `respond` runs under three. Pins effects, delivery target and output label, persisted reminder, STM rows, trace-row count and golden prompts. |
| `tests/test_c0_sweep_characterization.py` | Retention-sweep goal/commitment filtering ahead of C12a, run on a seeded store: goals, actions, confirmations, watches, reminders and efference rows for each owner kind (OWNER, HOUSEHOLD, GUEST, UNTRUSTED, unregistered, none). Also covers record-owner vs goal-owner cross cases, `source_event_id` links, direct derivation edges from untrusted and trusted roots, an executed action (redacted), a two-hop chain, controls, `PurgeReport` counts and idempotence. Fails under a one-tier change to `_PROTECTED_RETENTION_TIERS` or to `_UNEXECUTED_ACTION_STATES`. |
| `tests/c0_effects.py` | Comparison harness: ID-normalized ordered effects (traces + stance, goals, RAM goals, actions, confirmations, watches, emitted text, executive call count) and normalized prompt capture. |
| `tests/golden/c0_turn_prompts.json` | Normalized slot 0 / slot 1 prompts per scenario (system prompts stored once by digest). Regenerate only with `C0_UPDATE_GOLDEN=1` and review the diff. |

**Patch-site checklist for C1–C3.** Any semantic fix to a duplicated region must change, or justify skipping, every copy in §2:

- L1-P3 / guarded emit: C1 receipt emit (`3238`), C2 reply emit (`3400`), the fallback clarify emit (`3037`), the ack emit (`3308`), and C3/C4 (already re-checked; move them to the shared contract).
- R-IF1 goal-block labelling: Pass-1 prompt (`2451`), B1 and B2 (which reuse `goals_block`), isolation re-deliberation (`3613`), receipt (`3132`), worker re-entry (`goals_block` and `5358`). **Done in C2**, plus two sites the list missed: the private-watch DM nudge prompt and the worker receipt prompt. The B2 recall reassembly carries the Pass-1 goal fragments.
- R-IF2 efference label: C1 (`3226`), ack (`3297`), C2 (`3389`). **Done in C2.** Worker, DM nudge, clarify-fallback and isolated-receipt replies record no restrictions; each is then treated as one restriction introduced at its own turn (conservative).
- R-ISO1: A1, A2 and A3 isolation call sites.
- R-WK1 (C3): pre-submit re-check (`3329`), worker-completion audience checks (`4944`, `4946–4950`), re-entry liveness abort (`_goal_still_active_for_reentry`), and goal load on restart. **The list of goal-preserving exits in `_handle_worker_completed` is not complete.** Its other fail-closed returns after the claim (owner mismatch `4917–4922`, admission and visibility `4979–4990`, bundle checks `5056–5062`, fence `5164`) may also strand the goal. C3 must classify each of them as goal-ending, goal-releasing or unreachable. *(Done in C3: the release runs in the outer `finally` of `_handle_worker_completed`, so all of these are goal-releasing unless cancel or purge already ended the goal, which the CAS respects. See the plan's C3 note.)*

### 5.1 Audience matrix observations (baseline, not endorsed)

- **NO_STORE `execute_tools`:** the durable write is blocked and no row of any kind persists, yet the receipt-reply executive call still runs and its text is discarded. The emitted text is the deterministic `Blocked: durable_side_effect_blocked_under_no_store`, a raw reason code. Record both under the budget and UX reviews (§5.2 contract, D-C); neither is an information-flow defect.
- **Isolated commitment label:** in a `partial_unknown` room, ordinary output is labelled `household`, but output after a successful restricted pass is labelled `stream:<room>`. Both are admitted for the audience. Classify it in C2, which owns commitment label provenance, before sharing label computation.
- **Isolated commitment traces:** only the bystander's gate trace and the receipt trace persist; the broad turn's `stage2_full_parse` and `executive_plan` traces are dropped with its NO_STORE label. The executed write needs confirmation because the window is tainted.
- **PRIVATE_ONLY redirect:** the percept's STM row stays on the room stream under `private:alice`, and every derived row, goal, reminder and emission moves to `dm:alice`.

### 5.2 Retention sweep observations (baseline, not endorsed)

- **C12a scope is two stages, not one.** Besides the owner-tier filters at `1378–1511`, a later untrusted-root stage (`2074–2193`) re-evaluates actions and confirmations: every expired root spoken by a GUEST or UNTRUSTED person, or carrying `external_untrusted` or taint, is an untrusted root. Unexecuted actions linked directly to it are wiped even under a protected goal, executed ones are kept with arguments redacted (`retention_expired_untrusted_args`), and its confirmations are deleted unconditionally. Extract both stages in C12a, or record why the second one stays.
- **H1-P3 asymmetry made concrete.** Goals have no untrusted-root rule. A protected owner's goal derived from an expiring guest turn survives with its summary, efference row, goal-attached action, confirmation, watch and reminder. The same owner's action linked directly to that turn is wiped. C3 changes the goal side deliberately; the `PROTECTED_*` rows in the test are the ones expected to move. (Done in C3: they are now `REDACTED_GOALS`, with `two_hop_owner` wiped.)
- **Watches and reminders** survive if either their own owner or their goal's owner is protected, so a protected person's watch on a wiped guest goal survives. Records with no owner, or owned by an unregistered person, are treated as unprotected.

## 6. Residual C0 gaps (deferred, with owners)

- Worker re-entry: research-worker untrusted wrapping (`engine.py:5015`, needs a `web_research` fixture) and the per-call liveness check inside the re-entry tool batch (`_goal_still_active_for_reentry`) are **not covered**. Both are worker-only code that no step changes before C8. Add them in C8, before any commitment/dispatch helper is shared with worker re-entry (recorded in the plan's C8). *(Closed in C8: see §8.4.)*
- `narrow_goal_label` returning `None` on `continue` (`engine.py:5966`) is reachable only through a fence on the commitment label's sources or a CAS failure that lands between the caller's own checks and the narrowing. Both are races already guarded by the turn-abort and fence re-checks; no deterministic producer exists without patching internals. A goal-version change between batch calls likewise has no producer other than cancellation, which is covered.

## 7. C1 output-site inventory (delivery authorization)

Every engine release path goes through `OutputCoordinator`; no adapter is called directly (`main.py` and `sensory/text_sim.py` only register sinks). Since C1, `emit()` builds a `DeliveryAuthorization` (destination, purpose, audience revision, effective label, source IDs, optional abort handle) and re-validates it before **each** sink. `emit_stream_delta()` re-validates its stream registration before each stream sink, not only once per chunk. A failed check stops later sinks and skips the Efference Copy; sinks that already accepted the content are not retracted.

| Line (C1) | Method | Kind | Lifecycle handle passed | Why |
| :--- | :--- | :--- | :--- | :--- |
| `1716`, `1772` | `handle_percept` (cancel / confirmation control replies) | chat | none | Control acknowledgements must not inherit the turn they cancel. |
| `3037` | foreground fallback clarify | chat | `turn_abort` | Turn-owned reply. |
| `3247` | foreground receipt reply (§2 region C1) | chat | `turn_abort` | L1-P3: also an explicit abort/fence check after the receipt trace and the outcome-based goal transition (a CAS that cannot leave a cancelled or purged status), before the reply. |
| `3318` | foreground `ack_and_work` ack | chat | `turn_abort` | Turn-owned; the existing pre-submit re-check still guards job submission. |
| `3411` | foreground tool-free reply (§2 region C2) | chat | `turn_abort` | Turn-owned. |
| `3741`, `3973` | private watch nudges | nudge | none | Own lifecycle; routed to `dm:<owner>`. |
| `4160` | `_deliberate_with_optional_stream` stream deltas | stream | stream `abort_ev` | `turn_abort` is already bridged into the stream abort event. |
| `4394`, `4527`, `4584` | `_handle_forget_request` replies | chat | none | Forget acknowledgements; their own fences apply. |
| `4748` | reminder delivery | reminder | none | Reminder lifecycle (DUE until delivered); SpeechStop text fallback unchanged. |
| `5497`, `5566` | worker re-entry receipt / reply (§2 regions C3 / C4) | chat | `turn_abort` | Goal-registered re-entry abort. |
| `5661`, `5759`, `5800`, `5830`, `5885` | confirmation prompts and shortcut replies | chat | none | Control replies; must not inherit an aborted turn. |

Tests: `tests/test_c1_delivery_authorization.py` (authorized delivery; roster, capture-policy, purge and abort between sinks; pre-dispatch roster, purge, abort and expiry; expiry between sinks; observed-revision binding without an expected revision; per-stream-sink revalidation; SpeechStop between sinks), the L1-P3 and R-OUT1 regressions in `tests/test_c0_known_defects.py`, and the existing cancel-acknowledgement test `tests/test_phase1_v23_pass5_fixes.py::test_pass5_high1_singular_cancel_aborts_live_executive_decode_alice_and_bob` (cancel during a live decode still acknowledges).

## 8. C8 starting point (updated for C1–C7)

Locations are the C7 phase methods, not baseline line numbers.

### 8.1 Where the copies are now

| Region | Now |
| :--- | :--- |
| A1 / A2 / A3 | **Merged in C8** into `_fg_resolve_stance(ctx, ex, st, *, budget, fence_ids)`. Callers: `_fg_resolve_commitment` (first pass), and the thinking and recall branches of `_fg_second_pass`. |
| B1 / B2 | Both branches of `_fg_second_pass`. Not merged yet (§8.5, decisions 1–2). |
| C1 / C2 | `_fg_dispatch` (`ExecuteToolsOutput` with receipt; tool-free reply). |
| C3 / C4 | `_wk_dispatch` (re-entry tools with receipt; tool-free reply). |
| D1 / D2 | Merged in C5 (`SecurityPolicyEngine.entity_read_filter`). |

### 8.2 Semantic fixes landed in every copy

| Fix | Copies | Status |
| :--- | :--- | :--- |
| R-ISO1: dispatch the restricted pass's stance (C2) | A1, A2, A3 | All three were identical before the merge, and now share one helper. |
| C2 goal-summary provenance (`_fg_eligible_goal_summary`) | A1, A2, A3 | All three, now one call. |
| R-IF1 goal-block labelling (C2) | Pass-1, B1/B2 (reuse), isolation, C1 receipt, worker re-entry and worker receipt, DM nudge | All. B2 carries the Pass-1 goal fragments into its rebuilt bundle. |
| R-IF2 efference label (C2) | C1, ack, C2 | All. Worker, DM nudge, clarify-fallback and isolated-receipt replies record no restrictions (conservative, as C2 recorded). |
| L1-P3 guarded emit (C1) | C1 receipt (explicit check after the receipt trace and goal transition), C2, fallback clarify, ack: `abort_event=turn_abort`, revalidated before each sink | All. C3/C4 keep their explicit pre-emit checks. |
| R-WK1 stranded goals (C3) | Pre-submit re-check; every exit of `_handle_worker_completed` (outer `finally`) | All. |

### 8.3 Final classification of the remaining differences

Block A (§4.1) is **merged**. Statically, `st.active_goal` is `None` and `goal_created_here` is `False` on entry to A2 and A3, because goals are created only for a non-escalating output, and only an escalating output reaches a second pass. `active_goal` is turn-local, so no race can change it; the earlier "except through concurrent status races" caveat does not apply. The differences classified U therefore reduce to identity:

- the observe-only `active_goal_id`;
- the observe-only completion of a goal created this turn;
- `existing_goal=active_goal`;
- the B1/B2 fence sets, which equal `broad_source_ids`;
- the `goal_created_here or ...` merge;
- A3 not updating `safe_default_summary` (not read on the fallback-clarify path).

An argument-substituted AST diff of the helper against each pre-merge copy shows exactly these differences: none for A2, one line for A3 and the goal-form lines for A1. Two differences stay as parameters (both intentional): the restricted pass reuses the active pass's thinking budget, and the active pass's fence set. The goal-bearing observe-only branch stays in the helper as defensive code until decision 6.

| Row | Final class | Disposition |
| :--- | :---: | :--- |
| §4.2 context bundles, taint recomputation, budget, snippet caps, `extra_note`, chaining, repeated-escalation fallback | I | Parameters of a shared second-pass orchestration (thinking vs recall). |
| §4.2 B1 has no explicit audience-revision check | A | Decision 1. |
| §4.2 B1 trace lacks `context_tainted` / `taint_sources`; `input_trimmed` only on `executive_plan` | A (trace content) | Decision 2. |
| §4.3 goal operations, per-call liveness source, tool-call label, receipt context | I | Worker re-entry cannot create, continue or cancel goals. The foreground refreshes only persisted goals. Worker re-entry labels and contexts are untrusted. |
| §4.3 pre-emit re-check | Corrected (C1) | §8.2. |
| §4.3 efference label | Corrected (C2) / I | The foreground uses the R-IF2 rule. The worker combines the admission and receipt labels and records no restrictions. |
| §4.3 re-entry stance handling | A | Decision 3. |
| §4.3 goal status after tools | A | Decision 4. |
| Plan row "default summary after isolation" | Corrected (C2) | `_fg_eligible_goal_summary`. |

### 8.4 Worker prerequisites (closed before any helper is shared with worker re-entry)

`tests/test_c8_worker_reentry_gaps.py` covers:

- **Untrusted wrapping.** A research worker's result is wrapped in `<untrusted_external_data>`, an embedded closing tag is neutralized, and the turn is marked tainted. A coding worker's result is not wrapped. The rule `worker_name == "research"` is redundant defence in depth: the research worker's own label is already `external_untrusted`, so removing the name check alone is not observable.
- **Per-call liveness inside the re-entry tool batch.** Cancelling the goal or changing the roster between two calls stops the batch before the second call is attempted, makes no receipt call and emits nothing more. The roster change releases the goal (R-WK1). The pre-call and post-call checks are adjacent, with no await between them, so either one alone suffices. Removing both is caught, and `MCPRegistry` would also refuse the second call.

### 8.5 Decisions required before the rest of C8

1. **B1 audience-revision check.** The thinking escalation relies on `configure_stream` aborting the turn when the revision bumps. B2 checks explicitly. Proposal: add an explicit check before the deeper deliberation in the shared orchestration (fail-closed, and unobservable today).
2. **Second-pass trace payload.** `executive_escalated_think` lacks `context_tainted` / `taint_sources`. Proposal: add them, with the same values as Pass 1 since the thinking pass adds no inputs; `input_trimmed` stays Pass-1-only.
3. **Worker re-entry stances.** `ack_and_work`, `escalate_think` and `request_more_memory` fall into the tool-free branch. `observe_only` drops a coding worker's `verbatim_block` and completes the goal.
4. **Goal status after tools.** The foreground cancels a goal on all-failed outcomes only if it was created this turn, and leaves `awaiting_confirmation` to the registry. The worker cancels regardless of origin and sets `awaiting_confirmation` explicitly.
5. **C7 observations.** A stop signal during the foreground receipt re-entry leaves a goal `active` after its tool succeeded, with no reply. An exception in dispatch after goal binding leaves the goal `active`.
6. **Dead goal-bearing observe-only code** in `_fg_resolve_stance` and `_fg_observe_after_restricted_pass`: remove it now (plan row "no implicit creation, attachment or mutation of a goal from passive observation"), or keep it defensively.

### 8.6 Decisions taken (C8 part 2, semantic)

1. **Done.** The thinking escalation checks the audience revision explicitly before the deeper pass. Test: a revision change that bypasses the engine's turn abort still prevents the deeper call.
2. **Done.** `executive_escalated_think` records `context_tainted` / `taint_sources`, with the same key order as `executive_reentry_memory`. `input_trimmed` stays on `executive_plan` only.
3. **Done.**
   - Re-entry `ack_and_work`, `escalate_think` and `request_more_memory` stay bounded (tool-free branch), confirmed intentional.
   - `observe_only` with a coding worker's `verbatim_block` now delivers the block through the tool-free path: liveness and pre-emit checks apply, and the goal settles as for observe-only. Without a block it settles silently as before.
   - C0 pins: `observe_only_delivers_verbatim` (was `observe_only_drops_verbatim`) and the new `observe_only_without_verbatim`.
4. **Intentional, unchanged.**
   - The foreground cancels a goal on all-failed outcomes only if it was created this turn: a continued goal is not cancelled by one failed batch. `awaiting_confirmation` comes from the registry.
   - Worker re-entry always acts on the goal that dispatched it, so it cancels on all-failed outcomes, and it sets `awaiting_confirmation` explicitly.
   - Shared helpers carry the outcome classification only, not this policy.
5. **Stop during the receipt reply:** fixed as `R-RCP1`. Once the batch has run, a stop that ends the turn before the reply settles the goal from the outcomes (a CAS from an active status, so a cancel is kept; a purge does not settle). **Exception in dispatch:** recorded as `R-EXC1` in `OUTSTANDING_ISSUES.md`, not fixed.
6. **Done.** The unreachable goal-bearing branches are removed:
   - observe-only goal completion and `active_goal_id` in `_fg_resolve_stance` and `_fg_observe_after_restricted_pass`;
   - `existing_goal=` in its goal operations;
   - the goal IDs in the second-pass fence sets;
   - the goal branch of the fallback clarify.

   Observe-only never attaches to, completes or changes a goal.

Tests: `tests/test_c8_decisions.py` (7). All fail on the pre-decision engine. A mutation run catches all 7 seeded reversals: no explicit check, no taint fields, observe-only dropping the block, observe-only with a block left `active`, no settle on a stopped receipt, no settle after a batch abort, settle after a purge.

### 8.7 Mechanical merges (C8 parts 3–4)

| Shared code | Call sites | Parameters / kept apart | Equivalence evidence |
|---|---|---|---|
| `_fg_second_pass_deliberation` | Thinking escalation (B1), recall escalation (B2) | Budget, snippet cap 8/14, "deeper pass" note vs. none, trace stage. The prefixes stay at the call sites: thinking keeps its audience check; recall keeps its recall, rebuild, audience check, fence check and taint. | Argument-substituted AST diff against `engine_pre_c8c`. Pins on each pass's arguments. 6/6 mutants caught. |
| `classify_tool_batch` | `_fg_settle_goal_after_tools`, `_wk_dispatch` | Goal policy stays at the call sites (decision 4). | The pre-C8 rules as oracles over all 969 batches of up to three calls. Call-site pins on the all-failed policy. |
| `add_label_taint` | First pass, recall pass, foreground receipt, worker resume, worker receipt | Source name (`labelled_context_taint` / `worker_output_tainted`). | The receipt folds are pinned by injecting a tainted label. The first-pass, recall-pass and worker-resume folds are backstops (equivalent mutants): the label's taint already reaches `compute_turn_taint`. |
| `_receipt_reply_text` / `_grounded_reply_text` | Two receipt sites / four tool-free sites | Receipt fallback uses the batch outcomes and replaces a missing reply. Tool-free uses no outcomes and keeps `None`. | Existing ungrounded-claim and audience-matrix tests catch both mutants. |

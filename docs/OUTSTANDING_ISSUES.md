# `cat-ai` — Phase 2 Outstanding Issues & Audit Ledger

> **Snapshot Date:** December 19, 2026 (Phase 2 refactor C13)  
> **Git Baseline:** branch `refactor/phase2-runtime` (refactor C0–C13 at `3268eb1`, then the C14 Pass 4 fixes through `22def44`) on top of `main` at `a410939`, the Pass 3 baseline (Phase 1 close-out `7ec294b` + Phase 2 tickets `T0`–`T8`, `R1`–`R13`)  
> **Automated Health:** `857 passed` (`pytest -W error -q`, 0 warnings; the Pass 3 baseline had 462) · `ruff check src tests tools` clean  
> **Audit Status:** **`EXIT RECOMMENDED`** at the ninth Pass 4 re-run (December 20, 2026, fresh-eyes read-only, at `a94b7c5`): `0 Critical · 0 High · 0 Medium · 1 Low` (§7.10). It confirmed every earlier finding closed, including `P4I-1`, and found one Low, `P4J-1` (since fixed, §7.10; not yet re-audited). The eighth re-run (at `cb3e952`) was `HOLD` with `1 Medium (invariant-touching)` (`P4I-1`, §7.9); the seventh re-run (at `71f0817`) was `HOLD` with `1 Medium (invariant-touching)` (`P4H-1`, §7.8); the sixth re-run (at `65a0737`) was `HOLD` with `1 High · 1 Medium (invariant-touching)` (`P4G-1`, `P4G-2`, §7.7); the fifth re-run (at `6503122`) was `HOLD` with `1 High · 2 Medium (invariant-touching)` (`P4F-1` to `P4F-3`, §7.6); the fourth re-run (at `2121756`) was `HOLD` with `1 High · 1 Medium (invariant-touching)` (`P4E-1`, `P4E-2`, §7.5); the third re-run (at `97881e2`) was `HOLD` with `1 High` (`P4D-1`, §7.3); the second re-run (at `7eb5c30`) was `HOLD` with `1 High · 1 Medium (invariant-touching)` (`P4C-1`, `P4C-2`, §7.2); the first re-run (at `22def44`) was `HOLD` with `1 High` (`P4B-1`, §7.1); the first run (December 19, at `3268eb1`) was `HOLD` with `1 High · 1 Medium (invariant-touching) · 2 Low` (§7).  
> **Implementation Status:** every Pass 3 code finding is fixed on the refactor branch, with regression evidence (§1.1), and the `L2-P3` live probe passed on December 19, 2026 (C14). `R-TOP1` / `P4-1` (`5f5dbdd`), `P4-2` (`3cd0ff6`), `P4-3` / `R-EXC1` (`196f53e`), `P4-4` (`22def44`), the first re-run's `P4B-1` (`7eb5c30`; schema v7) and the second re-run's `P4C-1` and `P4C-2` (`97881e2`) and the third re-run's `P4D-1` (`4ceae6d`) are fixed, a label-class sweep followed (§7.4, `2121756`), the fourth re-run's `P4E-1` and `P4E-2` are fixed (`6503122`), the fifth re-run's `P4F-1` to `P4F-3` are fixed (`65a0737`), and the sixth re-run's `P4G-1` and `P4G-2` are fixed (`5a69a31`), with the architect's watch-expiry decision after it (`71f0817`), the seventh re-run's `P4H-1` is fixed (`cb3e952`), and the eighth re-run's `P4I-1` is fixed (`a94b7c5`). The ninth re-run returned `EXIT RECOMMENDED`; its one Low, `P4J-1`, is since fixed (§7.10).  
> **Related Docs:** [ARCHITECTURE.md](ARCHITECTURE.md) · [API.md](API.md) · [REMAINING_WORK.md](REMAINING_WORK.md)

---

## 1. Executive Summary & Audit Convergence

Phase 2 introduced 3-time bi-temporal long-term memory (`BELIEF_ASSERTIONS`, `LTM_EPISODES`, `FTS5`, `sqlite-vec`, CPU ONNX `bge-small-en-v1.5`), adaptive audience-filtered `MemoryMerger` with 1-step bounded recall escalation, preemptible Slot 2 `ConsolidationDaemon`, and isolated async `ResearchWorker` / `CodingWorker` execution with sandboxed toolsets (`ReadabilityFetchToolset`, `DevReadonlyToolset`).

Across three independent, read-only fresh-eyes adversarial audit passes (plus four intermediate Architect spec-drift gates `D1`, `D2`, `D3A`, `D3`), **zero Critical defects** appeared and blocking issues converged monotonically:

| Audit Pass | Critical | High | Medium | Low | Outcome |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Pass 1** | `0` | `4` (`H1`–`H4`) | `3` (`M1`–`M3`) | `2` (`L1`–`L2`) | Remediated via atomic tickets `R1`–`R8` |
| **Pass 2** | `0` | `1` (`H1-P2`) | `2` (`M1-P2`, `M2-P2`) | `3` (`L1-P2`–`L3-P2`) | Remediated via atomic tickets `R9`–`R13` |
| **Pass 3 (Current)** | **`0`** | **`1` (`H1-P3`)** | **`1` (`M1-P3`)** | **`2` (`L1-P3`, `L2-P3`)** | **Paused at 3-pass circuit breaker for targeted final close-out** |

Under the Phase 2 objective exit rule (`0 Critical · 0 High`, `0` invariant-touching `Medium`s, `<= 3` minor hygiene `Medium`s), Pass 3 left **two code issues (`H1-P3` and `M1-P3`) blocking Phase 2 sign-off**, alongside one 1-line race polish (`L1-P3`) and one idle-GPU live probe JSON refresh (`L2-P3`). The Phase 2 runtime refactor ([phase2_runtime_refactor_plan.md](phase2_runtime_refactor_plan.md)) fixed all three code issues and the further defects it reproduced. The audit verdict stays `HOLD` until Pass 4 verifies them.

### 1.1 Status by Finding (Audit vs. Implementation)

*Audit* is the last audit pass's verdict on a finding. *Implementation* is what the code does now, with the commit that changed it and the regression evidence. A finding leaves the audit ledger only when Pass 4 confirms it closed.

| ID | Severity | Audit | Implementation | Commit(s) | Regression evidence |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `H1-P3` | High | Open (Pass 3) | Fixed | `75fda30` (owner guard), `d3847be` (labels, schema v4), `0d24f17` (sweep), `f8e23d1` (reminders/watches, schema v5); C12a `ab9b7c0` | `test_h1_p3_*` (D1–D4) in `tests/test_c0_known_defects.py`; `tests/test_c3_untrusted_goal_retention.py`; `tests/test_c3_goal_label_persistence.py`; `tests/test_c3_untrusted_commitment_retention.py` |
| `M1-P3` | Medium (invariant) | Open (Pass 3) | Fixed (RE2, D-E) | `dec5d0e` | `test_m1_p3_*`; `tests/test_c4_regex_search_bounds.py` |
| `L1-P3` | Low | Open (Pass 3) | Fixed | `f7e561e` | `test_l1_p3_*`; `test_c1_roster_change_during_receipt_trace_*` |
| `L2-P3` | Low (operational) | Open (Pass 3) | Refreshed: live probe passed (C14) | — (run at `3268eb1`) | `tools/live_gate.sh`; `data/phase2_c14_live_gate/` (§3.2) |
| `R-ISO1` | Invariant-touching | Not yet audited | Fixed | `1b03b3a` | `test_r_iso1_*` (3) |
| `R-IF1` | Extension of `H1-P3` | Not yet audited | Fixed | `4e15886`, `886196c` (summary provenance) | `test_r_if1_*`; `tests/test_c2_goal_context_labels.py`; `tests/test_c2_commitment_provenance.py` |
| `R-IF2` | Invariant-touching | Not yet audited | Fixed (D-G) | `675647d` (decision), `3fd82a9` | `test_r_if2_*`; `tests/test_c2_efference_horizon.py` |
| `R-OUT1` | Invariant-touching | Not yet audited | Fixed | `f7e561e` | `test_r_out1_*`; `tests/test_c1_delivery_authorization.py` |
| `R-WK1` | Invariant-touching | Pass 4: partially closed | Fixed (D-I); the residual exits are fixed as `P4-2` | `af39f4e` (decision), `9978bc7` | `..._releases_goal` (4); `tests/test_c3_worker_goal_release.py` |
| `R-RCP1` | Low | Not yet audited | Fixed | `e551e01` | `tests/test_c8_decisions.py` |
| `R-EXC1` | Low | Pass 4: Low confirmed; a producer exists (`P4-3`) | Fixed with `P4-3` (§3.4) | `e551e01` (recorded), `196f53e` (fix) | baseline pin reversed in `tests/test_c7_turn_phases.py`; `tests/test_p4_3_turn_failure_settles_goal.py` |
| `R-FN1` | Low | Not yet audited | Fixed | `b4d429d` | `tests/test_c12_fence_ownership.py` |
| `R-PC1` | Low | Not yet audited | Fixed | `b4d429d` | `tests/test_c12_sweep_post_commit.py` |
| `R-TOP1` / `P4-1` | **High** (re-rated by Pass 4) | Open (Pass 4) | Fixed (schema v6 reminder labels) | `5f5dbdd` | `tests/test_p4_1_reminder_provenance.py` (8) |
| `P4-2` | Medium (invariant-touching) | Open (Pass 4) | Fixed (dropped jobs release their goal) | `3cd0ff6` | `tests/test_p4_2_dropped_worker_release.py` (6) |
| `P4-3` | Low | Open (Pass 4) | Fixed (stream sinks fail closed; turn-level settle; closes `R-EXC1`) | `196f53e` | `tests/test_p4_3_turn_failure_settles_goal.py` (6) |
| `P4-4` | Low | Open (Pass 4) | Fixed (the walk counts against the deadline) | `22def44` | `tests/test_p4_4_dev_walk_deadline.py` (5) |
| `P4B-1` | **High** | Open (Pass 4 re-run) | Fixed (schema v7 confirmation labels) | `7eb5c30` | `tests/test_p4b_1_confirmation_label.py` (5) |
| `P4C-1` | **High** | Open (Pass 4 re-run 2) | Fixed (confirmation text rendered under its proposal's label) | `97881e2` | `tests/test_p4c_confirmation_fragment_label.py` (5 of 6) |
| `P4C-2` | Medium (invariant-touching) | Open (Pass 4 re-run 2) | Fixed (cancel ack uses the legacy goal's floor) | `97881e2` | `tests/test_p4c_confirmation_fragment_label.py` (1 of 6) |
| `P4D-1` | **High** | Open (Pass 4 re-run 3) | Fixed (reminder scope and delivery follow every scope of its label) | `4ceae6d` | `tests/test_p4d_1_reminder_visibility.py` (5) |
| `P4E-1` | **High** | Open (Pass 4 re-run 4) | Fixed (an ungrounded commitment counts narrower content in view; widened by `P4F-2`) | `6503122` | `tests/test_p4e_1_ungrounded_private_paraphrase.py` (4 since `P4F-2`) |
| `P4E-2` | Medium (invariant-touching) | Open (Pass 4 re-run 4) | Fixed (a trusted reminder outlives its request's raw retention; I-10 outcome; no-restart path in `P4F-3`) | `6503122` | `tests/test_p4e_2_reminder_retention.py` (6) |
| `P4F-1` | **High** | Open (Pass 4 re-run 5) | Fixed (a watch's predicate is grounded as well as its value) | `65a0737` | `tests/test_p4f_1_watch_predicate.py` (4) |
| `P4F-2` | Medium (invariant-touching) | Open (Pass 4 re-run 5) | Fixed (an ungrounded commitment takes every source in view; observe-only watches in `P4G-1`) | `65a0737` | `tests/test_p4f_2_paraphrase_lineage.py` (5) |
| `P4F-3` | Medium (invariant-touching) | Open (Pass 4 re-run 5) | Fixed (a source past retention no longer binds a labelled reminder, swept or not) | `65a0737` | `tests/test_p4f_3_reminder_no_restart.py` (2) |
| `P4G-1` | Medium (invariant-touching) | Open (Pass 4 re-run 6) | Fixed (a watch is linked to, fenced and evicted by its label's sources) | `5a69a31` | `tests/test_p4g_1_watch_label_lineage.py` (3) |
| `P4G-2` | **High** | Open (Pass 4 re-run 6) | Fixed (the private-watch DM goal is linked to its label's sources) | `5a69a31` | `tests/test_p4g_2_dm_goal_lineage.py` (2) |
| `P4H-1` | Medium (invariant-touching) | Open (Pass 4 re-run 7) | Fixed (the private watch lane uses only the watches the DM may show) | `cb3e952` | `tests/test_p4h_1_dropped_watch_text.py` (3) |
| `P4I-1` | Medium (invariant-touching) | Open (Pass 4 re-run 8) | Fixed (perception output from a prompt listing watches is linked to them; goal default summary) | `a94b7c5` | `tests/test_p4i_1_perception_watch_lineage.py` (3) |
| `P4J-1` | Low | Open (Pass 4 re-run 9) | Fixed (in-flight guard in `_fire_reminder`; not yet re-audited) | — | `tests/test_p4j_1_resume_duplicate.py` (3) |

---

## 2. Pass 3 Blocking Findings (Audit: Open until Pass 4 · Implementation: Fixed)

File and line locations in §§2–3 are the audit evidence at the Pass 3 baseline (`main` at `a410939`). The refactor has since moved most of this code (see [SUBSYSTEM_ARCHITECTURE.md §1.2](SUBSYSTEM_ARCHITECTURE.md#12-startup-recovery--graceful-shutdown-mainpy-enginepy)).

### 2.1 `[HIGH]` `H1-P3` — Untrusted `goals.summary` Survival, Permanent `source_anchors`, & Post-Restart Taint Laundering

- **Severity:** **High** (Blocking)
- **Violated Invariants:**
  - Locked Policy Decision 1 (`ARCHITECTURE.md` §7.3): `UNTRUSTED` / `external_untrusted` content must expire within `<= 1` day of `source_event_time` and leave zero content-bearing bytes or orphaned `source_anchors` after `sweep_expired_retention` + `wal_checkpoint(TRUNCATE)`.
  - Taint Non-Laundering (`ARCHITECTURE.md` §6.1 Principle 3 & §6.3): `external_untrusted` / low-confidence (`identity_confidence < 0.80`) material must never re-enter an Executive prompt with `context_tainted = False`.
- **Exact Code Locations:**
  - `src/cat_ai/memory/privacy.py:1378-1394` & `1877-1896` — `_is_protected_owner(owner_id)` unconditionally exempts every `goals` row whose `owner_person_id` holds `OWNER` or `HOUSEHOLD` tier.
  - `src/cat_ai/memory/privacy.py:2120-2131` — `untrusted_desc = await self._store.collect_descendants(list(untrusted_expiring_roots))` extracts `action_record`, `pending_confirmation`, and `cognitive_trace` descendants of expiring untrusted sources, **but omits `untrusted_desc.get("goal", set())`**.
  - `src/cat_ai/memory/privacy.py:2260-2293` — `cand_goal_ids - wipe_goal_ids` treats the surviving `goals` row as a legitimate surviving descendant and writes a permanent `source_anchor(..., retention_class='derived', content_expires_at=None)` for the expired untrusted STM event.
  - `src/cat_ai/runtime/engine.py:6003-6015` — `_apply_goal_ops` stamps `owner_person_id = ident.person_id` onto newly created `GoalRecord`s even when `ident.identity_confidence < 0.80` (an unverified speaker claiming an owner/household name in a `partial_unknown` room).
  - `src/cat_ai/executive/goals.py:254-307` — `GoalManager.load_from_store()` reloads surviving active / `awaiting_confirmation` SQLite `goals` rows after process restart with `label = None` because `goals` does not persist taint/expiry metadata on disk.
- **Empirical Failure Scenarios (Reproduced in Pass 3 Audit):**
  1. **Low-confidence `< 0.80` speaker claiming `OWNER` identity (`confidence = 0.60` or `0.78`):**
     - `engine.py` rightly marks the raw STM row `provenance="external_untrusted"`, `context_tainted=True`, `retention_expires_at = t0 + 1d`.
     - However, `_apply_goal_ops` creates a SQLite `goals` row (`owner_person_id="alice"`, `summary="Confirm task: <UNTRUSTED_CANARY>"`).
     - On Day +2 `sweep_expired_retention`, STM, `action_records`, `pending_confirmations`, and `cognitive_traces` are 100% wiped, **but the `goals` row survives indefinitely** (with raw canary bytes in `.db`) and mints an indefinite `source_anchor(content_expires_at=NULL)`.
  2. **Clean `OWNER` (`confidence = 1.0`) recalling an expiring `external_untrusted` belief:**
     - If the Executive creates a goal whose `summary` echoes the recalled untrusted belief (`derivation_edges`: `belief -> goal`), Day +2 wipes the belief and traces, **but leaves `goals.summary` on disk indefinitely**.
  3. **Post-restart taint laundering into a clean `OWNER` prompt:**
     - In scenario (1) at `confidence = 0.78`, `ExecuteToolsOutput` leaves the goal in `status='awaiting_confirmation'`. Day +2 wipes its `pending_confirmation` and STM row, leaving the `goals` row in `awaiting_confirmation`.
     - After an engine restart (`GoalManager.load_from_store()`), the surviving goal reloads with `label = None` and is rendered inside `active_goals_block` on Alice's next clean (`confidence = 1.0`) turn with **`context_tainted = False`**, laundering expired untrusted text into an untainted Executive context.
- **Status:** **Fixed in Phase 2 refactor** ([phase2_runtime_refactor_plan.md](phase2_runtime_refactor_plan.md)): remediation 1 in C2 (`75fda30`), remediations 2 and 3 in C3 (`d3847be`, `0d24f17`; follow-up `f8e23d1`). D1–D4 pass as regressions in `tests/test_c0_known_defects.py`; C3's sweep and restart evidence is in `tests/test_c3_untrusted_goal_retention.py` and `tests/test_c3_goal_label_persistence.py`. A follow-up extends the sweep to untrusted-derived reminders and watch items, and cleans up pre-fix databases once (schema v5; `tests/test_c3_untrusted_commitment_retention.py`). The audit table above records Pass 3 as run, before the fix.
- **Concrete Remediation Design:**
  1. **Unverified speaker ownership guard (`src/cat_ai/runtime/engine.py`):** When `ident.identity_confidence < 0.80`, pass `owner_person_id = None` (not `ident.person_id`) when creating goals in `_apply_goal_ops`, matching §6.3/§6.4's `>= 0.80` verified-identity floor. **Status: fixed in Phase 2 refactor C2.** Regressions: `test_h1_p3_d1_d2_*` and `test_h1_p3_d4_*` in `tests/test_c0_known_defects.py`; D3 (a verified owner's goal echoing an expiring untrusted belief) and remediations 2–3 remain for C3.
  2. **Untrusted goal retention sweep (`src/cat_ai/memory/privacy.py`):** Include `untrusted_cand_goals = set(untrusted_desc.get("goal", set()))` in `sweep_expired_retention`:
     - If a goal in `untrusted_cand_goals` has **no** surviving clean executed `action_records` (`consumed_grant_id IS NOT NULL` or untainted executed state), surviving `reminders`, or surviving `watch_items`, add it to `wipe_goal_ids` (wiping `summary = ''`, `status = 'cancelled'`, `visibility_scope = 'private:__none__'`, `tombstoned_at = now_iso`, and deleting its `derivation_edges` so zero permanent `source_anchors` are minted). *(Note: clean pre-existing `OWNER` goals that spawn a `ResearchWorker` are parents—not descendants—of `worker_trace_anchor`, so they are never in `untrusted_cand_goals` and remain 100% untouched.)*
     - If a protected `OWNER`/`HOUSEHOLD` goal in `untrusted_cand_goals` *does* have surviving clean executed commitments, redact `goals.summary = ''` in place and sever the expired untrusted `derivation_edges` so zero untrusted text or permanent anchors remain.
  3. **Post-restart taint/expiry rehydration (`src/cat_ai/executive/goals.py` / `sqlite_store.py`):** Reconstruct conservative `InformationLabel` metadata when loading active goals from SQLite (inspecting live `derivation_edges` parents / `visibility_constraints_json`, or persisting `context_tainted` + `content_expires_at` on `goals`) and transition orphaned `awaiting_confirmation` goals (whose `pending_confirmations` were all swept/expired) to `'cancelled'` or `'active'` so stale unconfirmed untrusted summaries never reload untainted.

---

### 2.2 `[MEDIUM — Invariant-Touching]` `M1-P3` — Multi-Atom Fixed-Repeat ReDoS Bypass in `DevReadonlyToolset.search_code`

- **Status:** **Fixed in Phase 2 refactor C4** (`dec5d0e`; [phase2_runtime_refactor_plan.md](phase2_runtime_refactor_plan.md)) with Option A: `search_code(literal=False)` compiles with `google-re2`, the AST validator is removed, and there is no CPython fallback. Regressions: `tests/test_c0_known_defects.py::test_m1_p3_*` and `tests/test_c4_regex_search_bounds.py`; platform and latency are recorded in the plan's C4 close-out.
- **Severity:** **Medium (Invariant-Touching — Worker Sandbox & Slot 2 Preemption Responsiveness)**
- **Violated Invariants:**
  - Bounded non-blocking parsing & tool execution (`ARCHITECTURE.md` §8.1, §9, `P9`, `P2-6`, `P2-7`): `CodingWorker` runs on preemptible Slot 2; tool calls inside `asyncio.to_thread` must remain bounded by `MAX_SEARCH_DURATION_SEC = 2.0s` so worker cancellation and Slot 2 preemption cannot pin OS worker threads in uninterruptible C-level backtracking loops.
- **Exact Code Locations:**
  - `src/cat_ai/mcp/builtin_servers/dev_readonly.py:46-52`, `395-408`, `449-475` (`_validate_safe_regex_ast`)
  - `src/cat_ai/mcp/builtin_servers/dev_readonly.py:1115` (`compiled.search(scan_line)` using CPython's backtracking `re` engine inside `asyncio.to_thread`).
- **Root Cause & Empirical Reproduction:**
  - While `R9` blocked nested repeats, lookarounds, backreferences, unbounded alternation chains, and overlapping variable-length repeats, `_validate_safe_regex_ast` still permits **multi-atom fixed repeats** (`min_count == max_count`) up to `{512}` (and uncounted chains of `{32}`) immediately following an overlapping looping repeat (`a+`, `\w+?`) and multiplied by `_MAX_LOOP_CHOICE_PRODUCT = 16`.
  - In CPython's `sre` VM, `(?:aa){512}` executes `SRE_OP_REPEAT` backtracking frames across all $O(n^2 / 2)$ (`~8.4M`) `(start, end)` substrings of a single 4096-byte line (`"a" * 4095 + "!"`), hanging inside uninterruptible C code for **`6.67s` to `>8.0s+`** on one line (`a+(?:aa){256}$`, `a+(?:aa){512}a?a?a?a?$`, `\w+?(?:\w\w){32}{4}$`).
- **Concrete Remediation Options (Decision Ready):**
  - **Option A (Recommended — Structural Elimination via `google-re2`):**
    - Pre-verified on this environment's `.venv` (`Python 3.14.10` Linux x86_64): **`google-re2 1.1.20261208`** resolves to a single zero-dependency prebuilt binary wheel (`cp314-manylinux_2_28_x86_64.whl`).
    - Using `re2` for `DevReadonlyToolset.search_code(literal=False)` guarantees **strictly $O(n)$ linear-time execution** on every input line by automaton construction (zero catastrophic backtracking possible, permanently ending the regex AST cat-and-mouse game while supporting a richer set of normal code-search regexes).
  - **Option B (Zero-Dependency Fallback — Tighten `_validate_safe_regex_ast`):**
    - Cap total summed fixed-repeat iterations across the AST to `<= 32` (`<= 8` for multi-atom fixed repeats), check fixed repeats (`max_count >= 2`) for charset overlap against `trailing` identically to variable repeats, and lower `_MAX_LOOP_CHOICE_PRODUCT` to `<= 4` when a looping repeat is present (bounding worst-case single-line CPython `re.search` under `< 100 ms`).

---

## 3. Low-Severity, Hygiene & Refactor-Found Items

### 3.1 `[LOW]` `L1-P3` — Narrow Post-Receipt Cancellation Window on Main-Turn `ExecuteToolsOutput`

- **Status:** **Fixed in Phase 2 refactor C1** (`f7e561e`; [phase2_runtime_refactor_plan.md](phase2_runtime_refactor_plan.md)). An abort/fence re-check follows the receipt trace write and the outcome-based goal transition (a CAS from an active status, so a cancelled or purged goal is never resurrected), before the reply, and the reply's `emit()` carries the turn abort handle, re-checked before every sink. Regression: `tests/test_c0_known_defects.py::test_l1_p3_cancel_during_receipt_trace_emits_no_late_reply`.

- **Location:** `src/cat_ai/runtime/engine.py:3174-3252`
- **Detail:** If a `CancelGoalSignal` arrives during the narrow `await self.store.record_trace(stage="executive_receipt_reply", ...)` window *after* tool execution and receipt deliberation have already finished, `_update_goal_status` at line `3210` preserves `goals.status = 'cancelled'` in SQLite without resurrection, **but** line `3238` invokes `self.output.emit(...)` without re-checking `turn_abort.is_set()`, emitting one late receipt summary string. (Both `RespondOutput` at line `3383` and worker re-entry at line `5468` already re-check `turn_abort.is_set()`.)
- **Fix (2 lines):** Add `if turn_abort.is_set() or self.privacy.any_parent_fenced([*receipt_source_ids, str(active_goal.goal_id)]): return None` immediately before `self.output.emit(...)` at `engine.py:3238` (and verify `_update_goal_status` succeeded when transitioning active goals).

### 3.2 `[LOW]` `L2-P3` — Refresh Live RTX 4090 `P2-10` Probe Artifact When Desktop GPU Is Idle

- **Status:** **Refreshed in C14; all gates pass.** At `3268eb1` (clean tree), December 19, 2026, `tools/live_gate.sh`, llama-server build 12977, `Qwen3-30B-A3B-Q4_K_M`, Profile A launch (`--ctx-size 24576 --parallel 3 --kv-unified --kv-unified-per-slot 16384`, flash-attn, q8_0 KV): peak `21.29 GiB` (probe; independent 1 Hz sampler `21,828 MiB`), `12,787` concurrent prompt tokens inside `24,576`, server-confirmed Slot 2 preemption `13.26 ms`, Slot 0 p50/p95 `36.20 / 38.13 ms`; `passes_23_gib_gate`, `concurrent_slots_ok`, `preemption_server_confirmed` and `passes_500ms_p95_gate` all true. Desktop VRAM `2,385 MiB` before, `2,384 MiB` after teardown, no `llama-server` left. Raw JSON and logs: `data/phase2_c14_live_gate/` (gitignored).
- **Location:** `src/cat_ai/probes/runner.py:755-1162` (`probe_slot2_contention`) vs. recorded Wave 4A JSON artifact.
- **Detail:** In Wave 4A, the live RTX 4090 `vram` + `slot2_contention` probe and held-out `test` eval passed cleanly (`21.51 GiB / 23.99 GiB` peak VRAM `< 23.0 GiB` with CPU `BAAI/bge-small-en-v1.5` ONNX loaded at `0.00 GiB` VRAM; `12,795` concurrent prompt tokens inside `24,576`; `15.38 ms` server-confirmed Slot 2 preemption; `35.90 / 36.83 ms` Slot 0 p50/p95). Ticket `R6` subsequently enhanced `probe_slot2_contention` to reserve explicit Profile A `thinking_tokens` (`768` / `512` / `384`), pass `enable_thinking=True` on Slots 1 & 2, and estimate Slot 0 prompt tokens dynamically (`~1,150+` vs. `512`). Because desktop apps were using `~8.7 GiB` VRAM after `R6`, live `llama-server` re-capture was deferred to avoid disturbing the desktop.
- **Fix (Operational):** Once desktop GPU usage is below `~3.0 GiB` (`> 21.0 GiB` free in `nvidia-smi`), run `cat-ai-probes --probe vram slot2_contention` against a `trap`-guarded local `llama-server` to refresh the recorded artifact prior to tagging Phase 2 complete.

### 3.3 `[LOW]` `R-RCP1` — Stopped Receipt Reply Left a Goal `active` After Its Tools Ran

- **Status:** **Fixed in Phase 2 refactor C8** (`e551e01`, decision 5a; [phase2_refactor_c0_branch_inventory.md](phase2_refactor_c0_branch_inventory.md) §8.5). Found by the C7 stop-signal pins.
- **Detail:** When a foreground tool batch had run and a stop signal ended the turn before the receipt reply (during the receipt call, or between the last call and the receipt), the turn returned before the outcome-based goal transition. A goal whose tool succeeded stayed `active` with no reply and kept appearing in `active_goals_block`.
- **Fix:** the post-tool goal settlement (`StanceHandlers.settle_goal_after_tools` since C10) now also runs on those abort exits, unless a purge fence ended the turn. Each transition is a CAS from an active status, so an explicit cancel is kept. Regressions: `tests/test_c8_decisions.py` (success completes, all-failed cancels, stop after the batch, cancel kept, purge does not settle) and the updated C7 pin.

### 3.4 `[LOW]` `R-EXC1` — Exception in Foreground Dispatch Leaves the Goal `active`

- **Status:** **Fixed in C14 with `P4-3`** (recorded in `e551e01`; Pass 4 found a producer, a stream sink that raises, so it is no longer a crash path with no known producer).
- **Location:** `StanceHandlers.dispatch` and its three handlers in `runtime/stance_handlers.py` (since C10; `CognitiveEngine._fg_dispatch` in C7–C9), called from `CognitiveEngine._handle_perception_and_executive`.
- **Detail:** An unexpected exception raised after goal binding (for example while building or emitting the reply) propagates out of `handle_percept`. Turn and goal abort registrations are released in its `finally`, but the goal created or continued this turn stays `active` with no reply, and keeps appearing in `active_goals_block`. Worker re-entry is not affected: its outer `finally` releases the goal (R-WK1). Pinned as baseline by `tests/test_c7_turn_phases.py::test_exception_in_each_foreground_phase_propagates_and_releases_the_turn[dispatch]`.
- **Disposition:** Recorded in C8 (decision 5). Fixed in C14 with `P4-3` (§7): an exception that escapes a foreground phase now settles the goal created that turn, then propagates. The baseline pin is reversed (the goal is `cancelled`).

### 3.5 `[LOW]` `R-FN1` — A Rolled-Back Purge or Sweep Could Unfence an ID Another Flow Relied On

- **Status:** **Fixed in Phase 2 refactor C12** (`b4d429d`, the semantic commit before the mechanical sweep split `f4e37b4`). Found while mapping the C12 transaction contract.
- **Location:** `memory/privacy.py`: `PrivacyManager.purge_events` and `sweep_expired_retention` (whose planning and application moved to `memory/retention_sweep.py` in `f4e37b4`; the fence claims stayed in `privacy.py`).
- **Detail:** `purge_events` fences its roots before it waits for the write lock, so concurrent turns see the fence at once (HIGH-1). On rollback, each flow removed every ID it had newly added to the fence (H3). An ID that another in-flight flow had already fenced was not "newly added", so it was not owned:
  1. A sweep fenced X, then rolled back while a purge of X waited for the lock. The sweep unfenced X, and a writer queued ahead of the purge passed the fence check inside the write lock.
  2. A purge fenced X and waited for the lock while a sweep committed X's wipe. The sweep relied on the purge's entry. When the purge then rolled back, it unfenced X for good.
- **Fix:** each flow claims the IDs it needs fenced through a `_FenceClaim`, and `PrivacyManager._fence_claims` counts the in-flight claims on each provisional entry. Rollback releases only the flow's own claims, and an ID leaves the fence only when no in-flight flow still claims it. Commit makes the flow's entries permanent, as do RAM-only `add_to_purge_fence` entries. `_purge_fence` is still the one set of fenced IDs. Regressions: `tests/test_c12_fence_ownership.py`, which covers both interleavings, a rollback that still clears an unclaimed entry, a RAM-only fence added mid-flow, and no leaked claims.

### 3.6 `[LOW]` `R-PC1` — A Failed Post-Commit Step Skipped the Retention Sweep's Remaining Cleanup

- **Status:** **Fixed in Phase 2 refactor C12** (`b4d429d`; architect decision: finish, then re-raise).
- **Location:** `memory/privacy.py`: the end of `PrivacyManager.sweep_expired_retention`.
- **Detail:** After the sweep's transaction commits, three steps run in turn: RAM eviction, the goal resync (redacted or reconciled goals are reloaded) and the WAL checkpoint. An exception in one skipped the rest. A failing evictor therefore left redacted goals' old summaries in RAM and skipped the checkpoint. The wipe and its fences were committed either way, and no producer of such a failure is known.
- **Fix:** each post-commit step runs even if an earlier one failed. The first failure is re-raised at the end, so the caller still sees it, and later failures are logged. Cancellation still propagates at once. Regressions: `tests/test_c12_sweep_post_commit.py`.
- **Follow-up (Phase 2 housekeeping):** `purge_events` now applies the same post-commit parity across RAM eviction and WAL truncate checkpointing, with immediate `asyncio.CancelledError` propagation (`tests/test_c12_sweep_post_commit.py`).

### 3.7 `[HIGH]` `R-TOP1` / `P4-1` — Receipt Prompts Label Tool Results by the Call, Not Their Stored Source

- **Status:** **Fixed in C14 as `P4-1`** (`5f5dbdd`). Recorded during C2 under R-IF1 as a Low residual; Pass 4 reproduced a laundering path and the architect re-rated it **High** (invariant-touching: §6.1 Principle 3, §7.3 Decision 1, I-01, I-02).
- **Location:** the receipt pass in `StanceHandlers` (`runtime/stance_handlers.py`) and the worker receipt in `WorkerReentry`, with the receipt helper shared since C8.
- **Detail:** receipt prompts render each tool's full result payload under the call's commitment label. Web content cannot reach this path: `web_research` is limited to the research worker. But personal read tools return stored reminder text without the labels those reminders were created under. So a reminder created under a guest's restriction could be read back into an owner's receipt prompt under the owner's cleaner commitment label.
- **Pass 4 reproduction:**
  1. Guest Charlie's text becomes owner Alice's reminder.
  2. After a restart, Alice lists her reminders. The receipt prompt carries the text under `UNTAINTED`, and the reply copies are stored untainted with no expiry.
  3. On the next turn an owner thermostat write runs unconfirmed.
  4. After the day-8 sweep the text survives in short-term memory, its index, `action_records` and traces.
  
  Due delivery had the same root cause: its label was built by hand as untainted, so a copy delivered into the room after a restart was stored untainted.
- **Fix (architect decisions: schema v6 `reminders.label_json`; legacy reminders withheld in receipts; delivery in the same fix):**
  - **Creation:** a reminder stores the label its creating call ran under (the call's label combined with the goal's).
  - **Listing:** `MCPRegistry` admits each listed reminder by its own label before the receipt is stored. Items the audience may not read, that have expired or that are fenced are dropped. A legacy reminder keeps its ID and due time, has its text withheld, and counts as tainted. The admitted items' sources are linked to the read's action record.
  - **Receipts:** the foreground and worker receipts fold the result labels into the prompt, reply, efference (as restrictions introduced at the current turn under D-G) and trace lineage.
  - **Delivery:** it keeps the stored label's taint, provenance, expiry, capture floor and sources. The delivery route still decides the audience.
  - **Legacy delivery:** delivered as tainted, expiring with its goal's label or its sources.
- **Regressions:** `tests/test_p4_1_reminder_provenance.py` (8 tests):
  - the Pass 4 scenario end to end, with no table or WAL bytes holding the text after the sweep;
  - in-room delivery after a restart (on the pre-fix code the stored copy is untainted);
  - per-item admission (audience, expiry, fence, legacy);
  - unchanged clean listing and clean delivery;
  - label persistence across restart;
  - v5→v6 migration;
  - the worker receipt path.
  
  Twelve wiring mutations of the fix are each caught.

---

## 4. Ledger of Resolved Phase 2 Findings (Verified Closed in Pass 3)

For architectural traceability, the table below records every spec-drift and adversarial audit finding caught and closed during Phase 2 development:

| ID | Origin | Subsystem | Defect Summary & Permanent Defense Now in Code |
| :--- | :---: | :--- | :--- |
| **`D1-1`** | Architect Wave 1 | `memory/privacy.py` | **LTM prompt-exposure trace survival:** `purge_events` & `sweep_expired_retention` now include `belief_ids`, `episode_ids`, `goal_ids`, `watch_ids`, and `anchor_ids` in `trace_context_events` cleanup (strictly outside `DERIVATION_EDGES` closure). |
| **`D1-2`** | Architect Wave 1 | `memory/sqlite_store.py` | **LTM upsert `visibility_scope` widening:** `_strictest_visibility_scope` enforces monotonic precedence (`private:__none__ > private:* > stream:* > household > public`) on `ON CONFLICT` updates across base + `ltm_episodes_fts` tables. |
| **`D2-1`** | Architect Wave 2 | `memory/consolidator.py` | **Forged `source_indices` taint/retention laundering:** Batches partition by `(stream_id, visibility_constraints, capture_policy, trust_bucket)` and compute `derived_label`, Decision 1 expiry, and `DERIVATION_EDGES` conservatively across **all** admitted batch events (§6.1 Principle 5). |
| **`D2-2`** | Architect Wave 2 | `memory/consolidator.py` | **Post-Day-90 efference forget lineage:** Live human STM ancestors of AI efference copies link directly in `source_event_ids` so Day-90 STM expiry preserves human `author_person_id` anchors for Day-100+ `"forget that"`. |
| **`D2-3`** | Architect Wave 2 | `memory/consolidator.py` | **`PRIVATE_ONLY` hint leak into `NORMAL` batches:** `_is_compatible_capture_policy` blocks `PRIVATE_ONLY` beliefs from entering `NORMAL` batch prompt hints or conflict transitions. |
| **`D3A-1`** | Architect Wave 3A | `runtime/engine.py` | **Fabricated `0.95` re-entry confidence fallback:** Removed fallback; `_handle_worker_completed` fails closed unless `goal_id` is present in `_goal_handoff_confidence`. |
| **`D3A-2`** | Architect Wave 3A | `runtime/engine.py` | **`NO_STORE` window contamination on worker re-entry:** Persistable goals pass `allow_no_store=False` into `assemble_context_bundle` and combine `[effective_label, resume_bundle.effective_label]` on all tool calls. |
| **`D3A-3`** | Architect Wave 3A | `runtime/engine.py` | **`wait_idle()` post-pop race:** `engine.wait_idle()` unconditionally awaits `workers.wait_idle()` inside its convergence loop until both engine turn tasks and worker jobs drain. |
| **`H1` + `L1-P2`** | Pass 1 & Pass 2 | `workers/base.py`, `goals.py`, `engine.py` | **Spoofed / premature `worker_completed` re-entry:** `WorkerRunner` maintains authoritative `SubmittedWorkerJob` + post-completion `WorkerExecutionRecord` registries; atomic one-shot `claim_completed_job` rejects in-flight, unknown, cross-worker, or replayed events and ignores mutable bus payload fields; `GoalManager` preserves `active_worker_job_ids` across store refreshes. |
| **`H2` + `R8`** | Pass 1 & Wave C | `workers/{research,coding}.py`, `engine.py`, `sqlite_store.py`, `privacy.py` | **Indefinite untrusted worker/STM/trace retention:** `ResearchWorker`, `CodingWorker`, and `< 0.80` STM turns stamp dynamic `<= 1d` Decision 1 expiry ceilings; worker re-entry traces attach atomic ephemeral `SourceAnchor`s swept on expiry (including `ObserveOnlyOutput`). |
| **`H3`** | Pass 1 | `consolidator.py`, `coordinator.py`, `sqlite_store.py`, `privacy.py` | **Post-Day-90 multi-hop retention laundering & Day-366 LTM->STM orphan efference:** `OutputCoordinator` writes classified `parent_kind` edges (`belief_assertion`, `ltm_episode`, `source_anchor`); `ConsolidationDaemon` runs transitive multi-hop BFS folding intermediate LTM/anchor deadlines & writing direct `source_anchor_ids`; `sweep_expired_retention` cascades expiring LTM into derived STM efference before orphan anchor GC. |
| **`H4`** | Pass 1 | `executive/goals.py`, `runtime/engine.py` | **Pass-2 recall escalation / `continue` goal label widening:** Pass-1 escalation defers goal creation; `GoalManager.narrow_goal_label` monotonically narrows RAM + SQLite goals (and deletes/wipes SQLite rows on `NO_STORE` transition). |
| **`M1` + `L2b`** | Pass 1 | `readability_fetch.py` | **DNS rebinding TOCTOU, proxy bypass & `<title>` billing:** `resolve_and_validate_public_url` + `_PinnedIPNetworkBackend` connect strictly to validated pinned public IPs with TLS SNI intact and `trust_env=False`; `<title>` tokens bill against 2k/12k caps. |
| **`M2` (Jail)** | Pass 1 | `dev_readonly.py` | **Unconfigured `cwd` fallback & `.git`/`.venv`/secret reads:** Default `DevReadonlyToolset()` fails closed (`dev_root_dir_not_configured`); `IGNORED_DIR_NAMES` and `.env`/`*.db*`/`*.sqlite*`/`*.pem`/`*.key` are blocked across raw and symlink-resolved paths. |
| **`M3` + `H1-P2`** | Pass 1 & Pass 2 | `runtime/engine.py` | **Cancel races & cancelled-goal resurrection on `continue`:** `_active_goal_aborts` cancels in-flight turns; `AckAndWorkOutput` re-verifies active DB goal post-ack before `submit_job`; `_apply_goal_ops` fails closed (`(None, False)`) when `goal_op=="continue"` targets a cancelled/purged/completed handle. |
| **`M2-P2`** | Pass 2 | `mcp/registry.py`, `privacy.py`, `engine.py` | **Untrusted `action_records` & `pending_confirmations` survival:** Non-grant worker proposals link `extra_source_ids=(worker_trace_anchor.source_id,)`; `sweep_expired_retention` wipes unexecuted untrusted proposals/confirmations and redacts executed non-grant untrusted args even on protected `OWNER` goals. |
| **`L1` / `L2a` / `L3-P2`** | Pass 1 & Pass 2 | `probes/runner.py`, `sqlite_store.py`, `engine.py` | **Probe fidelity, LTM trace tombstones & `active_goals_block` exposure:** `probe_slot2_contention` reserves real `thinking_tokens` & dynamic Slot 0 tokens; `record_trace` checks tombstones across STM/beliefs/episodes/goals; `handle_map` goal IDs log to `trace_context_events` across all 6 Executive trace sites. |

---

## 5. Findings Reproduced During the Phase 2 Refactor

Each was reproduced deterministically before its fix. The plan's findings table ([phase2_runtime_refactor_plan.md §4](phase2_runtime_refactor_plan.md#4-findings-to-remediate-and-characterize)) holds the full evidence and measurements.

| ID | Scenario reproduced | Disposition |
| :--- | :--- | :--- |
| `R-ISO1` | A restricted commitment pass's `observe_only` (or escalation) output was not re-dispatched by stance, so it still reached the goal-operation bridge and left an orphaned `active` goal whose summary appeared in later prompts. | Fixed `1b03b3a`: each of the three isolation sites dispatches by stance. |
| `R-IF1` | A tainted, expiring goal's summary appeared in a clean executive prompt while the trace reported `context_tainted=False`: goal text was appended after the bundle's label was computed. | Fixed `4e15886`: goals and pending confirmations are labelled fragments at every prompt site; expired goals are not rendered. `886196c` closes three goal-summary provenance bypasses. |
| `R-IF2` | A reply that paraphrased a tainted earlier reply with no shared tokens dropped its taint, expiry and lineage. | Fixed `3fd82a9` under D-G (8-turn horizon with lexical carry-over). |
| `R-OUT1` | With two sinks, the first changed the audience roster mid-emission and the second still received the old private content. | Fixed `f7e561e`: `DeliveryAuthorization` re-validated before every sink. |
| `R-WK1` | A roster change before submit, during a worker job or during re-entry left the goal in `awaiting_worker` with no job, permanently. | Fixed `9978bc7` under D-I: released to `active` with a version bump on every such exit and on restart. |
| `R-RCP1` | A stop after the tool batch but before the receipt reply left a succeeded goal `active` with no reply. | Fixed `e551e01`. |
| `R-EXC1` | An exception in foreground dispatch after goal binding leaves the goal `active`. | Recorded `e551e01`; fixed with `P4-3` in C14 (§3.4, §7). |
| `R-FN1` | A rolled-back sweep or purge unfenced an ID another in-flight flow relied on (two interleavings). | Fixed `b4d429d`. |
| `R-PC1` | A failed post-commit step skipped the sweep's remaining RAM sync and checkpoint. | Fixed `b4d429d`. |
| `R-TOP1` | Receipt prompts label stored reminder text by the call, not its source. | Re-rated High by Pass 4; fixed as `P4-1` (§3.7). |

## 6. Approved Deviations, Decisions & API/Schema Changes

| Item | What was approved | Where |
| :--- | :--- | :--- |
| D-E | Runtime dependency `google-re2` for code search; unsupported regex constructs are rejected with no fallback. | `dec5d0e`; plan C4 |
| D-G | Approved exception to "no data-retention-policy changes": replies within 8 turns of an untrusted or guest input inherit its taint and earliest expiry. | `675647d`, `3fd82a9`; `ARCHITECTURE.md` §6.1 item 5 |
| D-I | A stranded `awaiting_worker` goal returns to `active` (not cancelled), with no notification in Phase 2; a private owner notice is a TODO. | `af39f4e`, `9978bc7`; [REMAINING_WORK.md §4](REMAINING_WORK.md#4-deferred-todos) |
| D-B / schema v4 | `goals.label_json` persists each goal's complete label; legacy unlabelled goals stay unclassified (summary withheld, treated as tainted). | `d3847be`; `ARCHITECTURE.md` §7.2 |
| Schema v5 | One-time data-only cleanup of pre-fix untrusted anchors. | `f8e23d1`; `ARCHITECTURE.md` §7.2 |
| C2 trade-off | When another speaker spoke within the last 8 turns, a model-written goal summary that paraphrases the request falls back to the request's own wording. | `886196c`; plan C2 close-out |
| R-PC1 | After a sweep commits, finish every post-commit step, then re-raise the first failure. | `b4d429d` |
| API | `SqliteCognitiveStore.is_open` (read-only property). | `766fc75` |

## 7. Pass 4 (Fresh-Eyes, Read-Only) — December 19, 2026

Run by an independent agent with a clean context, against `refactor/phase2-runtime` at `3268eb1`. Every reproduction was run in a scratch copy, and closure evidence came from running the new tests against the pre-fix source.

**Verdict:** `HOLD`. Counts: `0 Critical · 1 High · 1 Medium (invariant-touching) · 0 Medium (hygiene) · 2 Low`.

**Closed:** `H1-P3` (D1–D4), `M1-P3`, `L1-P3`, `R-ISO1`, `R-IF1` (goal and confirmation text), `R-IF2` (conforms to D-G), `R-OUT1`, `R-RCP1`, `R-FN1` and `R-PC1`. The `L2-P3` live evidence is consistent. No unapproved schema, API or behaviour drift, and no §14 scope creep.

| ID | Severity | Finding | Disposition |
| :--- | :--- | :--- | :--- |
| `P4-1` | High | `R-TOP1` re-rated (§3.7): guest-derived reminder text laundered through receipts into untainted prompts and outlived its retention. | Fixed (§3.7; `5f5dbdd`). |
| `P4-2` | Medium (invariant-touching: I-07, D-I) | A source in a worker job's hand-off label is forgotten while the job runs. `WorkerRunner` then suppresses the completion, or the re-entry claim fails before the `finally` that releases the goal, and the goal stays `awaiting_worker`. This predates the R-WK1 fix. | Fixed (`3cd0ff6`), see below. |
| `P4-3` | Low | A stream sink that raises (a disconnecting client) after the tools ran leaves the goal `active` with no reply: a real producer for `R-EXC1`. | Fixed (`196f53e`), see below; closes `R-EXC1`. |
| `P4-4` | Low | `search_code` and `list_files` walk the whole dev root before the 2 s deadline starts (15 s on a 232k-file root). This predates C4. | Fixed (`22def44`), see below. |

**`P4-2` fix.** The fix covers three exits. The audit named two, and the third was found while reproducing them.

| Exit | Cause |
| :--- | :--- |
| The runner suppresses a completion | A hand-off source was fenced while the job ran. |
| The re-entry claim fails | The purge evicted a published completion before its claim, or only the claim saw the fence. |
| The pre-submit re-check submits nothing | It skipped the release when a hand-off source was fenced. |

- `WorkerRunner` reports each submitted job whose completion it drops instead of delivering, once per job and never after `close()`, through `set_drop_listener`.
- The engine handles each report on a tracked task. `WorkerReentry.handle_dropped` takes the stream lock, removes the job from its goal and runs the R-WK1 compare-and-swap at the job's version.
- The pre-submit exit now releases whether or not a hand-off source is fenced.
- The compare-and-swap still refuses a goal that has ended, moved on, has another active job, or whose own sources are fenced, so forgetting a goal's own source still ends it.
- **Regressions:** `tests/test_p4_2_dropped_worker_release.py` (6 tests):
  - the three exits, plus a fence that only the claim sees;
  - forgetting the goal's own source still ends it;
  - a delivered job is never reported as dropped.
  
  On the pre-fix code the three exit tests fail with the goal in `awaiting_worker`, and the auditor's reproduction passes on the fix.
- **Mutations:** 6 of 8 caught. The two survivors are unreachable: a consumed-job guard, now removed as redundant, and the job-version pin. A goal in `awaiting_worker` with no job exists only inside a turn that holds the stream lock the release waits for, so the pin cannot be reached; it stays as the documented contract.

**`P4-3` fix (closes `R-EXC1`).**
- **Sinks fail closed:** stream sinks and stream-end sinks now fail closed, as text sinks already did. A failure is logged and the stream is aborted, so the coordinator refuses later chunks and the end sinks hear one aborted end. The deliberation then ends as aborted, and the receipt path settles the goal from its tool outcomes, as for any stopped receipt (`R-RCP1`).
- **Turn-level settle:** an exception that still escapes a foreground phase runs `StanceHandlers.settle_goal_after_failed_turn` from the turn, then propagates:
  - A goal created that turn is settled by its tool outcomes if a tool ran, and cancelled otherwise.
  - An `awaiting_worker` goal with no job is released (R-WK1).
  - A goal awaiting confirmation is left to the confirmation flow.
  - A goal continued from an earlier turn is left as it was.
- **Regressions:** `tests/test_p4_3_turn_failure_settles_goal.py` (6 tests):
  - the Pass 4 scenario, where the goal completes and nothing raises;
  - a failing stream-end sink;
  - an error after a tool ran, which completes the goal and still propagates;
  - a continued goal left `active`;
  - an error before submit, which releases the `awaiting_worker` goal;
  - the coordinator closing a failed stream itself.
  
  On the pre-fix code four of them fail; the continued-goal guard passes on both. The `R-EXC1` baseline pin in `tests/test_c7_turn_phases.py` is reversed from `active` to `cancelled`.
- **Mutations:** 7 of 8 caught. The survivor is the open-confirmation guard on the cancel. It is reachable only if an error lands inside the registry after it creates a confirmation and before the call returns, so it stays as a defensive check.

**`P4-4` fix.**
- `DevReadonlyToolset._iter_safe_files` now yields files lazily and takes a deadline, which it checks at every directory and every file. `search_code` starts its deadline before the walk, and `list_files` now has one, the same `MAX_SEARCH_DURATION_SEC` (2 s).
- When the walk stops at the deadline, both tools report `truncated`. Results within the deadline are unchanged, in the same order.
- **Measured on `/usr/share`:** `search_code` went from 15.83 s to 2.00 s and `list_files` from 16.90 s to 2.00 s; both now report `truncated`.
- **Regressions:** `tests/test_p4_4_dev_walk_deadline.py` (5 tests):
  - a slow walk stops at the deadline, for both tools;
  - results under the deadline are unchanged;
  - a tree of directories with no files stops at the deadline (only the per-directory check can stop it);
  - one directory of slow-to-check files stops at the deadline (only the per-file check can stop it).
  
  On the pre-fix code both slow-walk tests fail.
- **Mutations:** 6 of 6 caught.

**Backlog** (does not affect the verdict):
- The API-change list in §6 omits several additive keyword arguments: `emit(abort_event, efference_restrictions)`, `update_status(from_statuses)` and others.
- The `continue` goal branch has no 0.80 identity floor.
- Tool-free replies mark the goal `completed` before the final audience re-check.
- Private watch nudges pass no `abort_event`.
- There is a stray `TODO(D-I)` comment in `engine.py`.
- The C4 close-out's RE2 per-line cost claim is optimistic: 14–41 ms on varied 4 KiB lines. The bound still holds.
- `purge_events` keeps the evict-then-checkpoint shape.

**Corrected:** the auditor read `dirty=0` in the live-gate metadata as conflicting with the untracked `tools/live_gate.sh`. At run time the script was outside the repository, so the tree was clean. Its baseline note was right, and §2 now cites `a410939`.

### 7.1 Pass 4 Re-Run — December 20, 2026

Run by a new independent agent with a clean context, against `22def44`; the audit copy was checked byte-identical to that commit. It compared the fixes against `git archive` extracts of each pre-fix commit.

**Verdict:** `HOLD`. Counts: `0 Critical · 1 High · 0 Medium · 0 Low`.

**Closed:**
- The Pass 3 findings: `H1-P3` (D1–D4), `M1-P3` (the Pass 3 patterns re-run at about 2 ms) and `L1-P3`. `L2-P3` is consistent.
- Every refactor-found fix, `R-EXC1` included.
- From the first run: `P4-2`, `P4-3` and `P4-4`. The auditor checked the drop listener against cancellation, purge, restart and concurrent re-entry. On `/usr/share`, `search_code` takes 2.00 s and `list_files` 0.01 s, both truncated.
- No schema, API or scope drift: v4, v5 and v6 are approved, and the only new dependency is `google-re2` (D-E).
- `P4-1`: the reported scenario is closed, but not the class (`P4B-1`).

| ID | Severity | Finding | Disposition |
| :--- | :--- | :--- | :--- |
| `P4B-1` | High (same class as `P4-1`; §6.1 Principle 3, §7.3 Decision 1, I-01, I-02) | A write proposed during worker re-entry that needs confirmation was stored, on approval, under the approver's "yes" combined with the goal's label. Re-entry never narrows the goal's label, and a confirmation stored no label. So a reminder made from untrusted research output was stored clean with no expiry, and so was the reply copy. After a restart, listing it put the text into an `UNTAINTED` prompt, and the day-8 sweep left it in `reminders`, short-term memory, its index and the list receipt. This predates the first run. | Fixed (`7eb5c30`), see below. Closed on the approval path by the second re-run (§7.2). |

**`P4B-1` fix (architect decision: schema v7 `pending_confirmations.label_json`, chosen over narrowing the goal's label as the better long-term design).**
- **The confirmation keeps its proposal's label:** each confirmation now stores the label its proposing call ran under. That is the call's context label combined with the goal's, with the call's extra sources added, the worker output anchor among them. Before the fix, those extra sources reached only the action record.
- **Approval uses it:** approval folds this label (`confirmation_proposal_label`) into the approved action's stored output and into the confirmation reply. A confirmation stored before v7 counts as the goal's unclassified floor (tainted, inferred). The proposal's sources also fence the approval.
- **Reminder lineage:** a reminder is now linked to its label's sources, so the sweep and a purge reach it. This also covers the foreground path from `P4-1`.
- **Shared change:** every call's content label now carries its extra sources, so stored output is linked to them too.
- **Regressions:** `tests/test_p4b_1_confirmation_label.py` (5 tests):
  - the auditor's scenario, end to end;
  - a clean confirmation keeps its untainted label across a restart, and its reply stays untainted;
  - a confirmation stored before v7 is approved as tainted;
  - the v6→v7 migration;
  - approval is refused once the proposal's source is forgotten.
  
  On the pre-fix code all five fail. The schema-version checks in five test files move from 6 to 7.
- **Mutations:** 9 of 9 caught.

**Backlog** (does not affect the verdict):
- `WorkerRunner._reported_drops` grows by one entry per dropped job for the life of the process.
- The `P4-4` deadline is cooperative: `os.walk` lists a whole directory before yielding, and a hanging `stat` or `resolve` is not interrupted.
- A legacy reminder keeps `due_at_label` while its text is withheld, and its stand-in label has no expiry.
- The first run's backlog is still open.

### 7.2 Pass 4 Re-Run 2 — December 20, 2026

Run by another new independent agent with a clean context, against `7eb5c30`; the audit copy was checked byte-identical to that commit.

**Verdict:** `HOLD`. Counts: `0 Critical · 1 High · 1 Medium (invariant-touching) · 0 Low · 0 Medium (hygiene)`.

**Closed:**
- The Pass 3 findings `H1-P3`, `M1-P3` and `L1-P3`; `L2-P3` is consistent.
- Every refactor-found fix, `R-WK1` (D-I) and `R-EXC1` included.
- `P4-1` on the reported path. The auditor also checked that a reminder made from Alice's private belief is rerouted to `dm:alice` once Bob joins.
- `P4-2`, `P4-3` and `P4-4` (`search_code` and `list_files` both stop at 2.0 s on `/usr/share`, truncated).
- `P4B-1` on the approval path: approved output and the reply carry the proposal's label, its sources fence approval, and v6→v7 migrates.
- No schema, API or scope drift.

| ID | Severity | Finding | Disposition |
| :--- | :--- | :--- | :--- |
| `P4C-1` | High (same class as `P4-1` and `P4B-1`; §6.1 Principle 3, §7.3 Decision 1, I-01, I-02) | A pending confirmation's summary was rendered into later prompts (foreground, worker re-entry and the private-watch nudge, all through `GoalManager.context_fragments`) under its goal's label, not its own stored v7 label. After a restart within the confirmation's TTL, Alice's next clean turn put untrusted research text into an `UNTAINTED` prompt: a medium-risk `home.set_thermostat` ran unconfirmed, the reply was stored clean, and a reminder the model copied from the text was stored clean and survived the sweep. A pre-v7 confirmation rendered the same way, and the ambiguous-approval prompt listed proposals under the approver's label. | Fixed (`97881e2`), see below. Closed by the third re-run (§7.3). |
| `P4C-2` | Medium (invariant-touching; I-01, D-B) | The cancel acknowledgement skipped a legacy (unlabelled) goal's label and showed its summary, which prompts withhold, so the delivered ack and its stored copy were clean with no expiry. Reachable only on a database migrated from v3 that still holds an active legacy goal. | Fixed (`97881e2`), see below. Closed by the third re-run (§7.3). |

**Fixes.**
- **`P4C-1`:** a confirmation's fragment now carries its goal's label combined with `confirmation_proposal_label`, the same label approval uses: the stored proposal label, or the goal's unclassified floor (tainted, inferred) for a confirmation stored before v7. The ambiguous-approval prompt combines the approver's label with each listed proposal's goal and proposal labels.
- **`P4C-2`:** the cancel acknowledgement combines a legacy goal's unclassified floor and shows `UNCLASSIFIED_GOAL_SUMMARY` ("a goal from before labels were recorded") in place of its summary.
- **Regressions:** `tests/test_p4c_confirmation_fragment_label.py` (6 tests, built on the auditor's reproductions):
  - the auditor's scenario: after a restart the owner's next turn is tainted and the medium-risk write is not executed unconfirmed;
  - the fragment carries the proposal's taint, provenance, expiry and sources;
  - a confirmation stored before v7 renders as tainted;
  - text copied from the proposal into a reminder keeps its label and is gone after the day-8 sweep;
  - the ambiguous-approval prompt is clean for clean proposals and tainted for pre-v7 ones;
  - the cancel ack for a legacy goal is tainted and withholds the summary.

  On the pre-fix code all six fail.
- **Mutations:** 6 of 6 caught.

**Backlog** (does not affect the verdict):
- `label_from_watch_item` makes up a clean `user_stated` label for an unlabelled watch item; the `text_sim` dev command creates such items.
- Approval's `_validate_dispatch_context` checks the approver's and the goal's labels but not the confirmation's own. Not exploitable now: the audience revision is bound, and the confirmation TTL is shorter than any label expiry.
- The earlier runs' backlog is still open.

### 7.3 Pass 4 Re-Run 3 — December 20, 2026

Run by another new independent agent with a clean context, against `97881e2`; the audit copy was checked identical to that commit.

**Verdict:** `HOLD`. Counts: `0 Critical · 1 High · 0 Medium · 0 Low`.

**Closed:**
- The Pass 3 findings `H1-P3`, `M1-P3` and `L1-P3`; `L2-P3` is consistent with the recorded probe data.
- Every refactor-found fix.
- `P4-2`, `P4-3`, `P4-4`, `P4B-1` (approval path), `P4C-1` and `P4C-2`. For `P4C-1` the auditor checked every use of a confirmation's summary; for both, the six regressions fail on `7eb5c30` and pass at `97881e2`.
- `P4-1` for listing and receipts; delivery visibility is `P4D-1`.
- No schema, API or scope drift.

| ID | Severity | Finding | Disposition |
| :--- | :--- | :--- | :--- |
| `P4D-1` | High (same class as `P4-1`, `P4B-1` and `P4C-1`; §6.1 item 1, §6.4, I-02, I-06) | A reminder written during worker re-entry (or by approving a re-entry proposal) took the goal's scope, which re-entry never narrows, while its stored label held the private scope of the text it copied. Due delivery replaced the label's visibility with that broader scope. Scenario: Alice, alone in a channel, has a private belief recalled; an unrelated coding hand-off follows; re-entry copies the private text into a reminder; Bob (household) joins; the reminder is delivered into the channel and its copy stored as `stream:<channel>`. Predates C14: delivery built its visibility from the reminder's scope before `P4-1`, and `P4-1` kept that. | Fixed (`4ceae6d`), see below. |

**`P4D-1` fix.**
- **Creation:** a reminder's recorded scope is the strictest scope of its label, as `create_goal` does (`strictest_goal_visibility_scope`, now public).
- **Delivery:** routing checks every scope of the stored label, both against the target stream's allowed scopes and for the closed-channel member-tier check. Delivered where it was created, the reminder keeps all its label's scopes. Rerouted to the owner's DM, its visibility is the owner's private scope, and it is dropped if the label holds another person's private scope or the fail-closed scope. This covers rows stored before the fix with the broader scope.
- **Regressions:** `tests/test_p4d_1_reminder_visibility.py` (5 tests):
  - the auditor's scenario: the reminder takes `private:alice` and, after Bob joins, goes to Alice's DM, not the channel;
  - a row stored with the goal's broad scope is still routed by its label;
  - delivered in its own channel, the reminder keeps every label scope;
  - a label holding another person's private scope is not rerouted;
  - the member-tier check covers every label scope.

  On the pre-fix code all five fail.
- **Mutations:** 6 of 6 caught.

**Backlog** (does not affect the verdict):
- Approval checks the approver's and goal's label expiry but not the confirmation's own. During re-entry, a window turn near its expiry can lapse inside the 120 s confirmation TTL, so the action would run on expired content (the reply and later reads are refused as expired). Not reproduced.
- In the ambiguous-approval prompt, a pre-v7 confirmation whose goal is not in memory contributes no label.
- A re-entry `AskConfirmOutput` sets the goal to `awaiting_confirmation` with no pending confirmation behind it.
- The private watch lane's `handle_ambient` leaves a DM goal `active` for Clarify and AskConfirm outputs.
- A research hand-off's `phrased_context` may carry private-labelled text to an external fetch. It is labelled, but the spec has no egress rule.
- The `P4-4` walk's prune loop does not check the deadline per subdirectory.
- The earlier runs' backlog is still open.

### 7.4 Label-Class Sweep (Author, Before the Next Re-Run) — December 20, 2026

Four Pass 4 runs each found one path in the same class: content stored, rendered or delivered under a label broader, cleaner or longer-lived than its source (`P4-1`, `P4B-1`, `P4C-1`, `P4D-1`). Each fix closed the reported path, not the class. Before the next fresh re-run, the author swept the class across the code. This is not an audit: the next re-run still decides.

**Method.** Every place a label is:
- built from scratch (each `InformationLabel(...)` constructor);
- overwritten field by field rather than combined (`model_copy` on visibility, taint, provenance, expiry or sources);
- paired with a scope taken from a goal or context rather than from the label.

Also every `output.emit` site (text against label), and every store that keeps text with its own scope or label: reminders, confirmations, watch items, goals, source anchors, traces and consolidated memory. Suspect sites were reproduced before any change.

**Fixed:**
- **Watch proposals.** A watch item's recorded scope, which routes it, came from the turn while its label came from the commitment context. A watch proposed from Alice's private recall was stored `stream:<channel>` / `current_stream` with a `private:alice` label (reproduced). Prompts filter watches by label as well, so no private text reached another person's prompt in the reproduction. The scope now follows the label's strictest scope, so such a watch is private to its owner and nudges by DM.
- **Recovered due reminders.** `resume_stream_playback` rebuilt a due reminder from SQLite without its stored label (a gap left by `P4-1` on that one path), so it was delivered as a legacy reminder: the untrusted provenance and the label's expiry were lost. It now keeps the label.
- **Worker anchor scope.** The source anchor recorded during re-entry took the goal's scope; it now takes the strictest scope of the turn's labels. Consolidation rebuilds an anchor's label from its scope, so this keeps a later consolidation from widening it.
- **Unlabelled watch items** (I-01). `label_from_watch_item` made up a clean `user_stated` label for a watch item with no label. It now counts as unclassified (tainted, inferred), as for a goal (C3). The `text_sim` dev console, the only runtime creator of unlabelled watches, now gives its watches an explicit owner label.

**Checked, no change:**
- Every other `emit` site: fixed text, a combined label, or metadata only. The forget receipt shows speaker and time, never content.
- The confirmation reply replaces its lineage, but the goal tracks its label's sources as its source events, so nothing is lost (checked by experiment).
- The watch-label expiry handoff on a retention sweep (`P6-MED-1`) is the approved retention design.
- Traces carry no label of their own; none is marked trainable, and the export requires a label.
- Consolidation, merger and worker label builders rebuild from stored fields with fail-closed defaults, or are floors that are always combined.
- The private watch lane's DM goal takes its bundle's label; re-entry writes no goals or memory proposals.

**Regressions:** `tests/test_c14_label_class_sweep.py` (4 tests). All four fail on `4ceae6d`; 4 of 4 mutations caught. The `text_sim` change is a dev console and is not covered.

**Commit:** `2121756`.

### 7.5 Pass 4 Re-Run 4 — December 20, 2026

Run by another new independent agent with a clean context, against `2121756`, after the label-class sweep.

**Verdict:** `HOLD`. Counts: `0 Critical · 1 High · 1 Medium (invariant-touching) · 0 Low`.

**Closed:**
- The Pass 3 findings and every refactor-found fix.
- `P4-1` to `P4-4`, `P4B-1`, `P4C-1`, `P4C-2` and `P4D-1`.
- The four sweep fixes (§7.4).
- No schema, API or scope drift.

| ID | Severity | Finding | Disposition |
| :--- | :--- | :--- | :--- |
| `P4E-1` | High (same class; §6.1 item 1, §7.3 Decision 1, I-02) | The `MEDIUM-2` ungrounded fallback widens an ungrounded commitment's label only by other-speaker, lower-trust or tainted turns. Content the same speaker said or saw, including a private recall quoted back to them and a private goal in view, was skipped. Scenario: Alice, alone in a channel, has a private belief recalled; next turn the model writes a reminder that paraphrases it, sharing no token with it. The reminder was stored under the channel label and delivered into the channel after Bob (household) joined. Goal summaries had the same gap. Predates C14. | Fixed (`6503122`), see below. |
| `P4E-2` | Medium (invariant-touching; I-10; a regression from `P4-1`) | Since `P4-1` a reminder stores the label it was created under, and a request's label expires with its raw text (90 days for a household member). A household reminder due after day 90 was refused at delivery, recorded as `outcome_unknown` although no sink was tried (I-10), and dropped from listings. The retention sweep keeps such a reminder (protected), so its text stayed stored but unusable. At `3268eb1` (before C14) the same reminder was delivered. | Fixed (`6503122`; the architect chose the option), see below. |

**`P4E-1` fix.**
- `label_narrows(base, other)` (new, `security/commitment_labels.py`): whether folding `other` into `base` adds a visibility constraint, a stricter capture policy or taint.
- The ungrounded fallback in `resolve_commitment_label` also folds in any window turn or goal fragment whose label narrows the commitment context's label, whoever said it. `goal_summary_is_eligible` refuses a summary under the same rule.
- Expiry and trusted provenance are not compared. A trusted turn's expiry is its raw retention, and the assistant's own clean replies are `self_output`, so every earlier turn would count. Untrusted content is tainted, so it and its binding expiry are folded in already.
- **Regressions:** `tests/test_p4e_1_ungrounded_private_paraphrase.py` (5 tests):
  - the auditor's scenario: the reminder keeps `private:alice` and goes to Alice's DM, not the channel;
  - a paraphrase of a private goal in view keeps the private label;
  - a goal summary paraphrasing a private recall is not stored;
  - `label_narrows` compares visibility, capture and taint only;
  - a control: a paraphrase of channel-only content keeps the channel scope.

  On the pre-fix code the four defect tests fail and the control passes. The auditor's reproduction passes on the fix.
- **Mutations:** 6 of 6 caught.

**`P4E-2` fix.** Architect decision (December 20, 2026): a reminder from trusted content is not bound by its request's raw-retention window. The alternatives were handing the expiry off as for watch items (`P6-MED-1`), dropping content expiry from every trusted percept label, or keeping the limit and only reporting it.
- `reminder_storage_label(label)` (new, `security/commitment_labels.py`): an untainted label whose provenance is neither `external_untrusted` nor `inferred` drops its `content_expires_at`. The reminder lasts until it is delivered or cancelled. Tainted or untrusted content keeps its binding expiry (Decision 1), so `P4B-1` and `P4D-1` are unaffected.
- It applies when a reminder is created, and when a stored reminder is loaded back (start-up recovery of pending and due reminders, playback resume). So a row stored at v6 or v7 with such an expiry is covered without a migration.
- At delivery, a source the retention sweep has already tombstoned no longer binds a reminder with a recorded label. The sweep keeps the tombstoned STM row with its past `retention_expires_at`, and since `P4-1` the delivered copy also takes the stored label's sources. So the copy expired at birth. A legacy reminder (no recorded label) still expires with its sources.
- I-10: a reminder whose label has expired is recorded `failed`, and no sink is tried. `outcome_unknown` stays for a sink that was tried.
- **Regressions:** `tests/test_p4e_2_reminder_retention.py` (6 tests):
  - a household reminder due at day 100 is delivered after the sweep tombstones its request;
  - it is listed at day 100;
  - the storage rule drops only a clean expiry;
  - a clean expiry already stored is dropped when pending and due reminders are loaded;
  - and on playback resume;
  - an expired tainted reminder is recorded `failed`, with nothing sent.

  On the pre-fix code all six fail. The auditor's three reproductions pass on the fix.
- **Mutations:** 8 of 8 caught.
- `tests/test_p4_1_reminder_provenance.py`: the listing test's expired item now uses a tainted label. A clean label no longer gives a reminder a binding expiry.

**Backlog** (does not affect the verdict):
- The private-watch DM `extra_note` and the goal-summary fallback can include descriptions of watches that were dropped.
- `eligible_agenda` does not check a watch label's expiry.
- The RAM watch-label handoff replaces the expiry whenever a source is wiped. The SQLite one does so only if it has already expired.
- A household goal's label expires at 90 days (its summary is withheld and a cancel ack refused). This predates C14, and is the goal form of `P4E-2`.
- `label_narrows` could compare expiry once trusted percepts stop treating raw retention as content expiry.
- The retention sweep runs only at engine start; there is no periodic sweep.
- `WITHHELD_REMINDER_TEXT` was missing from the plan's API list (added now).
- The earlier runs' backlog is still open.

**Commit:** `6503122`.

### 7.6 Pass 4 Re-Run 5 — December 20, 2026

Run by another new independent agent with a clean context, against `6503122`; the audit copy was checked byte-identical to that commit.

**Verdict:** `HOLD`. Counts: `0 Critical · 1 High · 2 Medium (invariant-touching) · 0 Low`.

**Closed:**
- The Pass 3 findings, every refactor-found fix, `P4-1` to `P4-4`, `P4B-1`, `P4C-1`, `P4C-2`, `P4D-1` and the four sweep fixes. Each was checked by running its scenario or its regressions against the pre-fix parent.
- The reported paths of `P4E-1` and `P4E-2`. The classes were not closed: `P4F-1`, `P4F-2` and `P4F-3`.
- Tainted and untrusted labels keep their expiry on every reminder path checked.
- No schema, API or scope drift.

| ID | Severity | Finding | Disposition |
| :--- | :--- | :--- | :--- |
| `P4F-1` | High (same class as `P4E-1`; §6.1 item 1, I-02, I-04) | A watch item's stored description is `predicate: value`, but the `MEDIUM-2` grounding check looked only at the value. A predicate paraphrasing Alice's private recall skipped the fallback, so the watch was stored as `stream:<channel>` with a clean channel label. Once Bob (household) joined, it appeared in his turn's Stage 1/2 prompt. Predates C14. | Fixed (`65a0737`), see below. |
| `P4F-2` | Medium (invariant-touching; I-02, I-08; acceptance matrix "No-overlap paraphrase retains prior dependencies") | `P4E-1` counted only content in view that was narrower than the commitment context (visibility, capture or taint). A no-overlap paraphrase of a clean, same-scope recall that the assistant had quoted back kept neither the recall's lineage nor its expiry. After the fact was purged, the reminder and goal summary paraphrasing it survived. Predates C14. | Fixed (`65a0737`; the architect chose the option), see below. |
| `P4F-3` | Medium (invariant-touching; I-07; `P4E-2` not closed without a restart) | The `P4E-2` fix ignored only *tombstoned* sources at delivery, but the retention sweep runs only at engine start. In a process that stayed up past day 90, the request's STM row was live with a past `retention_expires_at`. The delivered copy expired at birth and the household reminder was recorded `failed`. | Fixed (`65a0737`), see below. |

**`P4F-1` fix.** A watch proposal's predicate and value are both grounded, each separately: one joined string makes cross-field word pairs that appear in neither field.
- **Regressions:** `tests/test_p4f_1_watch_predicate.py` (4 tests):
  - the auditor's scenario: the watch keeps `private:alice`;
  - none of Bob's prompts carries the paraphrase;
  - the grounding check covers the predicate;
  - a control: a channel recall keeps the channel scope.

  On the pre-fix code the three defect tests fail.
- **Mutations:** 1 of 1 caught.

**`P4F-2` fix.** Architect decision (December 20, 2026): everything in view is a possible source. The alternatives were inheriting only from turns that carry recalled memory, or accepting the residual and changing the acceptance matrix.
- An ungrounded durable proposal (tool call, grant or watch) combines the label of every window turn and goal fragment in view, whoever said it: scope, taint, expiry and lineage. It is not shown to be independent of any of them. For a reminder, a clean expiry is then dropped at storage (`P4E-2`).
- A goal summary that adds words beyond the restricted context is kept only when nothing else is in view. Otherwise the goal is summarized by the current request. Goals created later in a conversation get plainer summaries.
- `label_narrows` (added for `P4E-1`) is removed; the rule no longer needs it. `is_other_or_lower_trust_turn` is no longer called but is kept: it predates C14 (C5).
- **Changed tests:**
  - `test_c0_goal_continue_unknown_handle_creates_goal`: the second goal's summary is now its request (`@cat the kitchen`).
  - In `tests/test_p4e_1_ungrounded_private_paraphrase.py`, the goal-summary control now expects a paraphrase of channel content to be refused too, and the `label_narrows` unit test is removed (4 tests).
- **Regressions:** `tests/test_p4f_2_paraphrase_lineage.py` (5 tests):
  - after the fact is purged, a reminder paraphrasing it is gone (a channel room and a `partial_unknown` room);
  - so is a goal summary paraphrasing it;
  - unit tests for the fallback and the summary rule.

  On the pre-fix code all five fail.
- **Mutations:** 5 of 5 caught.

**`P4F-3` fix.** For a reminder with a recorded label, a source already past its retention no longer binds at delivery, whether or not the sweep has tombstoned it. A legacy reminder still expires with its sources.
- **Regressions:** `tests/test_p4f_3_reminder_no_restart.py` (2 tests):
  - the household reminder is delivered at day 100 with no restart;
  - a legacy reminder in the same position is still recorded `failed` with nothing sent.

  On the pre-fix code the first fails.
- **Mutations:** 2 of 2 caught.

The auditor's three reproduction files (8 tests) pass on the fix.

**Backlog** (does not affect the verdict):
- `reminder_storage_label` drops every trusted expiry, not only the request's raw retention: for example a recalled household belief's 365-day bound. A purge still reaches the reminder through its lineage, but the fact simply expiring does not. Put to the architect to confirm the scope of the `P4E-2` decision.
- Public watch fragments count toward the broad bundle's label but are never rendered in the Executive prompt. This over-labels; it leaks nothing.
- The `§7.5` item on `label_narrows` comparing expiry no longer applies: `P4F-2` folds expiry in.
- The earlier runs' backlog is still open.

**Commit:** `65a0737`.

### 7.7 Pass 4 Re-Run 6 — December 20, 2026

Run by another new independent agent with a clean context, against `65a0737`.

**Verdict:** `HOLD`. Counts: `0 Critical · 1 High · 1 Medium (invariant-touching) · 0 Low`.

**Closed:**
- The Pass 3 findings (and `L2-P3` consistent with its recorded data), every refactor-found fix, `P4-1` to `P4-4`, `P4B-1`, `P4C-1`, `P4C-2`, `P4D-1` and the four sweep fixes.
- `P4E-1`, `P4E-2`, `P4F-1` and `P4F-3`. `P4F-2` for reminders, goals and watches with a goal; its observe-only path is `P4G-1`.
- No schema, API or scope drift.

Both findings have one root cause, which predates C14: a stored copy whose label records its sources, with no derivation edge to them. So the purge and the retention sweep, which follow edges, did not reach it. `P4B-1` added the edges for reminders, and goal ops add them for foreground goals; two stores were missed. The §7.4 sweep had checked the DM goal's label but not its lineage.

| ID | Severity | Finding | Disposition |
| :--- | :--- | :--- | :--- |
| `P4G-1` | Medium (invariant-touching; I-08, I-02; `P4F-2` not closed on the observe-only path) | A watch was linked only to its request and its goal. An `observe_only` turn has no goal, so a watch paraphrasing a fact the assistant had quoted back recorded the fact in its label but had no edge to it. After `purge_events([fact])`, the watch stayed in SQLite and in RAM, and its text reached the next turn's prompt. | Fixed (`5a69a31`), see below. |
| `P4G-2` | High (same class as `H1-P3` and `P4-1`; §7.3 Decision 1, I-08, I-02) | The private watch lane stored its DM goal under the whole DM bundle's label (room window turns included) but linked it only to the triggering percept and the matched watches' sources. Its summary is model text. After Bob's room turn was purged, the goal stayed active, and after a restart (fence gone) it was rendered into Alice's DM prompts. A guest's text copied into the summary outlived the guest's 7-day retention: at day 9 the sweep and WAL checkpoint left the canary bytes in the database. | Fixed (`5a69a31`), see below. |

**`P4G-1` fix.** A watch is linked to every source its label records, as a reminder is: derivation edges by node kind, the purge fence checked over them, and RAM eviction when any of them is purged.
- **Regressions:** `tests/test_p4g_1_watch_label_lineage.py` (3 tests):
  - the auditor's scenario: the observe-only watch is purged with the fact, in SQLite, RAM and later prompts;
  - a control: a watch with a goal is purged too;
  - a watch is linked to, evicted by and fenced by its label's sources.

  On the pre-fix code the defect test and the unit test fail; the control passes.
- **Mutations:** 3 of 3 caught.

**`P4G-2` fix.** The DM goal's parents are the matched watches' sources and every source of the label it is stored under, as foreground goals pass their commitment parents.
- **Regressions:** `tests/test_p4g_2_dm_goal_lineage.py` (2 tests):
  - the DM goal is purged with the room turn it paraphrased, and nothing of it is rendered after a restart;
  - a guest's text copied into the DM goal is gone, bytes included, after the guest's 7-day retention.

  On the pre-fix code both fail.
- **Mutations:** 1 of 1 caught.

The auditor's purge and guest-retention reproductions pass on the fix.

**Architect decision (December 20, 2026): derived commitments outlive the fact's expiry.** The auditor's second `P4G-1` reproduction lets the recalled fact reach its *own* expiry (a 30-day bound) instead of being purged. After the sweep, the observe-only watch's row was still stored with its label expired: unusable, but its text remained. The `P6-MED-1` handoff covers expired STM sources, not a fact's own bound, and the sweep wipes descendants only of untrusted expiring roots. The architect decided that a commitment derived from trusted content outlives the fact's own expiry, as reminders already did (`P4E-2`); a purge of the fact still removes it through its lineage.
- `commitment_storage_label` (renamed from `reminder_storage_label`, now shared) applies to watch items too: `AttentionAgenda.add_watch_item` and `load_from_store` drop a trusted label's expiry, so a watch lasts until its own `expires_at`. Tainted or untrusted content keeps its binding expiry.
- **Regressions:** `tests/test_p4g_3_watch_outlives_fact_expiry.py` (3 tests): the auditor's scenario keeps a usable watch with its lineage; a clean expiry already stored is dropped on load; a tainted watch keeps its expiry. On the pre-fix code the first two fail.
- **Mutations:** 3 of 3 caught.
- This also settles the `§7.6` backlog item on `reminder_storage_label` dropping a recalled fact's bound: intended.
- Goals are not changed for now (architect, December 20, 2026): a household goal's label still expires with its request's 90-day raw retention, as recorded in the `§7.5` backlog.
- **Commit:** `71f0817`.

**Backlog** (does not affect the verdict):
- A watch's label expiry is handed off only by the sweep, which runs at start-up. In a process that stays up, a watch likely stops matching after expiry. This is the watch analogue of `P4F-3`. Not reproduced.
- `claim_reminder_due` refuses a reminder whose `source_event_id` row is tombstoned and records no outcome. It relies on the sweep having cleared that ID first.
- `resume_stream_playback` re-claims reminders already `due` (DUE→DUE), which could double-deliver one in flight. Not reproduced.
- The earlier runs' backlog is still open.

**Commit (P4G-1, P4G-2):** `5a69a31`.

### 7.8 Pass 4 Re-Run 7 — December 20, 2026

Run by another new independent agent with a clean context, against `71f0817`.

**Verdict:** `HOLD`. Counts: `0 Critical · 0 High · 1 Medium (invariant-touching) · 0 Low`.

**Closed:**
- The Pass 3 findings (and `L2-P3` consistent with its recorded data), every refactor-found fix, `P4-1` to `P4-4`, `P4B-1`, `P4C-1`, `P4C-2`, `P4D-1`, the four sweep fixes, `P4E-1`, `P4E-2`, `P4F-1` to `P4F-3`, `P4G-1` and `P4G-2`. Most were checked by running their regressions on the pre-fix tree.
- The watch-lifetime decision (`71f0817`): tainted or untrusted content keeps its expiry on every path found.
- A purge-residue scan of every table, the WAL and the database files after forgetting the fact behind a `P4F-2` reminder: no residue.
- No schema, API or scope drift.

| ID | Severity | Finding | Disposition |
| :--- | :--- | :--- | :--- |
| `P4H-1` | Medium (invariant-touching; same class as `P4G-1` and `P4G-2`; I-08, I-01, I-02) | A watch proposed from Alice's private recall in a channel has a label holding both `private:alice` and that channel's scope; since the §7.4 watch-scope fix it is routed privately. When Bob's turn in another room matched it, the private watch lane's DM bundle dropped the watch fragment (the channel scope is not allowed in her DM). The lane still put every matched watch's description into the DM prompt (the matched note) and used it as the DM goal summary's fallback, and the goal was linked to none of the watch label's sources. After the fact was purged the goal kept its text, and after a restart it was rendered into Alice's DM prompts. Reachable since `2121756`. | Fixed (`cb3e952`), see below. |

**`P4H-1` fix.**
- Ambient path: only the watches the DM bundle admitted are used for the matched note, the summary fallback and the goal's links. When none is admitted, the lane sends nothing (its nudge would have been refused at emit anyway).
- Direct out-of-band nudge (the auditor's first backlog item): a watch whose label the DM may not show is left out, so the other watches are still nudged. Before, one such watch made the whole nudge fail at emit.
- **Regressions:** `tests/test_p4h_1_dropped_watch_text.py` (3 tests):
  - end to end: nothing of the watch reaches Alice's DM prompt or a DM goal, and nothing of the fact is left in any table after she forgets it;
  - with one admissible and one channel-scoped watch, the DM prompt and goal summary carry only the admissible one;
  - the direct nudge is delivered with only the admissible watch.

  On the pre-fix code all three fail.
- **Mutations:** 3 of 3 caught.

**Backlog** (does not affect the verdict):
- Worker re-entry shows a legacy goal's raw summary in its utterance, which D-B says to withhold. The prompt is still tainted through the goal's floor. Not reproduced.
- Two watch checks look only at the watch's own ID, request and goal, not its label sources: the pending-eviction check in `AttentionAgendaManager.load_from_store` and the "fenced mid-flight" filter in `perception_turn.py`. Both are race windows; purge closure itself goes through the `P4G-1` edges.
- The earlier runs' backlog is still open.

**Commit:** `cb3e952`.

### 7.9 Pass 4 Re-Run 8 — December 20, 2026

Run by another new independent agent with a clean context, against `cb3e952`.

**Verdict:** `HOLD`. Counts: `0 Critical · 0 High · 1 Medium (invariant-touching) · 0 Low`.

**Closed:** every earlier finding, including `P4H-1` and the watch-lifetime decision; most by running the fix commit's regressions on its parent tree. No schema, API or scope drift.

| ID | Severity | Finding | Disposition |
| :--- | :--- | :--- | :--- |
| `P4I-1` | Medium (invariant-touching; same root cause as `P4G-1` and `P4G-2`; I-08, I-02) | The Stage 1/2 prompts list every eligible public watch's description. What is stored from them (the `stage2_full_parse` trace, and the parse written onto the request's STM row when no window turn was in view) was linked only to the window turns, the request and the matched watches' requests, never to the watches shown. With no window turn in view, a new goal's default summary was Stage 2's `topic_summary`, and the goal-summary rule (`P4F-2`) does not count watches as in view. Scenario: an observe-only watch paraphrasing a recalled fact; after a restart Bob addresses the cat and Stage 2's topic paraphrases the watch; after the fact was purged (the watch goes, `P4G-1`), the paraphrase stayed in the trace, on the STM row and, with a `clarify` reply, in an active goal's summary rendered into Bob's next prompt. Private watches were already guarded (NO_STORE traces, request-text summary). Predates C14. | Fixed (`a94b7c5`), see below. |

**`P4I-1` fix.**
- The Stage 1 and Stage 2 traces are linked to every watch rendered into those prompts, its request and its goal. A watch is itself linked to its label's sources (`P4G-1`), so forgetting a recalled fact behind it reaches the trace through the watch. (Linking the traces to the label sources directly was tried and is redundant: its mutation survived.)
- A parse is written onto the request's STM row only when nothing but the request was in view: no window turn and, now, no watch. Otherwise it is kept only as the linked trace (P6-HIGH-1).
- A new goal's default summary is the request, not Stage 2's topic, when any watch was shown (`PerceptionResult.agenda_rendered`, new).
- `tests/test_c7_turn_phases.py` pins the number of fields of each turn frame; `PerceptionResult` now has 6. This is an internal turn type, not the facade contract.
- **Regressions:** `tests/test_p4i_1_perception_watch_lineage.py` (3 tests):
  - the parse of a shown watch is kept only as a linked trace and goes with the fact;
  - a new goal is summarized by the request, and nothing of the paraphrase is left or rendered after the purge;
  - a control: a self-contained parse (no window turn, no watch) is still stored on the request's row.

  On the pre-fix code the two defect tests fail and the control passes.
- **Mutations:** 3 of 3 caught.

**Backlog** (does not affect the verdict):
- A reminder delivered after its request's 90-day retention stores its delivered copy with no retention deadline. The next start-up sweep removes it through lineage, so nothing outlives its source; it is an inconsistency, not a leak.
- A matched private watch the DM bundle drops (`P4H-1`) is still marked fired, so its cooldown is spent with no nudge sent.
- When Stage 2 saw private watches and there are no memory queries, the copied public parse keeps `target_name` and `mentioned_entities` from the private-lane parse. Predates C14.
- The `P4H-1` filter in the direct nudge checks audience but not label expiry; this matters only for legacy watches.
- The earlier runs' backlog is still open.

**Commit:** `a94b7c5`.

### 7.10 Pass 4 Re-Run 9 — December 20, 2026

Run by another new independent agent with a clean context, against `a94b7c5`.

**Verdict:** **`EXIT RECOMMENDED`**. Counts: `0 Critical · 0 High · 0 Medium (invariant-touching) · 0 Medium (hygiene) · 1 Low`. The §8.4 rule (no Critical, High or invariant-touching Medium; at most 3 hygiene Mediums) is met.

**Closed:** every earlier finding (the Pass 3 findings, the refactor-found fixes, `P4-1`–`P4-4`, `P4B-1`, `P4C-1`, `P4C-2`, `P4D-1`, the §7.4 sweep fixes, `P4E-1`–`P4I-1` and the watch-lifetime decision). For each fix commit the auditor ran its regressions on the commit's parent tree (they fail, apart from the controls) and at `a94b7c5` (they pass). `L2-P3` was checked against the stored live-gate data, not re-run. No schema, API or scope drift: schema v7, the only new dependency `google-re2` (D-E), `PerceptionResult.agenda_rendered` an internal turn type.

The author checked the result: the audit copy matches `git archive a94b7c5` apart from the auditor's two test files, and both of its tests ran as reported.

| ID | Severity | Finding | Disposition |
| :--- | :--- | :--- | :--- |
| `P4J-1` | Low (no information-flow or authority impact) | `resume_stream_playback` re-claims every due reminder with `expected_statuses=(DUE,)`, and `claim_reminder_due` allows DUE→DUE. If a reminder's delivery is still waiting on a slow sink when playback resumes on its stream, a second `timer_fired` is published and the sink gets the same reminder (same `delivery_id`) twice. Both deliveries pass the audience, fence and label checks. Listed in the §7.7 backlog as not reproduced; now reproduced. | Fixed after this run: `_fire_reminder` tracks reminders with a delivery attempt in flight and does not re-fire them (the guard clears when the attempt returns, so deferred reminders still fire on resume). `tests/test_p4j_1_resume_duplicate.py`. Not yet re-audited. |

**Backlog** (does not affect the verdict):
- An expired watch is never tombstoned or swept: it is only skipped at load, so its description stays in SQLite until its sources are purged.
- `PersonalMcpServer.invoke` for `create_reminder` returns "purged_by_privacy_fence" from its final fence check after the row and its edges are written, and leaves them; a concurrent purge's closure is expected to catch them. Not reproduced.
- The `delete_reminder` permission-denied reason shows the reminder owner's person ID.
- The earlier runs' backlog is still open: `eligible_agenda` has no label-expiry check (legacy watches only); re-entry AskConfirm leaves a goal `awaiting_confirmation` with nothing pending; the DM lane leaves a goal `active` for Clarify and AskConfirm outputs; the copied public parse keeps `intent` and entities from the private-lane parse.

### 7.11 Phase 2 Housekeeping & Pass 4 Backlog Cleanup

Post-exit cleanup resolving `R-PC1` parity on `purge_events` and safe non-blocking backlog items from §§7–7.10 without disturbing pinned C0/Pass-4 contracts or architect-deferred decisions.

**Resolved:**
- **`R-PC1` post-commit parity on `PrivacyManager.purge_events` (§3.6, §7):** post-commit RAM eviction and WAL truncate checkpoint now both run even if an earlier step raises; the first non-cancellation exception propagates at the end while subsequent failures are logged, and `asyncio.CancelledError` propagates immediately (`src/cat_ai/memory/privacy.py`; `tests/test_c12_sweep_post_commit.py`).
- **`WorkerRunner._reported_drops` bounding (§7.1):** replaced the unbounded set with a FIFO-bounded `OrderedDict` (`_MAX_REPORTED_DROPS = 1024`), cleared on `close()`, preserving once-per-job semantics for live and recently dropped jobs (`src/cat_ai/workers/base.py`; `tests/test_phase2_backlog_housekeeping.py`).
- **`DevReadonlyToolset._iter_safe_files` per-subdirectory deadline check (§7.3):** added `deadline.passed()` check inside the `sorted(dirnames)` prune loop (`src/cat_ai/mcp/builtin_servers/dev_readonly.py`; `tests/test_p4_4_dev_walk_deadline.py`).
- **`PersonalMcpServer` `delete_reminder` denial message (§7.10):** returns `"permission_denied"` without disclosing the reminder owner's `person_id` (`src/cat_ai/mcp/builtin_servers/personal.py`; `tests/test_phase2_backlog_housekeeping.py`).
- **Watch label expiry filtering (§7.5, §7.9, §7.10):** `AttentionAgendaManager.eligible_agenda` skips watches whose recorded label has expired, and `PrivateWatchLane.emit_out_of_band` filters by `label_not_expired` alongside audience scope (`src/cat_ai/state/attention_agenda.py`, `src/cat_ai/runtime/private_watch_lane.py`; `tests/test_phase2_backlog_housekeeping.py`).
- **Private watch fired-state & `abort_event` propagation (§7, §7.9):** `PerceptionTurn` marks only public watches fired immediately; `PrivateWatchLane` marks private watches fired only after DM admission and delivery, and passes `turn_abort` to `OutputCoordinator.emit` on both ambient and out-of-band nudges (`src/cat_ai/runtime/private_watch_lane.py`, `src/cat_ai/runtime/perception_turn.py`, `src/cat_ai/runtime/engine.py`; `tests/test_phase2_backlog_housekeeping.py`).
- **Watch label-source checks (§7.8):** `AttentionAgendaManager.load_from_store` pending-eviction checks and `PerceptionTurn`'s mid-flight fence filter now inspect `label.source_ids` (and `source_goal_id` in `PerceptionTurn`) alongside watch and request IDs (`src/cat_ai/state/attention_agenda.py`, `src/cat_ai/runtime/perception_turn.py`; `tests/test_phase2_backlog_housekeeping.py`).
- **Tool-free `RespondOutput` pre-completion validation (§7):** `StanceHandlers.reply_without_tools` re-checks closing state, `turn_abort`, `audience_revision`, purge fences, and reply label audience/expiry admission before marking a goal `completed` (`src/cat_ai/runtime/stance_handlers.py`; `tests/test_phase2_backlog_housekeeping.py`).
- **`GoalOps` `continue` identity floor (§7):** enforced `ident.identity_confidence >= 0.80` before allowing a speaker to continue an owned goal (`src/cat_ai/runtime/goal_ops.py`; `tests/test_phase2_backlog_housekeeping.py`).
- **Worker re-entry legacy goal summary withholding (§7.8, D-B):** `WorkerReentry.build_reentry_context` withholds raw summary text (`"(summary withheld: unlabelled goal)"`) in both `worker_result_block` and `utterance` when `goal.label is None` (`src/cat_ai/runtime/worker_reentry.py`; `tests/test_phase2_backlog_housekeeping.py`).
- **Confirmation label expiry & pre-v7 ambiguous approval (§7.2, §7.3):** `MCPRegistry.execute_approved_confirmation` passes the confirmation's own label to `_validate_dispatch_context` (and checks persistence under the durable side-effect gate), and `ControlLane._emit_ambiguous_confirmation_prompt` retains the store-loaded parent goal so pre-v7 confirmations contribute their goal and proposal labels even when the goal is not cached in RAM (`src/cat_ai/mcp/registry.py`, `src/cat_ai/runtime/control_lane.py`; `tests/test_phase2_backlog_housekeeping.py`).
- **Copied public parse sanitization (§7.9, §7.10):** when Stage 2 saw private watches and produced no memory queries, `PerceptionTurn` builds a clean `FullParseLLMOutput` without carrying private-lane `intent`, `target_kind`, `target_name`, `complexity_hint`, `mentioned_entities`, or `matched_watch_indices` (`src/cat_ai/runtime/perception_turn.py`; `tests/test_phase2_backlog_housekeeping.py`).
- **Expired `watch_items` retention sweep (§7.10):** `RetentionSweepPlanner` collects non-tombstoned `watch_items` with `expires_at <= now` so `sweep_expired_retention` tombstones expired watch descriptions/hints/labels in SQLite and evicts them from RAM (`src/cat_ai/memory/retention_sweep.py`; `tests/test_phase2_backlog_housekeeping.py`).
- **Stray `TODO(D-I)` cleanup (§7):** removed the mis-indented `TODO(D-I)` comment in `src/cat_ai/runtime/engine.py` (still tracked in `docs/REMAINING_WORK.md §4`).

**Intentionally Deferred / Kept As-Is:**
- **Worker re-entry `AskConfirmOutput` status (§7.3, §7.10):** left `awaiting_confirmation` unchanged because `tests/test_c0_worker_reentry_characterization.py::test_c0_worker_reentry_stance_effects[ask_confirm]` explicitly pins `goal_status="awaiting_confirmation"`.
- **`PrivateWatchLane.handle_ambient` DM goals on `Clarify`/`AskConfirm` (§7.3, §7.10):** kept `active` because `tests/test_p4g_2_dm_goal_lineage.py` and `tests/test_p4h_1_dropped_watch_text.py` explicitly assert that clarifying DM nudges leave an active DM goal in `dm:<owner>` (matching foreground `reply_without_tools`).
- **Household goal 90-day expiry (§7.5, §7.7):** architect-deferred decision; unchanged.
- **`R-WK1`/`D-I` private owner notice:** deferred to Phase 3 chat bridges (`docs/REMAINING_WORK.md §4`).
- **Other low-priority / operational backlog items:** cooperative `os.walk` / hanging `stat` limits (§7.1), legacy reminder `due_at_label` (§7.1), research hand-off egress policy (§7.3), periodic vs. start-up-only retention sweep (§7.5, §7.7), RAM vs. SQLite watch-label handoff expiry nuance (§7.5), public watch fragment over-labelling (§7.6), `claim_reminder_due` reliance on sweep clearing tombstoned `source_event_id` (§7.7), post-90d reminder delivered-copy retention deadline (§7.9), `create_reminder` final fence-check residual (§7.10), and doc-only notes in §7 (additive kwargs in §6, RE2 per-line timing).

---

## 8. Fresh-Eyes Audit (`a1e2400..c5c3fc1`: `P4J-1`, Dynamic Context Allocator, Glimmer/DFlash & Housekeeping) — December 21, 2026

Run by an independent read-only auditor with a clean context across `a1e2400..c5c3fc1`.

**First run verdict:** `HOLD`. Counts: `0 Critical · 3 High · 3 Medium (invariant-touching) · 0 Medium (hygiene) · 6 Low`.

**Verified Clean:** `9536277` (`P4J-1`), `c5c3fc1` (all 14 Phase 2 housekeeping fixes + `R-PC1` + `virtual_home` runtime toggle), `Muse-Glimmer-1.5-30B` + `DFlash-2` escaping/prompting/HTTP-501 wipe fallback/thresholds, post-trim `ContextBundle` coherence, quarantine fencing, `legacy_pinned` parity, and all import/structural boundaries.

| ID | Severity | Finding (in `07dda2b`) | Fix |
| :--- | :--- | :--- | :--- |
| `AUD-01` | High | Privacy KV eviction bypass across 3 paths: `_undo_unstarted_lease_sync` restored invalidated cached snapshots without calling `_start_eviction`; `acquire()` Checkpoint 2 ignored `waiter.lease._cache_invalidated` / `interruption_cause()` when no `validate_context` was attached; unstarted `release()` skipped `evict_cached_unit` on invalidated or previously cached slots. | Fixed in `src/cat_ai/runtime/resource_allocator.py` (`_undo_unstarted_lease_sync`, `acquire`, `release`). Regressions: `test_aud01_path_{a,b,c}_*`. |
| `AUD-02` | High | `ExecutiveDeliberation` discarded `report_completion_occupancy` and charged `static_system_prefix` (~373 tok) as `resident_tokens` instead of actual prompt+cache+predicted occupancy, allowing unified KV oversubscription. | Fixed in `src/cat_ai/runtime/deliberation.py`: charge actual `report_completion_occupancy` (conservative fallback to `slot_res.reserved_tokens`). Regression: `test_aud02_*`. |
| `AUD-03` | High | `PerceptionTurn` ignored elastic `granted_prompt_tokens`, omitted Stage 2 suffix in sizing, bypassed strict live tokenization, and never called `report_completion_occupancy` on Slot 0. | Fixed in `src/cat_ai/runtime/perception_turn.py`, `src/cat_ai/perception/micro_gate.py`, `src/cat_ai/perception/full_parser.py` (worst-case Stage 2 sizing, post-grant elastic shrink + strict recount, `ContextVar`-scoped Stage 2 timings + `MicroGateOutput.timings`, `report_completion_occupancy` & exact `resident_tokens`). Regressions: `test_aud03_*`. |
| `AUD-04` | Medium (invariant) | `release()` did not re-check `backend_epoch` after `confirm_unit_released` (allowing stale-epoch `evict_cached_unit` onto a live post-restart lease), lacked `CancelledError` quarantine on the late-race erase loop, and called `validate_context()` before the `try:` block. | Fixed in `src/cat_ai/runtime/resource_allocator.py` and `src/cat_ai/runtime/inference_queue.py` (`_LlamaSlotLifecycleAdapter` epoch guard, re-checks before every `evict_cached_unit`, late-race `CancelledError` quarantine, fail-closed `validate_context` inside `try:`). Regressions: `test_aud04{a,b,c}_*`. |
| `AUD-05` | Medium (invariant) | `invalidate_scopes(scope_tags=set())` and `engine._evict_ram_ids(set())` crashed with `TypeError` on `max(...)`; `InferenceQueue(backend_identity=...)` called missing `PriorityResourceAllocator.set_backend_identity`. | Fixed in `src/cat_ai/runtime/resource_allocator.py`, `src/cat_ai/runtime/engine.py`, `src/cat_ai/runtime/inference_queue.py`. Regression: `test_aud05_*`. |
| `AUD-06` | Medium (invariant) | Lower-priority unpinned waiter could backfill onto a higher-priority queued waiter's `pinned_unit`. | Fixed in `src/cat_ai/runtime/resource_allocator.py` (`_evaluate_immediate_plan` excludes higher-or-equal waiters' pinned units from backfill candidates). Regression: `test_aud06_*`. |

Also fixed from non-blocking Low notes: `consolidator.py` re-runs `count_rendered_tokens_strict` after elastic post-grant rebuild, `resource_allocator.py` `_grace_fire` calls `_dispatch_waiters()` after removing invalidated waiters, and `llama_client.py` retries `_uses_muse_spark_template` after transient errors (`test_low04_*`). *(Note: `deliberation.py` keeps `was_aborted` gated on `PRIVACY_INVALIDATION` so `AUTH_REVOCATION` wipes KV on release while still recording `executive_plan:escalate_think` as pinned by `tests/test_c8_decisions.py`.)* All regressions in `tests/test_audit_07dda2b_fixes.py` (12 tests).

### 8.1 Fresh-Eyes Re-Audit 1 (`a1e2400..af3feba`) — December 21, 2026

Run by a new independent read-only auditor against `af3feba`.

**Verdict:** `HOLD`. Counts: `0 Critical · 0 High · 5 Medium (invariant-touching) · 0 Medium (hygiene) · 1 Low`.
**Closed:** `AUD-02`, `AUD-05`, and all reported regression paths of `AUD-01`/`AUD-03`/`AUD-04`/`AUD-06`.

| ID | Severity | Finding | Fix |
| :--- | :--- | :--- | :--- |
| `REA-01` | Medium (invariant) | Multi-unit late-race invalidation during a later unit's `await` left earlier units `"cached"`, and unstarted `release()` with `requested_cache > 0` relabeled invalidated prior cached KV. | Fixed in `src/cat_ai/runtime/resource_allocator.py`: post-loop multi-unit invalidation sweep before commit, and unstarted leases over prior cached snapshots cannot retain cache or relabel prior KV. Regressions: `test_rea01_*`. |
| `REA-02` | Medium (invariant) | Foreground HTTP timeouts / transport errors (`planner.py`, `micro_gate.py`, `full_parser.py`) returned `aborted=False` without flagging transport error, skipping `/slots` idle confirmation and retaining cache on busy slots. | Fixed in `planner.py`, `deliberation.py`, `micro_gate.py`, `full_parser.py`, `perception_turn.py`: propagate `transport_error` and force `aborted=True, resident_tokens=0, wipe_on_release=True` (preserving graceful degradation UX). Regressions: `test_rea02_*`. |
| `REA-03` | Medium (invariant) | `validate_context()` remained unguarded at Checkpoint 2 (`acquire`), `_dispatch_waiters`, `_grace_fire`, `_validate_request`, and `_mark_lease_active`. | Fixed in `src/cat_ai/runtime/resource_allocator.py`: centralized `_safe_validate_context()` failing closed to `PRIVACY_INVALIDATION` at every call site; undo unstarted lease synchronously before `cleanup_bridges()`. Regressions: `test_rea03_*`. |
| `REA-04` | Medium (invariant) | `_can_achieve_target_with_reclaim_or_hard_preempt` / `_drive_waiter_reclaim_and_preempt` ignored higher waiters' `pinned_unit` and non-starvation guards. | Fixed in `src/cat_ai/runtime/resource_allocator.py`: shared `_higher_waiter_constraints()` enforced across both immediate admission and reclaim/preemption, excluding higher waiters' pinned units from availability, eviction, and preemption. Regressions: `test_rea04_*`. |
| `REA-05` | Medium (invariant) | `PerceptionTurn` public re-parse `pub_slot` omitted `FullParser` timings consumption and `report_completion_occupancy`. | Fixed in `src/cat_ai/runtime/perception_turn.py`: clear/consume timings + transport error and call `report_completion_occupancy(pub_slot, ...)` inside `pub_slot`. Regression: `test_rea05_*`. |
| `REA-06` | Low | `ConsolidationDaemon` post-grant live recount did not catch `TokenizationUnavailableError`. | Fixed in `src/cat_ai/memory/consolidator.py` (caught at both post-grant recount and outer batch handler). Regression: `test_rea06_*`. |

Also cleaned up backlog notes: `InferenceQueue.evict_resident_cache(id_slot=...)` calls `_dispatch_waiters()` (`test_backlog1_*`), `_undo_unstarted_lease_sync` runs before `await cleanup_bridges()`, and removed duplicate `slot.backend_epoch` assignment in `handle_backend_restart`. All regressions in `tests/test_audit_rea_fixes.py` (11 tests).

### 8.2 Fresh-Eyes Re-Audit 2 (`a1e2400..d994ff3`) — December 22, 2026

Run by a new independent read-only auditor against `d994ff3`.

**Verdict:** `HOLD`. Counts: `0 Critical · 0 High · 4 Medium (invariant-touching) · 0 Medium (hygiene) · 3 Low`.
**Closed:** `REA-01`, `REA-02`, `REA-05`, `REA-06`, and Backlog `#1/#2/#3`; zero regressions across `AUD-01`..`AUD-06`, `c5c3fc1`, or `9536277`.

| ID | Severity | Finding | Fix |
| :--- | :--- | :--- | :--- |
| `REA2-01` | Medium (invariant) | Checkpoint 2 (`acquire()`) called `_undo_unstarted_lease_sync()` on `PRIVACY_INVALIDATION` / `AUTH_REVOCATION` / validator exception without marking `waiter.lease._cache_invalidated = True`, restoring prior cached KV when no `invalidate_scopes()` epoch bump occurred. | Fixed in `src/cat_ai/runtime/resource_allocator.py`: resolve cause first and mark `waiter.lease._cache_invalidated = True` on invalidation/auth/backend causes before `_undo_unstarted_lease_sync()` (without mutating external `abort_event`). Regression: `test_rea2_01_*`. |
| `REA2-02` | Medium (invariant) | Pinned-unit path in `_can_achieve_target_with_reclaim_or_hard_preempt` omitted unit-pool `ClassReserve` checks, allowing spurious eviction/preemption when reserves still barred admission. | Fixed in `src/cat_ai/runtime/resource_allocator.py`: enforce `_pinned_reserve_ok()` on the pinned-unit branch (skipping reserve-bound higher-class cached slots). Regression: `test_rea2_02_*`. |
| `REA2-03` | Medium (invariant) | `_higher_waiter_constraints()` compared unaged `req.base_priority` against aged `hw_eff` (breaking equal-priority FIFO upon aging) and only collected `reserved_pinned_units` inside `for ud in req.unit_demands` (allowing scalar-only waiters to evict higher waiters' coupled pinned slots). | Fixed in `src/cat_ai/runtime/resource_allocator.py`: thread `req_effective_priority` + `now_mono` through queued waiter checks, preserve equal-`base_priority` FIFO when aged, and collect `reserved_pinned_units` unconditionally. Regressions: `test_rea2_03a_*`, `test_rea2_03b_*`. |
| `REA2-04` | Medium (invariant) | Backfill non-starvation checked `sd.min_units` against raw capacity while `_evaluate_immediate_plan` granted `sd.desired_units`, starving higher-priority waiters once their victims cleared. | Fixed in `src/cat_ai/runtime/resource_allocator.py`: compute per-pool `max_backfill_scalars` (accounting for higher-class reserves withheld against `hw` and excluding only `hw`'s own pinned slot occupant), cap grants in `_evaluate_immediate_plan`, and reject unattainable targets in `_can_achieve_target_with_reclaim_or_hard_preempt`. Regression: `test_rea2_04_*`. |
| `REA2-05` | Low | `acquire()` fast-path `prefer_full` check omitted `higher_waiters=self._waiters`, causing spurious `AllocatorQueueFullError` instead of elastic immediate admission when queue full. | Fixed in `src/cat_ai/runtime/resource_allocator.py`: pass `higher_waiters=self._waiters, now_mono=t0`. Regression: `test_rea2_05_*`. |
| `REA2-06` | Low | Multi-unit `release()` late-race sweep omitted `_safe_validate_context()` re-check, and `ResourceLease` stored only the first unit pool's `backend_epoch`. | Fixed in `src/cat_ai/runtime/resource_allocator.py`: re-check `_safe_validate_context()` in post-await and post-loop sweeps, and track per-unit-pool `backend_epochs` via `lease.backend_epoch_for(up_id)`. Regressions: `test_rea2_06a_*`, `test_rea2_06b_*`. |
| `REA2-07` | Low | `PerceptionTurn` `pub_slot` did not `return None` when aborted/invalidated mid-`parse_public`. | Fixed in `src/cat_ai/runtime/perception_turn.py`: mirror `slot0_res` by returning `None` on abort/fence/validator invalidation while preserving fallback only on `pub_transport_err`. Regression: `test_rea2_07_*`. |

All regressions in `tests/test_audit_rea2_fixes.py` (11 test cases).

### 8.3 Fresh-Eyes Re-Audit 3 (`a1e2400..c267fee`) — December 22, 2026

Run by a new independent read-only auditor against `c267fee`.

**Verdict:** `HOLD`. Counts: `0 Critical · 0 High · 4 Medium (invariant-touching) · 0 Medium (hygiene) · 2 Low`.
**Closed:** `REA2-03`, `REA2-05`, `REA2-06`, `REA2-07`; zero regressions across `947 passed`. All remaining findings localized to `src/cat_ai/runtime/resource_allocator.py`.

| ID | Severity | Finding | Fix |
| :--- | :--- | :--- | :--- |
| `REA3-01` | Medium (invariant) | `except BaseException:` rollback in `acquire()` omitted `_safe_validate_context()` / `invalidation_event` checks, restoring invalidated cached KV on concurrent task cancellation. | Extracted `_mark_unstarted_lease_if_invalidated()` and called it across all 3 rollback paths (`except BaseException:`, `waiter.error`, and Checkpoint 2), dispatching waiters before `cleanup_bridges()`. Regression: `test_rea3_01_*`. |
| `REA3-02` | Medium (invariant) | `_non_preemptible_*_usage_by_class` credited `quarantined`/`releasing`/`evicting` slots into `by_class` (violating `P2-C3`), masking higher-class reserves during backfill. | Removed `by_class` credit for degraded states (`quarantined`/`releasing`/`evicting`), keeping them in `total` only to match `_scalar_charges` / `_unit_charges`. Regressions: `test_rea3_02a_*`, `test_rea3_02b_*`. |
| `REA3-03` | Medium (invariant) | `_non_preemptible_*_usage_by_class` ignored `hw.request.preempt_lower_priority == False`, allowing `hard_abort`/`graceful_yield` backfillers to cumulatively starve a non-preempting higher waiter. | Passed `can_preempt=hw.request.preempt_lower_priority` and added post-simulation verification in `_can_achieve_target_with_reclaim_or_hard_preempt` excluding only actually-preempted victims. Regression: `test_rea3_03_*`. |
| `REA3-04` | Medium (invariant) | Step 1/Step 2 warm-reused pinned-slot interaction double-counted `pslot.scalar_charge` and ignored `max(old_cached, target)`, causing livelock under scalar `ClassReserve`s / `max_backfill_scalars` and warm-cache self-eviction. | Tracked `warm_reused_pinned` into Step 2 with exact `_warm_state` `max(old_cached, target)` peak checking, cold-evicting `warm_pslot` only when `old_cached > target` cannot fit warm (without touching other caches unnecessarily) and excluding `warm_pslot` when other idle caches suffice. Regressions: `test_rea3_04{a,b,c}_*`. |
| `REA3-05` | Low | Unpinned Step 1 and scalar Step 2 cache loops did not skip reserve-bound higher-class cached slots (`owner_class < req.scheduling_class` and `charge <= reserve`). | Added exact reserve-bound skip in unpinned Step 1 (`has_free_already or reserve_fails`) and scalar Step 2 (`_is_scalar_reserve_bound`). Regression: `test_rea3_05_*`. |
| `REA3-06` | Low | `_commit_grant_sync` stamped first-pool `b_epoch` onto every slot in multi-backend leases, and `_grace_fire()` did not re-check `deadline_mono`, `abort_event`, or `invalidation_event`. | Stamped `b_epochs.get(up_id, b_epoch)` per unit pool and guarded `_grace_fire()` on deadline, abort, and invalidation events. Regression: `test_rea3_06_*`. |

All regressions in `tests/test_audit_rea3_fixes.py` (11 test cases).

### 8.4 Fresh-Eyes Re-Audit 4 (`a1e2400..2002fce`) — December 22, 2026

Run by a new independent read-only auditor against `2002fce`.

**Verdict:** `HOLD`. Counts: `0 Critical · 0 High · 5 Medium (invariant-touching) · 0 Medium (hygiene) · 2 Low`.
**Closed:** `REA3-01`, `REA3-02`, `REA3-05`, `REA3-06`; zero regressions across `958 passed`. All remaining findings localized to `src/cat_ai/runtime/resource_allocator.py`.

| ID | Severity | Finding | Fix |
| :--- | :--- | :--- | :--- |
| `REA4-01` | Medium (invariant) | Warm-reused `"reserved"`/`"active"` slots did not track inherited prior cached `scope_tags`, allowing `invalidate_scopes()` on a prior event's tag to miss the slot across Checkpoint 2, `_mark_lease_active()`, and `release()`. | Added per-unit `lease._inherited_cache_scopes` + `_lease_prior_cache_invalidated()` checked in `invalidate_scopes()`, Checkpoint 2, `_mark_lease_active()`, and `release()`, propagated merged tags on cache retention, and replaced epoch bumps with a monotonic `_invalidation_seq`. Regressions: `test_rea4_01a_*`, `test_rea4_01b_*`. |
| `REA4-02` | Medium (invariant) | `_non_preemptible_*_usage_by_class` omitted un-evictable idle `"cached"` slots when `hw.request.preempt_lower_priority == False`, allowing backfillers to starve `hw` on both scalar and unit pools. | Counted non-excluded idle `"cached"` slots in `total` and `by_class` whenever `not can_preempt` (excluding caller-evicted `idle_to_evict` in post-simulation verification). Regressions: `test_rea4_02a_*`, `test_rea4_02b_*`. |
| `REA4-03` | Medium (invariant) | Ignoring in-flight `"evicting"` slots plus unconditional `_dispatch_waiters()` in `acquire()` caused warm-cache self-eviction (`old_cached > target`) and spurious `hard_abort` of active leases (`H3`). | Simulated in-flight `"evicting"` slots in `_plan_reclaim_or_preempt()`, returned early in B1/Case A on `pending_evicting`, and only called `_dispatch_waiters()` in `acquire()` when a synchronous (`hooks=None`) eviction completed. Regressions: `test_rea4_03a_*`, `test_rea4_03b_*`. |
| `REA4-04` | Medium (invariant) | Synchronous (`hooks=None`) `_start_eviction()` inside `_dispatch_waiters()` and `_grace_fire()` left slots `"available"` without re-dispatching, deadlocking queued waiters until `TimeoutError`. | Added `_start_evictions_sync_aware()`, bounded re-dispatch pass loop in `_dispatch_waiters()`, and post-eviction `_dispatch_waiters()` in `_grace_fire()`. Regression: `test_rea4_04_*`. |
| `REA4-05` | Medium (invariant) | `acquire()` `finally:` suppressed outer `asyncio.CancelledError` during wait-task teardown and returned a live `ResourceLease`. | Replaced `contextlib.suppress` teardown with `cur_task.cancelling()`-aware drain that rolls back any granted unstarted lease and re-raises `CancelledError`. Regression: `test_rea4_05_*`. |
| `REA4-06` | Low | `shrink_lease_scalar()` while `"reserved"` could lower `slot.scalar_charge` below `previous_cached_snapshot[6]`. | Clamped floor to `max(min_occupied_floor, slot.previous_cached_snapshot[6])` while `"reserved"`. Regression: `test_rea4_06_*`. |
| `REA4-07` | Low | `halt_pool()` did not cancel armed grace timers, and `_grace_fire()` checked `abort_event` before `validate_context`/`invalidation_event` and omitted halted-pool guards. | Added `_fail_halted_waiters()` in `halt_pool()`, enforced `H4` precedence + halted-pool check in `_grace_fire()`, and unified `can_preserve_warm` dry-run for all `old_cached > target`. Regression: `test_rea4_07_*`. |

All regressions in `tests/test_audit_rea4_fixes.py` (10 test cases).

### 8.5 Fresh-Eyes Re-Audit 5 (`a1e2400..1ea7c7b`) — December 22, 2026

Run by a new independent read-only auditor against `1ea7c7b`.

**Verdict:** `HOLD`. Counts: `0 Critical · 0 High · 1 Medium (invariant-touching) · 0 Medium (hygiene) · 2 Low`.
**Closed:** `REA4-01`, `REA4-02`, `REA4-03`, `REA4-05`, `REA4-06`, `REA4-07`; zero regressions across `968 passed`.

| ID | Severity | Finding | Fix |
| :--- | :--- | :--- | :--- |
| `REA5-01` | Medium (invariant) | `_dispatch_waiters()` did not break and restart the pass immediately when a higher waiter completed a synchronous (`hooks=None`) eviction, letting lower waiters in the same pass steal freed capacity (causing priority inversion, spurious `hard_abort`, and `prefer_full` `desired_units` theft). | Enumerated `self._waiters`; whenever `_drive_waiter_reclaim_and_preempt(...)` returns `sync_freed=True`, extend `still_waiting` with `self._waiters[idx:]` and `break` immediately to restart from the highest-priority waiter. Regressions: `test_rea5_01a_*`, `test_rea5_01b_*`. |
| `REA5-02` | Low | `_mark_lease_active()` unconditionally recorded `PRIVACY_INVALIDATION` on warm-reused invalidated slots (clobbering `BACKEND_FAILURE`/`AUTH_REVOCATION`), and Checkpoint 2 / `_grace_fire()` / `_dispatch_waiters()` used branch order instead of `min(causes)` (`H4`). | Tracked `lease._cache_invalidation_cause` with `min` in `record_interruption()` and `invalidate_scopes()`, preserved existing invalidating causes in `_mark_lease_active()`, and selected `min(causes)` across Checkpoint 2, `_grace_fire()`, and `_dispatch_waiters()` via `_waiter_interruption_cause()`. Regressions: `test_rea5_02a_*`, `test_rea5_02b_*`. |
| `REA5-03` | Low | `test_rea4_07` Part 2 exited via Checkpoint 2 rather than `_grace_fire()`, and `test_rea4_04` did not directly exercise `_grace_fire()`'s synchronous re-dispatch branch. | Added direct `_grace_fire()` regression tests (`test_rea5_03a_*`, `test_rea5_03b_*`) genuinely firing `waiter.grace_task` for both `H4` precedence and `hooks=None` synchronous re-dispatch. |

All regressions in `tests/test_audit_rea5_fixes.py` (6 test cases).

### 8.6 Fresh-Eyes Re-Audit 6 (`a1e2400..dd83259`) — December 22, 2026

Run by a new independent read-only auditor against `dd83259`.

**Verdict:** `HOLD`. Counts: `0 Critical · 0 High · 3 Medium (invariant-touching) · 0 Medium (hygiene) · 2 Low`.
**Closed:** `REA5-01` and `REA5-03`; zero regressions across `974 passed`.

| ID | Severity | Finding | Fix |
| :--- | :--- | :--- | :--- |
| `REA6-01` | Medium (invariant) | Phantom post-restart `"releasing"` leases remained in `_active_leases` until `release()` completed, inflating `plan_budget()` and causing `_eligible_active_victims()` to falsely simulate freeing phantom KV (triggering spurious cache eviction, spurious `hard_abort`, and `prefer_full` stalls). | Added `_lease_is_live_holder()` (requiring `not _released`, `not _releasing`, and all assigned slots attached in `"reserved"`/`"active"`) and enforced it in `plan_budget()`, `_eligible_active_victims()`, pinned-holder preemption, `_mark_lease_active()`, and `shrink_lease_scalar()`. Regression: `test_rea6_01_*`. |
| `REA6-02` | Medium (invariant) | `ResourceLease` aliased external `abort_event` and `_watch_external_abort()` unconditionally recorded `USER_CANCEL` when `record_interruption(BACKEND_FAILURE/DEADLINE_EXCEEDED)` set `self.abort_event`, clobbering `H4` causes on the next event-loop tick and mutating callers' external `abort_event`. | Isolated lease-owned `self.abort_event` from `self._external_abort_event` and tracked `_internal_abort_set` so internal interruptions never mutate callers' external event or wake `_watch_external_abort()` to inject `USER_CANCEL`. Regression: `test_rea6_02_*`. |
| `REA6-03` | Medium (invariant) | Lower-priority backfillers could steal a `prefer_full` higher waiter's `desired_units` during an active `hard_abort` victim's async release window (`"active"` or `"releasing"`). | In `_higher_waiter_constraints()`, when `hw` is `prefer_full` and `sp.spec.capacity - perm_np_full - hw_withheld_full >= hsd.desired_units` (ignoring transient `"releasing"`/`"evicting"` slots and `hard_abort` victims), withhold `hsd.desired_units` against lower-priority backfillers; also accounted for in-flight `"releasing"` units in `_plan_reclaim_or_preempt()` and transitioned units to `"releasing"` synchronously before `cleanup_bridges()` in `release()`. Regression: `test_rea6_03_*`. |
| `REA6-04` | Low | `acquire()` short-circuited `waiter.error` (`LeaseAbortedError`) before merging Checkpoint 2 `validate_context` causes, and `_validate_request()` checked `validate_context` before `abort_event` instead of `min(causes)`. | Merged `LeaseAbortedError` on `waiter.error` into `cp2_causes` via `min(cp2_causes)` and collected `min(pre_causes)` in `_validate_request()`. Regression: `test_rea6_04_*`. |
| `REA6-05` | Low | Formatting drift on `tests/test_schemas_and_config.py:53`. | Formatted with `ruff format tests/test_schemas_and_config.py`. |

All regressions in `tests/test_audit_rea6_fixes.py` (5 test cases).

### 8.7 Fresh-Eyes Re-Audit 7 (`a1e2400..f0c0a45`) — December 22, 2026

Run by a new independent read-only auditor against `f0c0a45`.

**Verdict:** `HOLD`. Counts: `0 Critical · 0 High · 2 Medium (invariant-touching) · 0 Medium (hygiene) · 2 Low`.
**Closed:** `REA6-01`, `REA6-02`, `REA6-04`, `REA6-05`; zero regressions across `979 passed` and all `GEMINI.md` security/lane/import boundaries.

| ID | Severity | Finding | Fix |
| :--- | :--- | :--- | :--- |
| `REA7-01` | Medium (invariant) | Aged lower-class waiters (`req.scheduling_class < hw.request.scheduling_class`) could starve higher-class callers out of their own protected `ClassReserve`s (`P2-C3`/`H2`) in `_higher_waiter_constraints()` across equal-effective-priority FIFO (`eff=20` vs `EXECUTIVE=20`), scalar `prefer_full` (`:1189-1210` regression from `REA6-03`), scalar `min_units`, and unit pools. | Scoped `same_eff_or_base` FIFO blocking to `req.scheduling_class >= hw.request.scheduling_class`, checked `prefer_full` feasibility against ALL reserves `< hw.request.scheduling_class` (`hw_withheld_full_all`) before withholding, clamped scalar `cap_for_hw` up to `req`'s remaining `ClassReserve` (`rem_req_res`), and skipped unit rejection when `net_unit_impact == 0` (pure consumption of `req`'s own already-withheld unit reserve). Regressions: `test_rea7_01a_*`, `test_rea7_01b_*[20,22]`. |
| `REA7-02` | Medium (invariant) | In-flight `"releasing"` leases holding uncoupled scalar pools still received `by_class` credit (`_scalar_charges`), ignored `include_transient_draining` (`_non_preemptible_scalar_usage_by_class`), and were omitted from `_plan_reclaim_or_preempt()` draining accounting (`H3`/`P2-C3`). | Excluded `lease._releasing` from `by_class` credit in `_scalar_charges()`, mirrored coupled `"releasing"` handling (`include_transient_draining`) in `_non_preemptible_scalar_usage_by_class()`, and subtracted releasing `uncoupled_charges` as `pending_uncoupled_draining` in `_plan_reclaim_or_preempt()`. Regression: `test_rea7_02_*`. |
| `REA7-03` | Low | Checkpoint 2 passed `ctx_cause=resolved_cause` to `_rollback_unstarted_waiter_sync()`, letting concurrent `USER_CANCEL` (30) mask `validate_context() -> BACKEND_FAILURE` (50) warm-cache eviction on unstarted leases. | Set `waiter.lease._cache_invalidated = True` whenever any cause in `cp2_causes` is invalidating, passed raw `ctx_cause` (not `resolved_cause`) to `_rollback_unstarted_waiter_sync()`, and also inspected `lease._causes` directly in `_mark_unstarted_lease_if_invalidated()`. Regression: `test_rea7_03_*`. |
| `REA7-04` | Low | Newly added unformatted lines in `src/cat_ai/probes/runner.py:1346-1351`, `src/cat_ai/runtime/executive_turn.py:368-370`, and `tests/test_phase1_review_regressions.py:558-560`. | Formatted all 3 newly added hunks cleanly; also tightened `test_rea6_03` (`min_units=2500`) and filtered `InferenceQueue.active_reservations` to slots still attached to `lease_id` (excluding detached post-restart releasing leases). |

All regressions in `tests/test_audit_rea7_fixes.py` (6 test cases).

### 8.8 Fresh-Eyes Re-Audit 8 (`a1e2400..a076c22`) — December 22, 2026

Run by a new independent read-only auditor against `a076c22`.

**Verdict:** `HOLD`. Counts: `0 Critical · 0 High · 2 Medium (invariant-touching) · 0 Medium (hygiene) · 0 Low`.
**Closed:** `REA6-03`, `REA7-02`, `REA7-03`, `REA7-04` (plus all non-blocking observations); zero regressions across `985 passed`, 200-trial `prefer_full` fuzzing, 150-trial degraded/uncoupled fuzzing, exhaustive `InterruptionCause` matrix, and all `GEMINI.md` boundaries.

| ID | Severity | Finding | Fix |
| :--- | :--- | :--- | :--- |
| `REA8-01` | Medium (invariant) | `_higher_waiter_constraints()` unconditionally added `hw`'s `pinned_unit` to `reserved_pinned_units` and rejected `ud.pinned_unit == hud.pinned_unit` even when `req.scheduling_class < hw.request.scheduling_class` and `req` had an unsatisfied `ClassReserve`, letting an aged pinned lower-class waiter starve higher-class callers out of an `available` reserved slot (or block valid preemption). | Added `_req_has_unsatisfied_reserve_for_unit_pool()` in `_higher_waiter_constraints()` so aged lower-class waiters do not pin-block a strictly higher-class caller with an unsatisfied unit or coupled-scalar `ClassReserve`, while keeping soft-pin tie-breaking in `_evaluate_immediate_plan()` so unpinned callers still prefer non-pinned slots when free. Regressions: `test_rea8_01_*`, `test_rea8_01b_*`. |
| `REA8-02` | Medium (invariant) | Behind a `preempt_lower_priority=False` higher waiter, `_evaluate_immediate_plan()` and `_plan_reclaim_or_preempt()` post-simulation checks double-counted in-place warm-reused `"cached"` slots (once as idle `"cached"` against `hw`, once as incoming `req` demand), starving both higher-class `ClassReserve` warm reuse and non-aging pinned warm reuse (and blocking own-reserve cold eviction when `proven_inplace_peak_bound=False`). | Added per-candidate in-place warm-replacement constraint evaluation in `_evaluate_immediate_plan()` (scoped to pinned warm candidates or strictly higher-class callers to preserve `REA4-02`), tracked all `warm_reused_pinned_units` and `own_pinned_cached` across `_plan_reclaim_or_preempt()` pre/post-checks, and allowed higher-class callers with `proven_inplace_peak_bound=False` to cold-evict their own cached `ClassReserve` slots cleanly. Regressions: `test_rea8_02{a,b,c}_*`. |

All regressions in `tests/test_audit_rea8_fixes.py` (11 test cases).

### 8.9 Fresh-Eyes Re-Audit 9 (`a1e2400..8bf38de`) — December 22, 2026

Run by a new independent read-only auditor against `8bf38de`.

**Verdict:** `HOLD`. Counts: `0 Critical · 0 High · 2 Medium (invariant-touching) · 0 Medium (hygiene) · 1 Low`.
**Verified clean:** `996 passed`, 400-trial general/pin/`REA4-02` fuzzing (`0` violations), warm transition peak checks, `PERCEPTION` pin protection, and all `GEMINI.md` boundaries.

| ID | Severity | Finding | Fix |
| :--- | :--- | :--- | :--- |
| `REA9-01` | Medium (invariant) | `_req_has_unsatisfied_reserve_for_unit_pool()` counted idle `"cached"` slots and caller-preemptible active leases owned by `req.scheduling_class` toward `req_used_u`/`req_used_s` even during reclaim/preemption pre-checks (`caller_can_evict_cached=True` / `caller_preempt_policies`), causing unpinned higher-class callers behind aged pinned lower-class waiters to starve over their own cached `ClassReserve`, spuriously `hard_abort` active lower-priority leases (`H3`), or fail to preempt lower-priority same-class reserve holders. | Excluded evictable `"cached"` slots when `caller_can_evict_cached` and caller-preemptible live leases when `caller_preempt_policies` in `_req_has_unsatisfied_reserve_for_unit_pool()`, added soft-pin tie-breaking across Step 1/Step 2 cache and victim sorts (preferring unpinned slots before soft-pinned slots), and verified `leases_to_preempt` against `post_reserved_pinned` in `_post_check()`. Regressions: `test_rea9_01{a,b,c,d}_*`. |
| `REA9-02` | Medium (invariant) | Global `warm_only_mode = True` in `_evaluate_immediate_plan()` skipped `"available"` slots on secondary unit pools even after a warm-cached unit demand satisfied `_higher_waiter_constraints()`, starving multi-unit-pool requests combining a warm-cached pool with an `"available"` pool. | Ordered unit demands with warm-exclusion candidates first (`ordered_uds`), cleared `constraints_satisfied` and refreshed `reserved_pinned_units` once warm exclusions satisfy constraints, supported tentative multi-pool pinned warm exclusion, and ran a final exact `_higher_waiter_constraints(..., exclude_cached_units=frozenset(chosen_warm_cached))` validation before returning the plan. Regression: `test_rea9_02_*`. |
| `REA9-03` | Low | `_req_has_unsatisfied_reserve_for_unit_pool()` omitted live non-releasing `sp_r.uncoupled_charges` owned by `req.scheduling_class`, letting an already-satisfied coupled scalar reserve override an aged waiter's pinned unit. | Summed live non-releasing, non-excluded, non-caller-preemptible `sp_r.uncoupled_charges` into `req_used_s`; also upgraded `test_rea8_02c` to a 4-slot pool so it fails on pre-fix `a076c22`. Regression: `test_rea9_03_*`. |

All regressions in `tests/test_audit_rea9_fixes.py` (11 test cases).

### 8.10 Fresh-Eyes Re-Audit 10 (`a1e2400..93719ae`) — December 22, 2026

Run by a new independent read-only auditor against `93719ae`.

**Verdict:** `HOLD`. Counts: `0 Critical · 0 High · 2 Medium (invariant-touching) · 0 Medium (hygiene) · 3 Low`.
**Closed:** `REA9-02`, `REA9-03`, `REA8-02`; verified clean across `1007 passed`, `120/120` pin-protection fuzz trials, `150/150` multi-pool warm + `REA4-02` fuzz trials, and all `GEMINI.md` boundaries.

| ID | Severity | Finding | Fix |
| :--- | :--- | :--- | :--- |
| `REA10-01` | Medium (invariant) | `_post_check()` in `_plan_reclaim_or_preempt()` did not verify that each `UnitDemand` retained a usable unit outside `post_reserved_pinned`, causing unpinned `EXECUTIVE` to starve when an `"available"` slot coexisted with an idle cached `EXECUTIVE` slot behind an aged pinned `WORKER` (and risking spurious `hard_abort` on a secondary pool in multi-pool requests, `H3`). | Added per-`UnitDemand` usability verification outside `post_reserved_pinned` inside `_post_check_with()` so unsatisfied post-check unit constraints trigger reconciliation or fail closed atomically with zero side effects. Regressions: `test_rea10_01a_*`, `test_rea10_01b_*`. |
| `REA10-02` | Medium (invariant) | When an `"available"` slot or multiple `EXECUTIVE_ASYNC` holders allowed Step 1/Step 2 to skip preempting active `hard_abort`/`graceful_yield` leases, `_post_check()` reconciliation only scanned idle caches and never preempted eligible active victims, starving `EXECUTIVE_FG` behind aged `WORKER` (pinned or unpinned) and above-reserve preemption. | Generalized `_post_check()` reconciliation into pure-trial Phase 1 (idle caches), Phase 2 (active victims in `allowed_policies` alone — zero unnecessary evictions), and Phase 3 (combined cache + active victims), committing only the minimal winning set and verifying every victim against post `t_res_pin`. Regressions: `test_rea10_02a_*`, `test_rea10_02b_*`. |
| `REA10-03` | Low | `_req_has_unsatisfied_reserve_for_unit_pool()` checked `req_res_u > 0` without checking `up_id in req_unit_ids`, letting a scalar-only caller whose scalar reserve was already satisfied override an aged waiter's pinned unit. | Guarded the unit-reserve branch on `up_id in req_unit_ids` (matching `csid_r in req_scalar_ids`). Regression: `test_rea10_03_*`. |
| `REA10-04` | Low | `_evaluate_immediate_plan()` ordered all warm-pool demands equally, so a dual-pool caller with unpinned `slot` (oversized cache + `"available"`) before pinned warm `aux:0` failed whereas `(aux, slot)` succeeded. | Ordered pinned warm-candidate pools (rank `0`) ahead of unpinned warm-candidate pools (rank `1`) ahead of non-warm pools (rank `2`) in `ordered_uds`. Regression: `test_rea10_04_*`. |
| `REA10-05` | Low | `_post_check()` cache fallback sort omitted `soft_hw_pinned_plan`, evicting an older soft-pinned cached slot before an unpinned equal-sized own-class cached slot. | Prepended `soft_hw_pinned_plan` preference (`0` non-soft-pinned, `1` soft-pinned) to `_post_check()`'s cache reconciliation sort key. Regression: `test_rea10_05_*`. |

All regressions in `tests/test_audit_rea10_fixes.py` (13 test cases).

### 8.11 Fresh-Eyes Re-Audit 11 (`a1e2400..7b0d482`) — December 22, 2026

Run by a new independent read-only auditor against `7b0d482`.

**Verdict:** `HOLD`. Counts: `0 Critical · 0 High · 3 Medium (invariant-touching) · 0 Medium (hygiene) · 2 Low`.
**Closed:** `REA10-01`, `REA10-03`, `REA10-04`, `REA10-05`; verified clean across `103/103` pin-protection fuzz trials, `80/80` multi-pool `H3` fuzz trials, and all `GEMINI.md` boundaries.

| ID | Severity | Finding | Fix |
| :--- | :--- | :--- | :--- |
| `REA11-01` | Medium (invariant) | Asymmetric `has_lower_cls_hw` gating between `reconcile_caches` and `reconcile_victims` let lower-class backfillers behind `H(preempt_lower_priority=False)` bypass idle caches and spuriously `hard_abort` active leases (`H3`), and `cs.owner_class >= req.scheduling_class` excluded above-reserve higher-class idle caches (`PERCEPTION`). | Gated `reconcile_victims` symmetrically on `has_lower_cls_hw` and replaced `owner_class >= req.scheduling_class` with exact `_cache_is_reserve_bound()` checking across unit & coupled scalar reserves (sorting own/lower-class caches ahead of above-reserve higher-class caches). Regressions: `test_rea11_01a_*`, `test_rea11_01b_*`. |
| `REA11-02` | Medium (invariant) | Single-item `t_res_pin` filtering in Phases 1–3 dropped multi-pinned and mixed-pinned own-class reserve holders before they could clear jointly (`P2-C3`/`H2`). | Pre-filtered only `hard_protected_pins` (higher/equal-class waiter pins), allowed Phases 1/2/3 (`eligible_cache_chain` + `reconcile_victims`) to clear joint reserve holders verified atomically by `_post_check_with()`, and applied backward greedy pruning. Regressions: `test_rea11_02_*` (3 modes). |
| `REA11-03` | Medium (invariant) | `_task_owned_leases: dict[int, set[str]]` keyed by raw `id(task)` caused false `NestedLeaseAcquisitionError` when CPython recycled memory addresses of GC'd `asyncio.Task` objects (`H5`, live flake in `test_resource_allocator.py`). | Replaced `dict[int, set[str]]` with `weakref.WeakKeyDictionary[asyncio.Task[Any], set[str]]` and stored `weakref.ref(owner_task)` on `ResourceLease` with `_discard_task_owned_lease()` cleanup. Regression: `test_rea11_03_*`. |
| `REA11-04` | Low | Phase 3 committed all `acc_caches`, over-evicting unrelated idle caches (`WORKER` Slot 3) alongside needed own-class cache eviction + preemption. | Added backward greedy pruning after resolution (pruning redundant active preemptions first per `H3`, then redundant idle cache evictions). Regression: `test_rea11_04_*`. |
| `REA11-05` | Low | Dual-unpinned multi-pool warm requests in `_evaluate_immediate_plan()` depended on `req.unit_demands` order when the first unpinned warm pool's cache exceeded backfill bounds while the second unpinned warm pool unlocked `constraints_satisfied`. | Added bounded deferred-pass loop in `_evaluate_immediate_plan()` so an unpinned warm pool with `chosen is None` defers when remaining warm pools can still flip `constraints_satisfied = True`. Regression: `test_rea11_05_*`. |

All regressions in `tests/test_audit_rea11_fixes.py` (9 test cases).

### 8.12 Fresh-Eyes Re-Audit 12 (`a1e2400..337ffd4`) — December 22, 2026

Run by a new independent read-only auditor against `337ffd4`.

**Verdict:** `HOLD`. Counts: `0 Critical · 0 High · 3 Medium (invariant-touching) · 0 Medium (hygiene) · 2 Low`.
**Closed:** `REA7-01`, `REA8-01`, `REA11-03`, `REA11-04`, `REA11-05`; verified clean across `1029 passed`, `0/250` pin/reserve/`REA4-02` breaches, `0/210` multi-pool warm asymmetries, and all `GEMINI.md` boundaries.

| ID | Severity | Finding | Fix |
| :--- | :--- | :--- | :--- |
| `REA12-01` | Medium (invariant) | `_cache_is_reserve_bound()` returned `u_bound or s_bound`, falsely blocking higher-class idle caches with excess on one axis (scalar excess at unit reserve, or unit excess at/below scalar reserve), causing `H3` spurious `hard_abort` and starvation. | Changed `_cache_is_reserve_bound()` to return `not (u_has_excess or s_has_excess)` (reserve-bound only when eviction yields zero headroom on every constrained axis; backward pruning drops unneeded caches). Regressions: `test_rea12_01a_*`, `test_rea12_01b_*`. |
| `REA12-02` | Medium (invariant) | Phase 2 escalated to `k >= 2` active preemptions ahead of Phase 3 combined `1` idle cache + `1` active victim (`H3`). | Ordered reconciliation strictly by active-victim count `k = 0, 1, 2...` and worst-victim priority/policy/soft-pin band (`itertools.combinations` when `comb(n, k) <= 64`, prefix fallback otherwise), trying victims alone then victims + `cache_tiers`, followed by backward greedy pruning. Regression: `test_rea12_02_*`. |
| `REA12-03` | Medium (invariant) | Bystander pinned idle caches (`comb_ev_keys`) and permanently pinned multi-pool victims (Loop 1 cross-pool omission & non-reserve lower-class pins) poisoned Phase 2/3 prefixes (`P2-C3`/`H2`). | Replaced `hard_protected_pins` with exact `permanent_protected_pins` from `_higher_waiter_constraints(..., caller_preempt_policies=allowed_policies, caller_can_evict_cached=...)`, enforced cross-pool pin filtering across `_eligible_active_victims()` (Step 1, Step 2, and reconciliation) and `reconcile_caches`, and tried `unpinned_cache_chain` tier ahead of soft-pinned caches. Regressions: `test_rea12_03a_*`, `test_rea12_03b_*`. |
| `REA12-04` | Low | `_evaluate_immediate_plan()` only scanned `pending_uds[ud_idx + 1:]` for `later_pinned_warm` and gated loop continuation on `constraints_satisfied`, missing joint `pinned + unpinned` warm exclusions. | Generalized tentative later-warm fallback across `(*pending_uds[ud_idx + 1 :], *deferred_uds)` for both pinned and unpinned warm pools (exact final validation post-loop) and continued deferred passes whenever `made_progress` is True. Regression: `test_rea12_04_*`. |
| `REA12-05` | Low | `test_rea11_03` ran `gc.collect()` without warming up CPython's Task freelist or yielding an event-loop tick, so `id(task)` did not recycle in isolated runs. | Added 30-task freelist warmup + `await asyncio.sleep(0)` before `gc.collect()` and asserted `len(seen_task_ids) < 50` in `tests/test_audit_rea11_fixes.py`. |

All regressions in `tests/test_audit_rea12_fixes.py` (11 test cases).

### 8.13 Fresh-Eyes Re-Audit 13 (`a1e2400..04e5637`) — December 22, 2026

Run by a new independent read-only auditor against `04e5637`.

**Verdict:** `HOLD`. Counts: `0 Critical · 0 High · 4 Medium (invariant-touching) · 0 Medium (hygiene) · 1 Low`.
**Closed:** `REA12-01`, `REA12-02`, `REA12-03`, `REA12-04`, `REA12-05` (all 11 `REA12` tests + upgraded `test_rea11_03` verified non-trivial against `337ffd4`/`7b0d482`); `1040 passed` (`-W error`), `0` safety/pin/`REA4-02` breaches across 600+ fuzz trials, `0` formatting drift, and `0` `GEMINI.md` boundary violations.

| ID | Severity | Finding | Fix |
| :--- | :--- | :--- | :--- |
| `REA13-01` | Medium (invariant) | `_cache_is_reserve_bound()` unconditionally dropped reserve-bound higher-class idle caches even when needed for physical `has_usable` unit availability outside `post_reserved_pinned`, causing spurious `hard_abort` of active `EXECUTIVE` leases (`H3`). | Included reserve-bound higher-class idle caches on demanded unpinned pools as a secondary physical-unit escape hatch (`rb_rank = 1`, tried after non-reserve-bound caches and pruned first if unused). Regression: `test_rea13_01_*`. |
| `REA13-02` | Medium (invariant) | Monolithic multi-pool `cache_tiers[1]` bundled soft-pinned caches from unrelated pools, and single-pass pruning left unneeded secondary-pool active `EXECUTIVE` preemptions (`H3`). | Replaced monolithic tiers with per-combo `_combo_cache_tiers()` filtered via exact `combo_pins` (`caller_preempt_policies=frozenset()`, `exclude_leases=full_v`) and fixed-point whole-plan backward pruning (`while changed:`). Regression: `test_rea13_02_*`. |
| `REA13-03` | Medium (invariant) | `_req_has_unsatisfied_reserve_for_unit_pool()` and `_lease_preemptible_by_caller()` treated caches/leases locked by higher/equal-class waiter pins as caller-evictable/preemptible, causing total starvation in single-pool `B2` and multi-pool `k = 0`. | Computed monotone fixed-point `immutable_pins` up front in `_higher_waiter_constraints()`, enforced `immutable_pins` in `_lease_preemptible_by_caller()`, `_req_has_unsatisfied_reserve_for_unit_pool()`, and all `_non_preemptible_*` helpers. Regressions: `test_rea13_03{a,b,c}_*`. |
| `REA13-04` | Medium (invariant) | Eager Step-1/Step-2 mutations baked unneeded victims and soft-pinned caches into `idle_to_evict`/`leases_to_preempt` ahead of `_post_check()`, causing `2`-for-`1` `hard_abort` over-preemption, redundant Step-1/2 idle evictions, and soft-pin priority inversions (`H3` / `H2`). | Added pure complete-plan validator `_evaluate_candidate_plan()`, clean-baseline band-ordered `k = 0..n` solver from `(mandatory_evicts, mandatory_victims)`, and whole-plan fixed-point backward pruning across both reconciled and Step-1/2 plans. Regressions: `test_rea13_04{a,b}_*`. |
| `REA13-05` | Low | `later_warm_tentative` in `_evaluate_immediate_plan()` selected unpinned warm candidates by raw `scalar_charge`, picking reserve-bound higher-class caches (`0` net headroom) over smaller lower-class caches. | Ranked `later_warm_tentative` candidates via `_warm_headroom_key` using exact reserve-adjusted headroom (`own-class` > non-reserve-bound by net excess > reserve-bound). Regression: `test_rea13_05_*`. |

All regressions in `tests/test_audit_rea13_fixes.py` (9 test cases).

### 8.14 Fresh-Eyes Re-Audit 14 (`a1e2400..9b08570`) — December 22, 2026

Run by a new independent read-only auditor against `9b08570`.

**Verdict:** `HOLD`. Counts: `0 Critical · 0 High · 3 Medium (invariant-touching) · 0 Medium (hygiene) · 1 Low`.
**Closed:** `REA13-01`, `REA13-02`, `REA13-03`, `REA13-04` (for `has_lower_cls_hw=True`), `REA13-05` (scalar-reserve-bound); all `9/9` `REA13` regressions verified non-trivial against `04e5637`; `1049 passed` (`-W error`), `0` breaches across `727` single/dual/cross-pool/pin-chain brute-force oracle trials and `55/55` `H4` + `40`-task async stress, `0` formatting drift, and `0` `GEMINI.md` boundary violations.

| ID | Severity | Finding | Fix |
| :--- | :--- | :--- | :--- |
| `REA14-01` | Medium (invariant) | `_higher_waiter_constraints()` calls inside `_plan_reclaim_or_preempt()` counted in-flight `"evicting"`/`"releasing"` slots as permanently non-preemptible (`include_transient_draining=True`, and missing on `_non_preemptible_unit_usage_by_class()`), causing spurious `hard_abort` (`H3`) and premature `prefer_full` degradation. | Added `include_transient_draining: bool = True` to `_higher_waiter_constraints()` and `_non_preemptible_unit_usage_by_class()`, keeping `True` in `_evaluate_immediate_plan()` and passing `False` across all `_higher_waiter_constraints()` calls in `_plan_reclaim_or_preempt()`. Regressions: `test_rea14_01{a,b}_*`. |
| `REA14-02` | Medium (invariant) | Non-monotone `prefer_full` reachability gate in `_higher_waiter_constraints()` passed optimistic `caller_preempt_policies`, falsely triggering `prefer_full` rejection on active leases `caller` will not preempt (Profile A `hard_abort` and B3 `graceful_yield`). | Evaluated `prefer_full` reachability with `caller_preempt_policies=frozenset()` (preserving explicit `exclude_leases` so exact candidate plans still enforce `prefer_full`) before computing the monotone `cap_for_hw_full` ceiling. Regressions: `test_rea14_02{a,b}_*`. |
| `REA14-03` | Medium (invariant) | Clean-baseline band-ordered `k = 0..n` solver was gated on `has_lower_cls_hw`, so `not has_lower_cls_hw` (including zero higher waiters) bypassed it and could commit `k = 2` single-pool victims over `k = 1` cross-pool victim (`H3`). | Changed solver gate to `if (has_lower_cls_hw and not step_valid) or bool(final_victims):` (preserving `not step_valid and not has_lower_cls_hw` `REA4-02`/`REA11-01a` fail-closed guard) and switched `_combo_cache_tiers()` to fixed 5-slot tier indices. Regressions: `test_rea14_03{a,b}_*`. |
| `REA14-04` | Low | `_warm_headroom_key` omitted unit-excess preference (picking unit-reserve-bound higher-class caches with `s_res=0` over lower-class caches), and `_evaluate_immediate_plan()`'s defer guard omitted `deferred_uds` (causing 3-pool permutation asymmetry). | Ranked own-class > dual-axis/lower-class excess > single-axis excess > reserve-bound with explicit `u_exc` in `_warm_headroom_key`, and checked `(*pending_uds[ud_idx + 1 :], *deferred_uds)` in the defer guard. Regressions: `test_rea14_04{a,b}_*`. |

All regressions in `tests/test_audit_rea14_fixes.py` (9 test cases).

### 8.15 Fresh-Eyes Re-Audit 15 (`a1e2400..1725b11`) — December 22, 2026

Run by a new independent read-only auditor against `1725b11`.

**Verdict:** **`EXIT RECOMMENDED`**. Counts: `0 Critical · 0 High · 0 Medium (invariant-touching) · 0 Medium (hygiene) · 1 Low`. The exit bar (`0 Critical · 0 High · 0 Medium (invariant-touching) · <= 3 Medium (hygiene)`) is met.

**Closed:** `REA14-01`, `REA14-02`, `REA14-03`, `REA14-04` (all `9/9` `REA14` regressions verified non-trivial against pre-fix `9b08570`, `9/9` pass on `1725b11`); full suite **`1058 passed`** (`-W error`, `0` warnings); `ruff check` and `ruff format --check` clean (`0` newly added formatting drift across `a1e2400..1725b11`); **`0` anomalies** across `1,350` brute-force subset-oracle planner trials, `200` same-band tier trials, `200` multi-waiter `prefer_full` trials, `1,700` 2-/3-pool warm permutation symmetry trials, `100` live async draining trials, `36`-pair `H4` matrix, and `40`-task async chaos; all `GEMINI.md` security, lane, worker, and runtime boundaries verified clean.

**Non-Blocking Backlog (Low, does not affect exit verdict):**
- `REA15-01` (Low — **closed by `d82e6fe..HEAD`**): In multi-coupled-pool `_evaluate_immediate_plan()` with `>= 2` unpinned warm pools holding both a small own-class cache and a larger lower-class cache (and no reserve on `later_ud`), `_warm_headroom_key` unconditionally preferred own-class over larger lower-class in `later_warm_tentative`, failing closed (`None`) across all permutations instead of finding a joint warm pair. Zero safety/reserve/asymmetry impact; unreachable on single-coupled-pool Profile A (`llama-server`), and eliminated when `PriorityResourceAllocator` was narrowed to one coupled `(slot, kv)` pair per request (`docs/POSTMORTEM_ALLOCATOR_AUDIT_LOOP.md §6.1`).

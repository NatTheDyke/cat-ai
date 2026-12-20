# `cat-ai` — Phase 2 Outstanding Issues & Audit Ledger

> **Snapshot Date:** December 18, 2026  
> **Git Baseline:** `HEAD = 7ec294b` (Phase 1 v2.3 Close-Out) + Phase 2 working tree (`T0`–`T8` + `R1`–`R13`)  
> **Automated Health:** `462 passed in 13.17s` (`pytest -W error -q`, 0 warnings) · `ruff check src tests` clean  
> **Current Audit Verdict:** **`HOLD`** at Pass 3 circuit breaker — **`0 Critical · 1 High · 1 Medium (invariant-touching) · 2 Low`**  
> **Related Docs:** [ARCHITECTURE.md](ARCHITECTURE.md) · [SUBSYSTEM_ARCHITECTURE.md](SUBSYSTEM_ARCHITECTURE.md) · [REMAINING_WORK.md](REMAINING_WORK.md)

---

## 1. Executive Summary & Audit Convergence

Phase 2 introduced 3-time bi-temporal long-term memory (`BELIEF_ASSERTIONS`, `LTM_EPISODES`, `FTS5`, `sqlite-vec`, CPU ONNX `bge-small-en-v1.5`), adaptive audience-filtered `MemoryMerger` with 1-step bounded recall escalation, preemptible Slot 2 `ConsolidationDaemon`, and isolated async `ResearchWorker` / `CodingWorker` execution with sandboxed toolsets (`ReadabilityFetchToolset`, `DevReadonlyToolset`).

Across three independent, read-only fresh-eyes adversarial audit passes (plus four intermediate Architect spec-drift gates `D1`, `D2`, `D3A`, `D3`), **zero Critical defects** appeared and blocking issues converged monotonically:

| Audit Pass | Critical | High | Medium | Low | Outcome |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Pass 1** | `0` | `4` (`H1`–`H4`) | `3` (`M1`–`M3`) | `2` (`L1`–`L2`) | Remediated via atomic tickets `R1`–`R8` |
| **Pass 2** | `0` | `1` (`H1-P2`) | `2` (`M1-P2`, `M2-P2`) | `3` (`L1-P2`–`L3-P2`) | Remediated via atomic tickets `R9`–`R13` |
| **Pass 3 (Current)** | **`0`** | **`1` (`H1-P3`)** | **`1` (`M1-P3`)** | **`2` (`L1-P3`, `L2-P3`)** | **Paused at 3-pass circuit breaker for targeted final close-out** |

Under the Phase 2 objective exit rule (`0 Critical · 0 High`, `0` invariant-touching `Medium`s, `<= 3` minor hygiene `Medium`s), **only two code issues (`H1-P3` and `M1-P3`) block Phase 2 sign-off**, alongside one 1-line race polish (`L1-P3`) and one idle-GPU live probe JSON refresh (`L2-P3`).

---

## 2. Open Blocking Issues (Must Fix Before Phase 2 Exit)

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
- **Status:** **Fixed in Phase 2 refactor** ([phase2_runtime_refactor_plan.md](phase2_runtime_refactor_plan.md)): remediation 1 in C2, remediations 2 and 3 in C3. D1–D4 pass as regressions in `tests/test_c0_known_defects.py`; C3's sweep and restart evidence is in `tests/test_c3_untrusted_goal_retention.py` and `tests/test_c3_goal_label_persistence.py`. A follow-up extends the sweep to untrusted-derived reminders and watch items, and cleans up pre-fix databases once (schema v5; `tests/test_c3_untrusted_commitment_retention.py`). The audit table above records Pass 3 as run, before the fix.
- **Concrete Remediation Design:**
  1. **Unverified speaker ownership guard (`src/cat_ai/runtime/engine.py`):** When `ident.identity_confidence < 0.80`, pass `owner_person_id = None` (not `ident.person_id`) when creating goals in `_apply_goal_ops`, matching §6.3/§6.4's `>= 0.80` verified-identity floor. **Status: fixed in Phase 2 refactor C2.** Regressions: `test_h1_p3_d1_d2_*` and `test_h1_p3_d4_*` in `tests/test_c0_known_defects.py`; D3 (a verified owner's goal echoing an expiring untrusted belief) and remediations 2–3 remain for C3.
  2. **Untrusted goal retention sweep (`src/cat_ai/memory/privacy.py`):** Include `untrusted_cand_goals = set(untrusted_desc.get("goal", set()))` in `sweep_expired_retention`:
     - If a goal in `untrusted_cand_goals` has **no** surviving clean executed `action_records` (`consumed_grant_id IS NOT NULL` or untainted executed state), surviving `reminders`, or surviving `watch_items`, add it to `wipe_goal_ids` (wiping `summary = ''`, `status = 'cancelled'`, `visibility_scope = 'private:__none__'`, `tombstoned_at = now_iso`, and deleting its `derivation_edges` so zero permanent `source_anchors` are minted). *(Note: clean pre-existing `OWNER` goals that spawn a `ResearchWorker` are parents—not descendants—of `worker_trace_anchor`, so they are never in `untrusted_cand_goals` and remain 100% untouched.)*
     - If a protected `OWNER`/`HOUSEHOLD` goal in `untrusted_cand_goals` *does* have surviving clean executed commitments, redact `goals.summary = ''` in place and sever the expired untrusted `derivation_edges` so zero untrusted text or permanent anchors remain.
  3. **Post-restart taint/expiry rehydration (`src/cat_ai/executive/goals.py` / `sqlite_store.py`):** Reconstruct conservative `InformationLabel` metadata when loading active goals from SQLite (inspecting live `derivation_edges` parents / `visibility_constraints_json`, or persisting `context_tainted` + `content_expires_at` on `goals`) and transition orphaned `awaiting_confirmation` goals (whose `pending_confirmations` were all swept/expired) to `'cancelled'` or `'active'` so stale unconfirmed untrusted summaries never reload untainted.

---

### 2.2 `[MEDIUM — Invariant-Touching]` `M1-P3` — Multi-Atom Fixed-Repeat ReDoS Bypass in `DevReadonlyToolset.search_code`

- **Status:** **Fixed in Phase 2 refactor C4** ([phase2_runtime_refactor_plan.md](phase2_runtime_refactor_plan.md)) with Option A: `search_code(literal=False)` compiles with `google-re2`, the AST validator is removed, and there is no CPython fallback. Regressions: `tests/test_c0_known_defects.py::test_m1_p3_*` and `tests/test_c4_regex_search_bounds.py`; platform and latency are recorded in the plan's C4 close-out.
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

## 3. Open Low-Severity / Hygiene Items

### 3.1 `[LOW]` `L1-P3` — Narrow Post-Receipt Cancellation Window on Main-Turn `ExecuteToolsOutput`

- **Status:** **Fixed in Phase 2 refactor C1** ([phase2_runtime_refactor_plan.md](phase2_runtime_refactor_plan.md)). An abort/fence re-check follows the receipt trace write and the outcome-based goal transition (a CAS from an active status, so a cancelled or purged goal is never resurrected), before the reply, and the reply's `emit()` carries the turn abort handle, re-checked before every sink. Regression: `tests/test_c0_known_defects.py::test_l1_p3_cancel_during_receipt_trace_emits_no_late_reply`.

- **Location:** `src/cat_ai/runtime/engine.py:3174-3252`
- **Detail:** If a `CancelGoalSignal` arrives during the narrow `await self.store.record_trace(stage="executive_receipt_reply", ...)` window *after* tool execution and receipt deliberation have already finished, `_update_goal_status` at line `3210` preserves `goals.status = 'cancelled'` in SQLite without resurrection, **but** line `3238` invokes `self.output.emit(...)` without re-checking `turn_abort.is_set()`, emitting one late receipt summary string. (Both `RespondOutput` at line `3383` and worker re-entry at line `5468` already re-check `turn_abort.is_set()`.)
- **Fix (2 lines):** Add `if turn_abort.is_set() or self.privacy.any_parent_fenced([*receipt_source_ids, str(active_goal.goal_id)]): return None` immediately before `self.output.emit(...)` at `engine.py:3238` (and verify `_update_goal_status` succeeded when transitioning active goals).

### 3.2 `[LOW]` `L2-P3` — Refresh Live RTX 4090 `P2-10` Probe Artifact When Desktop GPU Is Idle

- **Location:** `src/cat_ai/probes/runner.py:755-1162` (`probe_slot2_contention`) vs. recorded Wave 4A JSON artifact.
- **Detail:** In Wave 4A, the live RTX 4090 `vram` + `slot2_contention` probe and held-out `test` eval passed cleanly (`21.51 GiB / 23.99 GiB` peak VRAM `< 23.0 GiB` with CPU `BAAI/bge-small-en-v1.5` ONNX loaded at `0.00 GiB` VRAM; `12,795` concurrent prompt tokens inside `24,576`; `15.38 ms` server-confirmed Slot 2 preemption; `35.90 / 36.83 ms` Slot 0 p50/p95). Ticket `R6` subsequently enhanced `probe_slot2_contention` to reserve explicit Profile A `thinking_tokens` (`768` / `512` / `384`), pass `enable_thinking=True` on Slots 1 & 2, and estimate Slot 0 prompt tokens dynamically (`~1,150+` vs. `512`). Because desktop apps were using `~8.7 GiB` VRAM after `R6`, live `llama-server` re-capture was deferred to avoid disturbing the desktop.
- **Fix (Operational):** Once desktop GPU usage is below `~3.0 GiB` (`> 21.0 GiB` free in `nvidia-smi`), run `cat-ai-probes --probe vram slot2_contention` against a `trap`-guarded local `llama-server` to refresh the recorded artifact prior to tagging Phase 2 complete.

### 3.3 `[LOW]` `R-RCP1` — Stopped Receipt Reply Left a Goal `active` After Its Tools Ran

- **Status:** **Fixed in Phase 2 refactor C8** (decision 5a; [phase2_refactor_c0_branch_inventory.md](phase2_refactor_c0_branch_inventory.md) §8.5). Found by the C7 stop-signal pins.
- **Detail:** When a foreground tool batch had run and a stop signal ended the turn before the receipt reply (during the receipt call, or between the last call and the receipt), the turn returned before the outcome-based goal transition. A goal whose tool succeeded stayed `active` with no reply and kept appearing in `active_goals_block`.
- **Fix:** `_fg_settle_goal_after_tools` now also runs on those abort exits, unless a purge fence ended the turn. Each transition is a CAS from an active status, so an explicit cancel is kept. Regressions: `tests/test_c8_decisions.py` (success completes, all-failed cancels, stop after the batch, cancel kept, purge does not settle) and the updated C7 pin.

### 3.4 `[LOW]` `R-EXC1` — Exception in Foreground Dispatch Leaves the Goal `active`

- **Location:** `StanceHandlers.dispatch` and its three handlers in `runtime/stance_handlers.py` (since C10; `CognitiveEngine._fg_dispatch` in C7–C9), called from `CognitiveEngine._handle_perception_and_executive`.
- **Detail:** An unexpected exception raised after goal binding (for example while building or emitting the reply) propagates out of `handle_percept`. Turn and goal abort registrations are released in its `finally`, but the goal created or continued this turn stays `active` with no reply, and keeps appearing in `active_goals_block`. Worker re-entry is not affected: its outer `finally` releases the goal (R-WK1). Pinned as baseline by `tests/test_c7_turn_phases.py::test_exception_in_each_foreground_phase_propagates_and_releases_the_turn[dispatch]`.
- **Disposition:** Recorded in C8 (decision 5) and not fixed in the refactor; it is a crash path with no known producer. A fix would settle or release the goal from a turn-level `finally`: cancel a goal created this turn that has no outcomes, and leave a continued goal as it was.

### 3.5 `[LOW]` `R-FN1` — A Rolled-Back Purge or Sweep Could Unfence an ID Another Flow Relied On

- **Status:** **Fixed in Phase 2 refactor C12** (semantic commit before the mechanical sweep split). Found while mapping the C12 transaction contract.
- **Location:** `memory/privacy.py`: `PrivacyManager.purge_events` and `sweep_expired_retention`.
- **Detail:** `purge_events` fences its roots before it waits for the write lock, so concurrent turns see the fence at once (HIGH-1). On rollback, each flow removed every ID it had newly added to the fence (H3). An ID that another in-flight flow had already fenced was not "newly added", so it was not owned:
  1. A sweep fenced X, then rolled back while a purge of X waited for the lock. The sweep unfenced X, and a writer queued ahead of the purge passed the fence check inside the write lock.
  2. A purge fenced X and waited for the lock while a sweep committed X's wipe. The sweep relied on the purge's entry. When the purge then rolled back, it unfenced X for good.
- **Fix:** each flow claims the IDs it needs fenced through a `_FenceClaim`, and `PrivacyManager._fence_claims` counts the in-flight claims on each provisional entry. Rollback releases only the flow's own claims, and an ID leaves the fence only when no in-flight flow still claims it. Commit makes the flow's entries permanent, as do RAM-only `add_to_purge_fence` entries. `_purge_fence` is still the one set of fenced IDs. Regressions: `tests/test_c12_fence_ownership.py`, which covers both interleavings, a rollback that still clears an unclaimed entry, a RAM-only fence added mid-flow, and no leaked claims.

### 3.6 `[LOW]` `R-PC1` — A Failed Post-Commit Step Skipped the Retention Sweep's Remaining Cleanup

- **Status:** **Fixed in Phase 2 refactor C12** (semantic commit; architect decision: finish, then re-raise).
- **Location:** `memory/privacy.py`: the end of `PrivacyManager.sweep_expired_retention`.
- **Detail:** After the sweep's transaction commits, three steps run in turn: RAM eviction, the goal resync (redacted or reconciled goals are reloaded) and the WAL checkpoint. An exception in one skipped the rest. A failing evictor therefore left redacted goals' old summaries in RAM and skipped the checkpoint. The wipe and its fences were committed either way, and no producer of such a failure is known.
- **Fix:** each post-commit step runs even if an earlier one failed. The first failure is re-raised at the end, so the caller still sees it, and later failures are logged. Cancellation still propagates at once. Regressions: `tests/test_c12_sweep_post_commit.py`.
- **Not changed:** `purge_events` has the same evict-then-checkpoint shape; it is a candidate for the same treatment.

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

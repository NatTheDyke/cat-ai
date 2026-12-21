# Cat-AI — Phase 2 Runtime and Privacy Refactor Plan

**Date:** December 18, 2026  
**Status:** Proposed for architectural approval; not an implementation or a Phase 2 sign-off  
**Baseline:** `cat-ai-main (6).zip`, archive revision `a41093902c46015ff007570c36d73126d8cb5e5d`  
**Scope:** Runtime decomposition, information-flow correctness, output authorization, privacy retention sweep, and remaining Phase 2 close-out gates.

## 1. Executive decision

Approve a bounded refactor before starting Phase 3. The goal is to align the implementation's boundaries with the already-established cognitive architecture, not to introduce a different cognitive architecture.

The current implementation has a 6,067-line `CognitiveEngine`, including a 1,587-line foreground perception/executive method and a roughly 766-line worker re-entry method. The 1,659-line retention-sweep method in `PrivacyManager` combines policy decisions, dependency traversal, transactional mutation and cleanup. Both are difficult to audit and extend safely. The previous independent review ran the baseline suite with Python 3.12.16: **462 tests passed under `pytest -W error -q`; Ruff was clean.** The same result (462 passed, Ruff clean) was reproduced in the repository's local `.venv` on Python 3.14.10. `pyproject.toml` declares `requires-python = ">=3.12"`, so every supported interpreter from 3.12 through 3.14 is in scope for gates and dependency checks. Live hardware measurements were not independently reproduced.

The proposed division into runtime lanes, turn state, domain services and transactional sweep phases is appropriate. The amendments are:

1. Correct and characterize information-flow and delivery defects **before** merging duplicated security-sensitive logic.
2. Treat behavior-preserving changes and explicitly approved semantic corrections as different commits.
3. Give each extracted service narrow dependencies and clear authority; do not distribute a monolithic engine reference among new files.
4. Make the privacy sweep an auditable planning/application operation within a single write transaction.
5. Finish the existing Phase 2 exit process. Refactoring is not a substitute for remediation, independent audit, or hardware validation.

## 2. Sources and contractual authority

| Source | Role in this plan |
|---|---|
| `docs/ARCHITECTURE.md` (normative v2.3) | Binding behavior and security specification. Especially §§5, 6.1–6.4, 7.3, 8, 9, 13 and 14. |
| `docs/SUBSYSTEM_ARCHITECTURE.md` | As-built topology, package ownership and lifecycle description. Especially §§1, 4–5, 7–11. |
| `docs/OUTSTANDING_ISSUES.md` | Pass 3 findings H1-P3, M1-P3, L1-P3 and L2-P3; resolved findings remain regression requirements. |
| `docs/REMAINING_WORK.md` | Phase 2 close-out order, P2-10 live probe and exit rule. |
| `docs/README.md` | Documentation index and milestone status. |
| Proposed refactor screenshot | Original steps 0–7; superseded by this plan once approved. |
| Independent review of archive revision above | Three additional reproduced failure modes; added characterization and acceptance tests below. |

Where this plan conflicts with normative v2.3, stop and request architectural approval rather than changing behavior under the guise of refactoring. The plan's proposed clarifications reinforce existing §6.1 and §7.3 requirements. Exact paths and line ranges cited here refer to the baseline, not future locations.

## 3. Scope, non-goals and invariants

### 3.1 In scope

- Decompose the runtime's wiring, event routing, foreground processing, private watch matching, control lane, worker re-entry, commitment dispatch, goal operations and forgetting orchestration.
- Extract coherent information-label and audience-resolution policies into the appropriate existing subsystem.
- Correct H1-P3 and the additional live-context/efference provenance defects.
- Correct L1-P3 and extend protection to per-adapter output delivery.
- Extract the retention sweep, preserving its atomicity and privacy guarantees.
- Resolve M1-P3 in an independent commit and refresh L2-P3 when the GPU is available.
- Update docs, execute regression gates and hand off for Pass 4.

### 3.2 Out of scope

- Phase 3 features, model replacement, new cognitive tiers or background agents, extra inference slots, new bridges or modalities, and changes to existing hardware budgets.
- General rewrites of `sqlite_store.py`, the consolidator, MemoryMerger or the inference scheduler. Targeted storage changes needed for goal-label durability and sweep correctness are in scope.
- Unrequested API, tool schema, prompt-format, model parameter, data-retention-policy or authorization-threshold changes.
- Cosmetic decomposition of every large file; a line-count target is not an architectural invariant.

Preserve the documented `CognitiveEngine` construction and public interface, including publicly accessed components (e.g. `engine.store`, `engine.goals`, `engine.output`), lifecycle hooks, event contracts and compatibility of existing databases. Private forwarding methods may temporarily remain where existing tests or internal callers require them. Do not expose new public APIs simply to preserve accidental private coupling.

### 3.3 Architectural invariants (mandatory in every relevant subsystem)

| ID | Requirement | Normative basis |
|---|---|---|
| I-01 | Every dynamic content-bearing input admitted to a model, worker, RAM window, persistence or output sink is code-labelled; unknown labels fail closed. | §6.1 |
| I-02 | Visibility intersects, capture policy only tightens, taint is monotone, and expiry inherits the earliest applicable deadline. A clean restricted context or explicitly permitted retention transition is required to establish independence or relax a deadline. | §§6.1, 6.3, 7.3 |
| I-03 | Prompt exposure, content dependency and control ownership remain separate. A content edge is not authority to cancel or approve an unrelated goal. | §7.3 |
| I-04 | Stream admission, visibility and control authority remain separate predicates. Private watch parsing, traces, model context and delivery do not leak into the shared stream. | §§6.4, 8 |
| I-05 | MCP dispatch is serialized with cancellation and purge through the existing atomic claim, goal-version check, exact grant/confirmation consumption and write-ahead accounting. A failed claim never dispatches. | §§6.2–6.3, 9 |
| I-06 | Every delivery, including stream deltas and receipt replies, uses current authority. Obsolete audience revisions, aborts, purge fences and expired content prevent subsequent dispatch. Already released content cannot be recalled. | §§6.1, 9 |
| I-07 | Goal, reminder, watch, action and worker lifecycle ownership remains authoritative and durable where policy permits. Late completions cannot resurrect cancelled, erased or superseded state. | §§5, 6.2, 7.3, 9 |
| I-08 | Purge closure, content redaction, safe stubs, source-anchor eligibility, secure deletion and no-resurrection fences remain transactionally correct. NO_STORE leaves no durable content or stubs. | §7.3 |
| I-09 | Maintain fixed prompt prefixes, Slot 0 responsiveness, Slot 2 preemption, strict worker/tool isolation and existing token/batch budgets. No model or network calls while holding a DB write transaction. | §§4, 6.3, 8–9 |
| I-10 | Preserve receipt-grounded outputs and truthful uncertain outcomes. Playback cancellation remains distinct from cancellation of a reminder or durable commitment. | §9 |

The architectural decision record for this refactor should explicitly apply I-01/I-02 to **goal summaries, pending confirmations, receipt text, watch metadata and worker handoffs**, not only STM/LTM fragments. I-06 applies to each dispatch to each adapter, not merely to the beginning of an engine output operation.

## 4. Findings to remediate and characterize

Use stable provisional IDs below until incorporated into the existing audit ledger. These are not a claim that Pass 4 has occurred or a reclassification of all previous findings.

| ID | Evidence and baseline locations | Disposition |
|---|---|---|
| H1-P3 | Existing ledger: protected-owner exemption, untrusted goal descendants omitted from expiry wipe, orphan anchors, low-confidence owner assignment and missing labels on restart. | Owner guard (remediation 1) **fixed in C2**: D1, D2 and D4 pass. **Remediations 2–3 fixed in C3**: D3 passes, labels persist (schema v4), and the retention sweep wipes or redacts untrusted-derived goals regardless of the owner's tier, mints no anchors for them and cancels orphaned `awaiting_confirmation` goals. Regressions: `test_h1_p3_*` and `tests/test_c3_untrusted_goal_retention.py`. |
| R-IF1 | Reproduced live: a tainted, expiring goal appeared in a clean executive prompt while the `executive_plan` trace reported `context_tainted=False`. Goal text is appended after the bundle's label calculation in `runtime/engine.py:2350–2478`; `executive/goals.py:1119–1141` exposes handles without corresponding labels. | Treat as an extension of H1-P3. **Fixed in C2**: goal summaries and pending-confirmation text enter the context assembler as labelled `active_goal` / `pending_confirmation` fragments at every prompt site (Pass 1 and both escalations, the restricted commitment pass, receipt, private DM nudge, worker re-entry and worker receipt). Expired goals are no longer rendered, even before the sweep. A goal without a label (until C3, any goal reloaded after restart) keeps its handle with its summary withheld. Replies inherit every rendered goal's label. A durable commitment inherits a goal's label only when deterministic validation finds it contributed, or a tainted goal was in view while the commitment's arguments were ungrounded. Regressions: `test_r_if1_*` and `tests/test_c2_goal_context_labels.py`. |
| R-IF2 | Deterministic helper-level reproduction: `_compute_efference_label` (`engine.py:3421–3487`) dropped taint, expiry and lineage of a previous tainted response when its new paraphrase had no meaningful token overlap. Full production-model generation was not tested. The token-overlap rule is a deliberate design (its docstring cites preventing unbounded taint/expiry/lineage "snowballs" across unrelated dialogue), so the correction changes conversational retention and approval behavior. | Invariant-touching. **Fixed in C2** per D-G: each window turn carries a per-stream turn number, and each reply records the restrictions it inherited with the turn that introduced each one. Regressions: `test_r_if2_*` and `tests/test_c2_efference_horizon.py`. Measured, with the restriction introduced at turn 1 and one human turn plus one reply per exchange: replies 1–4 inherit it (paraphrases with no shared words included), reply 5 onwards does not. Prompts stay tainted through exchange 8, while reply 4 is still in the 8-turn window, so an owner write needs confirmation through exchange 8 and runs at exchange 9. Inheriting replies carry the restriction's expiry and source. Repeating content tokens from the carrying reply after the horizon reintroduces the restriction at that turn. |
| R-ISO1 | Found during C0 inventory; reproduced deterministically (`tests/test_c0_known_defects.py::test_r_iso1_*`). `_isolate_durable_commitment_if_needed` (`engine.py:3571–3648`) returns the restricted commitment pass's output without re-dispatching its stance. A restricted `observe_only` still reaches `_apply_goal_ops` (`2598–2617`) and leaves an orphaned `active` goal whose summary appears in later prompts; a restricted `escalate_think` / `request_more_memory` creates the goal before the second pass (contrary to H4) and makes the goal-bearing branches of the escalation copies reachable. See [phase2_refactor_c0_branch_inventory.md §3](phase2_refactor_c0_branch_inventory.md#3-reachability-finding-goal-bearing-branches-of-a2a3). | Invariant-touching (I-07, H4). **Fixed in C2**: each of the three isolation sites now dispatches the restricted output by stance (`observe_only` ends the turn with no goal; an escalation keeps goal creation deferred). Regressions: `test_r_iso1_*` (A1 observe, A1 escalate, A2 observe). |
| R-WK1 | Found during C0 worker re-entry characterization; pinned as baseline (`tests/test_c0_foreground_guard_characterization.py::test_c0_ack_roster_change_before_submit_strands_goal`, `tests/test_c0_worker_reentry_characterization.py::test_c0_worker_roster_change_during_{job,reentry}_strands_goal`). The goal moves to `awaiting_worker` before the ack is emitted (`engine.py:3279`). Three audience-revision exits then drop the work but leave the goal unchanged: the pre-submit re-check (`3329`), worker completion (`4944`) and the re-entry liveness check (`_goal_still_active_for_reentry`). No path moves a goal out of `awaiting_worker` without a `worker_completed` event. The worker registry (`workers/base.py:1076–1080`) is in memory only, yet a stranded goal reloads after restart as `awaiting_worker` and stays in `ACTIVE_GOAL_STATUSES`. See [phase2_refactor_c0_branch_inventory.md §3](phase2_refactor_c0_branch_inventory.md#3-reachability-finding-goal-bearing-branches-of-a2a3). | Invariant-touching (I-07); fix in C3 per decision D-I (return to `active`, no notification this phase). **Fixed in C3:** `GoalManager.release_stranded_worker_goal` CASes from exactly `awaiting_worker` at the expected version to `active`, bumps `goal_version` and clears the job IDs; it leaves a goal with another active job alone. Called at the pre-submit exit, from the outer `finally` of `_handle_worker_completed` (so every post-claim exit releases), and for every `awaiting_worker` goal on load. The pins are reversed as `..._releases_goal`; `tests/test_c3_worker_goal_release.py` covers restart, a late completion and the job guard. |
| L1-P3 | Existing post-trace receipt reply cancellation window, `engine.py:3174–3252`. | **Fixed in C1**: abort/fence re-check after the receipt trace, before the reply; the outcome-based goal transition is a CAS from an active status, so a cancel or purge is never undone and an audience change still completes a succeeded goal. Regressions `test_l1_p3_*`, `test_c1_roster_change_during_receipt_trace_*`. |
| R-OUT1 | Reproduced with two test sinks: the first sink changed the audience roster while an emission was in progress; the second still received the old private content. `output/coordinator.py:403–560`. A check only at engine call sites is insufficient. | Invariant-touching; **fixed in C1** (`DeliveryAuthorization` re-validated before every sink and stream sink; regression `test_r_out1_*`, `tests/test_c1_delivery_authorization.py`). |
| M1-P3 | Existing fixed-repeat backtracking defect in `mcp/builtin_servers/dev_readonly.py`; documented 6.67–8+ second stalls. | **Fixed in C4**: regex search runs on RE2 (`google-re2`), with no CPython fallback. Regressions: `test_m1_p3_*` and `tests/test_c4_regex_search_bounds.py`. |
| L2-P3 | Earlier P2-10 GPU pass predates R6 probe improvements. | Operational gate in C14. |
| R-FN1 | Found while mapping the C12 transaction contract; reproduced deterministically (`tests/test_c12_fence_ownership.py`). `purge_events` fences its roots before waiting for the write lock, and both it and `sweep_expired_retention` removed on rollback every ID they had newly added. A flow found an ID already fenced by another in-flight flow and so did not own it. (1) A sweep that rolled back while a purge of the same ID waited for the lock unfenced the ID until the purge took the lock, so a writer queued ahead of the purge passed the fence check. (2) A purge that rolled back after a sweep committed the ID's wipe unfenced it for good. | **Fixed in C12 (semantic, before the mechanical split):** each flow holds a `_FenceClaim`, and `PrivacyManager._fence_claims` counts the in-flight flows that rely on each provisional entry. Rollback releases only the flow's own claims, and an ID leaves the fence only when no in-flight flow claims it. Commit makes the flow's entries permanent, as do RAM-only `add_to_purge_fence` entries. `_purge_fence` is still the one set of fenced IDs. |
| R-PC1 | Found while mapping the C12 transaction contract (failure after DB commit). After `sweep_expired_retention` commits, RAM eviction, the goal resync and the WAL checkpoint ran in sequence, and an exception in one skipped the rest. A failing evictor left redacted or reconciled goals' old state in RAM and skipped the checkpoint. The data and fences were committed either way; no producer of such a failure is known. | **Fixed in C12 (semantic, architect decision: finish, then re-raise):** each post-commit step runs even if an earlier one failed. The first failure is re-raised at the end and later ones are logged. Cancellation still propagates at once. Regressions: `tests/test_c12_sweep_post_commit.py`. `purge_events` has the same evict-then-checkpoint shape and is unchanged. |
| R-TOP1 / P4-1 | Recorded during C2 as a Low residual of R-IF1. Pass 4 reproduced it: guest-derived reminder text read back through `personal.list_reminders` entered an UNTAINTED receipt prompt, its reply copies had no expiry, and the next owner write ran unconfirmed. Due delivery built an untainted label by hand. | Re-rated **High** (invariant-touching). **Fixed in C14:** schema v6 `reminders.label_json`; per-item admission at `MCPRegistry`; result labels folded into the foreground and worker receipts, efference and traces; delivery keeps the stored label. Regressions: `tests/test_p4_1_reminder_provenance.py`. |
| P4-2 | Pass 4: R-WK1 residual. A worker job is dropped without a completion, so no re-entry runs to release the goal. This happens when the runner suppresses the completion of a job whose hand-off source was fenced while it ran, or when the purge evicts a published completion before its claim. Found while reproducing it: the pre-submit re-check also skipped the release when a hand-off source was fenced. | Invariant-touching Medium (I-07, D-I). **Fixed in C14:** the runner reports each dropped job through `set_drop_listener`, `WorkerReentry.handle_dropped` runs the R-WK1 compare-and-swap at the job's version, and the pre-submit exit releases unconditionally. Regressions: `tests/test_p4_2_dropped_worker_release.py`. |
| P4-3 / R-EXC1 | Pass 4 found a producer for R-EXC1 (recorded in C8): a stream sink that raises (a client gone away) during the receipt pass, after the tools ran, escaped `handle_percept` and left the goal created that turn `active` with no reply. | Low. **Fixed in C14:** stream and stream-end sinks fail closed (the stream is aborted and the receipt path settles the goal). A turn-level handler settles the goal created that turn when a foreground phase raises, then re-raises. The R-EXC1 baseline pin is reversed. Regressions: `tests/test_p4_3_turn_failure_settles_goal.py`. |
| P4-4 | Pass 4: `search_code` and `list_files` collected the whole dev root before `search_code` started its 2 s deadline, and `list_files` had none (15 s on a 232k-file root). Predates C4. | Low. **Fixed in C14:** the walk is a lazy generator that checks one deadline shared with the scan, at every directory and file; both tools report `truncated`. Regressions: `tests/test_p4_4_dev_walk_deadline.py`. |
| P4B-1 | Pass 4 re-run: a write proposed during worker re-entry that needs confirmation was stored, on approval, under the approver's "yes" combined with the goal's label, since re-entry never narrows the goal's label and a confirmation stored none. A reminder made from untrusted research output was stored clean, read back into an UNTAINTED prompt and survived the sweep. Predates the first Pass 4 run. | High (same class as P4-1). **Fixed in C14 (schema v7):** `pending_confirmations.label_json` stores the proposing call's label, extra sources included; approval folds it into the approved output and the reply; its sources fence the approval; a reminder is linked to its label's sources. Regressions: `tests/test_p4b_1_confirmation_label.py`. |
| P4C-1 | Pass 4 re-run 2: a pending confirmation's summary was rendered into later prompts under its goal's label, not its own stored label, so after a restart untrusted research text reached a clean owner turn as UNTAINTED; pre-v7 confirmations and the ambiguous-approval prompt likewise. | High (same class as P4-1, P4B-1). **Fixed in C14:** the fragment and the ambiguous-approval prompt carry the proposal's label. Regressions: `tests/test_p4c_confirmation_fragment_label.py`. |
| P4C-2 | Pass 4 re-run 2: the cancel acknowledgement skipped a legacy goal's label and showed its summary. | Medium (invariant-touching). **Fixed in C14:** the legacy goal's unclassified floor is combined and the summary withheld. Regressions: `tests/test_p4c_confirmation_fragment_label.py`. |
| P4D-1 | Pass 4 re-run 3: a reminder written during worker re-entry took the goal's scope (never narrowed by re-entry) while its label held the private scope of the text it copied, and due delivery replaced the label's visibility with that scope, so Alice's private text was delivered into a channel after Bob joined. Predates C14. | High (same class as P4-1, P4B-1, P4C-1). **Fixed in C14:** the reminder's scope is its label's strictest; delivery routes by every scope of the label. Regressions: `tests/test_p4d_1_reminder_visibility.py`. |

## 5. Target module ownership

Paths below are proposed within `src/cat_ai/`. Existing package boundaries should be retained when they already own the domain. Final naming may vary without changing the ownership contract.

| Owner / module | Responsibilities | Must not own |
|---|---|---|
| `runtime/engine.py` | Facade, composition integration, start/stop, event routing, existing public component access. | Individual stance behavior, persistence semantics, model-context assembly or per-adapter delivery policy. |
| `runtime/wiring.py` | Construct and connect an `EngineComponents` object from configuration and explicit external dependencies. | Turn execution, a global mutable service locator, starting duplicate background loops. |
| `runtime/turn_control.py` | Stream locks; task tracking; stream and goal abort registration, invalidation and cleanup; idle/shutdown coordination. | Domain authorization, changing durable goal status, swallowing cancellation. |
| `runtime/turn_types.py` | Immutable turn identity/context snapshots and bounded phase-result types. | Hidden I/O or a general mutable engine-shaped object. |
| `runtime/control_lane.py` | Verified Stage 0 shortcuts, cancellation and confirmation orchestration. | Unverified admission bypass; replacing registry claims or goal CAS. |
| `runtime/perception_turn.py` | Foreground perception, allowed context request, STM/WM integration and perception-to-executive transition. | Direct write-tool authorization. |
| `runtime/private_watch_lane.py` | Isolated owner-authorized watch context, matching and DM nudge orchestration. | Passing raw private prompts, reasoning or KV suffixes into ambient turns. |
| `runtime/executive_turn.py` | Executive first pass, recall/thinking escalation orchestration, commitment isolation and stance routing. | Direct unaccounted tool calls, policy ownership. |
| `runtime/stance_handlers.py` | Narrow shared stance/dispatch and receipt-result orchestration, used by foreground and eligible worker re-entry. | Implicit new goals or grants; pretending worker results are user instructions. |
| `runtime/worker_reentry.py` | Validate asynchronous completion, fenced IDs, goal/version, job identity, provenance and audience revision; invoke appropriately constrained stance flow. | Worker execution or credential sharing; bypassing authoritative claims. |
| `runtime/goal_ops.py` | Bridge model-proposed goal operations to `GoalManager` with verified identity, commitment and version checks. | Duplicating the goal state machine or storage logic. |
| `runtime/forget_flow.py` | Ephemeral forget-command routing, authentication and orchestration of `PrivacyManager`. | Duplicating closure, transaction or erasure policy. |
| `security/context_assembler.py` + focused `security/commitment_labels.py` if useful | Code-assigned fragment labels and aggregate label, provenance and restricted commitment-context policy. | Inferring provable independence from token matching; arbitrary new retention rules. |
| Existing `security/policy.py` / audience resolver | Separate audience snapshot retrieval from pure admission/scope decisions. | Treating an identity claim as authorization without verification. |
| Existing `executive/goals.py`, `executive/actions.py`, MCP registry | Authoritative goal/action lifecycle, CAS, exact grant usage and tool claims. | Delegating authority to model output or runtime routing. |
| Existing `output/coordinator.py` | Authoritative release boundary for text, streaming, reminders and receipts. | Assuming an earlier engine check is still valid. |
| `memory/privacy.py` + focused `memory/retention_sweep.py` | Public privacy orchestration and transaction-scoped sweep planning/application. | Network/model calls during a sweep; changing the meaning of explicit forget. |

Dependency direction: facade → runtime lane/orchestrator → explicit domain services → infrastructure. Wiring constructs the graph but is not used as a runtime service locator. No extracted module imports `CognitiveEngine` solely to access its internals, receives the engine itself as a universal dependency, or requires a circular import. Public properties of the facade may delegate to the same underlying instances.

### 5.1 Turn-state contract

- `TurnContext`: frozen snapshot of percept, resolved identity, stream/situation, authorized scope snapshot, audience revision, immutable IDs and cancellation handle. The handle may be signalled externally; a frozen snapshot is not continuing authorization.
- Phase result types: e.g. `PerceptionResult`, `ExecutiveContext`, `DeliberationResult`, `CommitmentResult`, `DispatchResult` (names illustrative). Carry explicit labels, provenance, scope and validity where relevant.
- If `TurnState` is necessary, it is a small turn-local mutable carrier for genuine cross-phase changes, not a bag containing engine services, unrelated state or stale authority.
- A fresh authorization/cancellation/fence check is required after the appropriate await points and at each external effect boundary; no phase result changes that requirement.

### 5.2 Model invocation contract

Use existing context abstractions where possible. A labelled fragment includes content, source/dependency IDs, the code-assigned `InformationLabel`, and an explicit logical origin. Assemble **the exact dynamic content rendered into the model invocation** plus the corresponding label, expiry, dependency/exposure IDs and audience revision as one result. Static trusted prefixes are separately classified, not unlabelled dynamic content.

Apply the contract to foreground executive and perception, recalled memory, private watch calls, restricted commitment calls, worker re-entry and receipt-grounded calls. Exclude unauthorized or expired content before invocation; do not include it under a restrictive label as a substitute for read authorization. No ad hoc content-bearing block may be appended after assembly without recomputing the bundle and recording its exposure. Avoid duplicating prompt text or leaking raw content into traces when capture policy prohibits it.

Conservative attribution does not mean every prompt exposure automatically grants a control relationship or that restricted commitments inherit irrelevant broad context. Unrestricted generation conservatively attributes all admitted fragments; durable commitments use a separately authorized restricted context or deterministic validation/construction proving independence.

### 5.3 Delivery-authorization contract

Introduce a typed internal authorization snapshot (e.g. `DeliveryAuthorization`) or extend the existing output request contract without breaking public callers. It carries destination and purpose, expected audience revision, effective label/expiry, explicit dependency IDs and applicable abort/lifecycle handles. This is a **claim to validate**, not a capability that stays valid indefinitely.

The coordinator rechecks current policy/fences/expiry and applicable abort state before each actual adapter send, before each chunk and after awaited operations before further delivery or persistence. The adapter must validate at dispatch or atomically accept a guarded enqueue where supported. Document the linearization boundary: in-flight data already released to an external adapter may be irreversible; do not claim retroactive cancellation. Use cancellation-aware adapters and ensure invalidated requests never release subsequent chunks/sinks. Cancellation acknowledgements and reminders use appropriate lifecycle tokens rather than inheriting an already-aborted foreground turn's token. Delivery status changes require appropriate adapter acknowledgement.

## 6. Approved implementation sequence (proposed commit series)

Each C-number is an independently reviewable commit or a small named series when a single commit would be too large. The order is deliberate: failing invariants are first captured, corrected separately, and then protected through mechanical decomposition. Record the baseline and actual commit IDs in the audit evidence. Run the full warning-as-error suite and Ruff after **each** commit. A temporary strict xfail is acceptable only for an explicit, reproducible open defect with an issue ID and scheduled removal in its fix commit; unexpected passes fail CI. Never silently weaken an assertion or hide unrelated failures.

### C0 — Freeze baseline and characterization tests [tests only]

- Capture repository revision, dependency/Python versions, test results, public facade signatures/attributes, baseline prompt layouts, inference-call counts/budgets, storage effects, output routing, trace stages and worker/control lifecycles.
- Cover the unexecuted early returns highlighted in the screenshot: foreground (~81 uncovered statements), worker completion (~65), observe-only after thinking escalation and recall escalation guards. Treat these counts as original coverage observations, not acceptance targets; re-measure with branch coverage (`tools/branch_coverage.py`, CPython 3.14+).
- Add deterministic characterization tests for all eight executive stances and both second-pass pathways, isolated commitment, normal/private/unknown audiences, no-store, goal/worker version changes and cancellation at relevant await points.
- Add regression cases R-IF1, R-IF2, R-OUT1, R-ISO1 and Pass 3 D1–D4, L1-P3 and M1-P3. Pin R-WK1 as baseline; C3 reverses the pins. Use controlled clocks, fake models/sinks and async barriers, not real sleeps for ordering. Characterization of known defective behavior is not an assertion that it is desirable.
- Establish a comparison harness for unaffected behavior (ordered event/DB/trace/output effects and prompts with nondeterministic IDs/timestamps normalized). Avoid logging sensitive content from real conversations.
- Produce the **branch-difference inventory** (moved here from C8) before any semantic fix. At baseline, the post-deliberation observe-only/escalate/commitment-isolation block exists in three copies (Pass 1 at `engine.py:2512–2631`, after thinking escalation at `2676–2784`, after recall escalation at `2920–3027`). The second-pass orchestration exists in two copies (thinking and recall escalation), and the comparable commitment/dispatch/receipt logic exists again in `_handle_worker_completed` (`4809–5574`). For each copy, record its location, the differences from the other copies (at minimum input labels/sources, active goal/version, summary defaults, recall/decision budgets, watch writes, receipt generation, capture policy, trace stages, abort and grant checks), and a provisional classification: intentional, suspected defect, or architect decision required. Known examples: only the first two copies update `safe_default_summary`; Pass 1 passes `active_goal_id=None` while later copies pass the active goal.
- Use the inventory as a patch-site checklist: every C1–C3 semantic fix that touches a duplicated region must name every copy it changes (or justify why a copy is unaffected), and its tests must exercise each copy.

**Exit:** baseline green except explicit strict xfails, every new defect independently reproduced, and branch/behavior inventory plus branch-difference inventory available. Existing resolved audit cases remain intact.

### C1 — Correct guarded output and receipt cancellation [semantic fix; L1-P3 + R-OUT1]

- Fix the immediate post-`record_trace` receipt-cancellation window, including purge-fenced receipt and goal IDs and successful/appropriate goal transition.
- Implement §5.3 in the coordinator and adapters as applicable. Route all relevant engine output sites through the updated contract; inventory direct emissions, streaming, worker receipts, private watches, reminders and control replies, including bypass paths. The originally counted 19 `output.emit` sites are not the only release paths.
- Preserve deterministic receipt validation and playback/reminder distinctions; prevent late durable efference from reintroducing erased information.

**Exit:** cancellation during receipt trace produces no late reply and cannot resurrect goal state. Two-sink barrier test confirms a roster/capture change between sink sends blocks the second; test pre-dispatch purge, expiry, mid-stream change, authorized delivery/ack, stopped speech and cancellation acknowledgement. A sink already sent data is not counted as retroactively revoked. Remove corresponding xfails.

### C2 — Correct labelled context and commitment provenance [semantic fix; R-IF1/R-IF2/R-ISO1 + H1-P3]

- Extend context assembly to include every dynamic fragment, notably active goal summaries/handles and pending confirmation text, worker results and receipts. Implement the §5.2 contract before extracting lane code.
- Filter visibility, identity, fences, expiration and unclassifiable labels at entry. Apply the same result to prompt construction, aggregate label, dependency attribution and permissible traces.
- Replace the lexical-overlap relaxation in `_compute_efference_label` with the bounded inheritance **decided under D-G** (horizon H = 8 turns, with lexical carry-over). Within the horizon, a reply inherits the full label (taint, expiry, source IDs) of every admitted prior efference copy unconditionally. A restriction stops propagating once more than H turns have passed since the turn that introduced it (a human turn, recalled memory, a watch fragment or a worker result), unless it is reintroduced by recall, a human turn, or a reply that still shares content tokens with the carrying efference copy. Lexical overlap may only add restrictions after the horizon; it never proves independence. Stored labels are never relaxed: the bound only limits what new replies inherit. Track the introduction turn per inherited restriction on efference copies and keep it across restart. *(C2 implementation note: a "turn" is a window entry, human or reply, as in the 8-turn window, so a restriction is inherited while the turn that introduced it is among the stream's last 8 turns. RAM windows are not restored on restart, so no earlier reply is in the window afterwards and a restriction can re-enter only through recall, which reintroduces it. The tracking therefore lives on the in-RAM window turn; any later change that restores windows must restore it too.)* Add a measured propagation test showing: inheritance within the horizon (including a paraphrase with no shared words, the R-IF2 case), release after the horizon, carry-over by verbatim repetition after the horizon, and the resulting confirmation-prompt and retention effects.
- For durable commitments, ensure the resulting summary, arguments, watches, reminders and proposed grants are formed or deterministically validated within the authorized restricted context; do not relabel an unrestricted original. Any fallback summary must be freshly derived from eligible content or generic. A broad NO_STORE/tainted turn must not be granted an exemption merely because words differ.
- Dispatch the restricted commitment pass's output by stance (R-ISO1): a restricted `observe_only` creates no goal, and a restricted `escalate_think` / `request_more_memory` keeps goal creation deferred to the second pass. Apply at every isolation call site listed in the C0 patch-site checklist.
- Maintain authoritative owner guard: below the verified 0.80 identity floor, do not assign a claimed protected owner to the goal. Keep existing risk-specific tool floors intact.

**Exit:** tainted live goal canary cannot enter a clean-labelled prompt; label and dependency checks cover each dynamic source; no expired goal rendered even before sweep. Paraphrased efference retains restrictions and lineage. A restricted `observe_only` or escalation leaves no orphaned or prematurely created goal (R-ISO1). Mixed visibility/capture/retention, clean isolated commitments, and worker/private/receipt re-entry tests pass. Measure prompt growth, additional model calls and retention reach without weakening I-01/I-02. Remove applicable xfails.

**C2 close-out.** Every exit criterion is met. R-ISO1, R-IF1 and R-IF2 are fixed, and H1-P3 remediation 1 (the D1, D2 and D4 owner guard). Their xfails are now regressions, leaving H1-P3 D3 for C3 and M1-P3 for C4. No prompt grew except where a goal is expired or unlabelled, and no model call was added. Retention reach is measured in `tests/test_c2_efference_horizon.py`. The commitment-provenance check (fourth bullet) found that goal summaries bypassed validation in three ways, and C2 closes all three (`tests/test_c2_commitment_provenance.py`):

- A summary carried across escalation from the broad pass was stored under the restricted commitment label.
- A goal-only commitment (no tools, grants or watches) whose summary paraphrased a bystander's NO_STORE turn kept a clean label in RAM.
- The same commitment, paraphrasing a guest's turn, was persisted with a clean label.

A new goal's summary is now one of two things. It is the restricted pass's own summary, or a candidate that adds no words beyond the restricted context. A candidate may also add words when nothing in view is another speaker's, lower-trust or tainted (the MEDIUM-2 predicate, now shared). Otherwise the goal is summarized by the current request. *Trade-off:* in a room where someone else spoke within the last 8 turns, a model-written summary that paraphrases the request falls back to the request's own wording. The alternative, inheriting those turns' labels as tool arguments do, would keep the wording but taint goals and make them expire whenever a guest is in view, contradicting the requirement that clean owner goals survive guest expiry. Two baseline expectations changed accordingly: `test_c0_goal_continue_by_non_owner_creates_own_goal` and the H4 guest-retention test in `test_phase1_audit_pass3.py`.

**Residual recorded during C2 (R-IF1):** receipt prompts render each tool's full result payload under the call's commitment label. Web content cannot reach this path (`web_research` is limited to the research worker), but personal read tools return stored reminder text without the labels those reminders were created under. Labelling tool output by its stored source belongs with tool-output provenance, not R-IF1; schedule it before C8 shares the receipt helper.

**Interaction measured during C2 (R-IF1 × D-G):** a write requested on a tainted turn creates a goal labelled tainted. While that goal awaits confirmation it is rendered in every prompt of the stream, so every reply and prompt there stays tainted until the confirmation resolves, independent of the horizon. This follows from conservative attribution (the goal's text is in the prompt) and is recorded here rather than changed.

### C3 — Correct durable goal retention and restart semantics [semantic fix; H1-P3 + R-WK1]

- Make active goal security metadata durable or conservatively reconstruct it on load. Preferred approach: persist the complete label needed for enforcement, linked to existing lineage, rather than only a boolean taint. A minimal schema migration is permissible with architect approval; if reconstruction is selected, demonstrate complete coverage of STM, LTM, anchor and derived-parent cases, including missing parents and mixed deadlines. Never map unknown metadata to a clean indefinite label.
- If persistence changes, increment schema version as appropriate, implement atomic idempotent migration/backfill, update the normative schema diagram and test real legacy v3 databases. Document what happens to unclassifiable legacy active goals: fail closed/quarantine rather than guessing labels. No blanket deletion or automatic granting of renewed authority. *(Done, C3 part 2, with architect approval for the migration: persist the complete label. Schema v4 adds a nullable `goals.label_json`, written on create and every narrowing and cleared on tombstone; the migration is the existing idempotent ADD COLUMN step with no backfill. Legacy policy: an unlabelled goal stays unclassified rather than quarantined. It keeps its handle and data, its summary stays withheld, it counts as tainted `inferred` content wherever its label is combined (worker re-entry, confirmation outcomes, grant freezing), and narrowing never attaches a label to it, since the old narrowing seed assumed an unknown goal was clean. Tests: `tests/test_c3_goal_label_persistence.py`, including a v3 database made by dropping the column and resetting `user_version`.)*
- Include untrusted-derived goals in retention closure. An owner's tier alone cannot exempt content dependent on expiring untrusted sources. Follow the ledger: tombstone/wipe goals without independent surviving clean commitments; redact restricted summaries and sever expired dependencies on goals whose clean independent commitments survive. *(Done, C3 part 4. `untrusted_root_stage` now also collects the goals descending from the expiring untrusted roots, and `untrusted_goal_stage` decides them after the owner-tier filter, so only protected owners' goals reach it. "Independent clean commitment" means an executed, unredacted action, a reminder or a watch item that is live, not being wiped, and not itself in the untrusted lineage. A goal with one is redacted: summary, preapproved actions and grants cleared, edges from the untrusted lineage deleted, the label kept tainted and expired minus wiped source ids, and the version bumped, so a writer holding the old copy cannot CAS the summary back. An `awaiting_worker` goal returns to `active`. A goal without one is wiped like any other. Either way the goal loses its pending confirmations, its unexecuted actions and its non-LTM efference rows, since the authority they evidenced came from the expired context. `tests/test_c0_sweep_characterization.py` moved deliberately: its protected-owner goals derived from the guest root are now redacted, or wiped for `two_hop_owner`. One Phase 1 expectation changed with it: in `test_h4_public_watch_and_window_derivative_purge_vs_guest_retention_preserving_owner_data`, Alice's goal created while a guest's message was in her window is labelled with that message as a source, has no independent commitment, and is now wiped with it at day 10 instead of surviving; C2 already stopped rendering it once its label expired at day 7.)*
- Preserve authorized content-free anchors only for legitimate retained descendants; never mint indefinite anchors for expired untrusted material and remove orphaned anchors/edges. Reconcile orphaned awaiting-confirmation goals; cancel by default where authority is no longer evidenced, reopen only if a separately valid active commitment remains under existing policy. Rehydrate labels before making goal text available to rendering. *(Done, C3 part 4. No anchor is minted from the untrusted lineage to a redacted goal, and wiped goals take their edges with them, so the sweep's orphan GC leaves no anchor behind. An `awaiting_confirmation` goal whose confirmations the sweep deleted, leaving none, is cancelled with a version bump, the same rule as runtime confirmation expiry (`GoalManager.sweep_expired_confirmations`); nothing is reopened, because the existing policy never reopens on expiry. Labels are rehydrated by persistence (part 2).)*
- Release stranded `awaiting_worker` goals (R-WK1, decision D-I). At each exit that drops worker work without cancelling the goal (pre-submit re-check, worker-completion audience checks, re-entry liveness abort), CAS the goal from `awaiting_worker` back to `active` against the expected version, bump `goal_version` so the dropped job's late completion cannot match, and clear its active worker job ID. If cancellation or purge has already ended the goal, the CAS fails and the terminal state stands. On load, apply the same transition to every `awaiting_worker` goal, because no worker job survives a restart. Do not notify the person in this phase; the private owner notification is deferred ([REMAINING_WORK.md §4](REMAINING_WORK.md#4-deferred-todos)). *(Done, C3 part 3. Rather than adding a release at each of the listed exits in `_handle_worker_completed`, the release runs once in its outer `finally`, after the job is removed from the goal. Every post-claim exit therefore releases, which also settles the inventory's open classification (§5.1, R-WK1): owner mismatch, admission and visibility, bundle, expiry, missing handoff confidence and re-entry abort exits are goal-releasing. Exits after cancel or purge are goal-ending, because the CAS fails on a terminal or tombstoned goal and the store's CAS refuses fenced goals. A delivered re-entry has already moved the goal out of `awaiting_worker`, so its CAS fails and the C0 re-entry goldens are unchanged. The version bump also leaves grants bound to the old version unusable, so the release can shrink authority but never grant it. Releases are skipped while closing, because the next start releases every reloaded `awaiting_worker` goal.)*
- Synchronize RAM/in-flight state with committed sweep effects. Explicit forget remains distinct from ordinary expiration; preserve clean pre-existing owner goals that are parents of an expiring worker result, not descendants. *(Done, C3 part 4. Wiped goals leave RAM through the retention evictor as before. Redacted and reconciled goals are reloaded after commit through a new `on_retention_goals_changed` hook (`GoalManager.resync_goals_from_store`, which reloads only goals already in RAM), and any in-flight turn bound to them is aborted. A failed sweep rolls back with its fence entries. Tests: `tests/test_c3_untrusted_goal_retention.py` covers D3 swept after a restart, redaction with a late stale writer, orphaned-confirmation reconciliation, and the controls (a clean owner goal with an authorized indefinite anchor and its grant, a goal that is the parent of an expiring worker result), plus rollback, reopen and idempotence.)*
- **Ordering exception (C12a before C3's sweep change):** C3 would otherwise add new goal-retention logic to the 1,659-line `sweep_expired_retention`, the function C12 exists to split. Before changing sweep behavior here, extract only the sweep's goal/commitment filtering phase into a named phase function. The phase has two stages: the owner-tier filters (baseline `privacy.py:1378–1511`, with `_is_protected_owner` at `1330`), and the untrusted-root stage for actions and confirmations (`2074–2193`, including the descendant collection at `2120–2131`). See [C0 inventory §5.2](phase2_refactor_c0_branch_inventory.md#52-retention-sweep-observations-baseline-not-endorsed). Do this as a behavior-preserving commit, **C12a**, within the same transaction and with the C12 transaction contract; `tests/test_c0_sweep_characterization.py` must pass unchanged across it. Then make the H1-P3 sweep fix in that phase. The rest of C12 follows later as planned. If C12a proves not to be separable without broader changes, record the trade-off in the audit evidence and make the fix in place. *(C12a done: the filters were not one contiguous block. The five per-kind owner-tier filters (goals, actions, confirmations, watches, reminders) run on the initial candidates and again at every step of the expiry cascade, interleaved with foreign-key expansion. So the phase is a named object, `_CommitmentRetentionPhase` in `memory/privacy.py` (moved verbatim to `memory/retention_sweep.py` in C12), rather than one function. It has one filter method per kind, used at both points, plus `untrusted_root_stage`, all running on the sweep's connection inside its single transaction. The cascade's control flow stays in `sweep_expired_retention`. `tests/test_c0_sweep_characterization.py` passes unchanged, and still fails when `_PROTECTED_RETENTION_TIERS` or `_UNEXECUTED_ACTION_STATES` is mutated.)*

**Exit:** all D1–D4 cases plus R-IF1 pass both before restart and after restart. Day+2 untrusted canaries leave zero content-bearing bytes in isolated test DB/WAL/SHM after verified checkpoint, zero newly unauthorized permanent anchors, zero orphan anchors and zero untainted re-entry. Control-case clean goals, independently valid reminders/watches and correct grants survive. Test migration/rollback/reopen and late writers. Remove H1-P3 xfails. R-WK1: the three C0 baseline pins are reversed (goal `active` with a bumped version and no active job), a late completion of the dropped job is rejected, and an `awaiting_worker` goal persisted before restart reloads as `active`; cancel and purge on the same paths still end the goal `cancelled`. A label-storage migration is the only proposed durable schema change; adapt tests and docs if chosen.

**C3 close-out.** Every exit criterion is met. D1–D4 pass. D3 is swept before and after a restart. D4 is the restart case for D1/D2, whose unowned goals take the unchanged owner-tier path. R-IF1 holds after restart (`tests/test_c3_goal_label_persistence.py`). The Day+2 D3 canary leaves no bytes in DB/WAL/SHM, and no anchor is left orphaned or minted for the untrusted lineage. Clean controls keep their summary, grant and authorized indefinite anchor. A failed sweep rolls back; reopening and a second sweep change nothing. A late writer holding a pre-redaction copy is refused by the version bump. The H1-P3 xfail is gone, leaving only M1-P3 for C4. Two questions were left open, outside the ledger's goal scope. After C5 the architect decided both, and the C3 follow-up commit implements them:

- **Untrusted-derived reminders and watch items are swept** whoever owns them. This covers those reached from an expiring untrusted, tainted or guest root by derivation edge (directly, through an efference copy, or through a goal), and those whose `source_event_id` is such a root or one of its descendants. They are decided before the goals, so one never keeps a goal as a redacted stub, and no anchor is minted for that material. A wiped goal's reminders and watch items go with it. A reminder or watch attached to a goal only by `goal_id` is not derived from the root and still counts as independent (`src_household` moved to wiped in `tests/test_c0_sweep_characterization.py`).
  - Consequence (pinned in `tests/test_phase1_audit_pass3.py` h4): C2's fail-closed grounding labels a commitment with a guest's turn when its arguments are not grounded in the owner's request while the guest is in the window. An owner's reminder created that way now expires with the guest's message (7 days).
- **One-time legacy cleanup: `SCHEMA_VERSION = 5`**, a data-only migration with no schema change. A pre-fix sweep left such commitments under an anchor with no expiry, and only commitments give an anchor none. The migration marks expired, at their source's own time, every expiry-less anchor authored by a guest, untrusted or unregistered person, or with no recorded author; `self` (efference) anchors are excluded. The start-up sweep then processes them as expired untrusted roots, and the anchors are collected once orphaned.
  - The sweep's early exit used to skip an expired anchor whose only live descendants are goals, reminders or watch items. It now continues for such anchors of untrusted authors (`_untrusted_anchor_commitments_in_tx`).
  - Limit: anchors record no taint, so a leftover whose root was tainted but spoken by a protected person is not recognised.
  - Evidence: `tests/test_c3_untrusted_commitment_retention.py`. A mutation run catches each of the ten seeded faults, including dropping either link type, deciding goals before commitments, removing the gate or the migration, and widening either to `self` or to protected authors.
  - Not changed: once the full sweep runs, `untrusted_root_stage` already classifies an expired `self` anchor as untrusted (`tier_for("self")` is UNTRUSTED). The new gate does not start a sweep for one alone.

### C4 — Bound regex search [semantic fix; M1-P3; independent]

- Recommended decision: use `google-re2` for non-literal code search. Verify availability for every supported Python/platform target: the ledger verified only the `cp314` Linux x86_64 wheel, while `requires-python = ">=3.12"` also requires prebuilt wheels (or an approved build path) for CPython 3.12 and 3.13, or an approved narrowing of `requires-python`, pin or constrain via project dependency policy, and disclose incompatibilities in tool documentation. For unsupported regex constructs return a clear validation error; do not silently fall back to CPython backtracking.
- Keep literal search semantics; retain bounded input, file/byte counts, line length, pattern length, result caps and overall search budget. Account for pattern compilation and cumulative corpus work; a non-backtracking engine is not itself a total wall-time bound.
- If dependency approval is declined, use the ledger's explicit AST-tightening option as an alternative only after empirical worst-case tests; do not combine both approaches by default.

**Exit:** existing pathological patterns and repeated-chain variants terminate within the documented 2-second search budget on the supported test profile, cancellation does not leave runaway background work, normal literal/regex semantics and sandbox/path checks remain correct, invalid/unsupported expressions fail predictably. Record platform and measured latency; remove M1-P3 xfails.

**C4 close-out.** Every exit criterion is met, with D-E decided for RE2.

- **Dependency.** `google-re2>=1.1.20251105,<2` is a runtime dependency in `pyproject.toml`; it has no sub-dependencies. Prebuilt wheels were checked with `pip download --only-binary=:all:` for CPython 3.12, 3.13 and 3.14 on manylinux x86_64 and aarch64, Windows amd64 and macOS 14 arm64. All exist, so `requires-python` stays `>=3.12`. The newest macOS wheel is from 1.1.20251105, which sets the lower bound.
- **Engine.** Non-literal `search_code` compiles with RE2 (captures off, `max_mem` 8 MiB stated explicitly), and nothing falls back to CPython `re`. CPython only classifies a pattern RE2 rejects: if CPython cannot parse it either, the error is `invalid_regex_pattern`. Otherwise it is `unsupported_regex_pattern`: backreferences, lookaround, atomic groups, possessive quantifiers, conditionals, verbose mode, `\Z`, `\u` escapes, or a program too large for the memory budget. The AST validator (`_validate_safe_regex_ast` and its tables) is deleted rather than kept alongside, per D-E.
- **Semantics.** Literal search is unchanged. RE2's `\d`, `\w` and `\s` are ASCII-only, where CPython's are Unicode (`\pL` and `\pN` cover Unicode); the tool description now says so, which changed the worker-prompt goldens by that text only. Pattern length, line length, file and byte caps, result caps and the 2-second budget are unchanged.
- **Tests.** The old ReDoS regressions asserted rejection as `unsafe_regex_pattern`. They now assert that each pattern completes, or is rejected as unsupported, in under 50 ms on the adversarial line.
- **Measured** (x86_64, Linux, Intel i9-13900K, CPython 3.14.10, google-re2 1.1.20261208, one 4,096-character line, worst of several lines):
  - the ledger's fixed-repeat patterns compile and search in 0.1–0.3 ms, against 6.7–8+ s on CPython;
  - the costliest linear patterns found (`.{1000}x`, `(?:.{0,1000})x`, `[^x]{1000}y`) take 40–60 ms on the first line, and microseconds per line after that, once RE2's DFA cache is warm;
  - compilation is under 3 ms.

  The budget is checked before every line, so a search overruns it by at most one line. A cancelled search's thread, which cannot be interrupted, ends at the budget (`tests/test_c4_regex_search_bounds.py`).

### C5 — Extract pure policies and audience resolution [mechanical]

Move genuine pure label helpers and deterministic decisions into appropriate security modules. Split asynchronous scope retrieval (`_allowed_scopes_for_stream`) from pure evaluation; avoid placing database access in a supposedly pure helper library. Centralize read-entity checks without broadening them. Keep compatibility delegates for existing direct callers/tests as needed.

**Exit:** identical corrected outputs, labels, source IDs, checks, errors and ordering; unit tests establish policy contracts. No engine import from domain services.

**C5 close-out.** Every exit criterion is met; the change is mechanical and `engine.py` shrinks from 6,541 to 5,869 lines.

- **Moved, under public names, into `security/`:**
  - new `commitment_labels.py`: content-token extraction and its tables, durable-argument grounding, `goal_summary_is_eligible` and `resolve_commitment_label`;
  - new `efference_labels.py`: `compute_efference`, `compute_efference_label`, `merge_restrictions` and `EFFERENCE_HORIZON_TURNS`;
  - `context_assembler.py`: the untrusted retention floor, the label reconstructors for stored events and watches, `owner_scoped_observation_label` and `goal_visible_to_audience`;
  - `policy.py`: `is_sender_admitted_for_turn`, `audience_capped_read_tier`, `evaluate_stream_scopes` and `SecurityPolicyEngine.entity_read_filter`.
- **Verbatim.** An AST comparison against the pre-C5 engine shows every moved body unchanged, apart from two seams:
  - `resolve_commitment_label` takes the tool-risk verdict as `has_durable_commitment`, so the label library needs no policy engine;
  - `evaluate_stream_scopes` takes the members' tiers as `member_tiers`. The engine's `_allowed_scopes_for_stream` reads them first, and only when the evaluation uses them (a DM or member list with a non-empty roster). It is the only part that touches storage.
- **Read-entity checks.** The two `_can_read_entity` closures (foreground snapshot and worker re-entry) are now `policy.entity_read_filter(...)`. Both pass the audience-capped tier explicitly, as before; nothing is broadened.
- **Compatibility.** The pinned private members (`_allowed_scopes_for_stream`, `_resolve_commitment_label`, `_owner_scoped_observation_label`, `_compute_efference_label`) remain as delegates. Unpinned engine helpers with no test callers (`_compute_efference`, `_goal_summary_is_eligible`, `_effective_read_tier`, `_is_sender_admitted`, `_goal_visible_to_audience`) are removed, and their call sites use the module functions. `_goal_context_fragments_of` stays in the engine, because it depends on `executive.goals` fragment kinds and moving it would make `security/` import `executive/`.
- **Tests.** The suite and goldens are unchanged. `tests/test_c5_security_policy_contracts.py` pins the seams:
  - no `security/` module imports `cat_ai.runtime`, and the label libraries have no coroutines;
  - scope evaluation equals snapshot-then-evaluate, with storage reads only where needed;
  - the entity filter checks the tier it is given;
  - the read-tier cap, admission of untrusted speakers, fail-closed goal visibility, and delegate equality.

  A mutation run catches an engine that always reads tiers, one that drops them, a filter that ignores its tier, and a delegate that drops the durability verdict. Dropping the evaluator's empty-roster guard survives, because `allowed_visibility_scopes` checks the roster again; that guard is redundant by design.

### C6 — Extract wiring and turn control [mechanical]

- Move the constructor's composition logic into `wiring.py` with explicit dependency injection. Preserve configuration defaults, injectable fakes, existing component identity, initialization and startup recovery order, and one-time callback registration.
- Move stream locks, turn/goal abort registries, task tracking and `wait_idle` into `turn_control.py`. Keep a single authoritative lock/registry instance. Preserve unregister-in-finally behavior, cancellation propagation and shutdown semantics.

**Exit:** identical public construction/property contracts, no lost tasks or orphan registrations at cancellation/shutdown, no duplicate startup, no changed lifecycle/lock ordering or scheduler admission. Test exception cleanup and concurrent streams/goals.

**C6 close-out.** Every exit criterion is met; the change is mechanical and `engine.py` shrinks from 5,869 to 5,549 lines.

- **`runtime/wiring.py`.** `build_engine_components(...)` returns a frozen `EngineComponents`. It builds the services in the original order, with the same defaults, injected fakes, toolset-alias checks and mock-transport handling. It starts nothing, subscribes nothing and holds no engine reference. The engine passes its eviction and goal-resync hooks, plus `current_client` / `current_queue` callables, as plain arguments. The mock-aware slot checker still reads `engine.client` at each use, because tests swap it after construction. The engine copies each component onto the same public attribute as before (the facade contract is unchanged), keeps the toolset aliases and subscribes to the bus once, in `__init__`.
- **`runtime/turn_control.py`.** `TurnControl` now owns the stream locks, the arbiter lock, the turn and goal abort registries, task tracking, the `closing` flag, `wait_idle` and shutdown cancellation. Each engine holds exactly one, as `_turns`. Call sites use it directly; the engine's thin private helpers are removed, since no test reached into them. `wait_idle` stays public on the engine as a delegate. `close()` keeps its order: set closing, abort stream turns then goal turns, stop consolidation, close workers, cancel and await turn tasks.
- **Verbatim.** An AST comparison against the pre-C6 engine shows every moved method unchanged apart from the renames. The constructor body differs from `build_engine_components` only in declarations and in the alias and latch assignments that stay on the engine.
- **Tests.** `tests/test_c6_wiring_turn_control.py` covers:
  - turn and goal abort bindings cleaning each other up;
  - scoped and global aborts, stream-lock identity, and `wait_idle` waiting for tasks spawned while it waits;
  - registries empty after a turn raises, with two streams in flight at once;
  - `close()` cancelling an in-flight turn and leaving no registration;
  - one `TurnControl` per engine;
  - wiring starting nothing, reusing injected dependencies and rejecting conflicting toolset aliases;
  - `start()` starting background consolidation once;
  - neither module importing the engine.

  A mutation run catches each of six seeded faults: stale goal bindings, no task cancellation at close, no unregister in `finally`, wiring starting the consolidator, a single-pass `wait_idle`, and `abort_all_turns` skipping goal-only turns.

### C7 — Introduce explicit phases inside the engine [mechanical]

- Introduce §5.1 types and split the 1,587-line foreground function into perception, first executive pass, optional second pass, restricted commitment resolution and dispatch/receipt processing.
- Preserve the exact timing of context snapshots and authorization refreshes, prompt suffix inputs, trace writes, goal association, abort registration, fences, error paths and resource budgets. Do not combine differing branches yet.
- Extract comparable boundaries in worker re-entry without changing its authoritative job/goal validation.

**Exit:** phase tests plus baseline comparison demonstrate identical unaffected behavior, including early returns; new tests cover all intermediate failure/cancel paths.

**C7 close-out.** Every exit criterion is met, and the change is mechanical. `engine.py` grows from 5,549 to 5,823 lines: the phase signatures, docstrings and carrier construction add lines, and no logic moved out of the engine. That move belongs to C9–C11.

- **Types (`runtime/turn_types.py`).**
  - `TurnContext` is the frozen snapshot §5.1 describes: the percept, the resolved identity, the situation (which carries the audience revision), the authorized scopes, the IDs, the admitted window and the cancellation handle.
  - `PerceptionResult` and `ExecutiveContext` are frozen phase results. `ExecutiveContext` holds what the first pass fixes and no later phase replaces: the output target and scopes, rendered goal blocks, admitted window, budget and snapshot.
  - `TurnState` is the slotted, turn-local carrier for what later phases genuinely replace. A memory escalation rebuilds the deliberation context (recall packet, both bundles, taint, exposure and dependency IDs). The restricted pass and the second pass replace the output and its commitment, and goal association sets the goal. It holds no services and no authority.
  - The illustrative `DeliberationResult` / `CommitmentResult` / `DispatchResult` are not separate frozen types yet. The second pass replaces exactly those values in two branch copies that C7 must not merge, so they stay in `TurnState` until C8 merges the copies.
  - Worker re-entry gets `WorkerTurnContext` (what the one-shot claim established), then the frozen results `WorkerReentryAdmission`, `WorkerReentryContext` and `WorkerDeliberation`. It needs no mutable carrier, because `goal` is re-read only in the deliberation phase.
  - The module imports only the standard library at runtime.
- **Foreground phases.** `_handle_perception_and_executive` keeps its signature and its single caller. It builds the `TurnContext` and runs five phases in order:
  - `_fg_perception` (466 lines), from Stage 1/2 to the public re-parse;
  - `_fg_first_pass` (238), from recall and bundles to the first deliberation and its trace;
  - `_fg_resolve_commitment` (138), covering observe-only, the restricted pass and goal association;
  - `_fg_second_pass` (465), covering the thinking or memory escalation and the clarify cap;
  - `_fg_dispatch` (412), covering tools and receipt, the worker hand-off, or the reply.

  Each phase ends the turn by returning its result, which can be `None`; otherwise it returns its result type or `CONTINUE_TURN`. The three closures became methods (`_fg_bind_goal_abort`, `_fg_eligible_goal_summary`, `_fg_observe_after_restricted_pass`). They still read the goal, summary and commitment bundle at call time, through `TurnState`.
- **Worker re-entry phases.** These are `_wk_validate_reentry`, `_wk_build_reentry_context`, `_wk_deliberate` and `_wk_dispatch`. A phase that ends the re-entry returns `None`. `_handle_worker_completed` keeps the following, unchanged and in place:
  - the event checks and the one-shot claim, under the stream lock;
  - the abort registration and the live-goal closure, which is passed to the last two phases under its own name;
  - both `finally` blocks: abort unregistration, job removal, stranded-goal release and confidence clean-up.

  The authoritative job and goal validation moved verbatim into `_wk_validate_reentry`.
- **Timing.** Each phase boundary falls between top-level statements of the original body. No branch was split, combined or reordered. The dispatchers add no await point: only synchronous result checks run between phases, and no I/O. Every snapshot, authorization refresh, abort, fence and audience check, trace write, goal association and abort registration runs at the same point as before.
- **Verbatim.** An AST check re-inlines the phases and compares the result with the pre-C7 engine. It maps carrier attributes back to locals and closure methods back to closures, removes the added result returns, and splices the worker phases back into the handler.
  - All 111 top-level statements of the foreground function match. The closures match in body, arguments and docstring. The re-inlined worker handler is identical.
  - Every other engine method is unchanged, and nothing writes to a frozen carrier.
  - One deliberately wrong carrier reference makes either check fail.
- **Tests.** `tests/test_c7_turn_phases.py` (30 tests) covers:
  - the §5.1 types: frozen results, slotted state, no runtime imports of the engine or services;
  - foreground sequencing: every phase ending the turn with `None` or a result stops the later phases, and one context and one state reach every phase;
  - the worker handler: a validation, context or deliberation phase ending the re-entry skips the rest and still releases job, goal and turn registrations;
  - a stop signal landing in each foreground phase: perception, first pass, restricted commitment pass, deep pass, recall re-entry, receipt re-entry;
  - an exception raised inside each foreground phase and each worker phase.

  The 15 behavioural pins pass unchanged on the pre-C7 engine. They characterize baseline behavior and are not endorsed. Two of them leave an active goal with no reply: a stop during the receipt re-entry, and an exception in dispatch after goal binding. A mutation run catches all 9 seeded sequencing faults: each of the five ending checks ignored or weakened, a fresh state for dispatch, and the three worker ending checks ignored. It also catches `TurnState` without slots, but only once `__pycache__` was cleared between mutants. A same-size mutant written within the same second as the restored file reuses stale bytecode.

### C8 — Consolidate repeated executive and stance policies [mechanical or separately approved fix]

Start from the C0 branch-difference inventory, updated for C1–C3. Before merging, show that the semantic fixes landed in every copy, and give each remaining difference a final classification: intentional, an accidental defect already corrected, or an architect decision required. Before sharing any helper with worker re-entry, close the two worker-only gaps the C0 inventory defers (§6): research-worker untrusted wrapping and the per-call liveness check inside the re-entry tool batch.

| Decision | Proposed resolution |
|---|---|
| Thinking vs. recall escalation | Share orchestration; recall rebuilds the bundle and recalculates visibility, label, budgets and exposure/dependency IDs. Thinking increases reasoning allocation with its existing allowed inputs. Preserve the specified one-step escalation and slot limits. |
| Repeated post-deliberation / observe-only blocks | Share policy only after preserving distinct input semantics. No implicit creation, attachment or mutation of a goal from passive observation. |
| Default summary after isolation | Derive from the isolated eligible request/context or an approved generic summary; never reuse restricted text from the discarded pass. |
| `active_goal_id=None` vs. an existing goal | Explicitly distinguish no-goal, authorized existing-goal, and goal-created-this-turn cases. Preserve intentional lifecycle transitions; a worker cannot invent a new association. |
| Worker vs. foreground handling | Share narrow commitment/dispatch/receipt helpers, not identity, admission or job lifecycle. Worker result is an untrusted or separately labelled observation, not a fresh instruction. |

Do not change intentional branch differences just to reduce duplication. Any additional behavioral change discovered during this step receives a separate issue, test and semantic commit before the mechanical merge.

**Exit:** exhaustive stance/second-pass matrix, prompt and effects comparison, no unauthorized new side effects/grants, both foreground and worker cases pass, architect approval for unresolved semantic choices.

**C8 progress (part 1).** See [the inventory §8](phase2_refactor_c0_branch_inventory.md#8-c8-starting-point-updated-for-c1c7) for the updated difference table and the decisions still open. Done so far:

- **Worker prerequisites closed.** `tests/test_c8_worker_reentry_gaps.py` (5 tests) covers research-worker untrusted wrapping and the per-call liveness check inside the re-entry tool batch. A mutation run catches never wrapping, no sanitizing, and both liveness checks removed. The research-name rule alone and each liveness check alone are redundant (inventory §8.4).
- **Block A merged.** `_fg_resolve_stance` replaces the three post-deliberation copies; `engine.py` goes from 5,823 to 5,629 lines. Every remaining difference was classified U and reduces to identity, because `active_goal` is statically `None` on entry. An argument-substituted AST diff against each pre-merge copy shows only those differences. The two intentional differences (restricted-pass budget and fence set) are parameters.
- **Tests.** `tests/test_c8_stance_resolution.py` (10 tests) checks three things: a second pass that ends the turn never reaches dispatch, the restricted pass reuses the active pass's budget, and a purge during the restricted pass ends the turn before any commitment on both the first and the deeper pass. These pass on the pre-merge engine. A mutation run catches 4 of 5 seeded faults. The survivor, ignoring the fence set after the restricted pass, is an equivalent mutant: a purge of those sources also aborts the in-flight stream, and no await separates the call's return from the check.
- **Open at the time.** Merging B1/B2 and sharing narrow helpers with worker re-entry waited for decisions 1–6 in inventory §8.5. Both are done in parts 3 and 4.

**C8 progress (part 2, semantic).** Decisions 1–6 were taken as recommended (inventory §8.6), each with tests in `tests/test_c8_decisions.py` and the updated C0 and C7 pins:

- an explicit audience check before the thinking pass;
- taint fields in its trace;
- worker `observe_only` delivers a coding worker's verbatim block;
- the goal-status asymmetry is intentional;
- `R-RCP1` fixed (a stopped receipt reply still settles the goal), and `R-EXC1` recorded;
- unreachable goal-bearing branches removed.

**C8 progress (part 3, mechanical).** `_fg_second_pass_deliberation` now holds the shared tail of the thinking and recall escalations: deliberation, the abort and fence check, the trace, then `_fg_resolve_stance`. Each escalation keeps its own prefix:

- the thinking pass keeps its audience check and `complex` budget;
- the recall pass keeps its recall, rebuild, re-check and taint.

What differs between them is passed in as parameters: budget, snippet cap (8 / 14), the "deeper pass" note, and trace stage. An argument-substituted AST diff against each pre-merge copy differs only in where the fence list is built and in returning the result directly. Nothing mutates the fence list. Two pins were added to `tests/test_c8_stance_resolution.py` (one per escalation, plus a thinking-then-recall case): they check that each pass keeps its cap, note and stage. A mutation run catches all 6 seeded faults, including the snippet cap, which no test covered before.

**C8 progress (part 4, mechanical).** Narrow helpers are now shared by the foreground turn and worker re-entry:

- `executive/tool_outcomes.classify_tool_batch` (pure). Each call site keeps its own goal policy (decision 4).
- `security/policy.add_label_taint` (five sites).
- `_receipt_reply_text` (two receipt sites).
- `_grounded_reply_text` (four tool-free sites).

Identity, admission and job lifecycle stay separate. `tests/test_c8_shared_helpers.py` (14 tests) checks both goal policies against the pre-C8 rules over all 969 batches of up to three calls. It also pins, at the call sites, the all-failed policies and the receipt label-taint folds (by injecting a tainted label). All 14 pass on the pre-helper engine.

A mutation run catches every non-equivalent fault. The equivalent ones are the label-taint folds after the first and recall passes, and the worker `worker_output_tainted` fold. In each, the label's taint already reaches `compute_turn_taint` through `has_untrusted_memory`, so the fold is a backstop. Across the whole suite no label-taint site ever changed a turn's taint.

**C8 close-out.** The exit criteria are met:

- **Matrix:** the stance and second-pass matrix is covered by the C0 stance, audience and worker matrices, `test_c8_stance_resolution.py` and `test_c8_decisions.py`.
- **Prompts:** golden prompts are unchanged, except the decision-3 rename and the new `observe_only_without_verbatim` key.
- **Behaviour changes:** the only ones are the approved decisions 1, 2, 3, 5a and 6. There are no new grants.
- **Coverage:** the foreground and worker cases both pass.

`engine.py` goes from 5,629 lines (after part 1) to 5,627: the parts 2–4 additions roughly offset the removed copies, and the outcome classification moved to `executive/`.

### C9–C11 — Move phases into runtime modules [mechanical series]

- **C9:** extract control, perception and private watch lanes. Maintain verified control priority, audience separation and private-only inference boundaries.
- **C10:** extract executive turn and narrow stance handlers; use explicit services for authorization, commitment resolution, claims and output. Keep fixed prefixes and calls to the existing inference queue.
- **C11:** extract worker re-entry, goal operation bridge and forget orchestration. Preserve job identity/version and source checks, taint/expiry and verbatim coding output; defer goal status authority to `GoalManager`. Preserve exact grant semantics, write-ahead ledger and ephemeral forget behavior.

**Exit (each):** green suite and comparison harness, no service locator/circular import or private access to another module's internals that bypasses its contract. All cancellation, recall, private-watch, worker and forget cross-lane tests pass. `engine.py` should become predominantly a front door; ~600 lines is an aspiration, not a gate.

**C9 close-out.** The control, perception and private watch lanes are extracted. `engine.py` goes from 5,627 to 4,152 lines. The change is mechanical.

- **`runtime/control_lane.py` (`ControlLane`).**
  - `evaluate_stage0` holds the pre-gate evaluation and each control kind's verified authorization, which `submit_percept` and `handle_percept` each carried as identical copies.
  - `is_fast_control` is `submit_percept`'s fast-path classification.
  - `handle_stage0` runs the shortcuts: speech stop, goal cancel, in-flight cancel, and confirmation approval or disambiguation. It returns `CONTINUE_TURN` when none applies.
  - The lane also holds the three shortcut handlers and the control-signal bus callback.
- **`runtime/perception_turn.py` (`PerceptionTurn`).**
  - `admit`: verified admission, capture policy, label and the audience-filtered window.
  - `capture`: the working-memory turn, the STM row and the Stage 0 trace.
  - `run`: what was `_fg_perception`. The forget-candidate and prompt-token helpers move here too.
- **`runtime/private_watch_lane.py` (`PrivateWatchLane`).** It holds the ambient and out-of-band DM nudges. `ensure_private_dm_situation` now goes through the public `WorldStateManager.ensure_stream`. That is equivalent: `ensure_stream` creates a missing stream and returns an existing one unchanged, so it no longer reads `world_state._situations`.
- **`handle_percept`** is now a front door: admit, then evaluate Stage 0, capture, run the shortcuts, then the foreground turn. New carriers in `turn_types.py`: `AdmittedPercept` and `CapturedTurn`. `ContinueTurn` (the sentinel's type) is now public, because two modules annotate with it.
- **The cancel-phrase match** moves into `perception/pre_gate.cancel_phrase_kind`, next to the private helpers it uses.
- **Dependencies.**
  - Each lane receives its components explicitly. It also receives the engine operations it needs as bound methods at construction: allowed scopes, deliberation, goal context, goal status, reply text and the forget flow.
  - Several of those operations move in C10 and C11. Until then, tests patch the lane or the component, not the engine attribute.
  - The engine keeps three delegates:
    - `_fg_perception`, because the C7 phase test stubs it;
    - `_handle_ambient_private_watches`, pinned in the facade contract;
    - `_ensure_private_dm_situation`, still used by the first pass and internal events.
- **Verification.**
  - AST comparison against the pre-C9 engine:
    - all 11 moved functions match after the declared renames (0 differing lines);
    - the four re-inlined `handle_percept` slices and the `submit_percept` block match exactly;
    - the two Stage 0 copies were identical;
    - the other 59 engine methods are unchanged.
  - Golden prompts are unchanged.
  - `tests/test_c9_lanes.py` (14 tests) pins what the new orchestration must keep:
    - capture runs before a shortcut, and a shortcut's reply follows the captured turn;
    - the STM-persisted flag reaches the forget route;
    - taint sees the raw window, context the audience-filtered one;
    - the turn's abort is registered with its speaker.

    It also pins the structure: no lane imports the engine, imports a private name, or touches another object's private attribute, and the lanes share the engine's component instances.
  - A mutation run catches all 9 seeded faults in the orchestration. Five of them were caught by no test before C9.
- **Remaining private access in the engine** (not new): `configure_stream` and `update_stream_config` still read `world_state._situations`.

**C10 close-out.** The executive turn and the stance handlers are extracted, with the Slot 1 deliberation and goal-context rendering as shared services. `engine.py` goes from 4,152 to 2,528 lines. The change is mechanical.

- **`runtime/executive_turn.py` (`ExecutiveTurn`).**
  - Phases: `first_pass`, `resolve_commitment` and `second_pass`.
  - Shared tails: `resolve_stance` and `second_pass_deliberation` (C8).
  - Commitment isolation and its label (`resolve_commitment_label`, `_isolate_durable_commitment_if_needed`), the eligible goal summary, the restricted-pass observe path, goal-abort binding and watch-proposal registration.
- **`runtime/stance_handlers.py` (`StanceHandlers`).**
  - `dispatch` keeps `_fg_dispatch`'s guard and routes each stance to one handler:
    - `execute_tools_and_reply`: the direct tool batch and its receipt re-entry;
    - `hand_off_to_workers`: the Slot 2 hand-off;
    - `reply_without_tools`.
  - Each handler body is the original branch unchanged. Its opening `assert` only restates the router's precondition, for type narrowing.
  - The module also holds `settle_goal_after_tools` and the reply's efference label. The reply-text helpers are module functions (`extract_streamable_reply`, `grounded_reply_text`, `receipt_reply_text`) because they need no state. Worker re-entry and the private watch lane call them too.
- **`runtime/deliberation.py` (`ExecutiveDeliberation`).**
  - What was `_deliberate_with_optional_stream`: the one Slot 1 Executive call for the foreground passes, the receipt pass, the watch lane and worker re-entry.
  - Its body is unchanged, so the fixed prompt prefixes and the existing inference-queue calls are unchanged. The golden prompts confirm it.
- **`runtime/goal_context.py` (`GoalContextRenderer`).** `render_goal_context`, `goal_context_with_label` and `goal_context_fragments_of` (R-IF1).
- **`estimate_prompt_tokens`** moves from `perception_turn` to `inference_queue`. It is the estimate for queue reservations, and both perception and deliberation use it.
- **Explicit services.** Each class receives what it uses at construction:
  - authorization: `SecurityPolicyEngine` and the engine's scope resolution;
  - commitment resolution: `security/commitment_labels`, through `ExecutiveTurn`;
  - claims: the grounded reply helpers;
  - output: `OutputCoordinator`;
  - plus the shared `TurnControl`, the hand-off confidence map, and the two services above.

  The goal-operation bridge, cancel handles, goal transitions and stranded-goal release move in C11. Until then they are passed in as bound engine methods.
- **Engine.**
  - `_handle_perception_and_executive` now only sequences `PerceptionTurn.run`, the three `ExecutiveTurn` phases and `StanceHandlers.dispatch`.
  - The pinned `_resolve_commitment_label` delegates to `ExecutiveTurn`, and `_compute_efference_label` is unchanged.
  - The `_fg_perception` delegate is gone; the C7 test now stubs the lane objects.
  - Three methods with no caller are removed: `_format_recalled_hits`, `_visibility_scope_for` and `_fallback_receipt_summary`.
- **Tests retargeted** to the new owners, with expectations unchanged:
  - the C7 phase stubs and failure injection, where a phase now in a module function is patched on the module;
  - the C8 dispatch, isolation, deliberation, second-pass and settle spies;
  - the goal-context taint wrapper, which now matches the caller frame `execute_tools_and_reply`.
- **Verification.**
  - AST comparison against the pre-C10 engine:
    - all 18 moved methods, the three reply helpers, `goal_context_fragments_of` and `estimate_prompt_tokens` match after the declared renames (0 differing lines);
    - `_fg_dispatch`'s guard and three branches match the router and handlers exactly;
    - the orchestrator differs only in its phase targets;
    - of the other engine methods, only `_wk_build_reentry_context`, `_wk_deliberate` and `_wk_dispatch` change, and only in their call targets.
  - Golden prompts are unchanged.
  - `tests/test_c10_executive_turn.py` (15 tests) pins:
    - dispatch routing for each stance, and no handler once the turn is aborted or has no goal;
    - one instance each of the turn-control registry, hand-off confidence map, deliberation service and goal-context renderer for every holder;
    - the engine callbacks are the engine's bound methods;
    - the watch lane grounds its nudge (an ungrounded claim sends the fallback);
    - the token estimate;
    - the module boundaries.
  - A mutation run seeded 9 wiring faults, and all 9 are caught. Four are caught only by the new pins:
    - the deliberation or the stance handlers given their own `TurnControl`;
    - the watch lane's reply not grounded (an existing gap since C9);
    - a changed token estimate.

    The deliberation fault is equivalent in current behaviour, because every deliberation caller also passes a turn abort it has already registered. The identity pin keeps that defence in depth.

**C11 close-out.** Worker re-entry, the goal-operation bridge and the forget flow are extracted. `engine.py` goes from 2,528 to 1,122 lines. The change is mechanical, apart from one small store accessor (below).

- **`runtime/goal_ops.py` (`GoalOps`).** `apply_goal_ops`, `apply_cancel_handles`, `update_goal_status` and `release_stranded_worker_goal`. Every transition is still `GoalManager`'s CAS. The bridge keeps the bookkeeping around it unchanged: it aborts the goal's turns, cancels its worker jobs and prunes the hand-off confidence.
- **`runtime/worker_reentry.py` (`WorkerReentry`).**
  - `handle_completed` and the four C7 phases, renamed without the `_wk_` prefix: `validate_reentry`, `build_reentry_context`, `deliberate`, `dispatch`.
  - It also holds the untrusted output floor.
  - Job identity and version, the one-shot claim, source and fence checks, taint and expiry, the verbatim coding block, and the R-WK1 release on every exit are unchanged.
- **`runtime/forget_flow.py` (`ForgetFlow`).**
  - `handle_forget_request` (always ephemeral) and the body of `forget_last_in_stream`. The public method stays on the engine as a one-line delegate, so the facade contract is unchanged.
  - Grant semantics, the write-ahead ledger and closure stay in `PrivacyManager`, untouched.
- **Engine.**
  - It keeps composition, start/stop, the public facade, the pinned compatibility delegates, event routing (`_on_internal_event` now calls `WorkerReentry.handle_completed`) and RAM eviction (passed to the forget flow as `evict_ram_ids`).
  - Every lane and handler that called a goal transition now holds a `GoalOps` bound method.
- **Store accessor (API addition).**
  - The moved worker code read `store._conn is not None`, private access the exit criteria rule out. The engine had five more copies.
  - `SqliteCognitiveStore.is_open` (a read-only property, `self._conn is not None`) replaces all six. Behaviour is identical.
- **Tests retargeted**, with expectations unchanged:
  - the worker rig's completion hook;
  - the C7 worker phase wrappers and the scope-failure injection;
  - the C8 validation and taint wrappers;
  - the C9 forget spy;
  - the C2 horizon test's status call;
  - the C10 bound-method pin, which now names `GoalOps`.
- **Verification.**
  - AST comparison against the pre-C11 engine:
    - all 12 moved methods match after the declared renames and the `is_open` substitution (0 differing lines);
    - `_on_internal_event` differs only in its worker route;
    - `close`, `update_stream_config` and `resume_stream_playback` differ only by `is_open`;
    - every other engine method is unchanged.
  - Golden prompts are unchanged.
  - `tests/test_c11_worker_goal_forget.py` (12 tests) pins:
    - a terminal transition prunes the shared hand-off confidence;
    - a cancel handle aborts the goal's registered turn;
    - the hand-off map, turn registry, event index and services are shared;
    - the worker floor uses the configured untrusted retention;
    - the callbacks are bound methods of their owners;
    - `is_open` tracks the connection;
    - the module boundaries hold, and the engine no longer reads `_conn`.
  - A mutation run seeded 10 wiring faults, and all 10 are caught. Five are caught only by the new pins:
    - goal ops given a private hand-off map;
    - goal ops given their own `TurnControl`;
    - the forget flow given its own event index;
    - `is_open` always true;
    - the worker's untrusted retention changed. This is a real behaviour change: with the configured 1 day, untrusted worker output would expire after 2 days.
- **Left in the engine** (not in C11's scope):
  - the reminder delivery inside `_on_internal_event` (about 150 lines of audience and delivery checks);
  - the two `world_state._situations` reads in `configure_stream` / `update_stream_config`, which need a public membership accessor on `WorldStateManager`.

### C12 — Extract retention sweep planning and application [mechanical after C3]

The goal/commitment filtering phase may already have been extracted as C12a (see C3). C12 extracts the remaining phases and must not reorder or change C12a's behavior.

Retain `PrivacyManager.sweep_expired_retention` as public entry. Map existing read/write ordering and side effects before moving code. The new plan is a transaction-bound, typed description of IDs and dispositions (not copies of sensitive summaries). Where the existing algorithm depends on earlier modifications, represent those dependencies explicitly and prove equivalence or retain staged transactional application; do not move all reads ahead of writes blindly.

Proposed phases:

1. Capture the sweep clock and identify expired roots, retention classes and eligible descendants.
2. Compute full transaction-aware dependency closure; distinguish content dependence from mere exposure and control ownership.
3. Resolve dispositions: preserve, redact, tombstone/purge, minimal safety-stub transition, anchor create/update/removal, edge cleanup and affected RAM/lifecycle IDs. Handle overlapping roots and surviving clean/approved LTM without indiscriminate cancellation.
4. Validate the `SweepPlan` (or ordered subplans) against the transactional snapshot. Apply all durable mutations, install/coordinate purge fences before a writer can repopulate affected IDs, and commit under the existing secure-deletion settings.
5. After successful commit, synchronize RAM and notifications, then execute/verify WAL checkpoint per policy. If checkpoint is busy, retry/report incomplete rather than asserting forensic deletion. Never hold the transaction over model/network calls.

**Transaction contract:** planning and application use the same connection and `BEGIN IMMEDIATE` write transaction or equivalent existing transaction ownership. No nested independent transactions, stale plan execution or interleaving writers. Rollback clears only newly installed provisional fences when safe under the same synchronization; preserve prior fences and any concurrent purge authority. No committed counters or RAM eviction from uncommitted plans. Handle cancellation/exception paths and failure after DB commit with explicit cleanup/recovery. Coordinate writer fence checks atomically with writes; an early RAM check alone is not sufficient.

**Exit:** original corrected retention outcomes preserved for identical clocks/data, including SQL batching, NO_STORE, explicit forgetting and safety stubs. New tests cover empty/no-op, overlapping roots, partial redaction, surviving authorized LTM anchors, orphan cleanup, in-flight writers, duplicate sweeps, rollback fault injection before/after fence registration, post-commit cleanup failure and WAL busy behavior. Test actual storage contents and restart, not only row counts.

**C12 close-out.** The retention sweep is split into planning and application. `memory/privacy.py` goes from 3,342 lines (3,261 before the semantic fixes) to 1,288, and the new `memory/retention_sweep.py` has 2,397. Two semantic fixes landed first, as their own commit: R-FN1 (purge-fence ownership) and R-PC1 (post-commit failure). See the findings table.

- **Read/write map (before moving code).** The 1,507-line sweep wrote in two places while it was still planning:
  - **W1:** an `UPDATE` tightening `content_expires_at` on surviving approved LTM rows, inside the LTM evaluation.
  - **W2:** direct surviving edges, content-free source anchors and their edges, cleared reminder and watch `source_event_id`, and rewritten watch `label_json`. These came after the anchor collection and before trace collection.

  Neither is read back by planning. The later planning reads look at LTM rows only by ID and `tombstoned_at`. They read trace lineage only through `child_kind = 'cognitive_trace'` edges, which W2 never writes, and they never read source anchors, `source_event_id` or watch labels. So the plan records W1 as `ltm_expiry_tightenings` and carries W2's inputs, and the applier makes both writes first, in their original relative order, before the wipes. Everything else was already staged correctly and keeps its order. In particular, the applier still reads `conf_goal_ids` before deleting the confirmations, and still collects orphan anchors last.
- **`memory/retention_sweep.py`.**
  - `RetentionSweepPlanner.collect_roots` (phase 1) returns `SweepRoots`. `SweepRoots.is_empty` is the old no-op condition.
  - `RetentionSweepPlanner.plan` (phases 2–3) returns a frozen `SweepPlan` of ID sets and dispositions. It reads only; a test checks that the connection's `total_changes` does not move. The only metadata it carries is the author, scope, timestamps and expiry that anchors are written from.
  - `RetentionSweepApplier.apply` (phase 4) makes every write. It first checks the plan's `SweepTransaction`: the plan must be applied on the same connection, inside the transaction it was planned in, and only once.
  - `_CommitmentRetentionPhase` (C12a), the four in-transaction helpers the sweep alone used, `chunked` and the retention constants moved verbatim.
- **`PrivacyManager.sweep_expired_retention`** stays the public entry and is now the orchestrator. It opens the one `BEGIN IMMEDIATE` transaction and plans. It fences the plan's wiped IDs, except surviving anchors, before apply runs; this is earlier than before, when the fence went in after W2. It then applies, fences the GC'd anchors, and runs the post-commit steps.
  - The planner and applier are built on each call from the store's and the manager's current methods, as C12a's phase already was. So tests that patch the store's methods still reach the sweep.
- **Verification.**
  - **AST comparison** against the pre-split sweep (declared renames only):
    - the moved classes and helpers, the roots phase (14 statements), the plan (63, with W1 replaced by its record), W2 (5) and the apply body (29) all match;
    - the no-op branch and the GC fence claim match.
  - **Differential harness** (pre-split sweep vs split, on copies of the same database, same clock and fence state; compares the full database dump, report, fence, claims, evicted IDs, eviction suppression and resynced goals):
    - all 366 sweeps the suite makes: 0 differences;
    - 1,000 random derivation graphs: 0 differences.
    - Seeding nine silent mutants into the old sweep first (W1, W2 parts, staged order, redaction, fence, eviction suppression) showed the random graphs catch all nine. The graphs first had to be extended so the tighten path is reached.
  - **`tests/test_c12_retention_sweep.py`** (10 tests) covers the exit list. Every test reads storage contents, and several reopen the store:
    - stored outcome and restart (overlapping roots, partial redaction, a surviving authorized LTM anchor with tightened expiry, orphan cleanup, fences, RAM eviction, and an in-flight writer refused after the commit);
    - a duplicate sweep after restart, and two concurrent sweeps;
    - an empty/no-op sweep;
    - planning only reads and carries no content;
    - a plan applies once and only inside its transaction;
    - rollback from a fault before, and after, the fence is installed, keeping a prior fence;
    - WAL busy, with a real reader holding a snapshot;
    - lineage kept through an expiring efference copy (a direct surviving edge);
    - orphan-anchor cleanup when nothing expired.
  - Together with `tests/test_c12_fence_ownership.py` and `tests/test_c12_sweep_post_commit.py`, the C12 files hold 20 tests.
  - **Mutation run:** 14 wiring faults were seeded in the planner, the applier and the orchestrator, and 13 are caught by the suite:
    - fence installed after apply;
    - no transaction check;
    - tightenings not applied;
    - planner given no LTM caps;
    - report drops confirmations;
    - apply drops changed goals;
    - apply drops GC'd anchors;
    - `is_empty` ignores expired confirmations;
    - surviving anchors fenced;
    - direct surviving edges skipped;
    - no-op GC counts dropped;
    - roots drop expired anchors;
    - the plan's `all_wiped` narrowed.

    Two of these (direct edges, no-op GC counts) first survived, because no suite test reached those paths; the last two tests above pin them. The fourteenth (the plan drops `wiped_context_ids`) is equivalent. Every trace that references a wiped context is already in `wipe_trace_ids`, so deleting by trace ID removes those context rows anyway. The differential fuzzer agrees: 0 differences over 600 seeds with that mutant applied.

### C13 — Documentation and architecture reconciliation [documentation/verification]

- Update `ARCHITECTURE.md` §§6.1, 7.3, 9 and §12 as needed to clarify exact context admission, per-adapter release, and committed sweep contract; update schema only if C3 chose a migration. No revised retention durations, authority thresholds or cognitive model.
- Update `SUBSYSTEM_ARCHITECTURE.md` diagrams, responsibilities, module/line references and dependency topology; document composition, phase boundaries, output and privacy transaction ownership.
- Update `OUTSTANDING_ISSUES.md` with implementation commit IDs, evidence, test names and dispositions; keep audit status distinct from implementation status. Include the newly reproduced scenarios and any approved deviations.
- Update `REMAINING_WORK.md` and README status; synchronize baseline revision and actual test count. Keep Phase 2 in close-out until all gates below pass.

**Exit:** signed architectural diff with no unapproved normative drift or §14 scope creep; all pointers and documented responsibilities match code. Full tests, linter and reproducible regression evidence clean.

**C13 close-out.** The architect signed off on the documentation diff (December 19, 2026). No code changed: `773` tests pass with `-W error`, and `ruff check src tests tools` is clean.
- `ARCHITECTURE.md`. No retention duration, threshold or schema changed.
  - §6.1 adds D-G to item 5, plus two new items: exact context admission (§5.2) and per-adapter release (§5.3).
  - §7.3 adds fence ownership (R-FN1), untrusted-derived commitments, and the committed sweep contract (plan/apply, rollback, post-commit R-PC1).
  - §9 adds the receipt re-check (L1-P3), RE2 (D-E) and dropped worker jobs (D-I).
  - §12 lists the new modules.
- `SUBSYSTEM_ARCHITECTURE.md`:
  - §1.2 now describes the composition, phase boundaries and transaction ownership as built.
  - The topology diagram shows the runtime lanes, the shared services and the security label modules.
  - The R-WK1 release is in §8.1 and §10.1; exact admission and D-G are in §4.1; per-sink `DeliveryAuthorization` and the receipt window are in §11.
  - Line, module and test counts are corrected.
- `OUTSTANDING_ISSUES.md`:
  - A status table keeps audit status (Pass 3 `HOLD` until Pass 4) separate from implementation status, with commit IDs and evidence.
  - The receipt-labelling residual is filed as `R-TOP1` (open, Low).
  - New sections cover the reproduced scenarios and the approved deviations.
- `REMAINING_WORK.md` and `docs/README.md`: status, baseline and test count are updated, and Phase 2 stays in close-out.
- All 14 Mermaid diagrams in `docs/` render with `@mermaid-js/mermaid-cli` 12.2.0. Five sequence-diagram lines from before C13 used `;`, which Mermaid reads as a statement separator. They are now `,`.

### C14 — Live gate, Pass 4 and milestone [verification; not a refactor commit]

Complete §8. Do not tag or push Phase 2 until the required evidence and user's explicit go-ahead, as stated in the existing close-out tracker.

**C14 progress.**
- **§8 item 1:** met. `857` tests pass with `-W error` (773 at the live gate, plus 8 P4-1, 6 P4-2, 6 P4-3, 5 P4-4, 5 P4B-1, 6 P4C, 5 P4D-1, 4 sweep, 4 P4E-1, 6 P4E-2, 4 P4F-1, 5 P4F-2, 2 P4F-3, 3 P4G-1, 2 P4G-2, 3 watch-expiry, 3 P4H-1, 3 P4I-1 and 3 P4J-1 regressions), and `ruff check src tests tools` is clean. There are no skips or xfails.
- **§8 item 2:** met. The closure evidence is in [OUTSTANDING_ISSUES.md §1.1](OUTSTANDING_ISSUES.md#11-status-by-finding-audit-vs-implementation).
- **§8 item 3 (L2-P3):** passed. At `3268eb1` (clean tree), December 19, 2026, `tools/live_gate.sh`, llama-server build 12977, `Qwen3-30B-A3B-Q4_K_M`, Profile A launch (`--ctx-size 24576 --parallel 3 --kv-unified --kv-unified-per-slot 16384`, flash-attn, q8_0 KV): peak `21.29 GiB` (probe; independent 1 Hz sampler `21,828 MiB`), `12,787` concurrent prompt tokens inside `24,576`, server-confirmed Slot 2 preemption `13.26 ms`, Slot 0 p50/p95 `36.20 / 38.13 ms`; `passes_23_gib_gate`, `concurrent_slots_ok`, `preemption_server_confirmed` and `passes_500ms_p95_gate` all true. Desktop VRAM `2,385 MiB` before, `2,384 MiB` after teardown, no `llama-server` left. Raw JSON and logs: `data/phase2_c14_live_gate/` (gitignored). The run used `tools/live_gate.sh`, which refuses to start when `llama-server` is already running or desktop VRAM is at or above 3,000 MiB, and tears down through an `EXIT` trap. The held-out eval was not re-run, because this gate measures hardware only and changes no thresholds.
- **§8 item 4 (Pass 4):** first run `HOLD` (a fresh agent, read-only, at `3268eb1`; [OUTSTANDING_ISSUES.md §7](OUTSTANDING_ISSUES.md#7-pass-4-fresh-eyes-read-only--december-19-2026)). The refactor author does not issue a verdict.
  - **P4-1 (R-TOP1, re-rated High by the architect): fixed.**
    - Architect decisions: schema v6 `reminders.label_json`; legacy reminders withheld in receipts and delivered as tainted; reminder delivery fixed in the same commit.
    - Regressions: `tests/test_p4_1_reminder_provenance.py`, 8 tests. On the pre-fix code the delivery test fails on its taint assertion; the auditor's reproduction fails there too and passes on the fix.
    - Wiring mutations: 12 of 12 caught.
    - Commit: `5f5dbdd`.
  - **P4-2 (R-WK1 residual, invariant-touching Medium): fixed.**
    - `WorkerRunner` reports each job it drops without delivering. `WorkerReentry.handle_dropped` releases the goal through the R-WK1 compare-and-swap. The pre-submit exit releases even when a hand-off source is fenced.
    - Regressions: `tests/test_p4_2_dropped_worker_release.py`, 6 tests. On the pre-fix code the three exit tests fail.
    - Mutations: 6 of 8 caught; the 2 survivors are unreachable (see OUTSTANDING_ISSUES.md §7).
    - Commit: `3cd0ff6`.
  - **P4-3 (R-EXC1 producer, Low; closes R-EXC1): fixed.**
    - Stream sinks and stream-end sinks fail closed: the stream is aborted and the receipt path settles the goal.
    - An exception that escapes a foreground phase settles the goal created that turn, then propagates. A continued goal is left as it was.
    - Regressions: `tests/test_p4_3_turn_failure_settles_goal.py`, 6 tests; the R-EXC1 baseline pin in `tests/test_c7_turn_phases.py` is reversed (`active` to `cancelled`).
    - Mutations: 7 of 8 caught; the survivor is a defensive guard (see OUTSTANDING_ISSUES.md §7).
    - Commit: `196f53e`.
  - **P4-4 (file walk before the search deadline, Low): fixed.**
    - The walk is lazy and checks one deadline shared with the scan; `list_files` now has the same 2 s bound. On `/usr/share`, 15.83 s / 16.90 s fell to 2.00 s each.
    - Regressions: `tests/test_p4_4_dev_walk_deadline.py`, 5 tests; on the pre-fix code both slow-walk tests fail.
    - Mutations: 6 of 6 caught.
    - Commit: `22def44`.
  - **Re-run (a new fresh agent, read-only, at `22def44`): `HOLD`** ([OUTSTANDING_ISSUES.md §7.1](OUTSTANDING_ISSUES.md#71-pass-4-re-run--december-20-2026)). P4-2–P4-4 and every earlier finding confirmed closed; one new High, P4B-1.
  - **P4B-1 (High): fixed.**
    - Architect decision: schema v7 `pending_confirmations.label_json`, chosen over narrowing the goal's label.
    - A confirmation stores its proposing call's label, extra sources included; approval folds it into the approved output and the reply, and its sources fence the approval. A reminder is linked to its label's sources.
    - Regressions: `tests/test_p4b_1_confirmation_label.py`, 5 tests; all fail on the pre-fix code.
    - Mutations: 9 of 9 caught.
    - Commit: `7eb5c30`.
  - **Re-run 2 (another fresh agent, read-only, at `7eb5c30`): `HOLD`** ([OUTSTANDING_ISSUES.md §7.2](OUTSTANDING_ISSUES.md#72-pass-4-re-run-2--december-20-2026)). P4B-1 closed on the approval path, every earlier finding closed; one High (P4C-1) and one invariant-touching Medium (P4C-2).
  - **P4C-1 (High) and P4C-2 (Medium): fixed.**
    - P4C-1: a pending confirmation's summary is rendered under its goal's label combined with its proposal's label (`confirmation_proposal_label`), in context fragments and in the ambiguous-approval prompt.
    - P4C-2: the cancel acknowledgement uses a legacy goal's unclassified floor and withholds its summary.
    - Regressions: `tests/test_p4c_confirmation_fragment_label.py`, 6 tests; all fail on the pre-fix code.
    - Mutations: 6 of 6 caught.
    - Commit: `97881e2`.
  - **Re-run 3 (another fresh agent, read-only, at `97881e2`): `HOLD`** ([OUTSTANDING_ISSUES.md §7.3](OUTSTANDING_ISSUES.md#73-pass-4-re-run-3--december-20-2026)). P4C-1, P4C-2 and every earlier finding closed; one High, P4D-1.
  - **P4D-1 (High): fixed.**
    - A reminder's recorded scope is the strictest scope of its label; due delivery routes by every scope of the stored label, keeps them all where it was created, and reroutes to the owner's DM (or drops) otherwise.
    - Regressions: `tests/test_p4d_1_reminder_visibility.py`, 5 tests; all fail on the pre-fix code.
    - Mutations: 6 of 6 caught.
    - Commit: `4ceae6d`.
  - **Label-class sweep (author, before the next re-run)** ([OUTSTANDING_ISSUES.md §7.4](OUTSTANDING_ISSUES.md#74-label-class-sweep-author-before-the-next-re-run--december-20-2026)): every label construction, field overwrite, goal-derived scope and `emit` site reviewed.
    - Fixed: a watch item's scope follows its label; a due reminder recovered on playback resume keeps its label; the re-entry worker anchor takes the turn's label scope; an unlabelled watch item counts as unclassified.
    - Regressions: `tests/test_c14_label_class_sweep.py`, 4 tests; all fail on `4ceae6d`.
    - Mutations: 4 of 4 caught.
    - Commit: `2121756`.
  - **Re-run 4 (another fresh agent, read-only, at `2121756`): `HOLD`** ([OUTSTANDING_ISSUES.md §7.5](OUTSTANDING_ISSUES.md#75-pass-4-re-run-4--december-20-2026)). P4D-1, the sweep and every earlier finding closed; one High (P4E-1) and one invariant-touching Medium (P4E-2).
  - **P4E-1 (High): fixed.**
    - The ungrounded-commitment fallback and the goal-summary check also count any window turn or goal in view whose label is narrower than the commitment context's (visibility, capture or taint), whoever said it.
    - Regressions: `tests/test_p4e_1_ungrounded_private_paraphrase.py`, 5 tests; the four defect tests fail on the pre-fix code.
    - Mutations: 6 of 6 caught.
  - **P4E-2 (invariant-touching Medium, a P4-1 regression): fixed.**
    - Architect decision: a reminder from trusted content is not bound by its request's raw-retention window. Its stored label drops that expiry, at creation and on load; tainted or untrusted content keeps its expiry.
    - At delivery, a source already tombstoned by the sweep no longer binds a labelled reminder. An expired reminder is recorded `failed`, not `outcome_unknown` (I-10).
    - Regressions: `tests/test_p4e_2_reminder_retention.py`, 6 tests; all fail on the pre-fix code.
    - Mutations: 8 of 8 caught.
    - Commit: `6503122`.
  - **Re-run 5 (another fresh agent, read-only, at `6503122`): `HOLD`** ([OUTSTANDING_ISSUES.md §7.6](OUTSTANDING_ISSUES.md#76-pass-4-re-run-5--december-20-2026)). The reported paths of P4E-1 and P4E-2 closed, not their classes; one High (P4F-1) and two invariant-touching Mediums (P4F-2, P4F-3).
  - **P4F-1 (High): fixed.** A watch proposal's predicate is grounded as well as its value. Regressions: `tests/test_p4f_1_watch_predicate.py`, 4 tests.
  - **P4F-2 (invariant-touching Medium): fixed.**
    - Architect decision: everything in view is a possible source. An ungrounded durable proposal combines the label of every window turn and goal in view; a goal summary adding words is kept only when nothing else is in view.
    - `label_narrows` (P4E-1) is removed.
    - Regressions: `tests/test_p4f_2_paraphrase_lineage.py`, 5 tests; all fail on the pre-fix code. Mutations: 5 of 5 caught.
  - **P4F-3 (invariant-touching Medium): fixed.** A source past its retention no longer binds a labelled reminder at delivery, whether or not the sweep has run. Regressions: `tests/test_p4f_3_reminder_no_restart.py`, 2 tests.
  - Commit (P4F-1 to P4F-3): `65a0737`.
  - **Re-run 6 (another fresh agent, read-only, at `65a0737`): `HOLD`** ([OUTSTANDING_ISSUES.md §7.7](OUTSTANDING_ISSUES.md#77-pass-4-re-run-6--december-20-2026)). One High (P4G-2) and one invariant-touching Medium (P4G-1), both a stored copy with no derivation edge to the sources its label records.
  - **P4G-1 (invariant-touching Medium): fixed.** A watch is linked to, fenced and evicted by its label's sources. Regressions: `tests/test_p4g_1_watch_label_lineage.py`, 3 tests.
  - **P4G-2 (High): fixed.** The private watch lane's DM goal is linked to its label's sources. Regressions: `tests/test_p4g_2_dm_goal_lineage.py`, 2 tests; both fail on the pre-fix code.
  - Commit (P4G-1, P4G-2): `5a69a31`.
  - **Architect decision: derived commitments outlive a trusted fact's expiry.** A watch from trusted content drops a trusted source's expiry when stored or loaded, as a reminder does; `reminder_storage_label` is renamed `commitment_storage_label`. Regressions: `tests/test_p4g_3_watch_outlives_fact_expiry.py`, 3 tests. Commit: `71f0817`.
  - **Re-run 7 (another fresh agent, read-only, at `71f0817`): `HOLD`** ([OUTSTANDING_ISSUES.md §7.8](OUTSTANDING_ISSUES.md#78-pass-4-re-run-7--december-20-2026)). No Critical or High; one invariant-touching Medium (P4H-1).
  - **P4H-1 (invariant-touching Medium): fixed.** The private watch lane uses only the watches the owner's DM may show, for the DM prompt, nudge text, goal summary and lineage. Regressions: `tests/test_p4h_1_dropped_watch_text.py`, 3 tests; all fail on the pre-fix code. Mutations: 3 of 3 caught. Commit: `cb3e952`.
  - **Re-run 8 (another fresh agent, read-only, at `cb3e952`): `HOLD`** ([OUTSTANDING_ISSUES.md §7.9](OUTSTANDING_ISSUES.md#79-pass-4-re-run-8--december-20-2026)). No Critical or High; one invariant-touching Medium (P4I-1).
  - **P4I-1 (invariant-touching Medium): fixed.** Stage 1/2 traces are linked to every watch shown; a parse is stored on the request's row only when nothing else was in view; a new goal's default summary is the request when watches were shown. Regressions: `tests/test_p4i_1_perception_watch_lineage.py`, 3 tests. Mutations: 3 of 3 caught. The C7 frame pin for `PerceptionResult` is now 6 fields. Commit: `a94b7c5`.
  - **Re-run 9 (another fresh agent, read-only, at `a94b7c5`): `EXIT RECOMMENDED`** ([OUTSTANDING_ISSUES.md §7.10](OUTSTANDING_ISSUES.md#710-pass-4-re-run-9--december-20-2026)). No Critical, High or Medium; one Low (P4J-1, since fixed). §8 item 4 is met.
  - **P4J-1 (Low): fixed.** `_fire_reminder` guards in-flight delivery attempts with per-attempt tokens and verifies RAM liveness/status for ephemeral reminders, preventing duplicate `timer_fired` delivery on playback resume while allowing deferred `due` reminders to fire on resume. Regressions: `tests/test_p4j_1_resume_duplicate.py`, 3 tests.
  - **API additions (additive; the facade and its pinned contract are unchanged):**
    - P4-1: `StoredReminder.label`, `PersonalMcpServer.invoke(label=)`, `PersonalMcpServer.get_reminder_label`, `ToolExecutionOutcome.result_label`, `compute_efference(result_labels=)`, `executive/tool_outcomes.fold_result_labels` and `mcp/registry.WITHHELD_REMINDER_TEXT`.
    - P4-2: `WorkerRunner.set_drop_listener` and `WorkerReentry.handle_dropped`.
    - P4-3: `StanceHandlers.settle_goal_after_failed_turn` and `TurnState.tool_outcomes`.
    - P4B-1: `PendingConfirmation.label`, `GoalManager.register_confirmation(label=)` and `executive/goals.confirmation_proposal_label`.
    - P4C-2: `runtime/control_lane.UNCLASSIFIED_GOAL_SUMMARY`.
    - P4D-1: `executive/goals.strictest_goal_visibility_scope` (was the private `_strictest_goal_visibility_scope`).
    - P4E-1: `security/commitment_labels.label_narrows` (removed again by P4F-2).
    - P4I-1: `runtime/turn_types.PerceptionResult.agenda_rendered`.
    - P4E-2: `security/commitment_labels.commitment_storage_label` (added as `reminder_storage_label`; renamed when it was applied to watch items too).
  - **Still to do:** merge to `main` on the architect's go-ahead.

## 7. Minimum acceptance matrix

The full existing suite is required; this matrix specifies the additional high-value tests, not a replacement for it. Name tests by behavior and record issue/commit IDs in the ledger.

| Area | Required additional evidence |
|---|---|
| Context completeness | Inject each goal/confirmation/watch/worker/receipt fragment with unique taint/expiry/source ID; verify exact prompt exposure and aggregate label. Unauthorized/expired/unknown-label fragments cannot be rendered. |
| Paraphrase and independence | No-overlap paraphrase retains prior dependencies; restricted clean invocation independently produces valid durable commitment; fallback cannot echo discarded broad context. Visibility conjunction and NO_STORE preserved. |
| Goal retention and migration | D1–D4; live/restart, clean owner recalling untrusted belief, 0.60/0.78 impersonation, mixed dependencies, protected clean pre-existing goal, orphan confirmation and anchor; v3 DB compatibility if migration selected. |
| Atomic output | Abort after trace; roster/capture revision between sinks and between chunks; source purge or deadline before dispatch; ack semantics; stale delivery cannot persist forbidden efference. |
| Control and claim | Cancel before claim (zero tool invocations); cancel after claim (no further batch calls; uncertain external outcome accounted for); exact-once grant consumption; version mismatch; bounded eight-call batch. |
| Workers | Out-of-order or stale job/result, cancel/purge/roster change before or during re-entry, multiple pending jobs, research taint, coding verbatim output, no credential or grant escalation. |
| Turn phases | Early-return branch tests, observe-only after deeper reasoning, recall guard exits, each stance, exception cleanup, shutdown/idle and concurrent stream isolation. |
| Privacy transaction | Expired root closure, independent survivors, anchor eligibility, safety-stub content, fault injection/rollback, late writer, checkpoint busy, restart and repeat sweep; zero raw canary bytes after successful verified test checkpoint. |
| Tool boundedness | Documented fixed-repeat regressions plus ordinary code queries, unsupported syntax, literal mode, limits and cancellation. |
| Structural contracts | Facade API/attribute compatibility, no engine-as-dependency, correct instances and ownership, no circular imports, no uncontrolled prompt growth or unexpected extra inference on unaffected paths. |

Use deterministic fixtures with fake model responses, controllable clocks and barrier-controlled races; use real supported SQLite storage for transactional, migration and forensic tests. Keep live hardware and performance tests distinct from unit/integration proof. Collect actual branch coverage for moved guards; prioritize security and side-effect assertions over a single global coverage percentage.

## 8. Definition of done and Phase 2 exit

1. All original 462 tests (or justified explicit replacements preserving their claims) plus new regressions pass. Run from repo root in supported environment:
   ```sh
   .venv/bin/pytest -W error -q
   .venv/bin/ruff check src tests
   ```
   No skipped safety tests, unresolved strict xfails, unexpected warnings or silent test weakening.
2. H1-P3, M1-P3, L1-P3 and added invariant defects have reproducible closure evidence; docs reflect actual results, not merely planned fixes. Structural refactor preserves corrected baseline and leaves no unapproved schema/API/behavior drift.
3. Refresh L2-P3 **only on the user's available idle RTX 4090**, with desktop VRAM below the documented threshold (~3,000 MiB) and no running `llama-server`. Use the existing trap-guarded harness and current R6-aware `cat-ai-probes --probe vram slot2_contention`; preserve held-out eval requirements. Record model, launch config, versions, commit, raw probe JSON, peak VRAM, slot contention, server-confirmed preemption, Slot 0 p50/p95 and VRAM after teardown. Require `passes_23_gib_gate`, `concurrent_slots_ok`, `preemption_server_confirmed` and `passes_500ms_p95_gate` to be true, plus restoration to desktop baseline. Earlier Wave 4A numbers (21.51 GiB, 15.38 ms, 36.83 ms p95) are historical evidence, not a fresh pass.
4. Fresh-eyes **read-only Pass 4** audit against normative architecture, corrected behavior, prior ledgers and phase gates: required verdict **EXIT RECOMMENDED** with 0 Critical, 0 High, 0 invariant-touching Medium and at most 3 minor hygiene Medium findings under existing rule. Do not invent a pass verdict. Reopen only concrete failures/invariant violations with reproduction; unrelated cosmetic improvements go to later backlog.
5. After user approval, commit/push/tag Phase 2 per project release process. Phase 3 entry begins only after the close-out record is complete.

## 9. Decision register (approval requested, not assumed)

| Decision | Recommendation | Consequence / alternative |
|---|---|---|
| D-A: ordering | Approved semantic corrections before sensitive deduplication, then mechanical extraction. | Reduces compounded regressions; adds several small commits vs. screenshot's one per step. |
| D-B: durable goal labels | Persist complete enforceable label with an explicit minimal migration if needed. | Schema version/legacy compatibility work is necessary. Reconstruction may avoid migration but must meet the same conservative guarantees; unknown labels fail closed. |
| D-C: broad vs. restricted generation | Conservative lineage for unrestricted outputs; use genuinely independent restricted context for durable commitments. | Potential additional context/model work or shorter retention; measure against existing budgets, never weaken labels for speed. |
| D-D: second pass and goal association | Preserve semantic distinctions as in C8. | Do not merge mismatches until documented and approved. |
| D-E: regex engine | **Decided: adopt RE2 (`google-re2`).** Compatibility checked in C4: prebuilt wheels for every supported CPython. | Introduces a dependency and rejects unsupported constructs; AST alternative only with measured proof. |
| D-F: target size/module names | ~600-line engine is non-binding; domain ownership is binding. | A larger cohesive facade is acceptable; avoid artificial thin-wrapper proliferation. |
| D-G: efference taint propagation (R-IF2) | **Decided: Option 4, horizon H = 8 turns with lexical carry-over.** Unrestricted efference inherits prior efference labels unconditionally for H turns after a restriction was introduced, consistent with `ARCHITECTURE.md` §7.3 `min(E(x))` within that horizon. After it, lexical overlap with the carrying reply may re-add the restriction but never removes one. | Approved exception to §3.2's "no data-retention-policy changes": replies within the horizon of an untrusted or guest input inherit its taint (more confirmation prompts for owner writes) and its earliest expiry, so up to about 8 turns of ordinary dialogue may expire with it, and purges follow the same links. Residual risk accepted: a paraphrase that outlives the horizon without shared tokens escapes, as with any bound. Rejected: keeping the overlap rule (leaves R-IF2 open), unbounded inheritance (one tainted reply degrades the whole stream), a horizon without carry-over (verbatim repetition escapes after H). |
| D-H: C12a before C3 sweep fix | Extract the sweep's goal/commitment filtering phase (behavior-preserving) before adding H1-P3 retention logic to it. | Small ordering exception to D-A; the H1-P3 change is then reviewable in isolation. Alternative: fix in place and accept a harder C3 review. |
| D-I: stranded worker goals (R-WK1) | **Decided:** return the goal to `active` (re-askable, visible in later goal lists) rather than cancel it. No notification in this phase. | A notice in the room could disclose the goal to the changed audience; a private owner DM notice without the goal summary is tracked as a TODO in [REMAINING_WORK.md §4](REMAINING_WORK.md#4-deferred-todos). Alternative rejected: `cancelled`, which silently loses the request. |

## 10. Implementation handoff

Begin with C0 and the issue/test inventory. Report the baseline/test results, decision register and semantic diffs at review boundaries. Stop for user/architect approval if a contract conflict, schema decision, newly discovered intentional branch difference, unsupported dependency or live-hardware blocker arises. Continue independent mechanical work only when it cannot prejudge the unresolved decision.

This plan intentionally leaves the cognitive architecture, Phase 3 scope and current external contracts intact. It changes runtime ownership and makes the existing security/retention requirements enforceable at their true boundaries. It is based on a static review plus the prior independently reproduced scenarios and test run; no source code has been modified, implementation choices are proposals, and live GPU results have not been revalidated.

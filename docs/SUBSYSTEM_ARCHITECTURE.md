# `cat-ai` — As-Built Subsystem Architecture, Layouts & Behavioral Reference

> **Specification Baseline:** Normative v2.3 ([ARCHITECTURE.md](ARCHITECTURE.md))  
> **Implementation Scope:** Phase 0 + Phase 1 + Phase 2 (`SCHEMA_VERSION = 7` since Phase 2 C14 (P4-1 reminder labels in v6, P4B-1 confirmation labels in v7), 58 Python source modules (excluding `__init__.py`) across 16 packages, 69 test files / `845` tests)  
> **Hardware Target:** Profile A Default — Single NVIDIA RTX 4090 (`24.00 GiB`) running `Qwen3-30B-A3B-Q4_K_M` on `/usr/bin/llama-server` across 3 pinned unified-KV slots (`id_slot = 0, 1, 2`) + CPU-only `BAAI/bge-small-en-v1.5` ONNX embeddings (`0.00 GiB` VRAM)  
> **Related Docs:** [ARCHITECTURE.md](ARCHITECTURE.md) · [OUTSTANDING_ISSUES.md](OUTSTANDING_ISSUES.md) · [REMAINING_WORK.md](REMAINING_WORK.md)

---

## Table of Contents

1. [Macro Runtime Topology & Dual-Plane Control Loop](#1-macro-runtime-topology--dual-plane-control-loop)
2. [Configuration & Schema Contracts (`config.py`, `schemas/`)](#2-configuration--schema-contracts-configpy-schemas)
3. [Event Bus, Sensory Ingress & CLI Simulator (`bus/`, `sensory/`, `main.py`)](#3-event-bus-sensory-ingress--cli-simulator-bus-sensory-mainpy)
4. [Security, Information-Flow Algebra & Authorization (`security/`, `perception/identity.py`)](#4-security-information-flow-algebra--authorization-security-perceptionidentitypy)
5. [Three-Stage Perception & Isolated Private Watch Lane (`perception/`, `state/attention_agenda.py`)](#5-three-stage-perception--isolated-private-watch-lane-perception-stateattention_agendapy)
6. [Present-Tense State (`state/world_state.py`)](#6-present-tense-state-stateworld_statepy)
7. [Inference Runtime, `InferenceQueue` & RTX 4090 KV Physics (`runtime/`)](#7-inference-runtime-inferencequeue--rtx-4090-kv-physics-runtime)
8. [Executive Function, Goals, Actions & Atomic MCP Layer (`executive/`, `mcp/`)](#8-executive-function-goals-actions--atomic-mcp-layer-executive-mcp)
9. [Four-Tier 3-Time Memory, Hybrid Recall, Sleep & Privacy (`memory/`)](#9-four-tier-3-time-memory-hybrid-recall-sleep--privacy-memory)
10. [Isolated Async Workers & Sandboxed Worker Toolsets (`workers/`, `mcp/builtin_servers/`)](#10-isolated-async-workers--sandboxed-worker-toolsets-workers-mcpbuiltin_servers)
11. [Output Coordinator, Observability, Probes & Evaluation (`output/`, `observability/`, `probes/`, `eval/`)](#11-output-coordinator-observability-probes--evaluation-output-observability-probes-eval)

---

## 1. Macro Runtime Topology & Dual-Plane Control Loop

`cat-ai` is structured around a **continuously stateful cognitive engine** (`src/cat_ai/runtime/engine.py`) rather than a stateless request-response pipeline. Incoming stimuli and internal wakeups split immediately across two coordinated execution planes:

1. **Non-Blocking Deterministic Control Plane (`< 1 ms`, Zero LLM):** Processes verified `SpeechStopSignal`, `CancelGoalSignal`, exact unique `PendingConfirmation` replies, and ephemeral `FORGET_REQUEST` commands *even while* an LLM decode or tool call is actively running on a stream.
2. **Per-Stream Serialized Cognitive Plane (Brokered by `InferenceQueue`):** Serializes state transitions per `stream_id` while releasing the stream lock and Slot 1 reservation as soon as an async worker (`Slot 2`) is dispatched, enabling true multi-goal concurrency (`goal_15` answering immediately on Slot 1 while `goal_14` researches on Slot 2).

### 1.1 Master As-Built Package & Dependency Layout

```mermaid
flowchart TB
    subgraph Entry["Bootstrap & Sensory Ingress"]
        MAIN["main.py (Async Bootstrap & Signal Shutdown)"]
        SIM["sensory/text_sim.py (Concurrent CLI Room + DM Simulator)"]
        BUS["bus/event_bus.py (Percepts + InternalEvents + Control Signals)"]
    end

    subgraph Core["Facade, Composition & Turn Control"]
        ENG["runtime/engine.py (CognitiveEngine Facade + Start/Stop + Event Routing + RAM Eviction)"]
        WIRE["runtime/wiring.py (EngineComponents: Every Service Built Once)"]
        TC["runtime/turn_control.py (TurnControl: Locks + Abort Registries + Tasks + Shutdown)"]
    end

    subgraph Lanes["Turn Lanes & Phases (runtime/, Never Import the Engine)"]
        CTRL["control_lane.py (Stage 0 Shortcuts + Control Signals)"]
        PERC["perception_turn.py (Admission + Capture + Perception Phase)"]
        PWL["private_watch_lane.py (Owner-Authorized DM Nudges)"]
        EXT["executive_turn.py (First Pass + Commitment + Bounded Second Pass)"]
        STH["stance_handlers.py (Dispatch: Tools + Receipt / Worker Hand-Off / Reply)"]
        WRE["worker_reentry.py (1-Shot Claim + 4 Re-Entry Phases + R-WK1 Release)"]
        FGT["forget_flow.py (Ephemeral Forget Orchestration)"]
    end

    subgraph Services["Shared Executive Services (runtime/)"]
        DELIB["deliberation.py & goal_context.py (The Slot 1 Call + Labelled Goal Blocks)"]
        GOPS["goal_ops.py (Goal-Op Bridge over GoalManager CAS)"]
    end

    subgraph SecState["Security, Identity & Present State"]
        ID["perception/identity.py (IdentityResolver + Static RBAC)"]
        POL["security/policy.py (Admission + 3-Question Policy + Taint)"]
        CTX["security/context_assembler.py (InformationLabel Lattice + ContextBundle)"]
        LABS["security/commitment_labels.py & efference_labels.py (Commitment Provenance + D-G Reply Labels)"]
        WS["state/world_state.py (SituationalState + audience_revision + RAM Window)"]
        AG["state/attention_agenda.py (Priority-Preserving <=12 WatchItems)"]
    end

    subgraph PerceptSub["3-Stage Perception (Pinned Slot 0)"]
        PRE["perception/pre_gate.py (Stage 0 <1ms Verified Shortcuts + Latch)"]
        MIC["perception/micro_gate.py (Stage 1 1-Token S/N/E Logprobs + Private Watch Lane)"]
        FULL["perception/full_parser.py (Stage 2 Suffix-Extended Parse + Thinking Budget)"]
    end

    subgraph ExecSub["Executive, Commitments & Fast MCPs (Pinned Slot 1)"]
        PLAN["executive/planner.py (Fixed-Prefix Executive + Receipt Claim Guard)"]
        GOALS["executive/goals.py (CAS GoalManager + Bounded PreApprovedAction Grants)"]
        ACT["executive/actions.py (Write-Ahead ActionLedger)"]
        REG["mcp/registry.py (Atomic Claim + Durable Side-Effect Gate + Reconcile)"]
        FAST["mcp/builtin_servers/personal.py & virtual_home.py"]
    end

    subgraph WorkSub["Isolated Async Workers (Pinned Slot 2, Priority 30)"]
        WRUN["workers/base.py (WorkerRunner + Authoritative Completed Record Claim)"]
        WRES["workers/research.py (ResearchWorker -> external_untrusted + <=1d TTL)"]
        WCOD["workers/coding.py (CodingWorker -> Untouched verbatim_block)"]
        WTOOL["mcp/builtin_servers/readability_fetch.py & dev_readonly.py"]
    end

    subgraph MemSub["4-Tier 3-Time Memory & Privacy (SQLite v7 + FTS5 + sqlite-vec)"]
        STORE["memory/sqlite_store.py (Single WAL Store + CAS + vec0 + FTS5)"]
        MERG["memory/merger.py (Adaptive RRF Recall + 1-Step Bounded Escalation)"]
        CONS["memory/consolidator.py (Slot 2 Priority 40 Trust-Partitioned Sleep)"]
        PRIV["memory/privacy.py (Fixed-Point Purge + Retention Sweep Entry + Purge Fence + Stubs)"]
        SWEEP["memory/retention_sweep.py (Sweep Planner + Applier + Anchors)"]
    end

    subgraph InfOut["Inference Scheduler, Embeddings & Output"]
        QUEUE["runtime/inference_queue.py (Unified 24,576 / Per-Slot 16,384 KV + /slots Release)"]
        LLAMA["runtime/llama_client.py & json_streamer.py (2-Pass Thinking Cap + SSE Abort)"]
        EMB["runtime/embeddings.py (CPU ONNX FastEmbed bge-small-en-v1.5 384-dim)"]
        OUT["output/coordinator.py (Chunk-Checked Stream + Delivery State + Efference)"]
        TR["observability/trace_store.py"]
    end

    MAIN --> SIM
    MAIN --> ENG
    SIM --> BUS
    BUS --> ENG
    ENG --> WIRE
    ENG --> TC
    ENG --> Lanes
    Lanes --> Services
    Lanes -->|"state + audience_revision"| WS
    Lanes -->|"emit + DeliveryAuthorization"| OUT
    PERC --> ID --> POL --> CTX
    PERC --> PRE --> MIC --> FULL
    EXT & STH --> LABS --> CTX
    EXT --> MERG --> STORE
    MERG --> EMB
    DELIB --> PLAN
    DELIB --> OUT
    GOPS --> GOALS --> STORE
    STH & WRE & CTRL --> REG --> ACT --> STORE
    REG --> FAST
    STH & WRE & CTRL & GOPS --> WRUN --> WRES & WCOD --> WTOOL
    WRUN -->|"InternalEvent(worker_completed)"| BUS
    ENG --> CONS --> STORE
    CONS --> EMB
    FGT & GOPS --> PRIV --> STORE
    PRIV --> SWEEP --> STORE
    OUT --> STORE
    ENG --> TR --> STORE
    MIC & FULL & PLAN & WRUN & CONS --> QUEUE --> LLAMA
```

Edges from a group apply to the lanes in it. Not drawn: every lane and both shared services also read `PrivacyManager`'s purge fence before writes and releases.

### 1.2 Startup Recovery & Graceful Shutdown (`main.py`, `engine.py`)

**Composition and ownership (as built after the Phase 2 refactor).** The engine is a facade. It holds the public components (`engine.store`, `engine.goals`, `engine.output` and the rest), start/stop, event routing (`handle_percept`, `_on_internal_event`) and RAM eviction. It also keeps the compatibility delegates the facade contract pins (`tests/test_c0_facade_contract.py`).
- `runtime/wiring.py` builds every service once, in a fixed order, as `EngineComponents`. It starts nothing and holds no engine reference.
- `runtime/turn_control.py` holds one `TurnControl` per engine. It owns the stream and arbiter locks, the turn and goal abort registries, task tracking, the closing flag and idle/shutdown coordination.
- The engine builds each lane below. A lane receives the components it uses, plus the operations it calls back as bound methods of their owners. No lane imports the engine or reads another module's private state.

**Turn lanes.** `handle_percept` is a front door over three lanes:
- `ControlLane` (`runtime/control_lane.py`): Stage 0 evaluation, fast-path classification, the verified shortcuts (stop, cancel, confirmation reply) and the control-signal callback. It never runs an LLM.
- `PerceptionTurn` (`runtime/perception_turn.py`): admission, capture and the perception phase. It routes forget commands to `ForgetFlow` and private watch matches to `PrivateWatchLane` (`runtime/private_watch_lane.py`), which sends owner-authorized DM nudges.
- The foreground executive turn, below.

**Foreground phase boundaries.** `_handle_perception_and_executive` only sequences five phases. Each returns either a frozen phase result or the turn's final outcome:
1. `PerceptionTurn.run` produces a `PerceptionResult`.
2. `ExecutiveTurn.first_pass` (`runtime/executive_turn.py`) produces an `ExecutiveContext`.
3. `ExecutiveTurn.resolve_commitment`: restricted-commitment isolation, dispatched by stance (R-ISO1), and the commitment label.
4. `ExecutiveTurn.second_pass`: the bounded thinking or recall escalation.
5. `StanceHandlers.dispatch` (`runtime/stance_handlers.py`) sends each stance to one handler: the direct tool batch with its receipt re-entry, the worker hand-off, or the tool-free reply.

The value types are in `runtime/turn_types.py`. Phase results are frozen; the slotted `TurnState` holds only what later phases replace.

**Shared executive services.**
- `ExecutiveDeliberation` (`runtime/deliberation.py`) is the one Slot 1 Executive call. The foreground passes, the receipt pass, the private watch lane and worker re-entry all use it. It takes the inference-queue reservation, applies the turn-token, audience-revision and label checks, and owns streaming and abort handling.
- `GoalContextRenderer` (`runtime/goal_context.py`) renders goal and confirmation blocks from admitted, labelled fragments only (R-IF1).
- `GoalOps` (`runtime/goal_ops.py`) bridges model-proposed goal operations to `GoalManager`. It handles speaker-authorized cancel handles, `apply_goal_ops`, `update_goal_status` and the R-WK1 `release_stranded_worker_goal`. Status authority stays with `GoalManager`'s CAS. The bridge adds the runtime bookkeeping: it aborts a cancelled goal's turns, cancels its worker jobs and prunes the hand-off confidence.
- The foreground and worker re-entry share only narrow helpers: `executive/tool_outcomes.classify_tool_batch`, `security/policy.add_label_taint`, and the reply-text helpers in `stance_handlers.py`. Identity, admission and job lifecycle stay separate.

**Worker re-entry.** `WorkerReentry` (`runtime/worker_reentry.py`) handles `worker_completed`. It takes the one-shot registry claim, then runs four phases: validation, re-entry context, deliberation and dispatch. Every exit releases the job, and an `awaiting_worker` goal the job no longer serves returns to `active` (R-WK1). A job the runner drops without delivering (suppressed, cancelled, fenced, or evicted before its claim) has no re-entry. `WorkerRunner` reports it through its drop listener, and `handle_dropped` releases the goal the same way (P4-2).

**Forgetting.** `ForgetFlow` (`runtime/forget_flow.py`) runs the always-ephemeral forget command and the adapter-facing `forget_last_in_stream`. It orchestrates `PrivacyManager` and is given the engine's RAM eviction.

**Output and privacy transaction ownership.**
- `OutputCoordinator` is the release boundary for every chat, stream, reminder and nudge delivery. An emission carries a `DeliveryAuthorization`, which the coordinator re-validates before each adapter send (§11). No lane's earlier check counts as still valid.
- `PrivacyManager` owns the purge and retention-sweep transactions: one `BEGIN IMMEDIATE` each, the purge fence and its claims, RAM eviction after commit, and the WAL checkpoint. `memory/retention_sweep.py` plans and applies a sweep inside that transaction (§9.5). No model or network call runs while either transaction is open.

- **Startup (`CognitiveEngine.start()`):**
  1. Opens `SqliteCognitiveStore` (`WAL`, `PRAGMA foreign_keys = ON`, `PRAGMA secure_delete = ON`, `sqlite-vec` loaded on both write and `query_only=ON` read connections with `enable_load_extension(False)` locked down immediately afterward) and runs idempotent migrations to `SCHEMA_VERSION = 5`.
  2. Bootstraps static personas (`config/security.yaml`) into `persons` / `person_identities`.
  3. Restores `WorldStateManager` (`stream_situations` + `observed_entities`), `AttentionAgendaManager` (`watch_items`), `GoalManager` (`goals`, `preapproved_grants`, `pending_confirmations`), and `PersonalMcpServer` (`reminders`, recovering `due` / overdue timers with fence & visibility revalidation).
  4. Runs `MCPRegistry.reconcile_startup_unknowns()` to transition crashed `EXECUTING` actions to `OUTCOME_UNKNOWN` and execute read-only `reconciliation_hint` probes where permitted.
  5. Starts `ConsolidationDaemon` background idle poller (disabled automatically under `httpx.MockTransport` offline tests unless explicitly opted in).
- **Graceful Shutdown (`CognitiveEngine.close()`):**
  1. Sets `TurnControl.closing`, fires all per-stream and per-goal `abort_event`s to halt in-flight SSE decodes.
  2. Cooperatively stops `ConsolidationDaemon` (`Slot 2`), closes `WorkerRunner` (aborting active worker jobs and awaiting server-confirmed slot release), cancels and awaits tracked turn tasks (`TurnControl.cancel_tasks`), cancels reminder timer tasks, closes `EmbeddingProvider` and `LlamaServerClient`, and closes SQLite read/write connections cleanly.

---

## 2. Configuration & Schema Contracts (`config.py`, `schemas/`)

### 2.1 Configuration Hierarchy (`config/*.yaml` -> `src/cat_ai/config.py`)

| Config File | Pydantic Model(s) | Responsibility & Enforced Guardrails |
| :--- | :--- | :--- |
| `config/models.yaml` | `ModelsConfig`, `HardwareProfileConfig`, `ServerLaunchConfig`, `RoleModelConfig`, `EmbeddingConfig`, `ConsolidationConfig` | Defines `profile_a_4090_moe` (`ctx_size=24576`, `parallel_slots=3`, `kv_unified=True`, `kv_unified_per_slot=16384`, `slot_save_path=None`), pinned `id_slot` per role (`0` perception, `1` executive, `2` workers/consolidator), thinking budgets, conservative `effective_input_budget` (`chars_per_token=2.8`), CPU embedder config, and consolidation batch limits (`5..10`). |
| `config/mcp_servers.yaml` | `McpServersConfig`, `McpServerEntryConfig`, `WorkerSandboxConfig` | Enforces disjoint toolset mounting at config-validation time: `executive_fixed_toolsets = ("personal", "home")` vs. `worker_toolsets = {"research": ("web_research",), "coding": ("dev_tools",)}`. Cross-mounting raises `ValidationError`. Defaults `allow_live_network = False` and `dev_root_dir = None` (fail-closed). |
| `config/security.yaml` | `SecurityConfig`, `ResourceAclRule`, `BootstrapPersonConfig`, `ConfirmationTimingConfig` | Static read-only RBAC (`owner`, `household`, `guest`, `untrusted`), raw STM `retention_days` (`null / 90 / 7 / 1`), Decision 1 `ltm_retention_days` (`null / 365 / 7 / 1`, `household_ltm_indefinite_opt_in=False`), Decision 2 `safe_stub_tool_allowlist` & 10 exact `safe_stub_verified_resources`, `identity_confidence_floors`, `tool_risk_tiers`, and glob `resource_acls` (`owner_scoped`). |
| `config/salience.yaml` | `SalienceConfig`, `Stage0ShortcutsConfig`, `Stage1MicroGateConfig` | Stage 0 phrase lists (`speech_stop`, `cancel_singular`, `cancel_plural`, exact `confirmation_allowlist`, `conversational_latch_sec`), Stage 1 calibrated logprob thresholds & `min_candidate_mass = 0.50`, and `agenda_max_items = 12`. |

### 2.2 Frozen Schema Separation Rule (`src/cat_ai/schemas/`)
All contracts inherit `FrozenModel` (`ConfigDict(frozen=True)`) and enforce timezone-aware UTC datetimes (`AwareDatetime`):
- **`schemas/common.py`:** `InformationLabel`, `ContextFragment`, `ContextBundle`, `CapturePolicy`, `PermissionTier`, `ToolRiskTier`, `PolicyDecision`, `ActionState`, `ReminderDeliveryState`, `ProvenanceLevel`.
- **`schemas/perception.py`:** `Percept`, `InternalEvent` (7 typed causes), `MicroGateResult`, `FullParseLLMOutput`, `ParsedSituationEnvelope`.
- **`schemas/state.py`:** `ObservedEntityState`, `SituationalState` (carrying `audience_revision`), `WatchItem`, `AttentionAgenda`, `OperationalState`, `WorldState`.
- **`schemas/executive.py`:** Discriminated-union `ExecutiveLLMOutput` (8 stances: `respond`, `clarify`, `ack_and_work`, `ask_confirm`, `execute_tools`, `observe_only`, `escalate_think`, `request_more_memory`), `DirectToolCallSpec`, bounded `PreApprovedAction` (`grant_id`, `goal_version`, `remaining_uses=1`), `WorkerJobSpec`, `WorkerResult`, `ActionRecord`, `PendingConfirmation`, `GoalRecord`, `OutgoingAction`.
- **LLM/Envelope Boundary:** LLM-generated schemas (`*LLMOutput`, `*Spec`) **never** contain UUIDs, timestamps, `requires_confirmation`, `provenance`, or `InformationLabel`s. Prompt-scoped goal handles (`"g1"`, `"g2"`) are mapped bijectively in Python (`GoalManager.assign_handles`).

---

## 3. Event Bus, Sensory Ingress & CLI Simulator (`bus/`, `sensory/`, `main.py`)

### 3.1 Subsystem Layout
- **`src/cat_ai/bus/event_bus.py` (`121` lines):** Async pub/sub router separating three typed channels:
  1. `publish_percept(Percept)` — external text/future-audio/vision observations.
  2. `publish_control(SpeechStopSignal | CancelGoalSignal)` — high-priority non-blocking playback/cancellation interrupts.
  3. `publish_internal(InternalEvent)` — rate-limited (`rate_limit_key` cooldown) internal wakeups (`worker_completed`, `timer_fired`, `goal_overdue`, `confirmation_expired`, `entity_state_changed`, `belief_conflict_detected`, `watch_item_triggered`) that bypass Stage 0–2 perception completely.
- **`src/cat_ai/sensory/text_sim.py` (`262` lines):** Concurrent multi-speaker ambient room & DM CLI simulator (`cat-ai-sim`). Reads stdin asynchronously via `CognitiveEngine.submit_percept(...)` without awaiting full turn completion, so typing `@cat quiet` or `@cat cancel` mid-generation immediately fires Stage 0 on the control lane and aborts live HTTP SSE decoding. Supports `/dm <person>: ...`, `/sleep [max_batches]`, `/forget ...`, `/quiet`, `/cancel`, and `/quit`.

---

## 4. Security, Information-Flow Algebra & Authorization (`security/`, `perception/identity.py`)

Security and privacy guarantees are enforced deterministically in Python (`src/cat_ai/security/policy.py` and `src/cat_ai/security/context_assembler.py`). Prompt delimiters (`<untrusted_external_data>`) are defense-in-depth only.

The label policy is pure and lives outside the runtime:
- `security/commitment_labels.py`: commitment provenance and argument grounding;
- `security/efference_labels.py`: reply labels and D-G restrictions;
- label reconstructors and audience checks in `context_assembler.py`;
- scope evaluation, the audience-capped read tier and the snapshot entity filter in `policy.py`.

None of these modules imports the runtime. The engine keeps only the storage reads that feed them, such as the members' tiers read by `_allowed_scopes_for_stream`.

### 4.1 Five-Axis Monotonic `InformationLabel` Lattice (`context_assembler.py`)

Every content-bearing fragment in RAM, prompts, recall packets, worker handoffs, traces, and outputs carries a code-assigned `InformationLabel`. Whenever derived content $y$ is produced from fragment set $D$, `combine_labels(D)` computes:

```mermaid
flowchart LR
    subgraph Inputs["Admitted Fragments D = {x1, x2, ...}"]
        X1["Fragment x1<br/>vis=(household,)<br/>cap=NORMAL<br/>prov=user_stated<br/>taint=False, exp=365d"]
        X2["Fragment x2<br/>vis=(private:alice,)<br/>cap=PRIVATE_ONLY<br/>prov=external_untrusted<br/>taint=True, exp=1d"]
    end

    COMB["combine_labels(D)"]

    subgraph Output["Derived Label L(y)"]
        Y["vis = ('household', 'private:alice') [Conjunction]<br/>cap = PRIVATE_ONLY [NO_STORE > PRIVATE_ONLY > NORMAL]<br/>prov = external_untrusted [Lowest Trust Wins]<br/>context_tainted = True [Logical OR]<br/>content_expires_at = min(365d, 1d) = 1d<br/>source_ids = union(source_ids)"]
    end

    X1 --> COMB
    X2 --> COMB
    COMB --> Y
```

- **Fail-Closed Rule:** Empty `visibility_constraints`, unknown scopes, or sentinel `private:__none__` (`FAIL_CLOSED_SCOPE`) are rejected by `label_permitted_for_audience(...)` for every audience.
- **Exact Context Admission (R-IF1):** Goal summaries and handles and pending-confirmation text reach a prompt only as admitted fragments. At entry they are filtered for visibility, verified identity, purge fences, expiry and unclassifiable labels. They then count toward the same bundle label, dependency IDs and trace exposure as the rest of the prompt. Nothing content-bearing is appended after the label is computed. A goal with no recorded label (pre-v4) keeps its handle, but its summary is withheld. Worker results re-enter under their hand-off label. *Open residual (R-TOP1):* fixed as P4-1 (Pass 4 re-rated R-TOP1 High). A reminder stores the label it was created under (schema v6). `MCPRegistry` admits each listed reminder by that label before the receipt is stored, and `executive/tool_outcomes.fold_result_labels` folds the admitted items' labels into the foreground and worker receipt, reply and trace labels. Reminder delivery keeps the stored label's taint, expiry and lineage.
- **Bounded Efference Inheritance (D-G, `efference_labels.py`):** A reply inherits the full label (taint, expiry, source IDs) of every admitted prior efference copy while the turn that introduced the restriction is among the stream's last `EFFERENCE_HORIZON_TURNS = 8` turns. After that, lexical overlap with the carrying copy can re-add a restriction but never removes one. Stored labels are never relaxed.
- **Broad Dialogue vs. Restricted Commitment Context (`build_restricted_commitment_bundle`):**
  - Unrestricted conversational prompts conservatively treat all admitted window fragments as exposure (`TRACE_CONTEXT_EVENTS`).
  - Durable commitments (`GoalRecord`, `PreApprovedAction` grants, reminders, `WatchItem`s, write-ahead tool arguments) are isolated or deterministically grounded (`_isolate_durable_commitment_if_needed`, `commitment_labels.resolve_commitment_label`) against only the authorized current request + explicitly referenced permitted goals/memories—preventing a guest's earlier greeting in the 8-turn window from becoming a false `DERIVATION_EDGES` parent of an owner's unrelated reminder (`P3`), while preserving genuine cross-speaker quotes (`P4`).

### 4.2 Three Separate Stream Predicates (`policy.py`)
Evaluated **before** Stage 0 shortcuts or any context assembly:
1. **Verified Sender Admission (`is_sender_admitted_to_stream`):** On `private_dm` or `complete_member_list` streams, requires `identity_confidence >= 0.80` AND `person_id in known_audience_ids`. Unadmitted senders are quarantined to `("public",)` + `CapturePolicy.NO_STORE` with zero access to stream history, goals, watches, confirmations, or control signals.
2. **Audience-Mode Visibility (`allowed_visibility_scopes` & `visibility_scope_for_capture`):**
   - Newly captured content only receives `private:<id>` or `"household"` when `identity_confidence >= 0.80`.
   - `private_dm`: admits `private:<peer>`.
   - `complete_member_list`: admits `private:<id>` iff `known_audience_ids == (id,)`; admits `"household"` iff every member is `OWNER` or `HOUSEHOLD`.
   - `partial_unknown` (ambient shared room): **never** admits `private:<id>` into shared-room context or speech; admits `"household"` only when no `GUEST`/`UNTRUSTED` speaker is present in the room.
3. **Control Authority (`can_issue_stream_control`):** Verifies who may halt playback, cancel a specific goal, or approve a `PendingConfirmation`.

### 4.3 Taint Sources & Three-Question Tool Authorization (`SecurityPolicyEngine`)
- **Four Code-Computed Taint Triggers (`compute_turn_taint`):**
  1. `WorkerCompleted` output with `provenance == "external_untrusted"` (all `ResearchWorker` jobs),
  2. Any recalled STM / `BELIEF_ASSERTIONS` / `LTM_EPISODES` fragment with `provenance == "external_untrusted"` or `context_tainted == True`,
  3. Any admitted rolling-window turn from a `GUEST` or `UNTRUSTED` speaker,
  4. Speaker or window participant with `identity_confidence < 0.80`.
- **Three-Question Gate (`policy.evaluate_tool_call`):**
  1. **Identity:** `speaker_person_id` + `identity_confidence` vs. risk-tier confidence floor (`0.50` / `0.75` / `0.80` / `0.90`).
  2. **Permission:** Static `PermissionTier` + glob `resource_acls` evaluated strictly on Python-derived `derive_target_resource(toolset, tool_name, arguments, caller_id)` (never trusting LLM-supplied `target_resource`).
  3. **Approval Mode:** Untainted authorized calls -> `ALLOW` (except `HIGH_RISK_WRITE`, which **always** returns `CONFIRM_REQUIRED`). Tainted `LOW_IMPACT_WRITE` / `MEDIUM_IMPACT_WRITE` -> `ALLOW` **only** if matched by an unexpired, unrevoked exact `PreApprovedAction` grant (`remaining_uses > 0`, canonicalized arguments, matching `(goal_id, goal_version)`), otherwise `CONFIRM_REQUIRED`.

---

## 5. Three-Stage Perception & Isolated Private Watch Lane (`perception/`, `state/attention_agenda.py`)

### 5.1 Perception Pipeline Layout

```mermaid
flowchart TD
    IN["Admitted Percept + SituationalState + AttentionAgenda"] --> S0["Stage 0: evaluate_pre_gate (<1ms, 0 LLM)"]

    S0 -->|"Verified Addressed Quiet/Hold On"| STOP["Emit SpeechStopSignal<br/>(Halts playback only; preserves goals & due reminders)"]
    S0 -->|"Verified Addressed Cancel / Cancel All"| CAN["Cancel Owned Goal(s) + Abort Slot 1/2 SSE"]
    S0 -->|"Ephemeral Forget Candidate"| FORG["RAM-Only Forget Flow -> PrivacyManager<br/>(Command text NEVER persisted on any branch)"]
    S0 -->|"Unique Authorized Exact Confirm"| CONF["Execute Approved PendingConfirmation"]
    S0 -->|"Direct @cat / DM / Reply-to-Self"| S2PUB["Stage 2 Full Parse (Slot 0)"]

    S0 -->|"Ambient Shared-Room Turn"| PRIVCHK{"Eligible Private WatchItems<br/>Exist in Stream?"}

    PRIVCHK -->|"Yes: Isolated Private Lane"| S1PRIV["Stage 1 Private Micro-Gate (Slot 0)<br/>Includes owner's private WatchItems"]
    S1PRIV -->|"Match -> Opaque Handle"| DMNUDGE["Rebuild Clean Owner ContextBundle (dm:owner)<br/>-> Slot 1 Executive -> Private DM Nudge<br/>(Zero private fields written to shared room!)"]

    PRIVCHK -->|"Public Path (Filtered Public Agenda Only)"| S1PUB["Stage 1 Public Micro-Gate (Slot 0, 1 token, temp=1.0)<br/>Pre-sampling logprobs P(S), P(N), P(E) + candidate_mass"]
    S1PRIV -->|"Public evaluation (stripped private watches)"| S1PUB

    S1PUB -->|"Empty Agenda & Unlatched -> Structural Clamp"| CLAMP["Clamp E -> S/N (Zero Unsolicited Interrupts)"]
    S1PUB -->|"decision == S"| SIL["SILENT: Persist Raw STM per CapturePolicy -> IDLE"]
    S1PUB -->|"decision == N or low candidate_mass"| S2NOTE["Stage 2 Suffix-Extended Parse (Slot 0, ~80-100% KV Hit)<br/>Persist parsed_json (if clean) -> IDLE"]
    S1PUB -->|"decision == E"| S2PUB
    S2PUB --> EXEC["Engage Slot 1 Executive (Thinking Budget: 0 / 256 / 768)"]
```

### 5.2 Key Behavioral Mechanics
- **Monotonic Multi-Speaker Latch (`pre_gate.py`, `world_state.py`):** Uses `time.monotonic()` in live operation (and bounded `<= 2.0s` skew tolerance in deterministic event-time replay) to track active interlocutors within `conversational_latch_sec` (`15s` default), supporting joint multi-person conversations with the AI without letting uninvolved room bystanders hijack bare `"yes"` or `"cancel"` shortcuts.
- **Prefix-Invariant Slot 0 Layout (`micro_gate.py`, `full_parser.py`):** Stage 1 places `[Static System Rules + Few-Shot Examples]` **first** and `[Eligible WatchItems + Filtered 8-Turn Window + Current Utterance]` **after**, achieving `80–86%` measured KV cache hit ratios on Slot 0. Stage 2 appends the JSON extraction prompt directly onto Stage 1's message prefix within the same `InferenceQueue.slot_session(id_slot=0)` reservation so no competing stream can evict Slot 0's prefix between Stage 1 and Stage 2.
- **Priority-Preserving `AttentionAgendaManager` (`state/attention_agenda.py`):** Guarded by an `asyncio.Lock` and hard-capped at `12` active `WatchItem`s. Eviction never displaces a `high`-priority watch for a `low`/`normal` watch, tie-breaking deterministically by `(priority_rank, expires_at, created_at)`.

---

## 6. Present-Tense State (`state/world_state.py`)

`WorldStateManager` (`656` lines) maintains deterministic "right now" state in RAM (checkpointed to `stream_situations` and `observed_entities` in SQLite) rather than asking an LLM to infer present state from episodic transcripts:
- **Labelled Rolling Window (`WindowTurn`):** Retains up to 8 recent turns per stream, each carrying an immutable `InformationLabel`. `get_recent_turns(...)` filters dynamically by target audience scopes and `label_not_expired(..., now)` on every read.
- **`audience_revision` & Policy Transitions:** Every change to `known_audience_ids`, `audience_mode`, or `capture_policy` atomically increments `SituationalState.audience_revision` and evicts incompatible `NO_STORE` / restricted RAM turns—immediately invalidating any in-flight Executive generation or streaming output bound to an older revision.
- **Cascading RAM Eviction (`evict_ids`):** Runs a fixed-point closure over `WindowTurn.label.source_ids` so purging a parent event also evicts any RAM-only derived efference copy (`Pass 5 HIGH-5`) and recomputes `recent_speaker_ids`, `floor_holder_person_id`, and latch timestamps.

---

## 7. Inference Runtime, `InferenceQueue` & RTX 4090 KV Physics (`runtime/`)

### 7.1 Slot Architecture & Unified KV Admission (`inference_queue.py`)

```mermaid
flowchart LR
    subgraph Callers["Cognitive Subsystems"]
        P["Stage 1 -> Stage 2 Perception<br/>Priority 10 (Slot 0)"]
        E["Interactive Executive (2-Pass)<br/>Priority 20 (Slot 1)"]
        W["Async Workers (research / coding)<br/>Priority 30 (Slot 2)"]
        C["Idle ConsolidationDaemon<br/>Priority 40 (Slot 2, Preemptible)"]
    end

    subgraph Queue["InferenceQueue (Endpoint Scheduler)"]
        ADM["KV Budget & Priority Arbiter<br/>Pool <= 24,576 tok | Per-Slot <= 16,384 tok<br/>Prefix-aware accounting (no double-count)"]
        REL["Server-Confirmed Release Poller<br/>GET /slots -> is_processing == false<br/>Quarantine slot on timeout"]
    end

    subgraph Server["llama-server (Single RTX 4090 Process, 21.51 GiB Peak)"]
        S0["id_slot = 0 (Perception)"]
        S1["id_slot = 1 (Executive Fixed Prefix)"]
        S2["id_slot = 2 (Worker / Sleep Shared)"]
    end

    P --> ADM --> S0
    E --> ADM --> S1
    W -->|"Preempts Priority 40 SSE"| ADM --> S2
    C --> ADM
    S0 & S1 & S2 --> REL --> ADM
```

### 7.2 Key Runtime Mechanics
- **Unified 2-Pass Thinking Cap & Discriminated-Union GBNF (`llama_client.py`):**
  - Because `llama-server` build `12977` masks `json_schema` from token 1 (colliding with `<think>`) and rejects `continue_final_message` + `response_format`, `chat_complete_with_thinking_cap` runs **one unified 2-pass sequence inside a single held `Slot 1` (or `Slot 2`) reservation**:
    1. **Pass 1:** Streams reasoning via `contextlib.aclosing(...)`, cutting off cleanly at `</think>` or `thinking_cap_tokens` (`0`, `256`, `384`, `512`, `768`, `1024`).
    2. **Pass 2:** Renders the exact chat template via `POST /apply-template`, pre-fills sanitized reasoning strictly inside the **assistant** `<think>...</think>\n` turn (never as a `user` message), and completes via `POST /completion` with the discriminated-union `json_schema` grammar on the same `id_slot`.
- **Four-Boundary Abort & Server-Confirmed Slot Release (`llama_client.py`, `inference_queue.py`):**
  - Supports deterministic abort pre-request, pre-HTTP-headers (`3.24 ms`), mid-SSE stream, and inter-pass between Pass 1 and Pass 2 with zero leaked child tasks.
  - Because client socket close takes `~0.02–1.0 ms` while `llama-server` takes **`~15–56 ms`** to free the slot internally, `InferenceQueue.release_slot` polls `GET /slots` until `is_processing == false` before admitting the next waiter (quarantining the slot rather than overlapping sequences if release cannot be confirmed).
- **Incremental Tool-Free Reply Streaming (`json_streamer.py`):** `SafeReplyStreamer` inspects the discriminated-union `stance` field first; it streams `streamable_reply` UTF-8/UTF-16-safe deltas **only** for tool-free stances (`respond`, `clarify`, `ack_and_work`, `ask_confirm`), while `ExecuteToolsOutput` structurally omits `streamable_reply` from its schema.
- **Zero-VRAM CPU Embeddings (`embeddings.py`):** `FastEmbedProvider` lazy-loads `BAAI/bge-small-en-v1.5` (`384`-dim) under an `asyncio.Lock` inside `asyncio.to_thread` with explicit `providers=["CPUExecutionProvider"], cuda=False`, guaranteeing `0.00 GiB` GPU VRAM (`+0.02 GiB` noise measured live on RTX 4090) and non-zero unit-normalized float32 vectors. `HashMockEmbedder` provides fast offline unit/acceptance vectors.

---

## 8. Executive Function, Goals, Actions & Atomic MCP Layer (`executive/`, `mcp/`)

### 8.1 Goal & Write-Ahead Action State Machines

```mermaid
stateDiagram-v2
    state "GoalRecord Lifecycle (CAS on goal_version)" as GoalSM {
        [*] --> active : create_goal (Restricted Context)
        active --> awaiting_worker : AckAndWorkOutput (Freeze 1-Shot Grants)
        awaiting_worker --> active : WorkerCompleted (Clarify / Follow-up)
        awaiting_worker --> active : Dropped Job / Restart (R-WK1, Version Bump)
        awaiting_worker --> awaiting_confirmation : Out-of-Grant / HIGH_RISK Proposal
        active --> awaiting_confirmation : CONFIRM_REQUIRED
        awaiting_confirmation --> active : Approved / Denied
        active --> completed : RespondOutput / Receipt Grounded
        awaiting_worker --> completed : Worker Re-Entry Completed
        active --> cancelled : CancelGoalSignal / Purge
        awaiting_worker --> cancelled : CancelGoalSignal (Aborts Slot 2!)
        awaiting_confirmation --> cancelled : Cancel / Expiry / Purge
        active --> superseded : Replaced by Newer Goal
    }

    state "ActionRecord Write-Ahead Lifecycle" as ActionSM {
        [*] --> PROPOSED : Write-Ahead Persist
        PROPOSED --> AUTHORIZED : Policy ALLOW / Approval
        PROPOSED --> DENIED : Policy DENY
        PROPOSED --> CANCELLED : Pre-Claim Cancel / Purge (0 MCP Calls!)
        AUTHORIZED --> EXECUTING : Atomic BEGIN IMMEDIATE Claim (Consumes Grant 1->0)
        AUTHORIZED --> CANCELLED : CAS / Policy / Fence Failure (0 MCP Calls!)
        EXECUTING --> SUCCEEDED : Verified MCP Receipt
        EXECUTING --> FAILED : MCP Error Receipt
        EXECUTING --> OUTCOME_UNKNOWN : Timeout / Crash / Mid-Exec Cancel -> Read-Back Reconcile
    }
```

### 8.2 Key Subsystems & Safeguards
- **Fixed Executive Prefix & Receipt-Grounded Output (`executive/planner.py`):**
  - Static persona + canonical `personal` and `home` tool schemas never reorder across turns, maximizing Slot 1 KV prefix caching.
  - `build_budgeted_user_prompt` enforces `max_input_tokens = 6500` while protecting `worker_result_block`, active goals, and current utterance from tail-slicing and keeping `<untrusted_external_data>` tags balanced.
  - `detect_ungrounded_action_claim` + `detect_ungrounded_receipt_claim` inspect active, passive (*"The front door is now unlocked."*), and sentence-start (*"Unlocked the front door!"*) clauses across **both** tool-free and tool-using turns, replacing any unverified positive write claim with deterministic `build_receipt_grounded_fallback(...)`.
- **CAS `GoalManager` (`executive/goals.py`):**
  - Every mutation uses SQLite compare-and-set (`upsert_goal_cas` on `(expected_version, allowed_statuses)`), preventing stale async tasks from resurrecting `cancelled` or `completed` goals.
  - `narrow_goal_label` monotonically narrows `visibility_constraints`, `capture_policy`, `provenance`, `context_tainted`, and `content_expires_at` when Pass-2 recall escalation or `goal_op == "continue"` introduces restricted data (deleting/wiping the SQLite `goals` row if narrowed to `NO_STORE`).
  - `GoalOps.apply_goal_ops` fails closed (`(None, False)`) if `goal_op == "continue"` targets a handle cancelled or purged mid-deliberation (`H1-P2`).
- **Linearized Dispatch Point & Durable Side-Effect Gate (`mcp/registry.py`, `sqlite_store.py::claim_action_for_execution`):**
  - Immediately before invoking any MCP write tool, `claim_action_for_execution` runs a single `BEGIN IMMEDIATE` transaction checking: (1) active goal + exact `expected_goal_version`, (2) expected action state + unique idempotency key + canonical args, (3) zero privacy fences across `[action_id, goal_id, *source_ids]` and every `bound_audience_revisions` snapshot still valid, (4) live stream admission + RBAC/ACL + risk tier + taint, (5) durable side-effect gate (`NO_STORE` writes rejected—never executed via ephemeral bookkeeping), and (6) atomic decrement of `preapproved_grants.remaining_uses` (`1 -> 0`) + transition to `EXECUTING` **before** the transaction releases for the MCP call.
- **Built-In Fast MCP Servers (`mcp/builtin_servers/`):**
  - `personal.py`: Non-backtracking $O(n)$ bounded (`<= 128` chars) `parse_reminder_time` (`P9`) and crash-recoverable `pending -> due -> delivered | failed | outcome_unknown` reminder state machine (`delivery_id`) decoupled from `SpeechStop` (`P8`).
  - `virtual_home.py`: Deterministic sandbox for lights, thermostats, locks (`HIGH_RISK_WRITE`), and alarms (`HIGH_RISK_WRITE`), updating `ObservedEntityState` and providing read-only `get_thermostat` / `get_lights` reconciliation endpoints.

---

## 9. Four-Tier 3-Time Memory, Hybrid Recall, Sleep & Privacy (`memory/`)

### 9.1 Four-Tier Memory & Separated Lineage Layout

```mermaid
flowchart TB
    subgraph T1["Tier 1: Present Working Memory (RAM + Checkpoints)"]
        WS2["WorldStateManager (WindowTurns + SituationalState + ObservedEntities)"]
    end

    subgraph T2["Tier 2: Exact Episodic Short-Term Memory (SQLite)"]
        STM2["short_term_events + stm_fts (FTS5, secure-delete=1)<br/>Raw retention: Owner=inf, Household=90d, Guest=7d, Untrusted=1d"]
    end

    subgraph T3["Tier 3: Consolidated Semantic & Episodic LTM (SQLite v7)"]
        BEL["belief_assertions + belief_assertions_vec (vec0 384-dim cosine)<br/>3-Time: source_event_time | valid_from..valid_until | recorded_at..invalidated_at<br/>Statuses: active | contested | superseded | retracted"]
        EP["ltm_episodes + ltm_episodes_fts (FTS5) + ltm_episodes_vec (vec0 384-dim)<br/>Approved LTM retention: Owner=inf, Household=365d, Guest<=7d, Untrusted<=1d"]
        ANC["source_anchors (Content-free post-STM-expiry roots for explicit forget)"]
    end

    subgraph T4["Tier 4: Separated Lineage & Audit Ledger"]
        DER2["derivation_edges (Actual / Conservative Content Dependencies)<br/>Cascades explicit forget & LTM->STM expiry"]
        EXP2["cognitive_traces + trace_context_events (Prompt Exposure Only)<br/>Wipes exposed traces WITHOUT deleting unrelated user goals"]
    end

    WS2 -->|"Persist if CapturePolicy != NO_STORE"| STM2
    STM2 -->|"Slot 2 ConsolidationDaemon<br/>(Trust-partitioned 5-10 event batch)"| BEL & EP
    STM2 -->|"Day-90 Raw STM Expiry<br/>(When authorized LTM survives)"| ANC
    STM2 & ANC & BEL & EP --> DER2
    STM2 & BEL & EP --> EXP2
```

### 9.2 SQLite `SCHEMA_VERSION = 7` Physical Store (`memory/sqlite_store.py`, `5,141` lines)
All durable state lives in **one** transactional SQLite WAL database (`16` relational tables + `2` `FTS5` virtual tables with `secure-delete=1` + `2` `sqlite-vec` `vec0` 384-dim cosine virtual tables):
- **Core Relational Tables:** `persons`, `person_identities`, `person_relationships`, `short_term_events`, `belief_assertions`, `ltm_episodes`, `source_anchors`, `derivation_edges`, `goals`, `preapproved_grants`, `action_grant_claims`, `action_records`, `pending_confirmations`, `watch_items`, `observed_entities`, `stream_situations`, `reminders`, `cognitive_traces`, `trace_context_events`.
- **`sqlite-vec` Transaction Discipline:** `vec0` tables with `TEXT PRIMARY KEY` use explicit `DELETE` + `INSERT` inside `BEGIN IMMEDIATE` transactions (avoiding `sqlite-vec 0.1.9` `INSERT OR REPLACE` constraint errors), progressive KNN oversampling (`max(limit*8, 64) -> 512 -> 4096`), and deterministic `None -> distance=1.0, score=0.0` sorting.
- **Monotonic Upserts:** `ON CONFLICT` updates on `belief_assertions` and `ltm_episodes` enforce monotonic taint OR, lowest provenance rank, `CapturePolicy` dominance, `visibility_constraints` conjunction + `_strictest_visibility_scope`, and `min(content_expires_at)`.

### 9.3 Audience-Filtered Adaptive `MemoryMerger` (`memory/merger.py`, `1,159` lines)
- Classifies queries into `exact_quote` (`60% STM / 20% Beliefs / 20% Episodes`), `factual_temporal` (`20% / 45% / 35%`), or `balanced` (`35% / 35% / 30%`) with proportional D'Hondt unused-slot redistribution.
- Fuses lexical + 384-dim vector hits via Reciprocal Rank Fusion (`RRF_K = 60`), passing `world_time_utc` and `belief_time_utc` into 3-time bi-temporal queries (`valid_from <= world_time < valid_until` AND `recorded_at <= belief_time < invalidated_at`).
- Surfaces competing beliefs with `[BELIEF][CONTESTED]`, wraps any `external_untrusted` / `context_tainted` hit in `<untrusted_external_data>...</untrusted_external_data>` (neutralizing embedded closing tags), fails closed on empty/invalid scopes or expired/fenced rows, and enforces a **hard 1-step cap** on `escalate_recall(...)` (`stance == "request_more_memory"`).

### 9.4 Trust-Partitioned Preemptible `ConsolidationDaemon` (`memory/consolidator.py`, `2,624` lines)
- Runs on `Slot 2` at lowest priority (`PRIORITY_CONSOLIDATION = 40`, Profile A `<= 6,000` input tokens). Any live perception (`submit_percept` -> `notify_live_activity()`) or `PRIORITY_WORKER` request immediately aborts the SSE stream, confirms server-side slot release, writes **zero** partial rows, and leaves `consolidated_at = NULL` for clean retry.
- **Trust-Bucket Partitioning (`D2` Defense):** Partitions unconsolidated non-`NO_STORE` STM events by `(stream_id, visibility_constraints, capture_policy, trust_bucket)` (`clean`, `tainted_trusted`, `tainted_guest`, `tainted_untrusted`) and computes `derived_label`, Decision 1 `content_expires_at`, and `DERIVATION_EDGES` conservatively across **all** events in the batch + transitive multi-hop BFS ancestors (`_list_lineage_ancestors`)—defeating forged LLM `source_indices`.
- **Decision 1 Clocks & Competing Beliefs:** Anchors LTM deadlines strictly to original `source_event_time` (`OWNER` indefinite, `HOUSEHOLD` `365d` default, `GUEST` `<= 7d`, `UNTRUSTED` / `external_untrusted` `<= 1d`). Clean temporal updates set `valid_until = new_valid_from` (`superseded`); same-time corrections set `invalidated_at = now`; contradictions or tainted updates mark beliefs `contested` and emit local-only `InternalEvent(cause="belief_conflict_detected")` after `commit_consolidation_batch` succeeds. Static RBAC/ACL tables are strictly untouchable.

### 9.5 `PrivacyManager` — Ephemeral Forget, Fixed-Point Purge & Retention Sweeps (`memory/privacy.py`, `1,288` lines; `memory/retention_sweep.py`, `2,397` lines)
- **Always-Ephemeral Forget Ingress:** `FORGET_REQUEST` utterances stay in RAM during resolution and are RAM-evicted on every branch (matched, unmatched, low-confidence, denied), never writing raw forget-command secrets to SQLite.
- **Direct-Authorship Root Authorization & Fixed-Point Closure:** `authorize_forget_roots` checks direct `speaker_person_id` / `author_person_id` / `owner_person_id` (never transitive ancestry). `purge_events` installs in-RAM **Purge Fences**, computes fixed-point closure across `derivation_edges` and FK relations (`<= 500` SQL parameter chunking), wipes/tombstones STM, FTS5, `belief_assertions`, `ltm_episodes`, `ltm_episodes_fts`, `belief_assertions_vec`, `ltm_episodes_vec`, goals, watches, reminders, confirmations, and exposed `cognitive_traces` (`trace_context_events`), converts executed allowlisted actions into content-free **Decision 2 safety stubs** (`redacted_reason="erased_source"`, exact `safe_stub_verified_resources` only when `state != FAILED`), deletes obsolete edges + orphan `source_anchors`, and verifies **`PRAGMA wal_checkpoint(TRUNCATE)` (`busy == 0`)**—leaving `0` leaked text or float32 vector bytes in `.db`, `.db-wal`, and `.db-shm`.
- **Retention Expiration (`sweep_expired_retention`):** Expires raw STM on tier clocks while preserving authorized surviving LTM + content-free `source_anchors`; cascades expiring LTM into derived STM efference copies (`H3`); sweeps ephemeral worker trace anchors (`R8`) and unexecuted untrusted proposals/confirmations (`M2-P2`). Since Phase 2 refactor C3 (`H1-P3`), goals descending from an expiring untrusted, tainted or guest root are wiped regardless of the owner's tier, or redacted in place while an independent clean commitment still refers to them; reminders and watch items descending from such a root are wiped whoever owns them; `awaiting_confirmation` goals left without confirmations are cancelled. Expired anchors of untrusted authors are processed even when their only descendants are commitments (the v5 migration marks pre-fix leftovers expired once).
- **Sweep structure (Phase 2 refactor C12):** `sweep_expired_retention` stays the public entry and runs one sweep in one `BEGIN IMMEDIATE` transaction. In `memory/retention_sweep.py`, `RetentionSweepPlanner` collects the expired roots (`SweepRoots`) and then the dependency closure and dispositions (`SweepPlan`). Planning only reads. The plan holds IDs and dispositions, plus the author, scope, timestamps and expiry that content-free anchors are written from, but no row content. It is bound to its transaction by a `SweepTransaction`. The manager then fences the plan's wiped IDs, except surviving anchors. `RetentionSweepApplier` checks that the plan belongs to this open transaction and has not been applied, then makes every write in the original order: tightened LTM expiries, lineage anchors and edges, cleared source IDs and watch labels, then the wipes, redactions, stubs, edge cleanup and orphan-anchor GC. The manager fences the GC'd anchors. After the commit, it evicts RAM, resyncs changed goals and checkpoints the WAL. Each of those steps runs even if an earlier one failed, and the first failure is re-raised (R-PC1). A busy checkpoint is reported as `incomplete_checkpoint`.
- **Purge-fence ownership (R-FN1):** `purge_events` and the sweep each hold a `_FenceClaim` on the provisional fence entries they install. `_fence_claims` counts the in-flight flows that rely on each entry, so a rollback removes an entry only when no other in-flight flow claims it. A commit, or a RAM-only `add_to_purge_fence`, makes entries permanent.

---

## 10. Isolated Async Workers & Sandboxed Worker Toolsets (`workers/`, `mcp/builtin_servers/`)

### 10.1 Async Worker Dispatch & Authoritative Re-Entry Sequence

```mermaid
sequenceDiagram
    participant User as Alice (Stream Lock Held)
    participant Eng as Engine Lanes - StanceHandlers / WorkerReentry (Slot 1)
    participant WRun as WorkerRunner (Slot 2, Priority 30)
    participant Sandbox as Isolated WorkerToolset
    participant Reg as MCPRegistry (Atomic Claim)

    User->>Eng: Untainted request -> Restricted Commitment Bundle
    Eng->>Eng: Freeze 1-shot PreApprovedAction grants + CAS goal -> awaiting_worker
    Eng-->>User: Stream AckAndWorkOutput reply & RELEASE Slot 1 + Stream Lock!
    Eng->>WRun: submit_job(job_spec, handoff_label, audience_revision)
    Note over Eng: Concurrent goals (e.g. Bob's goal_15) run freely on Slot 1!

    WRun->>Sandbox: Quarantined tool loop (web_research OR dev_tools, zero home/personal!)
    WRun->>WRun: Pop _active_handles -> Store authoritative WorkerExecutionRecord
    WRun->>Eng: Publish InternalEvent(worker_completed, job_id, goal_id, goal_version)

    Eng->>WRun: Atomic 1-shot claim_completed_job() (rejects in-flight, spoofed, replayed, fenced)
    Eng->>Eng: Verify goal==awaiting_worker, exact goal_version, unchanged audience_revision, label_not_expired
    Eng->>Eng: Re-enter Slot 1 (Research -> external_untrusted + <=1d TTL + context_tainted=True)
    Eng->>Reg: ExecuteToolsOutput (is_internal_goal_resume=True)
    Reg->>Reg: BEGIN IMMEDIATE: consume exact grant 1->0, block injected/replay/HIGH_RISK -> PendingConfirmation
    Eng-->>User: Receipt-grounded reply (or untouched CodingWorker verbatim_block)
    Note over Eng: Every exit that drops the job returns an awaiting_worker goal to active<br/>with a version bump, so a late completion cannot match (R-WK1)
```

### 10.2 Worker & Sandbox Hardening Inventory
- **`WorkerRunner` (`workers/base.py`, `1,543` lines):** Enforces static AST and runtime toolset isolation (`FORBIDDEN_WORKER_TOOLSETS = {"home", "personal"}`), Profile A admitted input budgets (`<= 10,000` research / `<= 9,500` coding minus thinking headroom), cooperative `abort_event` SSE cancellation on timeout/goal-cancel/purge-fence with `/slots` server-confirmed release, and authoritative one-shot `claim_completed_job` (`SubmittedWorkerJob` + `WorkerExecutionRecord`, ignoring mutable event-bus payload fields).
- **`ResearchWorker` (`workers/research.py`) & `ReadabilityFetchToolset` (`readability_fetch.py`, `1,331` lines):**
  - Offline fixture-backed by default (`allow_live_network = False`); pure-stdlib `html.parser` strips scripts/styles/SVG/iframes/comments.
  - Live-mode SSRF defense: blocks non-`http(s)`, credentials, localhost/single-label/homoglyph hosts, all private/loopback/link-local/CGNAT/ULA/NAT64/6to4/Teredo/non-canonical IPv4/IPv6 ranges, pins validated DNS IPs directly inside `_PinnedIPNetworkBackend` (`httpcore.AsyncConnectionPool` with TLS SNI preserved and zero second DNS lookup) across every manual redirect hop (`<= 5` hops, `<= 2 MiB`), and forces `trust_env=False` (ignoring `HTTP_PROXY`/`.netrc`).
  - Bills `<title>` + body tokens (`Decimal` `2.8 chars/token`) against `<= 2,000` tokens/page and `<= 12,000` cumulative tokens/job, and **unconditionally** stamps `provenance = "external_untrusted"`, `context_tainted = True`, and `content_expires_at <= now + 1d`.
- **`CodingWorker` (`workers/coding.py`) & `DevReadonlyToolset` (`dev_readonly.py`, `778` lines):**
  - Fails closed (`dev_root_dir_not_configured`) until an explicit workspace root is configured; step-by-step `resolve_jailed_path` resolves symlinks strictly (catching `ELOOP`), blocks `..`/absolute/symlink escapes, and blocks `.git`, `.venv`, `node_modules`, `__pycache__`, `.env*`, `*.db*`, `*.sqlite*`, `*.pem`, and `*.key` across `list_files`, `read_file`, and `search_code` (`400`-line / `64 KiB` caps, zero write or shell tools). `search_code(literal=False)` runs on RE2 (`google-re2`, linear-time, no backtracking) since Phase 2 refactor C4 (`M1-P3`); constructs RE2 lacks are rejected as `unsupported_regex_pattern`, with no fallback to CPython `re`. `search_code` and `list_files` share one 2 s deadline across the lazy directory walk and the scan, and report `truncated` when it passes (P4-4).
  - Preserves `WorkerResult.verbatim_block` character-for-character untouched through `CognitiveEngine` -> `OutputCoordinator` -> CLI/adapter without Executive paraphrasing.

---

## 11. Output Coordinator, Observability, Probes & Evaluation (`output/`, `observability/`, `probes/`, `eval/`)

- **`OutputCoordinator` (`output/coordinator.py`, `742` lines):**
  - Zero LLM calls. Binds every emission and streaming delta to `(target_stream_id, audience_revision)` and revalidates `validate_output_admission`, `label_not_expired`, and `PrivacyManager` purge fences at admission and **at every chunk boundary** (aborting mid-stream immediately if roster or capture policy changes).
  - **Per-sink release (R-OUT1).** Each `emit()` carries a `DeliveryAuthorization`: target stream, purpose (`chat`, `reminder` or `nudge`), audience revision, label, allowed scopes, source IDs and the caller's abort handle. This is a claim to validate, not a capability. The coordinator re-checks it against current fences, audience revision, expiry and the abort handle before **every** adapter sink and stream sink, so a roster or capture change between two sinks blocks the second. Content an adapter has already accepted is not recalled. Reminders and cancellation acknowledgements use their own lifecycle tokens, not an aborted turn's.
  - **Receipt cancellation (L1-P3).** After the receipt trace is recorded, the abort and fence checks run again before the receipt reply. The goal's outcome transition is a CAS from an active status, so a cancel or purge in that window is never undone.
  - Decouples `SpeechStop` (playback halt) from reminder delivery (`pending -> due -> delivered` only after sink acknowledgement, falling back to registered text/DM sinks when audio/speech playback is stopped).
  - Persists labelled efference copies (`is_efference_copy = 1`, `retention_expires_at = min(E(x))`) with classified multi-kind `DERIVATION_EDGES` (`short_term_event`, `belief_assertion`, `ltm_episode`, `source_anchor`) only when `label_permits_persistence(eff_label)` holds.
- **`CognitiveTraceStore` (`observability/trace_store.py`, `288` lines):** Records per-stage diagnostics (`stage0_pre_gate`, `stage1_micro_gate`, `stage2_full_parse`, `executive_plan`, `executive_reentry_memory`, `executive_receipt_reply`, `executive_worker_reentry`, `executive_worker_receipt_reply`) + `trace_context_events` exposure links and ephemeral worker trace anchors; opt-in dataset export (`trainable = 1 AND tombstoned_at IS NULL`) blocks `NO_STORE`, `PRIVATE_ONLY`, and unlabelled rows.
- **Hardware Probes (`probes/runner.py`, `1,337` lines, `cat-ai-probes`):** Seven live `llama-server` probes (`vram`, `logprobs`, `prefix`, `thinking`, `contention`, `kv_pool`, and Phase 2 `slot2_contention`). Measured live on RTX 4090: **`21.51 GiB / 23.99 GiB`** peak VRAM (`< 23.0 GiB` gate) with CPU `FastEmbedProvider` loaded, `80.3–86.1%` Slot 0 prefix reuse, `15.38–55.6 ms` server-confirmed SSE abort-to-slot-release, and **`35.90 / 36.83 ms`** p50/p95 Slot 0 micro-gate latency under active Slot 1 + Slot 2 contention.
- **Closed-Loop Multi-Party Evaluation (`eval/harness.py`, `eval/single_moe_baseline.py`, `cat-ai-eval`):** Replays 10 multi-party conversations (`calibration` + held-out `test` splits, ~330+ turns) in closed-loop mode (predicted `E` updates conversational latch and history, exposing cascading chatter), reporting Wilson 95% CIs (`3.50` FP/100 ambient turns `[1.50, 7.92]`, `3.45%` FN rate, `5/5` agenda catches, `0` private leaks, `0/7` Stage 0 trap failures, `3/3` bare confirms) against a fair prefix-cached single-MoE `SILENT` baseline.

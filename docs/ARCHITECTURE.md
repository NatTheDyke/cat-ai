# `cat-ai` Architecture & Normative Design Specification (v2.3)

> **Status:** Normative Design & As-Built Architecture Specification (`v2.3`, Phase 0–2 + Dynamic Pooled Resource Scheduler + Phase 3.3 Local Audio Pipeline `A0`–`A3` implemented, `SCHEMA_VERSION = 8`)
> **Hardware Target:** NVIDIA RTX 4090 (`24.00 GiB` VRAM) — **Profile A** (default: `profile_a_4090_glimmer`, with `profile_a_4090_moe` for `Qwen3-30B-A3B-Q4_K_M` via `--profile`) runs `Muse-Glimmer-1.5-30B` + `DFlash-2` speculative decoding on a single `llama-server` process (`--kv-unified --cache-ram 0 --no-context-shift`, 3 pooled slots, `131,072` `q4_1` unified KV pool) dynamically scheduled by `InferenceQueue` on top of the generic multi-resource `PriorityResourceAllocator` (with `scheduler_mode: "legacy_pinned"` retained as a safety-preserving fixed-slot rollback over the same hardened lifecycle engine), while local audio workloads (`A0`–`A3`) run CPU-first over dedicated audio pool pairs on the same `PriorityResourceAllocator`; **Profile B (Dual-GPU: RTX 4090 + RTX 5070 `12 GiB`, Milestones `A4`–`A6`)** follows controlled single-variable offload—moving STT onto GPU 1 first (`A4`), benchmarking TTS/DFlash/layer-split/quiet-bursting independently (`A5`), and adding Glimmer's `mmproj` vision projector in `A6`.
> **Stack:** Python `>=3.12`, `asyncio`, `Pydantic v2` (`FrozenModel` with `frozen=True, extra="forbid"`, `AwareDatetime`), SQLite (`WAL` + `PRAGMA secure_delete=ON` + `FTS5` + `sqlite-vec`), `fastembed` (`BAAI/bge-small-en-v1.5` CPU ONNX, `0.00 GiB` VRAM), `httpx`, `google-re2`

---

## Table of Contents & v2.3 Section Cross-Reference

Sections 1–5 follow the `doc-suite` architecture standard for fast orientation; Sections 6–14 preserve every normative specification, schema, security/privacy invariant, state machine, failure matrix, acceptance gate (`P1`–`P12`), and scope guardrail referenced across `src/cat_ai/*` and `config/*.yaml`.

| Section | Title | Legacy `ARCHITECTURE.md` Mapping |
| :--- | :--- | :--- |
| **[§1](#1-system-overview--core-principles)** | System Overview, Seven Non-Negotiable Principles & Empirical Grounding | Legacy `§1.1–1.3` |
| **[§2](#2-component-diagram--interaction-topologies)** | Component Diagram & Cognitive Sequence Scenarios (`A`, `B`, `C`) | Legacy `§2`, `§3.1–3.3` |
| **[§3](#3-directory--module-map)** | Directory, Package & Verified File Map | Legacy `§12` (corrected to as-built) |
| **[§4](#4-core-data-flows)** | Core Execution Data Flows (Foreground/MCP, Slot 2 Workers, Purge/Sweep) | Legacy `§2`, `§3`, `§6–9` |
| **[§5](#5-key-architectural-decisions--trade-offs)** | Key Architectural Decisions & Trade-offs | Legacy `§1.2–1.3`, `§4`, `§6`, `§7`, `§9` |
| **[§6](#6-local-compute-exact-gib-vram-ledger--llamacpp-runtime)** | Local Compute, Exact GiB VRAM Ledger, Profiles A/B & 7 Hardware Probes | Legacy `§4.1–4.3` |
| **[§7](#7-canonical-frozen-data-contracts-pydantic-v2)** | Canonical Frozen Data Contracts (`Pydantic v2`, `src/cat_ai/schemas/`) | Legacy `§5.1–5.3` |
| **[§8](#8-security-information-flow-algebra--atomic-authorization)** | Security, `InformationLabel` Algebra, Stream Predicates & 3-Question Dispatch | Legacy `§6.1–6.4` |
| **[§9](#9-four-tier-3-time-memory-sqlite-v8-schema--privacy)** | Four-Tier 3-Time Memory, SQLite `SCHEMA_VERSION = 8` ER Schema & Privacy | Legacy `§7.1–7.3` |
| **[§10](#10-three-stage-perception-state-machines-executive-workers--output)** | 3-Stage Perception, State Machines, Executive, Workers & `OutputCoordinator` | Legacy `§8.1–8.3`, `§9` |
| **[§11](#11-multi-modal-extensibility-text-first--audio--vision)** | Multi-Modal Extensibility (`v1` Text -> `v2` Audio -> `v3` Vision) | Legacy `§10` |
| **[§12](#12-failure-modes--resilience-matrix)** | Failure Modes & Resilience Matrix | Legacy `§11` |
| **[§13](#13-evaluation-first-phased-roadmap--acceptance-gates-p1p12)** | Evaluation-First Phased Roadmap & Acceptance Gates (`P1`–`P12`, Phase 2–3) | Legacy `§13` |
| **[§14](#14-explicitly-deferred--non-goals-scope-creep-guardrails)** | Explicitly Deferred / Non-Goals (Scope-Creep Guardrails) | Legacy `§14` |

---

## 1. System Overview & Core Principles

`cat-ai` is a continuously stateful local cognitive AI companion that separates deterministic present-tense state (`WorldState`, `AttentionAgenda`) and code-enforced information-flow control (`InformationLabel`) from LLM perception, planning, and sleep-time consolidation. Its runtime splits stimuli across a `< 1 ms` zero-LLM deterministic control plane (barge-in `SpeechStop`, scoped `LocalPlaybackInterruptSignal`, goal cancellation, exact unique `PendingConfirmation` replies, ephemeral forget) and a per-stream serialized cognitive plane backed by a single transactional SQLite WAL store (`SCHEMA_VERSION = 8` with `FTS5` and `sqlite-vec`), complemented by a four-plane CPU-first local audio stack (`src/cat_ai/audio/`, Milestones `A0`–`A3`) and a separate owner-only (`0o600`) voiceprint template store. Key external dependencies are a local `llama-server` (`llama.cpp`) serving `Muse-Glimmer-1.5-30B` + `DFlash-2` (default `profile_a_4090_glimmer`, or `Qwen3-30B-A3B` via `--profile profile_a_4090_moe`) across three dynamically pooled unified-KV slots brokered by `InferenceQueue` over a domain-agnostic `PriorityResourceAllocator`, CPU-only ONNX `fastembed` (`BAAI/bge-small-en-v1.5`, 384-dim) for zero-VRAM embeddings, and `google-re2` for linear-time sandboxed worker regex search.

### 1.1 Seven Non-Negotiable Principles

1. **Represent the Present Separately from the Past — With Runtime Labels:** Current circumstances (`WorldState`: audience presence, monotonic `audience_revision`, `ObservedEntityState`, active goals, open actions, pending confirmations, and labelled 8-turn RAM windows) are maintained deterministically in Python and checkpointed to SQLite rather than reconstructed from episodic transcripts. Private and ephemeral (`NO_STORE` / `PRIVATE_ONLY`) data stays explicitly stamped with `InformationLabel` in RAM so confidentiality, taint, and retention survive prompt composition and streaming.
2. **Passive-First, Commitment-Guided Attention:** The system defaults to silence on ambient multi-party speech, while active commitments populate a hard-capped (`<= 12`) `AttentionAgenda` steering Stage 1 perception. Private `WatchItem`s match inside an isolated private lane and deliver private DM nudges (`dm:<owner>`) without leaking into shared-room traces, KV reuse, or speech.
3. **Modality-Agnostic Core (Text-First, Voice/Vision-Ready):** Sensory adapters emit canonical `Percept`s; internal wakeups emit rate-limited typed `InternalEvent`s. Text interfaces remain permanent first-class channels alongside future audio/vision adapters.
4. **Separate Capabilities (MCP) from Cognitive Modes (Models):** Fast low-noise integrations (`personal`, `home`) are mounted permanently in the Executive's fixed cached prefix (`id_slot=1`), whereas high-volume or untrusted toolsets (`web_research`, `dev_tools`) run strictly inside quarantined async cognitive workers (`research`, `coding`) on `id_slot=2`.
5. **Enforce Information Flow, Verified Admission, Linearized Dispatch, Lineage Separation, and Truthful Outcomes in Code:** Stream admission is verified before Stage 0 or context assembly; every write atomically claims authorization and consumes bounded `PreApprovedAction` grants inside a `BEGIN IMMEDIATE` SQLite CAS transaction (`claim_action_for_execution`) with a durable side-effect gate rejecting `NO_STORE` writes; prompt exposure (`trace_context_events`), content dependency (`derivation_edges`), control authority, and retention clocks are strictly separated; playback (`SpeechStop`) is decoupled from reminder delivery state; and replies never make unverified positive action claims.
6. **Real Hardware Physics & Runtime Admission Discipline:** Binary GiB VRAM budgets, slot + KV resource conservation (`PriorityResourceAllocator`), dynamic soft-affinity slot scheduling with disjoint `SchedulingClass` reserves (`PERCEPTION`, unified `EXECUTIVE` across priorities `18/20/22`), strict live full-rendered `/apply-template` + `/tokenize` admission, transition-peak KV accounting, 2-pass thinking caps, 5-checkpoint `ContextValidationStamp` invalidation, and backend-confirmed `POST /slots/:id?action=erase` + `/slots` release verification (with `ambiguous_remote_op` quarantine fencing) are enforced in code rather than left to static token arithmetic.
7. **Evaluation-First & Scope-Disciplined:** Measure real GPU contention and run closed-loop multi-party conversation replay (`cat-ai-eval`, Wilson 95% CIs, Cohen's $\kappa$) against a fair prefix-cached single-MoE baseline first, treating Stage 1 thresholds as provisional until expanded on live traces and enforcing explicit non-goals (§14).

### 1.2 Empirical Literature Grounding

| Research / Engineering Source | Verified Finding / Observation | Concrete Safeguard in `cat-ai` |
| :--- | :--- | :--- |
| **MAST** (*Why Do Multi-Agent LLM Systems Fail?*, UC Berkeley) | 14-mode failure taxonomy dominated by coordination drift, handoff context loss, and missing verification. | Centralized Executive, bounded isolated workers, durable `ActionRecord` receipts, and single-MoE baseline A/B evaluation. |
| **Google Research / DeepMind / MIT** (*Towards a Science of Scaling Agent Systems*, 2025–2026) | Uncoordinated swarms amplified errors `17.2x` vs. `4.4x` for centralized orchestrators; sequential chains degraded planning `-39%` to `-70%`. | Single Executive owns conversation and fast MCPs (`streamable_reply`, `execute_tools`); workers run only parallelizable/quarantined subtasks. |
| **Cognition** (*Don't Build Multi-Agents*, 2025) | Parallel conflicting writers corrupt implicit shared state; isolated read-only sub-agents succeed reliably. | `ResearchWorker` and `CodingWorker` have zero write tools and zero SQLite/fast-MCP access, returning structured `WorkerResult`s to the Executive. |
| **Tam et al.** (*Let Me Speak Freely?*, EMNLP) & **`llama.cpp` engineering** | Token-1 hard JSON grammars degrade reasoning, and `llama-server` `json_schema` masks from token 1 (colliding with `<think>`). | Non-thinking 1-token/JSON for Stage 1/2; unified 2-pass `<think>` stream + `/apply-template` assistant prefill + `/completion` GBNF for Slot 1/2. |
| **Multi-Party Addressee Studies** & **CHI 2025** (*Inner Thoughts*) | ~80% of multi-party turns omit explicit addressees; ambient bots suffer null-addressee bias or intrusive chatter. | 8-turn adjacency window + `AttentionAgenda` + calibrated pre-sampling logprobs evaluated via false interruptions per 100 ambient turns (95% CI). |
| **LongMemEval / LoCoMo third-party audits** | Lossy write-time summarization drops exact details and self-editing LLMs drift over time. | Exact raw STM + `FTS5` archive retained alongside bi-temporal 3-time `belief_assertions` and `ltm_episodes` (`sqlite-vec` + `FTS5`). |
| **Letta** (*Sleep-Time Compute*, 2025) & **NVIDIA** (*SLMs for Agentic AI*, 2025) | Background consolidation removes live-path latency; domain traces enable targeted Phase 3 specialization. | SSE-preemptible Slot 2 micro-batch `ConsolidationDaemon` (`5..10` events) + opt-in `trainable=1` non-tombstoned trace export. |

---

## 2. Component Diagram & Interaction Topologies

### 2.1 System & Runtime Component Topology

```mermaid
flowchart TD
    subgraph Ingress["Ingress, Local Audio Plane & Bootstrap"]
        CLI["main.py / sensory/text_sim.py"]
        AUDIO["audio/ (RealtimeAudioSeam, AudioRoomAdapter, AudioOutputSink, AudioResourceManager)"]
        BUS["bus/event_bus.py (Percepts, Control, LocalPlaybackInterrupt, InternalEvents)"]
    end

    subgraph Core["Facade, Composition & Turn Control (src/cat_ai/runtime/)"]
        ENG["engine.py (CognitiveEngine Facade & RAM Eviction)"]
        WIRE["wiring.py (EngineComponents Built Once)"]
        TC["turn_control.py (TurnControl Locks, Aborts, Tasks)"]
    end

    subgraph Lanes["Turn Lanes & Shared Services (Never Import CognitiveEngine)"]
        CTRL["control_lane.py (Stage 0 Shortcuts & Interrupts)"]
        PTURN["perception_turn.py + private_watch_lane.py"]
        ETURN["executive_turn.py + deliberation.py + goal_context.py"]
        STANCE["stance_handlers.py + goal_ops.py"]
        WRE["worker_reentry.py (1-Shot Claim & 4-Phase Re-Entry)"]
        FGT["forget_flow.py (Always-Ephemeral Erasure)"]
    end

    subgraph Domain["Perception, Security, State, Executive & Workers"]
        PERC["perception/ (identity, pre_gate, micro_gate, full_parser)"]
        SEC["security/ (policy, context_assembler, commitment/efference labels)"]
        STATE["state/ (world_state, attention_agenda)"]
        EXEC["executive/ (planner, goals, actions, tool_outcomes)"]
        MCP["mcp/registry.py + builtin_servers/ (personal, virtual_home)"]
        WRK["workers/ (WorkerRunner, ResearchWorker, CodingWorker)"]
        WTOOLS["mcp/builtin_servers/ (readability_fetch, dev_readonly)"]
        OUT["output/coordinator.py (Chunk Stream, DeliveryAuthorization & PlaybackTicket)"]
    end

    subgraph Storage["Memory, Privacy & External Compute"]
        MEM["memory/ (merger, consolidator, privacy, retention_sweep)"]
        DB[("SQLite WAL v8 (sqlite_store.py: 19 Tables + 2 FTS5 + 2 vec0)")]
        VPDB[("VoiceTemplateStore (0o600 SQLite, Normalized Templates Only)")]
        EMB["runtime/embeddings.py (CPU ONNX FastEmbed 384-dim)"]
        IQ["runtime/resource_allocator.py -> inference_queue.py + llama_client.py + json_streamer.py"]
        LLAMA["llama-server (Unified-KV Pool: Dynamic Soft-Affinity Slots 0..2, --cache-ram 0)"]
    end

    CLI --> BUS --> ENG
    AUDIO --> BUS
    AUDIO --> IQ
    AUDIO --> VPDB
    OUT -->|"PlaybackTicket / playback_epoch"| AUDIO
    ENG --> WIRE & TC
    ENG --> CTRL & PTURN & ETURN & STANCE & WRE & FGT
    CTRL --> MCP & WRK & OUT
    PTURN --> PERC & SEC & STATE & FGT
    ETURN --> SEC & STATE & MEM & EXEC & OUT
    STANCE --> EXEC & MCP & WRK & OUT
    WRE --> WRK & SEC & EXEC & MCP & OUT
    WRK --> WTOOLS
    WRK -->|"InternalEvent(worker_completed)"| BUS
    FGT --> MEM
    PERC & EXEC & WRK & MEM --> IQ --> LLAMA
    MEM --> EMB
    STATE & EXEC & MCP & MEM & OUT --> DB
```

### 2.2 Cognitive Control Sequence Scenarios

#### Scenario A — Ambient Shared Room + Isolated Private `WatchItem` DM Nudge

```mermaid
sequenceDiagram
    participant Room as Shared Room (Alice + Bob)
    participant Pre as PerceptionTurn.admit + Stage 0
    participant Slot0 as MicroGate / FullParser (Slot 0)
    participant PWL as PrivateWatchLane + Executive (Slot 1)
    participant DM as Private DM Stream (dm:alice)

    Note over Slot0: WatchItem(owner=alice, visibility_scope="private:alice", delivery_policy="private_dm_only")
    Room->>Pre: Alice -> Bob: "Did you grab oat milk?"
    Pre->>Slot0: Isolated private-aware check (id_slot=0, max_tokens=1, temp=1.0)
    Slot0-->>Pre: decision="S" -> SILENT (zero private fields on shared-room row)

    Room->>Pre: Alice -> Bob: "Let's go out for drinks Wednesday evening!"
    Pre->>Slot0: Stage 1 -> Stage 2 match on private watch handle
    Note over Pre,Slot0: Evict Slot 0 cache; shared-room parsed_json & Stage 2 trace NOT persisted
    Pre->>PWL: Rebuild clean owner-authorized ContextBundle (dm:alice)
    PWL-->>DM: Private DM nudge to Alice (shared room stays completely silent)
```

#### Scenario B — One-Shot `PreApprovedAction` Grants, Concurrent Goals & Atomic `BEGIN IMMEDIATE` Dispatch

```mermaid
sequenceDiagram
    participant Alice as Alice (owner)
    participant Bob as Bob (household)
    participant Exec as Executive Lanes (Slot 1)
    participant Reg as MCPRegistry + SQLite CAS
    participant Res as ResearchWorker (Slot 2)
    participant Out as OutputCoordinator

    Alice->>Exec: "Will it freeze tonight? If so remind me at 6pm to drip pipes and set living room heat to 70."
    Exec->>Reg: Restricted commitment bundle -> goal_14 (v1, 1-shot PreApprovedAction grants remaining_uses=1)
    Exec-->>Out: stance="ack_and_work" -> Stream ack & release stream lock + Slot 1
    Exec->>Res: WorkerRunner.submit_job (goal_14, v1, id_slot=2, Priority 30)

    Bob->>Exec: "@cat what's 17 * 24?" (interleaved while goal_14 researches on Slot 2)
    Exec-->>Out: goal_15 (v1) -> stance="respond" -> "408."

    Res-->>Exec: InternalEvent(worker_completed, goal_14, v1, provenance="external_untrusted")
    Exec->>Exec: WorkerReentry 1-shot claim_completed_job (context_tainted=True)
    Exec->>Reg: ExecuteToolsOutput -> pre-approved reminder + set_thermostat(living_room, 70)
    Reg->>Reg: BEGIN IMMEDIATE claim_action_for_execution: verify RBAC/ACL/fence/version + consume grant 1->0
    Note over Reg: Any replay or injected out-of-grant / HIGH_RISK call -> CONFIRM_REQUIRED or DENY
    Reg-->>Exec: Validated ActionRecord receipts
    Exec-->>Out: Receipt-grounded reply to Alice
```

#### Scenario C — Non-Blocking Stage 0 Barge-In, Cancel/Claim Serialization & `OutcomeUnknown` Reconciliation

```mermaid
sequenceDiagram
    participant Alice as Alice (owner)
    participant Ctrl as ControlLane (<1ms, Non-Blocking)
    participant Reg as GoalManager + ActionLedger + Home MCP
    participant Out as OutputCoordinator

    Note over Reg: goal_14 (Alice, set_thermostat EXECUTING -> timeout -> OUTCOME_UNKNOWN) & goal_15 (Bob, active)
    Alice->>Ctrl: "@cat hold on, quiet" (processed mid-decode without waiting on stream_lock)
    Ctrl->>Out: SpeechStopSignal (halts playback only; goals & due reminders preserved)

    Alice->>Ctrl: "@cat never mind, cancel that"
    Ctrl->>Reg: CancelGoalSignal(scope="most_recent_owned") -> CAS goal_14 v1->v2 (cancelled), abort SSE, Bob's goal_15 untouched
    Reg->>Reg: Pre-claim actions cancelled (0 MCP calls); post-claim OUTCOME_UNKNOWN reconciled via home.get_thermostat
    Ctrl-->>Out: Truthful state report reflecting reconciled ObservedEntityState
```

---

## 3. Directory & Module Map

### 3.1 Package Responsibility Table

| Path | Single Responsibility |
| :--- | :--- |
| `config/` | Declarative YAML configs for hardware/slot profiles (`models.yaml`), Stage 0/1 salience gates (`salience.yaml`), static RBAC/ACLs/retention (`security.yaml`), disjoint MCP toolset mounts (`mcp_servers.yaml`), and fail-closed local audio pipeline & allocator settings (`audio.yaml`). |
| `src/cat_ai/config.py` | Frozen Pydantic v2 configuration loader (`load_config`), KV budget helpers, `llama-server` argv builder, audio pool feasibility validators, and Executive/Worker toolset isolation validator. |
| `src/cat_ai/main.py` | Async runtime bootstrap (`build_engine`, `run_runtime`, `cli_main`) managing `SIGINT`/`SIGTERM` and guaranteed `CognitiveEngine.close()` teardown. |
| `src/cat_ai/schemas/` | Immutable `FrozenModel` (`frozen=True, extra="forbid"`) contracts: labels/bundles/identity basis (`common.py`), percepts/parses (`perception.py`), present state including `physical_audience_unverified` (`state.py`), and discriminated-union `ExecutiveLLMOutput`, goals, grants, and actions (`executive.py`). |
| `src/cat_ai/bus/` | Typed async pub/sub `EventBus` (`event_bus.py`) separating `Percept`s, `SpeechStopSignal`/`LocalPlaybackInterruptSignal`/`CancelGoalSignal` controls, and rate-limited `InternalEvent` wakeups. |
| `src/cat_ai/sensory/` | Concurrent multi-speaker room and private-DM CLI simulator (`text_sim.py`, `cat-ai-sim`) dispatching non-blocking inputs via `CognitiveEngine.submit_percept`. |
| `src/cat_ai/audio/` | Four-plane local audio pipeline (`A0`–`A3`): immutable utterance/playback types (`types.py`), preallocated SPSC capture & epoch-gated playback rings (`ring_buffer.py`), host resampler (`resampler.py`), verified-AEC / half-duplex / PTT gate (`aec_gate.py`), CPU VAD & two-stage barge-in endpointer (`vad.py`), fake-clock device protocols (`devices.py`), real-time seam (`realtime_seam.py`), admin-only `0o600` voiceprint template store & `cat-ai-voice-enroll` CLI (`enrollment.py`), pluggable STT/speaker-ID/TTS engines (`engines.py`), finalized-only revocable `AudioOutputSink` (`output_sink.py`), `AudioRoomAdapter` (`room_adapter.py`), and `PriorityResourceAllocator` audio pool adapter with bounded single-worker native executors (`allocator.py`). |
| `src/cat_ai/perception/` | Deterministic `IdentityResolver` & process-local `AudioIngressVerifier` (`identity.py`), `< 1 ms` Stage 0 shortcuts, spoken wake-phrase normalization, and latch (`pre_gate.py`), Slot 0 1-token `S/N/E` logprob gate (`micro_gate.py`), and suffix-extended Stage 2 parser (`full_parser.py`). |
| `src/cat_ai/security/` | Pure deterministic stream admission, 3-question RBAC/ACL policy, and taint tracking (`policy.py`), 5-axis `InformationLabel` lattice and `ContextBundle` assembly (`context_assembler.py`), commitment grounding (`commitment_labels.py`), and bounded efference inheritance (`efference_labels.py`). |
| `src/cat_ai/state/` | Present-tense `WorldStateManager` (`world_state.py`: labelled 8-turn windows, `audience_revision`, cascading RAM eviction) and locked priority-preserving `AttentionAgendaManager` (`attention_agenda.py`, `<= 12` `WatchItem`s). |
| `src/cat_ai/runtime/` | `CognitiveEngine` facade (`engine.py`), one-shot composition (`wiring.py`), lock/abort registries (`turn_control.py`), value types (`turn_types.py`), turn lanes (`control_lane.py`, `perception_turn.py`, `private_watch_lane.py`, `executive_turn.py`, `stance_handlers.py`, `worker_reentry.py`, `forget_flow.py`), shared services (`deliberation.py`, `goal_context.py`, `goal_ops.py`), generic multi-pool `PriorityResourceAllocator` (`resource_allocator.py`), LLM scheduler adapter (`inference_queue.py`), 2-pass `llama-server` client (`llama_client.py`), stream-safe JSON delta extractor (`json_streamer.py`), and CPU ONNX embedder (`embeddings.py`). |
| `src/cat_ai/executive/` | Fixed-prefix prompt builder & ungrounded-claim guard (`planner.py`), CAS `GoalManager` & `PreApprovedAction` grants (`goals.py`), write-ahead `ActionLedger` (`actions.py`), and batch outcome/label helpers (`tool_outcomes.py`). |
| `src/cat_ai/mcp/` | Policy-gated fast-tool gateway (`registry.py`) and built-in servers: crash-recoverable reminders (`personal.py`), virtual smart home (`virtual_home.py`), and worker-only sandboxes (`readability_fetch.py`, `dev_readonly.py`). |
| `src/cat_ai/workers/` | Isolated Slot 2 `WorkerRunner` with one-shot job claims (`base.py`), `external_untrusted` `ResearchWorker` (`research.py`), and read-only `CodingWorker` preserving untouched `verbatim_block` outputs (`coding.py`). |
| `src/cat_ai/memory/` | Unified SQLite v8 WAL store (`sqlite_store.py`), adaptive bi-temporal RRF `MemoryMerger` (`merger.py`), preemptible Slot 2 trust-partitioned `ConsolidationDaemon` (`consolidator.py`), cascading `PrivacyManager` (`privacy.py`), and transaction-bound sweep planner/applier (`retention_sweep.py`). |
| `src/cat_ai/output/` | Zero-LLM `OutputCoordinator` (`coordinator.py`) enforcing per-sink `DeliveryAuthorization`, revocable `PlaybackTicket` / `PlaybackAck` / `playback_epoch` acoustic delivery, chunk-boundary `audience_revision` and fence checks, `SpeechStop` separation, and efference lineage. |
| `src/cat_ai/observability/` | Standalone SQLite `CognitiveTraceStore` (`trace_store.py`) supporting `CapturePolicy`-gated trace writes, tombstoning, and opt-in `trainable=1` export. |
| `src/cat_ai/probes/` | Seven live `llama-server` / RTX 4090 hardware & contention probes (`runner.py`, `cat-ai-probes`). |
| `src/cat_ai/eval/` | Closed-loop and teacher-forced multi-party replay harness (`harness.py`, `cat-ai-eval`) and baseline runners (`single_moe_baseline.py`). |
| `tests/` | Offline unit, C0–C14 characterization/refactor, Pass 1–5 security/privacy regression, and Phase 1/2 acceptance suites plus `tests/eval_conversations/{calibration,test}/` JSONL benchmarks. |
| `tools/` | CPython 3.14+ `sys.monitoring` branch-arm coverage plugin (`branch_coverage.py`) and trap-guarded live GPU verification runner (`live_gate.sh`). |

### 3.2 As-Built Repository Layout

```text
cat-ai/
├── pyproject.toml
├── config/
│   ├── audio.yaml                   # Fail-closed local audio pipeline, AEC gate, room privacy & allocator budgets
│   ├── models.yaml                  # Profile A (Glimmer+DFlash default / Qwen3 MoE) + embeddings & consolidation
│   ├── mcp_servers.yaml             # Disjoint executive_fixed_toolsets vs. worker_toolsets + worker_sandbox
│   ├── security.yaml                # Static RBAC, resource_acls, risk floors, Decision 1/2 retention & stubs
│   └── salience.yaml                # Assistant names, spoken wake phrases, Stage 0 latch, Stage 1 logprob cutoffs
├── src/cat_ai/
│   ├── __init__.py
│   ├── config.py
│   ├── main.py
│   ├── audio/
│   │   ├── {types.py,ring_buffer.py,resampler.py,aec_gate.py,vad.py,devices.py}
│   │   └── {realtime_seam.py,enrollment.py,engines.py,output_sink.py,room_adapter.py,allocator.py}
│   ├── bus/event_bus.py
│   ├── eval/{harness.py,single_moe_baseline.py}
│   ├── executive/{actions.py,goals.py,planner.py,tool_outcomes.py}
│   ├── mcp/
│   │   ├── registry.py
│   │   └── builtin_servers/{dev_readonly.py,personal.py,readability_fetch.py,virtual_home.py}
│   ├── memory/{consolidator.py,merger.py,privacy.py,retention_sweep.py,sqlite_store.py}
│   ├── observability/trace_store.py
│   ├── output/coordinator.py
│   ├── perception/{full_parser.py,identity.py,micro_gate.py,pre_gate.py}
│   ├── probes/runner.py
│   ├── runtime/
│   │   ├── {engine.py,wiring.py,turn_control.py,turn_types.py}
│   │   ├── {control_lane.py,perception_turn.py,private_watch_lane.py,forget_flow.py}
│   │   ├── {executive_turn.py,stance_handlers.py,worker_reentry.py}
│   │   ├── {deliberation.py,goal_context.py,goal_ops.py}
│   │   └── {embeddings.py,inference_queue.py,json_streamer.py,llama_client.py,resource_allocator.py}
│   ├── schemas/{common.py,executive.py,perception.py,state.py}
│   ├── security/{commitment_labels.py,context_assembler.py,efference_labels.py,policy.py}
│   ├── sensory/text_sim.py
│   ├── state/{attention_agenda.py,world_state.py}
│   └── workers/{base.py,coding.py,research.py}
├── tests/
│   ├── eval_conversations/{calibration,test}/
│   ├── golden/c0_turn_prompts.json
│   └── test_*.py
└── tools/{branch_coverage.py,live_gate.sh}
```

---

## 4. Core Data Flows

### 4.1 Foreground Percept Lifecycle, Dual-Plane Routing & Direct MCP Tool Dispatch

1. **Non-Blocking Ingress (`src/cat_ai/runtime/engine.py`):** `CognitiveEngine.submit_percept` calls `ConsolidationDaemon.notify_live_activity()`, resolves speaker identity via `IdentityResolver.resolve` (`src/cat_ai/perception/identity.py`), and checks `is_sender_admitted_for_turn` (`src/cat_ai/security/policy.py`). Unadmitted closed-stream senders return immediately with zero SQLite or RAM writes.
2. **Fast Control Plane vs. Stream Lock (`src/cat_ai/runtime/control_lane.py`, `turn_control.py`):** `ControlLane.evaluate_stage0` runs `< 1 ms` checks (`evaluate_pre_gate` in `src/cat_ai/perception/pre_gate.py`). Verified `speech_stop`, `cancel_goal`, or unique exact `confirmation_reply` turns matching `ControlLane.is_fast_control` execute `CognitiveEngine.handle_percept` immediately without waiting on `TurnControl.stream_lock(stream_id)`, aborting active SSE decodes mid-flight; addressed forget candidates also abort in-flight stream turns before queueing on `stream_lock`.
3. **Admission, Label Stamp & Capture (`src/cat_ai/runtime/perception_turn.py`):** `PerceptionTurn.admit` computes effective `CapturePolicy`, audience-allowed visibility scopes, retention deadline, and `InformationLabel`, filtering the 8-turn `WorldStateManager` window by target audience. `PerceptionTurn.capture` records the `WindowTurn` and `short_term_events` row unless held by `is_forget_candidate` (deferred until Stage 2 rules out `FORGET_REQUEST`) or `CapturePolicy.NO_STORE`.
4. **Dynamic Soft-Affinity Perception & Private Watch Isolation (`src/cat_ai/runtime/perception_turn.py`, `private_watch_lane.py`):** Inside one `InferenceQueue.slot_session(id_slot=None, preferred_slot=0, priority=PRIORITY_PERCEPTION)` reservation backed by `PriorityResourceAllocator` (`SchedulingClass.PERCEPTION`), ambient turns run `MicroGate.evaluate` (`1` token, `temperature=1.0` pre-sampling `S/N/E` logprobs + `candidate_mass` in `src/cat_ai/perception/micro_gate.py`). Decisions `N` or `E` suffix-extend the exact assigned `slot_res.id_slot` prefix via `FullParser.parse` (`src/cat_ai/perception/full_parser.py`)—automatically failing over to a healthy sibling slot if preferred Slot 0 is quarantined while preserving Stage 1 -> Stage 2 continuity. If an unaddressed shared-room turn matches only `private_dm_only` `WatchItem`s, the used slot's resident cache is confirmed-erased (`POST /slots/:id?action=erase`) and `PrivateWatchLane.handle_ambient` rebuilds a clean owner-scoped `ContextBundle` targeting `dm:<owner>`.
5. **Elastic Executive Recall, Coherent Post-Trim Attribution & Bounded Escalation (`src/cat_ai/runtime/executive_turn.py`, `deliberation.py`):** `ExecutiveTurn.first_pass` consults `InferenceQueue.plan_input_budget` to size bi-temporal hybrid recall elastically (`MemoryMerger.recall` in `src/cat_ai/memory/merger.py`), renders admitted labelled goals/confirmations via `GoalContextRenderer`, assembles a `ContextBundle` (`assemble_context_bundle`), and calls `ExecutiveDeliberation.deliberate` (priority `20` for Pass 1, `18` for continuations/receipts/escalations/isolation, `22` for worker re-entry & private watch nudges—all unified under `SchedulingClass.EXECUTIVE`). Before HTTP dispatch, live calls compute exact rendered tokens via `/apply-template` + `/tokenize` (failing closed on `TokenizationUnavailableError`), re-trim tail recall/history to the actual elastic grant if tightened under contention, align `ContextBundle` labels and `trace_context_events` strictly to retained prompt fragments, and enforce 5-checkpoint `ContextValidationStamp` revalidation (birth epoch never refreshed across queue, grant, dispatch, Pass 2, or release). `LlamaServerClient.chat_complete_with_thinking_cap` runs Pass 1 `<think>` and Pass 2 `/apply-template` + `/completion` on the exact assigned `slot_res.id_slot` (stepping down `complex -> tool_simple -> trivial` under degraded pool headroom rather than failing). `ExecutiveTurn.resolve_commitment` isolates durable commitments via `build_restricted_commitment_bundle` and `resolve_commitment_label`; `ExecutiveTurn.second_pass` allows at most one `escalate_think` or `request_more_memory` pass (using `preemption_preference="prefer_full"` on recall escalation).
6. **Atomic Dispatch & Receipt-Grounded Output (`src/cat_ai/runtime/stance_handlers.py`, `src/cat_ai/mcp/registry.py`, `src/cat_ai/output/coordinator.py`):** On `ExecuteToolsOutput`, `StanceHandlers.execute_tools_and_reply` refreshes live `GoalRecord` state before each call and invokes `MCPRegistry.execute_call`. Write tools write-ahead an `ActionRecord` (`ActionLedger` in `src/cat_ai/executive/actions.py`) and run `SqliteCognitiveStore.claim_action_for_execution` (`src/cat_ai/memory/sqlite_store.py`) inside one `BEGIN IMMEDIATE` transaction—verifying goal CAS version, zero purge fences, unchanged `audience_revision`, live RBAC/ACL on Python-derived `derive_target_resource`, `CapturePolicy != NO_STORE`, and atomic `PreApprovedAction.remaining_uses` (`1 -> 0`) consumption—before calling `PersonalMcpServer` or `VirtualHomeMcpServer`. Admitted receipt labels fold via `fold_result_labels` (`src/cat_ai/executive/tool_outcomes.py`), receipts re-enter `ExecutiveDeliberation.deliberate`, ungrounded claims are replaced by `build_receipt_grounded_fallback` (`src/cat_ai/executive/planner.py`), and `OutputCoordinator.emit` re-validates `DeliveryAuthorization` per sink before persisting labelled efference copies and `derivation_edges`.

### 4.2 Async Slot 2 Worker Handoff & Tainted Re-Entry

1. **Goal CAS & Handoff (`src/cat_ai/runtime/stance_handlers.py`, `src/cat_ai/executive/goals.py`):** `StanceHandlers.hand_off_to_workers` CAS-transitions `GoalRecord` to `awaiting_worker` (freezing untainted one-shot `PreApprovedAction` grants bound to `(goal_id, goal_version)`), emits the `AckAndWorkOutput` acknowledgment, re-checks abort and purge fences, submits jobs via `WorkerRunner.submit_job` (`src/cat_ai/workers/base.py`), and releases `stream_lock` and `id_slot=1`.
2. **Quarantined Dynamic-Pool Worker Execution (`src/cat_ai/workers/base.py`, `research.py`, `coding.py`):** `WorkerRunner` acquires any healthy available slot (`preferred_slot=2`, `PRIORITY_WORKER = 30`, `preempt_policy="graceful_yield"`, `wipe_on_release=True`) via `InferenceQueue.slot_session`, preempting lower-priority `ConsolidationDaemon` batches (`PRIORITY_CONSOLIDATION = 40`, `hard_abort`) and awaiting server-confirmed slot release/erase. Worker interruption strictly separates scheduler preemption (`InterruptionCause.SCHEDULER_PREEMPT`, triggering bounded inference-only round retries up to `3` within the job deadline with zero tool replay) from job-ending causes (`PRIVACY_INVALIDATION > AUTH_REVOCATION > USER_CANCEL > SHUTDOWN > DEADLINE > SCHEDULER_PREEMPT`, which abort immediately without retry). `ResearchWorker` runs `ReadabilityFetchToolset` (`provenance="external_untrusted"`, `context_tainted=True`, `<= 1d` TTL); `CodingWorker` runs read-only `DevReadonlyToolset` and preserves exact `verbatim_block` output. Completion stores an authoritative `WorkerExecutionRecord` and publishes `InternalEvent(cause="worker_completed")`.
3. **One-Shot Claim, Tainted Re-Entry & Stranded-Goal Release (`src/cat_ai/runtime/worker_reentry.py`, `goal_ops.py`):** `WorkerReentry.handle_completed` takes the one-shot `WorkerRunner.claim_completed_job` claim (deriving metadata strictly from the claimed job, never the event payload) and runs `validate_reentry`, `build_reentry_context` (`wrap_untrusted_external_data`), `deliberate` (Slot 1), and `dispatch` (grant-gated tool execution + verbatim coding block). Every exit—including jobs dropped prior to claim via `WorkerReentry.handle_dropped`—calls `GoalOps.release_stranded_worker_goal` to return unserved `awaiting_worker` goals to `active` with a version bump (`D-I` / `R-WK1`).

### 4.3 Ephemeral Erasure, Fixed-Point Cascading Purge & Bounded Retention Sweep

1. **Always-Ephemeral Forget Routing (`src/cat_ai/runtime/perception_turn.py`, `forget_flow.py`):** `is_forget_candidate` utterances skip initial RAM and STM persistence; when Stage 2 emits `IntentType.FORGET_REQUEST`, `PerceptionTurn.run` skips Stage 2 trace persistence and invokes `ForgetFlow.handle_forget_request` (evicting RAM on matched, unmatched, low-confidence, and denied branches alike).
2. **Authorized Fixed-Point Cascading Purge (`src/cat_ai/memory/privacy.py`):** `PrivacyManager.resolve_forget_targets` and `authorize_forget_roots` verify direct authorship/ownership. `PrivacyManager.purge_events` claims provisional IDs via reference-counted `_FenceClaim` on the in-RAM purge fence, opens one `BEGIN IMMEDIATE` transaction, computes the fixed-point closure across `derivation_edges` and FK relations (`<= 500` SQL chunking), wipes STM, `FTS5`, `belief_assertions`, `ltm_episodes`, `vec0` embeddings, goals, grants, confirmations, watches, reminders, and anchors, redacts executed non-`NO_STORE` actions into allowlisted Decision 2 safety stubs, tombstones exposed `cognitive_traces` via `trace_context_events`, commits permanent fence entries, runs `_evict_ram_ids`, and verifies `PRAGMA wal_checkpoint(TRUNCATE)`.
3. **Committed Retention Sweep (`src/cat_ai/memory/privacy.py`, `retention_sweep.py`):** `PrivacyManager.sweep_expired_retention` executes `RetentionSweepPlanner.plan` (read-only `SweepPlan` bound to `SweepTransaction`) and `RetentionSweepApplier.apply` inside one `BEGIN IMMEDIATE` transaction, anchoring LTM expiry strictly to `source_event_time` (Decision 1), minting content-free `source_anchors` when 90-day household STM expires ahead of 365-day LTM, wiping or in-place redacting untrusted-derived commitments regardless of owner tier, and running post-commit RAM eviction, `_resync_retention_goals`, and WAL checkpointing.

---

## 5. Key Architectural Decisions & Trade-offs

- **Facade + Independent Turn Lanes vs. Monolithic Engine (`C6`–`C12`):** `CognitiveEngine` is a thin facade over one-shot `wiring.build_engine_components`, `TurnControl`, pure `security/*` modules (which never import `runtime/*`), and isolated turn lanes (which never import `CognitiveEngine`). *Trade-off:* Requires explicit constructor dependency wiring and narrow callback protocols, eliminating hidden state coupling while preserving public facade compatibility (`tests/test_c0_facade_contract.py`).
- **`PriorityResourceAllocator` + Dynamic Pooled Scheduling (LLM & Audio):** `PriorityResourceAllocator` (`src/cat_ai/runtime/resource_allocator.py`) has no LLM- or audio-specific imports and supports multiple independent `(UnitPoolSpec, ScalarPoolSpec)` pairs while keeping every `AllocationRequest` in exact single-pair shape (`1` exclusive unit + elastic coupled scalar; see [`POSTMORTEM_ALLOCATOR_AUDIT_LOOP.md`](POSTMORTEM_ALLOCATOR_AUDIT_LOOP.md) §6.1). `InferenceQueue` registers the LLM `(slot, kv_tokens)` pair over one `llama-server` process—default `profile_a_4090_glimmer` (`Muse-Glimmer-1.5-30B` + `DFlash-2`, `131,072` unified `q4_1` hybrid SWA+Global KV across 3 slots) or `profile_a_4090_moe` (`Qwen3-30B-A3B-Q4_K_M`, `24,576` unified `q8_0` KV across 3 slots), both with `--cache-ram 0 --no-context-shift`—while `AudioResourceManager` (`src/cat_ai/audio/allocator.py`, Milestone `A3`) registers separate per-device audio `(worker, transient_mib)` pair(s) with bounded `ThreadPoolExecutor(max_workers=1)` units, native-completion `AudioPoolLifecycleHooks`, separate static `ResidentModelAllocation` accounting (never double-charged as KV or transient scratch), and zero cross-pool interference with LLM perception/executive headroom. *Failure Modes & Mitigations:* (1) Timed-out `POST /slots/:id?action=erase`, `/slots` probes, or hung audio native threads fence the unit into `Quarantined` until confirmed idle/erased or backend restart (`P2-C1`, `A-H5`); (2) warm replacement of a larger cached KV footprint charges transition-peak `max(old, new)` unless cold-erased first or empirically proven in-place (`proven_inplace_peak_bound`), and reported occupancy exceeding a grant halts further admission fail-closed (`P2-C2`); (3) `legacy_pinned` remains available as a safety-preserving fixed-slot rollback over the same hardened lifecycle engine. *Telemetry Privacy:* Allocation telemetry honors turn/batch `CapturePolicy` (`NO_STORE` emits zero durable rows) and labels unverified backend states `"unknown"`.
- **Two-Pass Assistant-Prefilled Thinking Cap + Multi-Template Support + Discriminated-Union GBNF:** Works around `llama-server`'s token-1 `json_schema` vs. `<think>` collision while structurally omitting `streamable_reply` from `ExecuteToolsOutput`. Supports both Qwen3 ChatML `<think>...</think>\n\n` and Muse Spark Open (`Muse-Glimmer-1.5`) native channels: non-thinking Muse calls stay on `/v1/chat/completions` with `continue_final_message="content"` + `add_generation_prompt=False` (preserving `message_spans` SWA context checkpointing at the last user message for ~85% prefix reuse while landing token 1 directly on `S`/`N`/`E` or JSON schema), and thinking-capped Pass 2 prefills sanitized `to=self<|message|>...<|eom|><|start|>assistant to=user<|message|>` with iterative control-token stripping and `<|`/`<image>`/`<video>` escaping. *Trade-off:* Adds one local `/apply-template` + `/completion` round-trip on thinking turns, amortized by same-slot KV prefix reuse.
- **Deterministic `InformationLabel` Lattice & Separated Lineage (`derivation_edges` vs. `trace_context_events`):** Enforces confidentiality, taint, and expiry in Python across RAM and SQLite and isolates commitments in `build_restricted_commitment_bundle` so ambient bystander turns in the 8-turn window never become false deletion parents of unrelated owner commitments (`P3`).
- **Four-Plane Audio Separation & Attribution-Only Voice Identity (`A0`–`A3`):** Physical audio introduces uncertain room bystanders, replayable speaker embeddings, and irreversible acoustic output. `src/cat_ai/audio/` therefore separates real-time capture/playback (preallocated SPSC PCM rings, zero `asyncio.Queue` in callbacks, lock-free `playback_epoch` silence gate), cognitive admission (process-local one-shot `AudioIngressVerifier` attestation, hard `0.85` `VOICEPRINT_MAX_CONFIDENCE` cap, `identity_basis="voice_attribution"` denied all durable writes/confirm/cancel, `physical_audience_unverified=True` enforcing `public`-only output and `NO_STORE` ambient capture), revocable finalized-only acoustic delivery (`PlaybackTicket` + sentence-streamed post-validation TTS), and allocator-governed native compute (`AudioResourceManager`). *Trade-off:* Spoken replies wait ~350 ms for schema/receipt validation before sentence synthesis rather than streaming speculative ungrounded tokens aloud (`A-C4`), and hands-free full-duplex fails closed to half-duplex/PTT until live echo rejection is verified (`A-H3`).
- **Single SQLite WAL Store (`SCHEMA_VERSION = 8`) + Zero-VRAM CPU ONNX Embeddings:** Enables atomic single-transaction `claim_action_for_execution`, `purge_events`, and `sweep_expired_retention` with `secure_delete=ON` and WAL truncation while `FastEmbedProvider` (`CPUExecutionProvider`, `cuda=False`) consumes `0.00 GiB` GPU VRAM. Normalized voiceprint templates live in a separate owner-only (`0o600`) SQLite store (`VoiceTemplateStore`) with zero raw PCM persisted. *Constraints:* Single write lock forbids LLM/network I/O inside write transactions; `sqlite-vec` `TEXT PRIMARY KEY` tables require explicit `DELETE` + `INSERT` rather than `INSERT OR REPLACE`.
- **Disjoint Prefix-Cached Fast MCPs vs. Quarantined Slot 2 Workers:** Canonical `personal` + `home` schemas keep Slot 1's prefix 100% cache-invariant, while `web_research` (offline-first + pinned-IP SSRF transport) and `dev_tools` (workspace-jailed + linear-time `google-re2`) run exclusively on Slot 2 with zero access to write MCPs or SQLite.

---

## 6. Local Compute, Exact GiB VRAM Ledger & `llama.cpp` Runtime

### 6.1 KV-Cache Arithmetic & Candidate Model Comparison (Binary GiB, RTX 4090 = `24.00 GiB`)

All memory budgets use binary units ($1\text{ GiB} = 1024^3\text{ B}$; `18,556,685,824 B` = `17.28 GiB`).

$$\text{KV Bytes / Token} = 2 \times L \times n_{\text{kv}} \times d_{\text{head}} \times b_{\text{elem}}$$

*(In `llama.cpp`, `q8_0` uses 34 bytes per 32 elements = `1.0625 B/elem`; `fp16` = `2.0 B/elem`.)*

| Candidate Model | Architecture ($L \times n_{\text{kv}} \times d_{\text{head}}$) | Weights (GiB) | Approx. Decode (4090) | KV / Token | Total KV @ 32k | Total KV @ 48k / 128k |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Qwen3-4B-Instruct`** (dense) | $36 \times 8 \times 128$ | ~2.33–2.50 GiB (`Q4_K_M`) | ~150–200 tok/s | ~76.5 KiB (`q8_0`) | ~2.39 GiB | ~3.59 GiB (48k) |
| **`Qwen3-30B-A3B`** (MoE, 3B active) | $48 \times 4 \times 128$ | **17.28 GiB** (`Q4_K_M`) | **~120–180 tok/s** | **~51.0 KiB** (`q8_0`) | **~1.60 GiB** | **~2.39 GiB** (48k) |
| **`Muse-Glimmer-1.5-30B` + `DFlash-2`** (hybrid SWA+Global dense + 5-layer drafter) | $39\text{ SWA}_{2048} + 13\text{ Global} \times 2 \times 128$ | **16.73 GiB** target + **1.75 GiB** DFlash (`INT4-Q4_K`) | **~135–304 tok/s** (DFlash `n_max=15`) | **~4.16 KiB** global (`q4_1`) | ~0.15 GiB | **~0.59 GiB** (128k / `131,072`) |
| **Dense ~32B** (`Qwen2.5/3-32B`) | $64 \times 8 \times 128$ | ~17.20–18.50 GiB (`Q4_K_M`) | ~35–45 tok/s | ~136.0 KiB (`q8_0`) | ~4.25 GiB | ~6.38 GiB (48k) |

### 6.2 Hardware Profiles, Dynamic Pooled Scheduler & Conditional Guarantees (`config/models.yaml`)

#### Profile A-MoE (`profile_a_4090_moe`) — Single RTX 4090 (`24.00 GiB`), Single-Process Dynamic Pooled MoE

| Component | Desktop 4090 (Measured) | Headless / iGPU Display 4090 | Notes |
| :--- | :--- | :--- | :--- |
| `Qwen3-30B-A3B-Q4_K_M` weights | **17.28 GiB** | **17.28 GiB** | `--gpu-layers 99` (100% GPU offload; native `n_ctx_train = 40960`) |
| Unified KV cache (`q8_0`, ~51 KiB/tok) | **1.20 GiB** (`-c 24576`) | **1.60–2.00 GiB** (`-c 32768–40960`) | `--kv-unified --cache-ram 0 --no-context-shift` (`kv_unified_per_slot: null` in `dynamic_pooled`) |
| CUDA context + compute scratchpad | ~0.40–0.80 GiB | ~0.40–0.80 GiB | Single process avoids duplicate CUDA contexts |
| Desktop compositor / IDE (when display on 4090) | ~2.5–4.0 GiB | ~0.00 GiB | Desktop headroom motivates `ctx_size: 24576` default |
| CPU Embedder (`BAAI/bge-small-en-v1.5` ONNX) | **0.00 GiB** | **0.00 GiB** | ~150 MiB system RAM (`CPUExecutionProvider`, `cuda=False`) |
| **Measured Peak VRAM** | **21.51–22.87 GiB** (`< 23.0 GiB` gate) | **~19.7–20.1 GiB** | Verified via `tools/live_gate.sh` & `cat-ai-probes` |

| Cognitive Role | `SchedulingClass` & Priority | Preferred Slot & Failover | Elastic Input Bounds (`min` -> `policy_max`) & Cache Discipline |
| :--- | :--- | :--- | :--- |
| **`perception_micro` + `perception_full`** | `PERCEPTION` (`10`) | Soft affinity `slot 0`; fails over to any healthy slot if `0` is quarantined | Protected reserve: `1` slot + `2,560` KV tokens. Compact Stage 1 (`min 1,024`, `policy_max 4,096`); Stage 2 (`policy_max 8,192`) suffix-extends the exact assigned `slot_res.id_slot`. |
| **`executive`** | `EXECUTIVE` (`18` continuation/receipt/escalation, `20` Pass 1, `22` worker re-entry / private watch) | Soft affinity `slot 1`; multi-stream turns may run concurrently across 2 slots while Perception reserve holds | Unified `EXECUTIVE` class reserve (`1` slot + `5,632` KV tokens shared across `18/20/22` without double-withholding). `min_input_tokens: 3,072`, `policy_max_input_tokens: 19,500`, `max_tokens: 1,536`, `thinking_budgets: {trivial: 0, tool_simple: 256, complex: 768}`. Steps down thinking cap on degraded pool headroom; `prefer_full` on Pass-2 recall escalation. |
| **`worker_research` / `worker_coding`** | `WORKER` (`30`) | Soft affinity `slot 2`; any non-reserved free slot | `preempt_policy="graceful_yield"`, `wipe_on_release=True`. `min 2,048`, `policy_max: 14,700` (research) / `13,200` (coding). Only `SCHEDULER_PREEMPT` retries inference rounds (`<= 3`, zero tool replay). |
| **`consolidator`** | `CONSOLIDATION` (`40`) | Soft affinity `slot 2`; idle background only | `preempt_policy="hard_abort"`, `wipe_on_release=True`. `min 1,536`, `policy_max: 12,000` (`5..10` event micro-batches). Preempted immediately by foreground/worker work with confirmed release + erase. |

> [!NOTE]
> **Truthful Conditional Guarantees & Scope Boundaries:**
> 1. **Healthy-Capacity Conditional Reserves:** Perception (`1` slot / `2,560` tokens) and Executive (`1` slot / `5,632` tokens) admission reserves hold **subject to healthy unquarantined capacity**; when slots enter `Quarantined` (`ambiguous_remote_op`), degraded pools reduce availability fail-closed rather than fabricating headroom, and reclamation latency from `Cached`/`Evicting`/`Releasing` slots is tracked separately from immediately `Available` slots.
> 2. **Logical Cache Isolation (Not Physical VRAM Shredding):** `LlamaServerClient.erase_slot` issues `POST /slots/:id?action=erase` and, when `llama-server` explicitly returns HTTP `501` because `--slot-save-path` is intentionally disabled (RAM-only KV invariant), executes a serialized RAM-only 1-token wipe (`POST /completion` with `prompt="."`, `n_predict=0`, `id_slot=N`, `cache_prompt=False`), still failing closed into quarantine on any non-`501` error or wipe failure. Together with `--cache-ram 0`, this enforces logical server-confirmed KV erasure (`cache_n == 0` verified live in `8.1 ms`) and prevents host-RAM KV snapshot resurrection; it does **not** claim physical GPU VRAM block-level zeroization/shredding.
> 3. **Practical Anti-Nesting Guard (Not Universal Deadlock Proof):** `PriorityResourceAllocator` rejects same-task re-entrant lease acquisition and explicit parent-awaiting-child lease cycles (`NestedLeaseAcquisitionError`) without blocking fire-and-forget worker submission, but does **not** prove freedom from arbitrary cross-subsystem lock cycles outside the allocator.
> 4. **Workload-Dependent GPU Latency & Live Gate Verification:** Single-GPU prefill/decode latency varies with active peer workloads. Measured live on RTX 4090 (`llama-server` build `12977`):
>    - **`profile_a_4090_moe` (`Qwen3-30B-A3B`):** `39.47 / 40.94 ms` Stage 1 p50/p95 under `slot2_contention`, `147.84 / 465.69 ms` under concurrent `20,276`-token prefill + decode, `22,006`-token post-erase prefill, `0` HTTP 500s, `19.27 GiB` peak VRAM (`< 23.0 GiB`).
>    - **`profile_a_4090_glimmer` (`Muse-Glimmer-1.5-30B` + `DFlash-2`):** `20.26 GiB` peak VRAM (`< 23.0 GiB`), `131,072` unified KV across 3 slots, `135–289 tok/s` constrained JSON decode (up to `304 tok/s` reasoning), `221.3 / 229.4 ms` Stage 1 p50/p95 under `slot2_contention`, `76.6 ms` server-confirmed preemption (`0` quarantines), `18,823 == 18,823` exact token match, `20,410`-token post-erase prefill, `0` HTTP 500s. Because Glimmer is dense 30B on prefill (`~2,200 tok/s` vs. Qwen3 MoE's 3B active `~5,800 tok/s`), `batch_size: 512` bounds chunking and concurrent Stage 1 during an active 18.8k-token dense prefill measures `442.7 / 723.9 ms` p50/p95 (vs. `133.7 / 152.0 ms` p50/p95 ambient).
>    - `ServerLaunchConfig.proven_inplace_peak_bound` defaults conservatively to `false` for unverified servers and is set to `true` in `config/models.yaml` for the live-verified RTX 4090 profiles (`warm_replace_10k_to_4k_ok=true`, `0` HTTP 500s on build `12977`).
> 5. **Safety-Preserving Rollback (`legacy_pinned`):** Setting `scheduler_mode: "legacy_pinned"` and `kv_unified_per_slot: 16384` (followed by draining active leases and a controlled `llama-server` restart) reverts allocation to fixed slots/caps while keeping the hardened backend-confirmed lifecycle, `ambiguous_remote_op` fencing, 5-checkpoint `ContextValidationStamp`, and typed `InterruptionCause` engine intact.

#### Profile A-Glimmer (`profile_a_4090_glimmer`, Default) — Single RTX 4090 (`24.00 GiB`), `Muse-Glimmer-1.5-30B` + `DFlash-2`

Active default in `config/models.yaml` (override back to Qwen3 via `--profile profile_a_4090_moe` or `CAT_AI_PROFILE=profile_a_4090_moe`):

| Component | Measured RTX 4090 | Notes |
| :--- | :--- | :--- |
| `Muse-Glimmer-1.5-30B` weights (`Mix-18G`) | **16.73 GiB** | `--gpu-layers 999`, `52` layers (`39` SWA `2048` + `13` global, `2` KV heads, `1M` native ctx) |
| `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K` drafter | **1.75 GiB** | `--spec-type draft-dflash --spec-draft-n-max 15 --spec-draft-sampling probabilistic --n-gpu-layers-draft 999` (`5` SWA layers, constant KV) |
| Unified KV cache (`q4_1`, `~4.16 KiB/tok` global) | **~0.59 GiB** (`-c 131072`) | `--kv-unified --cache-ram 0 --no-context-shift --batch-size 512 --ubatch-size 512`; elastic ceilings: Executive `49,152`, Workers `32,768`, Consolidator `24,576` |
| CUDA context + desktop baseline + CPU embedder | ~1.19 GiB | `FastEmbedProvider` stays `0.00 GiB` VRAM |
| **Measured Peak VRAM** | **20.26 GiB** (`< 23.0 GiB` gate) | `20.14 GiB` loaded in `4s`; `20.26 GiB` peak across all 6 probes + eval |

- **Calibrated Stage 1 Thresholds (`config/salience.yaml` -> `profile_thresholds.profile_a_4090_glimmer`):** Auto-applied by `load_config` (`engage_min_prob: 0.90`, `note_min_prob: 0.35`, `min_candidate_mass: 0.50`, `proactive_cooldown_sec: 30`), tuned strictly on `--split calibration` (`0/117` FP, `0/43` FN, `5/5` note recall, `2/2` AttentionAgenda catches, `0` private leaks, `133.7 / 152.0 ms` p50/p95, `0.849` mean prefix cache hit ratio). Blind held-out aggregate `--split test` verification: `0/143` FP (`0.0 [0.0, 2.62]`), `3/29` FN (`0.1034`), `8/9` note recall, `0` private leaks, `0` low-mass fallbacks, `129.8 / 164.5 ms` p50/p95 (`0.846` cache hit ratio).
- **Sampling Discipline:** `presence_penalty: 1.0` is applied per-role on `executive`, `worker_research`, `worker_coding`, and `consolidator` (never server-globally) so `perception_micro` pre-sampling `S`/`N`/`E` logprobs remain undistorted.

#### Profile B (Optional Dual-GPU Upgrade) — RTX 4090 + Secondary Perception GPU

- **GPU 0 (`:8080`, RTX 4090):** Dedicated to `Qwen3-30B-A3B` (`id_slot = 1, 2` with larger context or higher quantization).
- **GPU 1 (`:8081`, `CUDA_VISIBLE_DEVICES=1`, e.g., RTX 2080 Super 8 GiB or RTX 3060 12 GiB):** Dedicated `Qwen3-4B-Instruct` (`id_slot = 0`, ~3.4–3.6 GiB total) + future `faster-whisper` / TTS.
- **Mandatory Recalibration Rule:** Switching Stage 1 from `Qwen3-30B-A3B` to `Qwen3-4B-Instruct` alters token logprob distributions; `config/salience.yaml` Stage 1 thresholds **must** be recalibrated on the calibration split via `cat-ai-eval` before deployment.

### 6.3 `llama-server` Launch Template & Eight Verification Probes (`src/cat_ai/probes/runner.py`)

```bash
# Generated programmatically by ServerLaunchConfig.build_command() in src/cat_ai/config.py
# Profile A (scheduler_mode: "dynamic_pooled", kv_unified_per_slot: null)
llama-server \
  -m ./models/Qwen3-30B-A3B-Q4_K_M.gguf \
  --alias qwen3-30b-a3b \
  --host 127.0.0.1 --port 8080 \
  --gpu-layers 99 \
  --ctx-size 24576 \
  --parallel 3 \
  --kv-unified \
  --cache-ram 0 \
  --no-context-shift \
  --flash-attn on \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --reasoning-format deepseek

# Profile A-Glimmer (profile_a_4090_glimmer: Muse-Glimmer-1.5-30B + DFlash-2)
llama-server \
  -m /home/natalie/homellm/models/Muse-Glimmer-1.5-30B-abliterated-Mix-18G.gguf \
  --alias muse-glimmer-30b \
  --host 127.0.0.1 --port 8080 \
  --gpu-layers 999 \
  --ctx-size 131072 \
  --parallel 3 \
  --flash-attn on \
  --cache-type-k q4_1 --cache-type-v q4_1 \
  --reasoning-format auto \
  --kv-unified \
  --cache-ram 0 \
  --no-context-shift \
  --jinja \
  --batch-size 512 --ubatch-size 512 \
  --reasoning-effort medium \
  --temperature 1.0 --top-k 64 --top-p 0.95 \
  --model-draft /home/natalie/homellm/models/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --spec-type draft-dflash \
  --spec-draft-n-max 15 \
  --n-gpu-layers-draft 999 \
  --spec-draft-sampling probabilistic
```

*(Privacy invariants: `slot_save_path` is `null` / `--slot-save-path` omitted so raw KV caches never touch disk; `--cache-ram 0` disables secondary host-RAM KV snapshots; `--no-context-shift` rejects silent mid-request context truncation.)*

1. **`vram`:** Verifies `nvidia-smi` binary GiB (`< 23.0 GiB` gate), `/slots` topology, and unified-KV slot capacity (`n_ctx_slot == 24576` in `dynamic_pooled`, or `16384` in `legacy_pinned`).
2. **`logprobs`:** Confirms `S`, `N`, `E` tokenize as single BPE tokens and measures real Stage 1 pre-sampling logprobs (`temperature=1.0`) and `candidate_mass`.
3. **`prefix`:** Measures Slot 0 Stage 1 -> Stage 2 suffix-extension KV cache hit rate and `FullParseLLMOutput` schema validity.
4. **`thinking`:** Verifies `enable_thinking=false`, reproduces token-1 `<think>`+`json_schema` collision, and validates the unified 2-pass `/apply-template` + `/completion` thinking-cap path (both capped and uncapped).
5. **`contention`:** Runs 50 real `build_stage1_messages()` calls on Slot 0 while Slots 1 & 2 decode (`p50`, `p95`, `max`, cache hit ratio) plus SSE abort-to-slot-release latency.
6. **`kv_pool`:** Exercises concurrent Slot 0 + Slot 1 + Slot 2 inside the `24,576` unified pool plus over-budget saturation behavior.
7. **`slot2_contention` (Phase 2 `P2-10`):** Validates real `InferenceQueue` 3-slot admission, `PRIORITY_CONSOLIDATION` preemption by `PRIORITY_WORKER` with `/slots` release confirmation, and `0.00 GiB` GPU VRAM coexistence with loaded CPU `FastEmbedProvider`.
8. **`dynamic_context` (Dynamic Pooled Gate):** Empirically verifies on the live `llama-server` build: `POST /slots/:id?action=erase` confirmation + `n_ctx_slot == 24576`, `> 18k`-token single-slot prefill + decode, confirmed erase followed by `20k`-token prefill, strict `/apply-template` + `/tokenize` alignment, `--no-context-shift` overflow enforcement, and Stage 1 latency under dynamic background prefill/decode (reporting free-slot vs. reclaimed-slot latency separately).

---

## 7. Canonical Frozen Data Contracts (`Pydantic v2`)

**Strict Separation Rule (`src/cat_ai/schemas/`):** Every contract inherits `FrozenModel` (`ConfigDict(frozen=True, extra="forbid")`) and normalizes timestamps to timezone-aware UTC `AwareDatetime` (`utc_now()`, `to_utc_iso()`; naive datetimes raise `ValueError`). LLM-generated schemas (`FullParseLLMOutput`, `ExecutiveLLMOutput` branches, `DirectToolCallSpec`, `WorkerJobSpec`, `MemoryProposalSpec`) **never** carry UUIDs, timestamps, `requires_confirmation`, `provenance`, or `InformationLabel`; prompts expose short handles (`"g1"`, `"g2"`) mapped bijectively in Python (`GoalManager.assign_handles`).

### 7.1 Shared Primitives & Information Labels (`src/cat_ai/schemas/common.py`)

- **Enums & Literals:**
  - `Modality`: `"text" | "audio" | "vision"`
  - `CapturePolicy`: `"normal" | "private_only" | "no_store"`
  - `PermissionTier`: `"owner" | "household" | "guest" | "untrusted"`
  - `ToolRiskTier`: `"read_only" | "low_impact_write" | "medium_impact_write" | "high_risk_write"`
  - `PolicyDecision`: `"allow" | "confirm_required" | "deny"`
  - `ActionState`: `"proposed" | "authorized" | "executing" | "succeeded" | "failed" | "outcome_unknown" | "denied" | "cancelled"`
  - `ReminderDeliveryState`: `"pending" | "due" | "delivered" | "failed" | "outcome_unknown" | "cancelled" | "purged"`
  - `ProvenanceLevel`: `"user_verified" | "user_stated" | "system_internal" | "external_untrusted" | "inferred" | "self_output"`
  - `RetentionClass`: `"raw" | "derived" | "approved_ltm"`
- **`InformationLabel`:** `(visibility_constraints: tuple[str, ...] = ("public",), capture_policy: CapturePolicy = NORMAL, provenance: ProvenanceLevel = "user_stated", context_tainted: bool = False, retention_class: RetentionClass = "raw", content_expires_at: AwareDatetime | None = None, source_ids: tuple[str, ...] = ())`.
- **`ContextFragment` & `ContextBundle`:** `ContextFragment(fragment_id, kind, content, label)` and `ContextBundle(purpose, target_stream_id, audience_revision >= 1, fragments, effective_label)`.

### 7.2 Present-Tense State (`src/cat_ai/schemas/state.py`)

- **`ObservedEntityState`:** `(entity_id, state: dict[str, Any], source, observed_at, stale_after_sec=300, uncertainty="authoritative" | "estimated" | "disconnected")`.
- **`SituationalState`:** `(stream_id, capture_policy=NORMAL, audience_mode="private_dm" | "complete_member_list" | "partial_unknown", known_audience_ids, audience_revision >= 1, recent_speaker_ids, floor_holder_person_id, last_ai_utterance_at, observed_entities, updated_at)`.
- **`WatchItem` & `AttentionAgenda`:** `WatchItem(watch_id, source_goal_id, source_event_id, owner_person_id, visibility_scope, delivery_policy="private_dm_only" | "current_stream", description <= 160 chars, match_hints, priority="low" | "normal" | "high", on_match="note" | "engage", cooldown_sec=300, fired_at, expires_at, created_at, label: InformationLabel | None)` inside `AttentionAgenda(items <= 12, updated_at)`.
- **`OperationalState` & `WorldState`:** `OperationalState(active_goal_ids, active_worker_job_ids, open_action_ids, pending_confirmation_ids, active_output_streams, attention_agenda, updated_at)` combined with `situational: dict[str, SituationalState]` in `WorldState`.

### 7.3 Sensory Ingress, Internal Events & Perception (`src/cat_ai/schemas/perception.py`)

- **`IntentType`:** `direct_request | question | casual_chat | side_conversation | statement_of_fact | confirmation_reply | correction | forget_request | cancel_interrupt | noise`.
- **`Percept` & `SensoryEpisode`:** `Percept(percept_id, trace_id, timestamp, stream_id, modality, source: SourceHint(channel, external_id, display_name, biometric_ref, confidence in 0..1), content, structured_payload, signals: AttentionSignals(direct_mention, reply_to_self, reply_to_message_id, is_private_channel, urgency_hint))` and burst-aggregated `SensoryEpisode`.
- **`InternalEvent`:** Rate-limited (`rate_limit_key`) internal wakeups with 7 typed `cause`s: `"worker_completed" | "timer_fired" | "goal_overdue" | "confirmation_expired" | "entity_state_changed" | "belief_conflict_detected" | "watch_item_triggered"`.
- **`MicroGateResult`, `FullParseLLMOutput` & `ParsedSituationEnvelope`:**
  - `MicroGateResult(decision="S"|"N"|"E", prob_silent, prob_note, prob_engage, candidate_mass, low_confidence_fallback, matched_watch_indices, triggered_by="code_pregate"|"logprob_gate", latency_ms)`.
  - `FullParseLLMOutput(target_kind="self"|"person"|"group"|"ambient"|"unknown", target_name, intent, fact_worthiness="none"|"low"|"high", complexity_hint="trivial"|"tool_simple"|"complex", topic_summary <= 200 chars, memory_queries <= 3, mentioned_entities <= 6, matched_watch_indices <= 6)`.
  - `ParsedSituationEnvelope` stamps deterministic `IdentityResolver` confidence (`1.00` authenticated CLI / verified private DM `external_id`; `0.85` verified shared-channel `external_id`; `0.50–0.95` future adapter-capped biometric score; `0.00–0.40` unresolved display name / unknown speaker).

### 7.4 Executive Discriminated Union, Goals, Grants, Actions & Workers (`src/cat_ai/schemas/executive.py`)

- **`ExecutiveLLMOutput` (8-branch union discriminated on `stance`):**
  - Streamable tool-free branches: `RespondOutput` (`streamable_reply: str`), `ClarifyOutput` (`streamable_reply: str`), `AckAndWorkOutput` (`streamable_reply: str | None`, `worker_jobs: tuple[WorkerJobSpec, ...] >= 1`), `AskConfirmOutput` (`streamable_reply: str`).
  - Non-streamable branches: `ExecuteToolsOutput` (`direct_tool_calls: tuple[DirectToolCallSpec, ...]` of length `1..8`; **no `streamable_reply` field**), `ObserveOnlyOutput`, `EscalateThinkOutput` (`escalation_reason`), `RequestMoreMemoryOutput` (`extra_memory_query`).
  - Shared trailing `_ExecutiveCommonTail`: `(goal_op="create"|"continue"|"none", target_goal_handle, goal_summary, proposed_preapproved_actions, cancel_goal_handles, memory_proposals)`.
  - `executive_output_json_schema()` normalizes every branch so `stance` is strictly **first** (without default) and `streamable_reply` is strictly **second** in `properties` and `required`, enabling `SafeReplyStreamer` to stream deltas before trailing metadata.
- **Durable & Runtime Envelopes:**
  - `PreApprovedAction(grant_id, toolset, tool_name, target_resource, arguments, authorized_by_person_id, authorized_at, goal_version >= 1, remaining_uses=1, expires_at, revoked_at)`.
  - `GoalRecord(goal_id, goal_version >= 1, stream_id, owner_person_id, visibility_scope, visibility_constraints, summary, preapproved_actions, status in {"active", "awaiting_worker", "awaiting_confirmation", "completed", "cancelled", "superseded"}, active_worker_job_ids, action_ids, audience_revision, delivery_id, label: InformationLabel | None, created_at, updated_at)`.
  - `ActionRecord(action_id, idempotency_key, goal_id, goal_version, toolset, tool_name, target_resource, arguments, state: ActionState, receipt_summary, reversible, reconciliation_hint, consumed_grant_id, redacted_reason, created_at, updated_at)`.
  - `PendingConfirmation(..., required_approver_ids, reason, created_at, expires_at, label: InformationLabel | None)` (v7 `label` preserves proposing context taint/expiry/lineage across `"yes"` approval).
  - `WorkerResult(job_id, goal_id, goal_version, worker="research"|"coding", status="ok"|"partial"|"failed"|"cancelled", provenance, summary, structured_data, verbatim_block, latency_ms, error)` and `OutgoingAction(..., text, verbatim_block, action_ids, audience_revision, delivery_id, label, created_at)`.

---

## 8. Security, Information-Flow Algebra & Atomic Authorization

Security is enforced deterministically in Python (`src/cat_ai/security/{policy,context_assembler,commitment_labels,efference_labels}.py`, none of which import `runtime/`). `<untrusted_external_data>` prompt delimiters are defense-in-depth only.

### 8.1 Eight Formal Information-Flow Rules (`InformationLabel` Lattice)

Every content-bearing fragment in RAM, prompts, recall packets, goals, confirmations, reminders, watches, worker handoffs, traces, and outputs carries a code-assigned `InformationLabel`. Missing or unparseable labels, empty scopes, or sentinel `private:__none__` (`FAIL_CLOSED_SCOPE`) fail closed for every audience. For derived content $y$ built from fragment set $D$, `combine_labels(D)` enforces:

1. **Visibility Conjunction ($A(y) \implies \forall x \in D,\ A(x)$):** Permitted audiences intersect across all contributing fragments; multiple distinct `private:*` principals collapse to `FAIL_CLOSED_SCOPE`.
2. **Persistence Monotonicity ($P(y) \implies \forall x \in D,\ P(x)$):** `NO_STORE > PRIVATE_ONLY > NORMAL`. Any contributing `NO_STORE` fragment forces derived output to RAM-only (no durable efference, trace, goal, reminder, watch, or write-ahead action).
3. **Taint & Provenance Monotonicity ($T(y) = \bigvee_{x \in D} T(x)$):** Provenance inherits the lowest-trust parent (`external_untrusted` < `inferred` < `self_output` < `user_stated` < `user_verified` / `system_internal`) and can never be laundered by summarization, consolidation, recall, or confirmation approval.
4. **Expiry Monotonicity ($E(y) \le \min_{x \in D} E(x)$):** Derived artifacts inherit the earliest contributing `content_expires_at` unless an explicit policy-authorized retention rule (§9.3 / §9.4) applies.
5. **Conservative Attribution & Bounded Efference Inheritance (`D-G`, `efference_labels.py`):** Unrestricted conversational prompts treat all admitted fragments as exposure. Replies inherit the full label (taint, expiry, `source_ids`) of every admitted prior AI efference copy unconditionally while the turn introducing the restriction remains within the stream's last `EFFERENCE_HORIZON_TURNS = 8` turns; beyond 8 turns, lexical token overlap with a carrying copy re-adds restrictions (never relaxing stored labels), while durable commitments isolate clean dependencies via `build_restricted_commitment_bundle`.
6. **`audience_revision` & Chunk-Boundary Invalidation:** Any change to `known_audience_ids`, `audience_mode`, or `capture_policy` atomically increments `SituationalState.audience_revision`, evicts incompatible RAM `WindowTurn`s, aborts active stream generation, and invalidates KV caches before further chunks deliver.
7. **Exact Context Admission (`R-IF1`):** Dynamic prompt inputs—window turns, recalled memories, goal summaries/handles, pending confirmations, watch items, worker handoffs, and tool receipts (`fold_result_labels`)—are filtered for audience visibility, verified identity, purge fences, expiry, and valid labels *before* model invocation and folded into one `ContextBundle` label and trace exposure set. Nothing content-bearing is appended post-assembly.
8. **Per-Adapter Release (`R-OUT1`):** Every `OutputCoordinator.emit` carries a `DeliveryAuthorization` (`target_stream_id`, `purpose` in `{"chat", "reminder", "nudge"}`, `audience_revision`, `label`, `allowed_scopes`, `source_ids`, `abort_event`) re-validated against live fences, revision, expiry, and abort state before **each** output or stream sink receives data.

### 8.2 Three Stream Predicates & Isolated Private Watch Lane (`policy.py`, `private_watch_lane.py`)

1. **Verified Sender Admission (`is_sender_admitted_to_stream`):** On `private_dm` or `complete_member_list` streams, requires `identity_confidence >= 0.80` **and** `person_id in known_audience_ids`. Unadmitted senders are quarantined (`("public",)` + `NO_STORE`) with zero access to stream history, goals, watches, confirmations, or Stage 0 controls.
2. **Audience-Mode Visibility (`allowed_visibility_scopes` & `visibility_scope_for_capture`):**
   - Assigning `private:<id>` or `"household"` to newly captured content requires `identity_confidence >= 0.80` **and** `identity_basis == "authenticated"`; low-confidence (`< 0.80`) or voice-attributed (`"voice_attribution"`) turns are capped to `external_untrusted` / tainted `<= 1d` retention.
   - `private_dm`: admits `private:<peer>` only for authenticated callers (`identity_basis == "authenticated"`).
   - `complete_member_list`: admits `private:<id>` iff `known_audience_ids == (id,)`; admits `"household"` iff every member holds `OWNER` or `HOUSEHOLD` tier and no untrusted recent turn is present.
   - `partial_unknown` (ambient shared room): **never** admits `private:<id>` into shared-room prompts or speech (rerouting `PRIVATE_ONLY` replies to `dm:<speaker>`); admits `"household"` only when `physical_audience_unverified == False` and no `GUEST`/`UNTRUSTED` speaker is present. When `physical_audience_unverified == True` (mandatory on v1 physical audio rooms, `A-C2`), `evaluate_stream_scopes` unconditionally restricts prompts and speech to `("stream:<id>", "public")` before prompt assembly regardless of recognized speaker.
3. **Voice Attribution vs. Authentication (`A-C1`, `identity.py`, `policy.py`):**
   - `ResolvedIdentity` carries `identity_basis: Literal["authenticated", "voice_attribution", "unverified"]`. On `channel == "local_audio"` (or `Modality.AUDIO`), raw `SourceHint.biometric_ref` / `external_id` strings are never trusted directly; only a one-shot process-local `AudioIngressVerifier` token bound to `(percept_id, utterance_id, adapter_session_id)` can resolve a speaker, hard-capped at `VOICEPRINT_MAX_CONFIDENCE = 0.85` with `identity_basis = "voice_attribution"`.
   - `voice_attribution` is strictly a conversational speaker hint: `policy.py` denies all persistent writes (`LOW_IMPACT_WRITE`, `MEDIUM_IMPACT_WRITE`, `HIGH_RISK_WRITE`), pre-approved grant consumption, `confirm`, durable `goal_cancel`, and private/household recall for voice-only callers. Goal handoffs fail closed to `"unverified"` across `WorkerReentry` and `MCPRegistry`.
4. **Isolated Private `WatchItem` Matching Lane:** Private watches remain active in shared rooms inside an isolated Slot 0 pass, pinning matches to opaque eligible handles and delivering nudges exclusively to `dm:<owner>` from a freshly assembled owner-authorized `ContextBundle` (only using watches whose label `dm:<owner>` is permitted to see, and never persisting shared-room `parsed_json` or private Stage 2 traces).

### 8.3 Taint Model, Three-Question Gate & Atomic `BEGIN IMMEDIATE` Dispatch (`policy.py`, `mcp/registry.py`)

- **Four Code-Computed Taint Triggers (`compute_turn_taint`):**
  1. `WorkerCompleted` output with `provenance == "external_untrusted"` (all `ResearchWorker` jobs),
  2. Any recalled STM / `belief_assertions` / `ltm_episodes` fragment with `provenance == "external_untrusted"` or `context_tainted == True`,
  3. Any admitted rolling-window turn from a `GUEST` or `UNTRUSTED` speaker,
  4. Current speaker or window participant with `identity_confidence < 0.80` (plus unclassified legacy goals/confirmations/reminders).
- **Three-Question Tool Policy Matrix (`SecurityPolicyEngine.evaluate_tool_call`):** Evaluated on Python-derived `derive_target_resource(tool_name, canonicalize_tool_arguments(...), caller_person_id)` against static config-only `resource_acls` (`owner_scoped` enforced for `personal.reminder:*`):

| `ToolRiskTier` | Min Tier & `identity_confidence` | `context_tainted = False` | `context_tainted = True` (Matching Unexpired `PreApprovedAction`, `remaining_uses > 0`) | `context_tainted = True` (No / Exhausted Grant) |
| :--- | :--- | :--- | :--- | :--- |
| **`READ_ONLY`** | `guest` (`>= 0.50`) + read ACL | `ALLOW` | `ALLOW` | `ALLOW` |
| **`LOW_IMPACT_WRITE`** | `household` (`>= 0.75`) + write ACL | `ALLOW` | `ALLOW` *(consumes `1 -> 0`)* | **`CONFIRM_REQUIRED`** (`120s` TTL) |
| **`MEDIUM_IMPACT_WRITE`** | `household` (`>= 0.80`) + write ACL | `ALLOW` | `ALLOW` *(consumes `1 -> 0`)* | **`CONFIRM_REQUIRED`** (`120s` TTL) |
| **`HIGH_RISK_WRITE`** | `owner` (`>= 0.90`) + write ACL | **`CONFIRM_REQUIRED`** (`60s` TTL) | **`CONFIRM_REQUIRED`** *(always confirms)* | **`CONFIRM_REQUIRED`** (`60s` TTL) |

- **Grant Freezing & Atomic Dispatch Claim (`SqliteCognitiveStore.claim_action_for_execution`):**
  - `proposed_preapproved_actions` are minted **only** when `context_tainted == False`, grounded in a restricted commitment context, authorized for the speaker, and committed via `GoalManager` CAS; tainted turns never mint or replenish grants.
  - Immediately prior to MCP write invocation, `claim_action_for_execution` executes a single `BEGIN IMMEDIATE` transaction verifying: (a) active goal + exact `expected_goal_version`, (b) expected predecessor `ActionState` + unique `idempotency_key` + canonical args, (c) zero privacy fences across `[action_id, goal_id, *source_ids]` and unchanged `audience_revision`, (d) live stream admission + RBAC/ACL + confidence floor + approval mode, and (e) **durable side-effect gate** (`CapturePolicy.NO_STORE` forbids write dispatch rather than executing unaccounted side effects), then atomically decrements `preapproved_grants.remaining_uses` (`1 -> 0`), records `action_grant_claims`, and commits `ActionState.EXECUTING` **before** releasing the DB lock for the MCP call.

---

## 9. Four-Tier 3-Time Memory, SQLite v8 Schema & Privacy

### 9.1 Bi-Temporal 3-Time Model, Adaptive `MemoryMerger` & Trust-Partitioned `ConsolidationDaemon`

- **Three Normalized UTC Times (`YYYY-MM-DDTHH:MM:SS.ffffffZ`):**
  1. **Event time (`source_event_time`):** When the source utterance was observed (anchors retention clocks).
  2. **Valid time (`valid_from`, `valid_until`, `valid_time_precision` in `exact|day|month|year|approx|unknown`):** When true in the world.
  3. **Transaction time (`recorded_at`, `invalidated_at`):** When asserted or retracted in SQLite (`valid_from <= world_time < valid_until AND recorded_at <= belief_time < invalidated_at`).
- **Competing Beliefs:** `belief_assertions.assertion_status` (`active | contested | superseded | retracted`) preserves contradictory or tainted assertions as `contested` rather than overwriting clean facts, emitting local-only `InternalEvent(cause="belief_conflict_detected")` scoped to the originating `stream_id`.
- **Adaptive RRF `MemoryMerger` (`src/cat_ai/memory/merger.py`):** Classifies queries into `exact_quote` (`60% STM / 20% Beliefs / 20% Episodes`), `factual_temporal` (`20% / 45% / 35%`), or `balanced` (`35% / 35% / 30%`) with D'Hondt unused-slot redistribution, fusing `FTS5` lexical + `sqlite-vec` 384-dim cosine hits via Reciprocal Rank Fusion (`RRF_K = 60`), wrapping untrusted/tainted fragments in `<untrusted_external_data>`, and capping `escalate_recall` (`stance="request_more_memory"`) at **1 step** per turn.
- **Preemptible `ConsolidationDaemon` (`src/cat_ai/memory/consolidator.py`):** Runs on `id_slot=2` at `PRIORITY_CONSOLIDATION = 40` (`5..10` events per batch), partitioning unconsolidated non-`NO_STORE` STM rows by `(stream_id, visibility_constraints, capture_policy, trust_bucket)` (`clean`, `tainted_trusted`, `tainted_guest`, `tainted_untrusted`) and computing conservative multi-hop ancestor labels and `DERIVATION_EDGES` across the entire batch so forged LLM `source_indices` cannot launder trust or retention. Live traffic aborts SSE immediately with zero partial writes.

### 9.2 Physical SQLite `SCHEMA_VERSION = 8` Schema (`src/cat_ai/memory/sqlite_store.py`)

All durable state resides in one SQLite WAL database (`PRAGMA foreign_keys = ON; PRAGMA secure_delete = ON;`, `sqlite-vec` loaded on write and `query_only=ON` read connections with `enable_load_extension(False)` locked immediately after) comprising **19 relational tables** and **4 virtual index tables**:

```mermaid
erDiagram
    PERSONS ||--o{ PERSON_IDENTITIES : "recognized by"
    PERSONS ||--o{ PERSON_RELATIONSHIPS : "relates to"
    PERSONS ||--o{ BELIEF_ASSERTIONS : "subject of"
    SHORT_TERM_EVENTS ||--o{ DERIVATION_EDGES : "parent of"
    SOURCE_ANCHORS ||--o{ DERIVATION_EDGES : "post-expiry root"
    SHORT_TERM_EVENTS ||--o{ TRACE_CONTEXT_EVENTS : "exposed in"
    COGNITIVE_TRACES ||--o{ TRACE_CONTEXT_EVENTS : "records exposure"
    GOALS ||--o{ PREAPPROVED_GRANTS : "freezes"
    GOALS ||--o{ ACTION_RECORDS : "executes"
    PREAPPROVED_GRANTS ||--o{ ACTION_GRANT_CLAIMS : "consumed by"
    ACTION_RECORDS ||--o| ACTION_GRANT_CLAIMS : "claims"
    GOALS ||--o{ PENDING_CONFIRMATIONS : "awaits"
    GOALS ||--o{ WATCH_ITEMS : "registers"
    GOALS ||--o{ REMINDERS : "schedules"
    STREAM_SITUATIONS ||--o{ OBSERVED_ENTITIES : "tracks"

    PERSONS {
        text person_id PK
        text display_name
        text permission_tier
        text notes
        text first_seen_at
        text last_seen_at
    }
    PERSON_IDENTITIES {
        text identity_id PK
        text person_id FK
        text channel
        text external_id
        text alias
        blob biometric_embedding
        real confidence
    }
    PERSON_RELATIONSHIPS {
        text rel_id PK
        text src_person_id FK
        text dst_person_id FK
        text relation_type
        real strength
        text updated_at
        text tombstoned_at
    }
    STREAM_SITUATIONS {
        text stream_id PK
        text capture_policy
        text audience_mode
        text known_audience_ids_json
        integer audience_revision
        integer physical_audience_unverified
        text floor_holder_person_id
        text last_ai_utterance_at
        text updated_at
    }
    OBSERVED_ENTITIES {
        text entity_id PK
        text stream_id
        text state_json
        text source
        text observed_at
        integer stale_after_sec
        text uncertainty
    }
    SHORT_TERM_EVENTS {
        text event_id PK
        text trace_id
        text goal_id
        text stream_id
        text visibility_scope
        text visibility_constraints_json
        text capture_policy
        text speaker_person_id
        text raw_content
        text parsed_json
        text provenance
        integer context_tainted
        text retention_class
        integer is_efference_copy
        integer trainable
        text event_timestamp
        text consolidated_at
        text retention_expires_at
        text tombstoned_at
    }
    BELIEF_ASSERTIONS {
        text assertion_id PK
        text subject_key
        text predicate
        text object_value
        text assertion_status
        text provenance
        text visibility_scope
        text visibility_constraints_json
        text capture_policy
        integer context_tainted
        text retention_class
        text content_expires_at
        real confidence
        text source_event_time
        text valid_from
        text valid_until
        text valid_time_precision
        text recorded_at
        text invalidated_at
        text superseded_by_id
        text tombstoned_at
    }
    LTM_EPISODES {
        text episode_summary_id PK
        text stream_id
        text visibility_scope
        text visibility_constraints_json
        text capture_policy
        text participant_ids_json
        text summary_text
        text provenance
        integer context_tainted
        text retention_class
        text content_expires_at
        real importance_score
        text episode_start
        text episode_end
        text created_at
        text tombstoned_at
    }
    SOURCE_ANCHORS {
        text source_id PK
        text author_person_id
        text visibility_scope
        text retention_class
        text created_at
        text content_expires_at
    }
    DERIVATION_EDGES {
        text parent_id PK
        text parent_kind PK
        text child_id PK
        text child_kind PK
        text created_at
    }
    GOALS {
        text goal_id PK
        integer goal_version
        text stream_id
        text owner_person_id
        text visibility_scope
        text visibility_constraints_json
        text summary
        text preapproved_actions_json
        text status
        text created_at
        text updated_at
        text tombstoned_at
        text label_json
    }
    PREAPPROVED_GRANTS {
        text grant_id PK
        text goal_id FK
        integer goal_version
        text toolset
        text tool_name
        text target_resource
        text canonical_args_json
        text authorized_by_person_id
        integer remaining_uses
        text authorized_at
        text expires_at
        text revoked_at
    }
    ACTION_GRANT_CLAIMS {
        text action_id PK
        text grant_id FK
        text goal_id FK
        text claimed_at
    }
    ACTION_RECORDS {
        text action_id PK
        text idempotency_key
        text goal_id FK
        integer goal_version
        text toolset
        text tool_name
        text target_resource
        text arguments_json
        text state
        text receipt_summary
        text consumed_grant_id
        text redacted_reason
        integer reversible
        text reconciliation_hint
        text created_at
        text updated_at
        text tombstoned_at
    }
    PENDING_CONFIRMATIONS {
        text confirmation_id PK
        text action_id FK
        text goal_id FK
        integer goal_version
        text stream_id
        text toolset
        text tool_name
        text target_resource
        text arguments_json
        text action_summary
        text required_approver_ids_json
        text reason
        text created_at
        text expires_at
        text label_json
    }
    WATCH_ITEMS {
        text watch_id PK
        text source_goal_id FK
        text source_event_id
        text owner_person_id
        text visibility_scope
        text delivery_policy
        text description
        text match_hints_json
        text priority
        text on_match
        integer cooldown_sec
        text fired_at
        text expires_at
        text created_at
        text label_json
        text tombstoned_at
    }
    REMINDERS {
        text reminder_id PK
        text delivery_id
        text goal_id FK
        text source_event_id
        text owner_person_id
        text stream_id
        text visibility_scope
        text text
        text due_at_utc
        text due_at_label
        text status
        text delivery_ack_at
        text created_at
        text tombstoned_at
        text label_json
    }
    COGNITIVE_TRACES {
        text trace_row_id PK
        text trace_id
        text event_id
        text stage
        text payload_json
        integer trainable
        text created_at
        text tombstoned_at
    }
    TRACE_CONTEXT_EVENTS {
        text trace_row_id PK
        text context_event_id PK
    }
```

- **Four Transactional Virtual Tables (added in v3):** `short_term_events_fts` (`FTS5`, `secure-delete=1`), `ltm_episodes_fts` (`FTS5`, `tokenize='porter unicode61'`, `secure-delete=1`), `ltm_episodes_vec` (`vec0`, `episode_summary_id TEXT PRIMARY KEY`, `float[384] cosine`), and `belief_assertions_vec` (`vec0`, `assertion_id TEXT PRIMARY KEY`, `float[384] cosine`). `vec0` updates use explicit `DELETE` + `INSERT` inside `BEGIN IMMEDIATE` and progressive KNN oversampling (`max(limit*8, 64) -> 512 -> 4096`).

### 9.3 Schema v4–v8 Label Persistence, Physical Audience & Commitment Lineage Rules

- **Goal Labels (`SCHEMA_VERSION = 4`, `D-B`):** `goals.label_json` persists each goal's complete `InformationLabel` (written on create and monotonic `narrow_goal_label`, cleared on tombstone). Legacy unlabelled (or unparseable) goals stay *unclassified*: they keep their handle (`g1`) for cancel/continue, withhold `summary` from prompts, and combine as tainted `inferred` content (`unclassified_goal_label`).
- **Legacy Anchor Cleanup (`SCHEMA_VERSION = 5`):** One-time migration marking pre-fix `source_anchors` with `content_expires_at IS NULL` from guest, untrusted, unregistered, or unrecorded authors (never `self`) expired so the next retention sweep processes them as expired untrusted roots.
- **Reminder Labels (`SCHEMA_VERSION = 6`, `P4-1`):** `reminders.label_json` stores the creating context+goal label. `personal.list_reminders` admits each reminder by its label (dropping unauthorized, expired, or fenced items and folding surviving labels via `fold_result_labels` into receipt, reply, and trace labels); legacy unlabelled reminders show `[text withheld: reminder has no recorded label]` and count as tainted. At fire time, delivery preserves the stored label's taint, provenance, expiry, capture floor, and `source_ids`: if the creation stream cannot see all label scopes (or is a closed channel with non-household members), delivery reroutes to `dm:<owner>` under `private:<owner>` (or drops if holding another principal's `private:*` or `FAIL_CLOSED_SCOPE`).
- **Confirmation Labels (`SCHEMA_VERSION = 7`, `P4B-1`):** `pending_confirmations.label_json` records the proposing call's context+goal label plus extra action `source_ids` (worker output or recalled memory). Approval folds this label into the approved action's stored output and confirmation reply so `"yes"` never launders a tainted proposal as clean, and fencing any proposal source blocks approval. Pre-v7 confirmations render and approve under the goal's unclassified floor (`tainted`, `inferred`).
- **Physical Audience Flag (`SCHEMA_VERSION = 8`, `A-C2`):** `stream_situations.physical_audience_unverified` (`INTEGER NOT NULL DEFAULT 0`) persists physical-room silent-bystander protection across restarts. When `1`, `evaluate_stream_scopes` withholds `"household"` and `private:*` before prompt assembly. Normalized speaker templates live in a separate owner-only (`0o600`) SQLite store (`VoiceTemplateStore`, `PRAGMA secure_delete=ON`, WAL truncate on revoke) so raw PCM and biometric vectors never enter the main cognitive DB or traces.
- **Scope Follows Label:** Wherever stored text keeps a routing `visibility_scope` alongside `label_json` (goals, reminders, watches, worker anchors), `visibility_scope` is the strictest scope of the label—never the broader scope of the creating turn or goal. Legacy unlabelled watches count as unclassified (`tainted`, `inferred`).
- **Ungrounded Commitments Count Everything in View (`P4E-1`, `P4F-1`, `P4F-2`):** When a durable proposal's predicate and value are not grounded in the restricted commitment context, its label combines every window turn and goal in view (preserving dependencies even for zero-word-overlap paraphrases). A goal summary adding words outside the restricted context is kept only when nothing else is in view; otherwise it defaults to the current request.
- **Commitment Lifetime (`P4E-2`, `P4F-3`, `P4G-3`):** Reminders and watches created from trusted (untainted, non-`external_untrusted`, non-`inferred`) content do not inherit their request's raw-STM retention window or a trusted fact's TTL (`commitment_storage_label`): reminders live until delivered/cancelled and watches until `WatchItem.expires_at` (while explicit purge of any source still removes them via `derivation_edges`). Tainted/untrusted commitments keep their binding `content_expires_at`; if a reminder's label has expired when due, nothing is sent and status becomes `failed` (not `outcome_unknown`).
- **Lineage Follows Label (`P4G-1`, `P4G-2`, `P4I-1`):** Every stored artifact whose label names `source_ids` writes `derivation_edges` to each source (including `PrivateWatchLane` DM goals, watches, and reminders). Stage 1/2 perception traces link to every rendered `WatchItem`, its request, and its goal; `short_term_events.parsed_json` is written onto the event row only when no window turns or watches entered Stage 2.

### 9.4 Separated Lineage, Erasure & Locked Policy Decisions 1 & 2 (`PrivacyManager`)

1. **Pre-Capture `NO_STORE` & Always-Ephemeral Forget Ingress:** `CapturePolicy.NO_STORE` writes zero SQLite rows (no STM, traces, or stubs). `FORGET_REQUEST` candidates remain in RAM until Stage 2 classification and are RAM-evicted on every branch.
2. **Three-Way Lineage Split:**
   - **Prompt Exposure (`trace_context_events`):** Wipes exposed `cognitive_traces` without deleting unrelated user commitments.
   - **Content Dependency (`derivation_edges`):** Cascades explicit forget and retention expiry across genuinely dependent artifacts.
   - **Control Authority (`owner_person_id`, `author_person_id`, `goal_version`):** Governs cancel, confirm, and `authorize_forget_roots` (never derived by walking dependency or exposure graphs).
3. **Locked Policy Decision 2 — Post-Deletion Action Safety Stubs & Purge Fences:**
   - Reference-counted `_FenceClaim` entries populate `_purge_fence` before awaiting `write_lock`; rollback releases only the failing flow's unclaimed provisional IDs, while commit makes entries permanent (`R-FN1`).
   - Pending actions (`PROPOSED`, `AUTHORIZED`) are cancelled and deleted. Executed actions (`SUCCEEDED`, `FAILED`, `OUTCOME_UNKNOWN`) on non-`NO_STORE` turns are redacted into content-free stubs (`redacted_reason = "erased_source"`, allowlisted `safe_stub_tool_allowlist` tool name, and verified `safe_stub_verified_resources` resource only when `state != FAILED`; zero arguments or receipt text). Purging an `EXECUTING` action transitions it to `OUTCOME_UNKNOWN` and blocks late receipts from resurrecting erased data. Commit runs under `PRAGMA secure_delete = ON` + FTS5 `secure-delete=1` and verifies `PRAGMA wal_checkpoint(TRUNCATE)` (`busy == 0`).
4. **Locked Policy Decision 1 — Bounded LTM Retention, `SOURCE_ANCHORS` & Committed Sweep Contract:**
   - Raw STM retention (`config/security.yaml`): `OWNER = None`, `HOUSEHOLD = 90d`, `GUEST = 7d`, `UNTRUSTED = 1d`.
   - Approved LTM retention: `OWNER = None`, `HOUSEHOLD = 365d` (`household_ltm_indefinite_opt_in: false` default), `GUEST <= 7d`, `UNTRUSTED <= 1d`. Clocks run strictly from original `source_event_time` (never reset by consolidation, recall, or later speakers; mixed sources take `min`).
   - When 90-day household STM expires while 365-day LTM survives, `RetentionSweepApplier` retains a content-free `source_anchors` row (`source_id`, `author_person_id`, `visibility_scope`, `retention_class`, `created_at`, `content_expires_at`) so later explicit forget requests still cascade to surviving LTM; orphaned anchors and edges are garbage-collected automatically.
   - **Untrusted-Derived Commitments (`H1-P3`):** An owner's tier never exempts artifacts descending from an expiring untrusted, tainted, or guest root: derived reminders and watches are wiped; derived goals are wiped, or redacted in place (clearing summary, pre-approved actions, and grants, severing untrusted lineage, and bumping `goal_version`) while an independent clean commitment still references the goal; `awaiting_confirmation` goals left without confirmations are cancelled.
   - **Committed Sweep Contract (`C12`, `R-PC1`):** Runs inside one `BEGIN IMMEDIATE` transaction with zero LLM/network calls: `RetentionSweepPlanner.plan` reads expired roots and dispositions into a content-free `SweepPlan` bound to `SweepTransaction`; `_FenceClaim` fences wiped IDs (excluding surviving anchors); `RetentionSweepApplier.apply` executes writes in deterministic order; after commit, RAM eviction, `_resync_retention_goals`, and `checkpoint_wal_truncate` all run even if an earlier post-commit step raises (re-raising the first error and reporting `incomplete_checkpoint` if WAL truncation is busy).
5. **Opt-In Dataset Export:** `trainable` defaults to `0`; `CognitiveTraceStore` exports strictly `WHERE trainable = 1 AND tombstoned_at IS NULL` subject to `InformationLabel` persistence/visibility checks.

---

## 10. Three-Stage Perception, State Machines, Executive, Workers & Output

### 10.1 Stage 0–2 Perception Rules (`src/cat_ai/perception/`)

- **Stage 0 (`pre_gate.py`, `< 1 ms`, Zero LLM):** Every shortcut requires **all three**:
  1. Verified stream admission (`is_sender_admitted_for_turn`) and control authority (`can_issue_stream_control`).
  2. Addressed to the AI: `@cat` / `cat-ai` (bare `"cat"` excluded to avoid pet-cat false positives; on `Modality.AUDIO` only, spoken wake phrases `"hey cat"`, `"okay cat"`, `"ok cat"`, `"cat ai"`, `"cat-ai"` normalize consistently across Stage 0 detection and `cancel_phrase_kind()`), reply-to-self, admitted `private_dm`, or speaker within `latch_window_sec` (`45s` config) using `time.monotonic()` (`<= 2.0s` skew tolerance in replay) with `floor_holder_person_id in ("self", speaker_person_id)`.
  3. Matching active target in `stream_id`: active output (`speech_stop_phrases`), active owned goal (`singular_cancel_phrases` cancels most-recent speaker-owned goal; `plural_cancel_phrases` cancels all speaker-owned goals, or all stream goals for `owner`), or a **unique** unexpired `PendingConfirmation` matching `confirmation_allowlist` from `required_approver_ids` (simultaneous confirmations trigger explicit disambiguation).
- **Stage 1 (`micro_gate.py`, Slot 0) -> Stage 2 (`full_parser.py`, Slot 0 Suffix Extension):**
  - Stage 1 evaluates 1-token pre-sampling `{S, N, E}` logprobs (`engage_min_prob: 0.95`, `note_min_prob: 0.50`, `proactive_cooldown_sec: 30`); `candidate_mass < min_candidate_mass` (`0.50`) triggers low-confidence fallback to Stage 2.
  - **Structural Empty-Agenda Silence Invariant:** Unaddressed ambient turns with `in_active_latch == False` and an empty `AttentionAgenda` clamp `E -> S/N`, guaranteeing zero unsolicited interrupts.
  - `AttentionAgendaManager` (`<= 12` `WatchItem`s, `asyncio.Lock`-serialized) never evicts higher-priority items for lower-priority items, tie-breaking by `(priority_rank, expires_at, created_at)`.
  - Stage 2 emits `FullParseLLMOutput` (`complexity_hint` selects Slot 1 thinking cap `0` / `256` / `768`). Typed `InternalEvent`s bypass Stage 0–2 completely under per-key rate limits.

### 10.2 Cognitive, Goal & Write-Ahead Action State Machines

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> ADMISSION : External Percept
    IDLE --> GOAL_RESUME : Typed InternalEvent
    IDLE --> CONSOLIDATING : Idle Timeout (Slot 2, Priority 40)
    CONSOLIDATING --> ADMISSION : Live Activity / Priority 30 Preempt -> SSE Abort + /slots Release

    ADMISSION --> IDLE : Unadmitted Closed-Stream Sender (Quarantined)
    ADMISSION --> PRE_GATE : Verified Admission + InformationLabel

    PRE_GATE --> SPEECH_STOP : Verified Addressed Quiet / Hold On (<1ms)
    PRE_GATE --> CANCEL_GOAL : Verified Addressed Cancel (<1ms)
    PRE_GATE --> FORGET_FLOW : Ephemeral Forget Candidate (RAM-Only)
    PRE_GATE --> MICRO_GATE : Ambient Turn (Slot 0)
    PRE_GATE --> FULL_PARSE : Addressed Mention / DM / Reply / Unique Confirm

    MICRO_GATE --> IDLE : S -> SILENT
    MICRO_GATE --> FULL_PARSE : N or E (Same-Context Slot 0 Suffix)
    FULL_PARSE --> IDLE : NOTE only
    FULL_PARSE --> EXECUTIVE : ENGAGE (or Isolated PrivateWatchLane -> dm:owner)
    GOAL_RESUME --> EXECUTIVE : One-Shot Claim + goal_version + Fence OK

    EXECUTIVE --> IDLE : observe_only
    EXECUTIVE --> STREAM_OUT : respond / clarify / ask_confirm (Chunk-Checked)
    EXECUTIVE --> ASYNC_WORKER : ack_and_work (CAS awaiting_worker + Freeze 1-Shot Grants)
    EXECUTIVE --> ACTION_CLAIM : execute_tools (Restricted Commitment + BEGIN IMMEDIATE Claim)

    ACTION_CLAIM --> EXECUTIVE : Denied / Confirm Required / CAS or Fence Failure (0 MCP Calls)
    ACTION_CLAIM --> ACTION_EXEC : Claimed EXECUTING (Grant 1->0)
    ACTION_EXEC --> RECONCILE : Timeout / Mid-Exec Cancel -> OUTCOME_UNKNOWN -> Read-Back Hint
    RECONCILE --> EXECUTIVE : Reconciled Receipt
    ACTION_EXEC --> EXECUTIVE : Verified Receipt (L1-P3 Post-Trace Fence/Abort Check)
    ASYNC_WORKER --> GOAL_RESUME : InternalEvent(worker_completed) or Dropped-Job Release (active, v+1)

    SPEECH_STOP --> IDLE : Playback Stopped (Goals & Due Reminders Preserved)
    CANCEL_GOAL --> STREAM_OUT : CAS cancelled + Abort Slot 1/2 SSE + Reconcile
    FORGET_FLOW --> IDLE : Auth Roots + Fixed-Point Purge + WAL Truncate
    STREAM_OUT --> IDLE : Per-Sink DeliveryAuthorization + Labelled Efference Copy
```

- **`GoalRecord` CAS Lifecycle (`goals.py`):** `active` -> `awaiting_worker` / `awaiting_confirmation` / `completed` / `cancelled` / `superseded`. Dropped worker jobs or restarts without cancellation transition `awaiting_worker -> active` with `goal_version + 1` (`D-I`), invalidating late completions and old-version grants; failed turns settle newly created goals via `settle_goal_after_failed_turn` (`P4-3`).
- **`ActionRecord` Write-Ahead Lifecycle (`actions.py`):** `PROPOSED -> AUTHORIZED | DENIED | CANCELLED`; `AUTHORIZED -> EXECUTING | CANCELLED`; `EXECUTING -> SUCCEEDED | FAILED | OUTCOME_UNKNOWN`.

### 10.3 Executive Guards, Quarantined Workers & `OutputCoordinator`

- **Receipt-Grounded Output (`planner.py`, `stance_handlers.py`):** `detect_ungrounded_action_claim` and `detect_ungrounded_receipt_claim` inspect active, passive (*"The front door is now unlocked."*), and sentence-start (*"Unlocked the front door!"*) clauses across both tool-free and tool-using turns, substituting deterministic `build_receipt_grounded_fallback(outcomes)`. Abort and purge-fence checks re-run after recording the receipt trace and before emitting the receipt reply (`L1-P3`).
- **Worker Sandbox Hardening (`workers/`, `mcp/builtin_servers/`):**
  - `ResearchWorker` + `ReadabilityFetchToolset`: `allow_live_network = False` offline fixtures by default; live mode blocks private/loopback/link-local/CGNAT/ULA/NAT64/6to4/Teredo/non-canonical IPs and pins validated DNS IPs inside `_PinnedIPNetworkBackend` (`httpcore.AsyncConnectionPool`, `trust_env=False`, `<= 5` validated redirect hops, `<= 2 MiB` body), enforces `<= 2,000` tokens/page and `<= 12,000` cumulative tokens/job (`Decimal` `2.8 chars/token`) within Profile A's `<= 10,000` input budget, and stamps `provenance="external_untrusted"`, `context_tainted=True`, `<= 1d` TTL.
  - `CodingWorker` + `DevReadonlyToolset`: Fails closed when `dev_root_dir` is `None`; step-by-step `resolve_jailed_path` blocks `..`, absolute paths, symlink escapes/`ELOOP`, `.git`/`.venv`/`node_modules`/`__pycache__`, binary files, and `.env*`/`*.db*`/`*.sqlite*`/`*.pem`/`*.key` (`<= 400` lines, `<= 64 KiB`); `search_code(literal=False)` uses `google-re2` exclusively (`8 MiB` RE2 memory cap, zero CPython `re` fallback, `D-E`) under a shared `2.0s` `_WalkDeadline` across directory walk and file scan (`P4-4`); `verbatim_block` bypasses Executive paraphrasing untouched.
- **Deterministic `OutputCoordinator`, Revocable `PlaybackTicket` & Reminder Lifecycle (`output/coordinator.py`, `personal.py`, `audio/output_sink.py`):** Zero LLM calls; re-validates `DeliveryAuthorization` before each sink and at every streaming chunk boundary; decouples `SpeechStop` from `ReminderDeliveryState` (`pending -> due -> delivered | failed | outcome_unknown` tracked by `delivery_id`, falling back to registered text/DM sinks under `SpeechStop` and recovering `due` reminders on `start()` or `resume_stream_playback`). For acoustic playback (`AudioPlaybackSink`), `OutputCoordinator` mints a per-delivery `PlaybackTicket(playback_id, delivery_id, playback_epoch, authorization)` over finalized validated outputs only (`A-C4`), advances `playback_epoch` synchronously on `LocalPlaybackInterruptSignal` (playback-only scope without aborting unrelated turns/goals, `A-H2`), `SpeechStop`, purge fences, or audience revision changes (`A-C3`), and marks reminders `DELIVERED` only upon a matching `PlaybackAck(status="completed")` after final device block emission (`P8`).

---

## 11. Multi-Modal Extensibility (Text-First -> Audio & Vision)

- **v1 Text (Implemented):** Concurrent multi-speaker CLI simulator (`cat-ai-sim`: `<speaker>: <msg>`, `/dm <speaker>: <msg>`, `/room <name>`, `/capture <mode>`, `/watch <owner> <hints> | <desc>`, `/sleep [max_batches]`, `/forget [N]`, `/resume`, `/state`, `/goals`, `/quit`) + Phase 3.2 Matrix/Discord/WebSocket chat bridges supplying `audience_mode = "complete_member_list"`.
- **v2 Passive Local Audio (`A0`–`A3` Implemented on CPU/Mocks; `A4`–`A5` Live Hardware / 5070 Pending):** Because `Muse-Glimmer-1.5-30B` is vision+text only (no audio encoder), local voice uses the four-plane `src/cat_ai/audio/` pipeline configured via `config/audio.yaml` (disabled by default):
  1. **Real-Time Device Plane (`A1`):** Preallocated SPSC PCM capture ring and epoch-gated playback ring (`ring_buffer.py`, zero `asyncio.Queue` in callbacks), host resampling outside callbacks (`resampler.py`), CPU Silero/energy VAD & two-stage barge-in endpointer (`vad.py`) emitting scoped `LocalPlaybackInterruptSignal`, verified-AEC loopback gate failing closed to half-duplex/PTT (`aec_gate.py`), listening/mute/guest-privacy controls (`realtime_seam.py`), and 6 separately measured latency metrics (`types.py`).
  2. **Cognitive & Trust Plane (`A0`, `A2`):** Immutable `UtteranceSession` binding parallel STT (`FasterWhisperSttEngine` / `MockSttEngine` with multi-signal silence-artifact filtering) and attribution-only speaker verification (`SpectralSpeakerVerifier` / `VoiceTemplateStore` / `cat-ai-voice-enroll` CLI, `0o600` owner-only templates, zero raw PCM stored). `AudioRoomAdapter` unconditionally enforces `physical_audience_unverified=True` (`public`-only prompts/speech) and `CapturePolicy.NO_STORE`, minting one-shot `AudioIngressVerifier` attestations (`0.85` hard cap, `voice_attribution` denied all writes/confirm/cancel).
  3. **Revocable Acoustic Delivery Plane (`A0`, `A2`):** `AudioOutputSink` speaks finalized, schema-validated, receipt-grounded `OutgoingAction`s only (sentence-streamed post-validation via CPU `KokoroTtsEngine` + `PiperTtsEngine` fallback), revalidating `PlaybackTicket` before synthesis/enqueue/playback and returning per-`playback_id` `PlaybackAck`s (`P8`).
  4. **Allocator Plane (`A3`):** `AudioResourceManager` registers per-device `(worker, transient_mib)` pool pairs on the shared `PriorityResourceAllocator` with zero core scheduler edits (`PERCEPTION` priority `10` STT, `EXECUTIVE` priority `18` TTS, `WORKER` priority `30` speaker-ID), bounded `ThreadPoolExecutor(max_workers=1)` workers, native-completion `AudioPoolLifecycleHooks` retaining leases until OS thread exit (or quarantining past `release_timeout_sec`), generation-guarded late-result discard, separate static `ResidentModelAllocation` accounting, and explicit `CUDA_VISIBLE_DEVICES` / PCI mapping validation.
  5. **Next Hardware Milestones (`A4`–`A5`):** Live PipeWire/PortAudio capture/output & AEC probe + isolated STT offload onto RTX 5070 (`A4`), followed by single-variable dual-GPU tuning (Kokoro CPU vs. GPU, DFlash placement, layer split, freshness-stamped `RoomQuietHint` elastic background budgets) in `A5`.
- **v3 Vision (`A6` — Native via `Muse-Glimmer-1.5-30B` `mmproj`, No Separate VLM):** `Muse-Glimmer-1.5-30B` ships a native `1.9B` 50-layer ViT vision projector (`mmproj`, `image-text-to-text`, dynamic aspect-ratio grid up to `1024` tokens/image, compatible with `DFlash-2` and KV prefix matching). Under Profile B (`RTX 4090` + `RTX 5070`), `A6` adds multimodal content-part support in `LlamaServerClient`, exact multimodal token counting for `PriorityResourceAllocator` admission, RAM-only ephemeral image attachments bound to `InformationLabel` / `audience_revision` (zero image blob persistence in SQLite/traces/WAL), and a CPU frame-diff/motion gate for passive cameras.

---

## 12. Failure Modes & Resilience Matrix

| Failure Mode | Risk | Concrete Mitigation in `cat-ai` v2.3 |
| :--- | :--- | :--- |
| **Ambient shortcut misfire or remote non-member stop** | *"Yeah, go ahead"* to Bob approves an action, or outsider halts Alice's DM | Verified stream admission runs before Stage 0; shortcuts require admission + control authority + addressed-to-AI + active stream target + unique confirmation. |
| **Silent bystander or RAM window privacy leak** | Private DM secret or `PRIVATE_ONLY` turn leaks into shared room via RAM | Every `WindowTurn` carries `InformationLabel`; `ContextAssembler` filters by audience; private `WatchItem`s use `PrivateWatchLane`; `audience_revision` aborts active streams at chunk boundaries. |
| **Cross-percept `NO_STORE` promotion / retention laundering** | Ephemeral bystander turn or guest efference persists permanently under later owner turn | `NO_STORE` dominance + `min(E(x))` deadlines + `D-G` 8-turn efference inheritance; policy switches evict incompatible RAM turns; durable side-effect gate blocks `NO_STORE` writes. |
| **Mixed-speaker transitive over-deletion** | Guest forgetting an old greeting wipes owner's unrelated reminder via 8-turn window | Separated `trace_context_events` exposure vs. `derivation_edges` dependency vs. control ownership; durable commitments isolated in `build_restricted_commitment_bundle`. |
| **Duplicate grant replay or cancel/dispatch race** | Single pre-approval replayed 5x on tainted turn, or cancelled goal runs a write | Atomic `BEGIN IMMEDIATE` `claim_action_for_execution` verifies live policy/version/fence, consumes `remaining_uses` (`1 -> 0`), commits `EXECUTING` pre-MCP, and serializes with CAS cancel. |
| **Premature or passive/sentence-start false action claims** | Streams *"The front door is now unlocked"* without verified receipts | `ExecuteToolsOutput` omits `streamable_reply` in GBNF; `detect_ungrounded_action_claim` / `detect_ungrounded_receipt_claim` catch active, passive, and sentence-start claims across all turns. |
| **Action timeout ambiguity & post-deletion late receipts** | Device mutated before timeout, or late receipt resurrects erased secret | Write-ahead `OUTCOME_UNKNOWN` + `reconciliation_hint` read-back; Decision 2 safety stubs keep zero arguments/receipts and block late-receipt secret reinsertion. |
| **Queued reminder loss on `SpeechStop` or restart** | `SpeechStop` marks due reminder delivered without output, or fenced reminder fires | `SpeechStop` decoupled from `pending -> due -> delivered` (`delivery_id`); text-sink fallback; startup & `resume_stream_playback` recovery with fence/label revalidation. |
| **Slot overlap, delayed remote erase, or KV overflow on abort/saturation** | Aborted SSE still decodes, timed-out `erase_slot` wipes a new occupant, or concurrent slots exceed `24,576` KV | `PriorityResourceAllocator` + `InferenceQueue` enforce single-charge conservation, transition-peak replacement (`max(old, new)` or confirmed erase), fail-closed admission halt on `reported_occupancy > grant`, `ambiguous_remote_op` quarantine fencing (`P2-C1`), strict live `/apply-template` + `/tokenize` admission (`P2-H1`), 5-checkpoint `ContextValidationStamp` invalidation (`P2-C4`), and `/slots` + `POST /slots/:id?action=erase` confirmation. |
| **Crash loses confirmations, goals, watches, or entities** | Process restart orphans active commitments | All 19 relational + 4 virtual tables persist transactionally in one SQLite WAL database and reload in `CognitiveEngine.start()`. |
| **Deletion leaks via traces, vectors, WAL, or edges** | Forgotten secret survives in traces, `vec0` embeddings, or `.db-wal` | Reference-counted `_FenceClaim` + fixed-point closure across relational/FTS5/`vec0` + edge/anchor GC + `secure_delete=ON` + verified `wal_checkpoint(TRUNCATE)`. |
| **Voice replay, silent room bystander, stale TTS, or abandoned native audio job** | Replayed voice triggers a write, room speech leaks household data, revoked TTS speaks aloud, or cancelled native STT/TTS leaks compute | `AudioIngressVerifier` one-shot attestation + `0.85` cap + `voice_attribution` write/confirm/cancel denials (`A-C1`); `physical_audience_unverified=True` + `NO_STORE` (`A-C2`); finalized-only `PlaybackTicket` + lock-free `playback_epoch` silence gate (`A-C3`/`A-C4`); `AudioResourceManager` retains unit/scalar charge in `releasing`/`quarantined` until native thread exits and discards stale results (`A-H5`). |

---

## 13. Evaluation-First Phased Roadmap & Acceptance Gates (`P1`–`P12`)

- **Phase 0 (`llama-server` Probes, Eval Harness & Single-MoE Baseline — Complete):** Frozen schemas, 2-pass `LlamaServerClient`, `CognitiveTraceStore`, hardware probes (`cat-ai-probes`), 10-conversation closed-loop multi-party benchmark (`tests/eval_conversations/{calibration,test}`, ~330+ turns, leading with `fp_per_100_ambient` Wilson 95% CI and honest `synthetic_seed_labels` provenance), and apples-to-apples `SingleMoEBaselineRunner`.
- **Phase 1 (Core Stateful Loop, Information Flow, Atomic Dispatch & `P1`–`P12` — Complete):**
  - **P1 (Admission & scope):** Closed-channel non-members/unverified senders blocked from content, goals, watches, confirmations, and Stage 0 controls; membership changes revoke access.
  - **P2 (Transitive visibility & capture):** `InformationLabel`s survive RAM, restart, recall escalation, and handoffs; `PRIVATE_ONLY` and `NO_STORE` never leak or trigger unaccounted writes; mid-stream `audience_revision` changes halt active chunks.
  - **P3 (Unrelated commitment survival):** Guest forgetting an earlier turn never wipes an owner's independently grounded reminder/watch; rewrapping broad proposals cannot forge independence.
  - **P4 (Genuine transitive erasure):** Cross-speaker quotes, efference copies, cancel acks, denied/unmatched forget commands, `> 500`-ID chunked closures, edge cleanup, WAL truncation, and `EXECUTING` -> safety-stub lifecycle (`NO_STORE` leaves zero stub).
  - **P5 (Expiry vs. explicit forgetting):** `source_event_time` clocks unreset by recall/consolidation, mixed-source `min` expiry, `365d` household LTM survival with `source_anchors` cascade + orphan GC, guest/untrusted efference expiry.
  - **P6 (Cancel/dispatch race):** Pre-claim cancel/revocation/CAS failure -> `0` MCP invocations; post-claim cancel halts remaining batch calls and preserves `OUTCOME_UNKNOWN`.
  - **P7 (Grant & approval replay):** One-shot `remaining_uses` (`1 -> 0`) across batch/concurrency/restart; `HIGH_RISK_WRITE` always confirms; ambiguous simultaneous confirmations disambiguate.
  - **P8 (Interrupt & reminder lifecycle):** `SpeechStop` halts playback without marking `due` reminders `delivered`; restart recovery, `delivery_id` ack deduplication, fence & label revalidation.
  - **P9 (Bounded parsing):** $O(n)$ non-backtracking rejection of adversarial duration strings (`personal.py`) and linear-time `google-re2` code search (`dev_readonly.py`) without event-loop blocking.
  - **P10 (Scheduler, interrupt & slot safety):** Non-blocking Stage 0 stop/cancel during active decode, 4-boundary abort, `/slots` server-confirmed release, Slot 0 prefix reuse, and live RTX 4090 `< 23.0 GiB` gate.
  - **P11 (Receipt-grounded output):** Active, passive, and sentence-start ungrounded action claims replaced on both tool-free and tool-using turns.
  - **P12 (Agenda & time):** Priority-preserving locked `<= 12` eviction, monotonic live latch + `<= 2.0s` replay skew, silent shared room + private DM nudge.
- **Phase 2 (3-Time LTM, Hybrid Recall, Preemptible Sleep, Async Workers & C0–C14 Refactor — Complete):** `SCHEMA_VERSION = 7` (`belief_assertions`, `ltm_episodes`, `FTS5`, `sqlite-vec`, CPU `FastEmbedProvider`, goal/reminder/confirmation `label_json`), `MemoryMerger`, trust-partitioned `ConsolidationDaemon`, `ResearchWorker` & `CodingWorker` with one-shot `WorkerReentry`, decomposed runtime lanes (`C0`–`C14`), and live `slot2_contention` probe gate.
- **Phase 3 (Local Audio Pipeline, Real Bridges, Trace Inspector & Native Vision — In Progress):**
  - **Phase 3.3 Local Audio `A0`–`A3` (Complete, `e21535a`..`217560b`):** `SCHEMA_VERSION = 8` (`physical_audience_unverified`), `IdentityBasis` + `AudioIngressVerifier` + `PlaybackTicket`/`LocalPlaybackInterruptSignal` (`A0`), real-time SPSC rings/VAD/verified-AEC/half-duplex seam (`A1`), end-to-end CPU/mock `AudioRoomAdapter` + finalized-only `AudioOutputSink` + `VoiceTemplateStore` / `cat-ai-voice-enroll` (`A2`), and `PriorityResourceAllocator` audio pool adapter with bounded native executors (`A3`).
  - **Remaining Phase 3 Work:** Live audio hardware/PipeWire/AEC & RTX 5070 isolated STT bring-up (`A4`), single-variable dual-GPU tuning & `RoomQuietHint` elastic background budgets (`A5`), native Glimmer `mmproj` vision (`A6`), read-only trace inspector UI & opt-in LoRA audit (`3.1`), Matrix/Discord/WebSocket chat bridges (`3.2`), and deferred live Home Assistant MCP (`3.4`, `virtual_home.py` disabled in default runtime config and retained for tests).

---

## 14. Explicitly Deferred / Non-Goals (Scope-Creep Guardrails)

| Deferred Item | Why Left Out of Phases 0–2 | Concrete Trigger to Revisit |
| :--- | :--- | :--- |
| **1. Physical Disk / Backup / OS Swap Block Shredding** | `PRAGMA secure_delete=ON`, FTS5 `secure-delete=1`, `wal_checkpoint(TRUNCATE)`, RAM-only KV cache, and transactional trace/vector purging cover single-host privacy without SSD wear-leveling complexity. | Multi-tenant deployment or regulated compliance storage requirements. |
| **2. Large Multi-Week Benchmark Corpus Upfront** | 10 complete multi-party conversations (~330+ turns with Wilson 95% CIs & Cohen's $\kappa$) + fault-injection suites unblock real measurements immediately while marking thresholds provisional. | Live multi-day Phase 2/3 usage reveals rare ambient false-interrupt patterns. |
| **3. Dedicated Graph DB (Neo4j / Kuzu) & Multi-Hop Graph Engine** | SQLite relational tables + `derivation_edges` + `FTS5` + `sqlite-vec` handle all lineage and hybrid recall atomically in one WAL database without external server churn. | Entity/edge scale exceeds hundreds of thousands of rows with measurable join latency. |
| **4. Formal Probabilistic Truth-Maintenance Calculus** | Bayesian/Dempster-Shafer belief networks are brittle; 3-time intervals + provenance + `contested` status let the Executive surface competing evidence cleanly. | Frequent unresolved multi-source belief contradictions observed in held-out evals. |
| **5. Continuous Idle "Inner Monologue" LLM Polling** | Unprompted idle LLM loops waste GPU power and induce hallucinated state drift; cognition wakes strictly on `Percept`s, typed `InternalEvent`s, or bounded idle consolidation batches. | Never planned as an unbounded loop; proactive behavior stays event- or timer-driven. |
| **6. Upfront LoRA Fine-Tuning & Multi-LoRA Serving** | Zero-shot `Qwen3-30B-A3B` + calibrated logprobs must be measured first; fine-tuning before trace error analysis is premature optimization. | Held-out Phase 2/3 evaluation hits an unfixable accuracy or latency ceiling on Stage 1/2 or `coding`. |
| **7. Purchasing a Secondary GPU (Profile B) Upfront** | Shared-GPU contention probes (`35.90 / 36.83 ms` Slot 0 p50/p95 under Slot 1+2 load) prove single-4090 text-first viability without extra hardware cost/power. | Moving to always-on v2 local Audio (`faster-whisper` + TTS) or exceeding single-GPU latency gates. |
| **8. Live External Bridges & Physical Smart-Home Actuation** | Concurrent CLI room/DM simulator + deterministic `virtual_home` (disabled in default runtime config, enabled in tests) / `personal` / fixture-backed `web_research` sandboxes keep security and fault-injection testing deterministic and safe. Live Home Assistant MCP is deferred until the local HA server and smart devices are configured. | Chat bridges enter in Phase 3.2; Home Assistant MCP revisits once HA + devices are ready, passing the same `MCPRegistry` 3-question gate and `OUTCOME_UNKNOWN` reconciliation contract. |
| **9. Token-Level LLM Attribution, Physical Effect Reversal & Uncooperative Recall** | LLMs cannot prove token independence (solved via restricted commitment bundles + conservative labels), and erasure cannot undo physical device actions or recall sent adapter text (solved via safety stubs + per-sink `DeliveryAuthorization`). | Never claimed as absolute; Phase 3 external adapters add transport-level idempotency keys. |

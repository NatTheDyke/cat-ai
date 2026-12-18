# `cat-ai` — Cognitive Architecture Design Specification

> **Status:** v2.2 (**Frozen Pre-Implementation Blueprint — Ready for Phase 0**)
> **Confirmed Hardware:** NVIDIA RTX 4090 (**24.00 GiB** VRAM) — Default **Profile A** runs a single sparse MoE (`Qwen3-30B-A3B`) across 3 pinned KV slots; **Profile B** adds a dedicated Perception/Sensory GPU (e.g., RTX 2080 Super 8 GiB or RTX 3060 12 GiB; requires Stage 1 threshold recalibration)
> **Inference Server:** `llama.cpp` (`llama-server`, explicit `id_slot` pinning, `--flash-attn on`, `q8_0` KV cache, streaming SSE abort, pre-sampling token `logprobs`; Phase 0 probes `--kv-unified` and thinking-cap mechanics)
> **Tooling & Security:** Model Context Protocol (**MCP**) with fixed prefix-cached fast toolsets, isolated worker toolsets, untainted `PreApprovedAction` grants, full taint propagation, audience-mode memory visibility, and write-ahead durable `ActionRecord` accounting
> **Primary Mode:** Always-On Ambient Companion (Text-First, Modality-Agnostic Core)
> **Stack:** Python 3.12+, `asyncio`, `Pydantic v2` (`frozen=True`, `AwareDatetime`), SQLite (`WAL` + `secure_delete=ON` + `FTS5` + `sqlite-vec`, Postgres-ready)

---

## 1. Vision, Principles & Empirical Grounding

`cat-ai` is a cognitive AI system modeled around human information processing rather than a stateless request-response chatbot. Its core unit is **not** a prompt-to-reply LLM call; it is a **continuously stateful process** that takes its current state and a new observation (external or internal), updates its state, and *optionally* acts—invoking language models only where perception, reasoning, or offline consolidation genuinely requires them.

### 1.1 Seven Non-Negotiable Principles

1. **Represent the Present Separately from the Past:** Current circumstances (`WorldState`: audience presence, observed device states, active goals, open actions, pending confirmations) are maintained deterministically by the runtime and checkpointed to SQLite rather than reconstructed from episodic memory on every turn.
2. **Passive-First, Commitment-Guided Attention:** The system defaults to silence, but active goals and user watch-requests populate a compact persistent `AttentionAgenda` so perception can catch background events relevant to existing commitments (delivering private matches as private DM nudges rather than leaking them aloud).
3. **Modality-Agnostic Core (Text-First, Voice/Vision-Ready):** Swappable `SensoryAdapter`s emit canonical `Percept`s; internal state changes emit typed `InternalEvent`s. Text adapters are permanent first-class interfaces alongside future audio/vision adapters.
4. **Separate Capabilities (MCP) from Cognitive Modes (Models):** Standard integrations (smart home, reminders, calendar, search APIs) live in plug-and-play **MCP servers**. The Executive handles conversation, planning, and **fast low-noise MCP tools directly**, delegating to isolated async **cognitive workers** (`research`, `coding`) only for context quarantine, distinct model/LoRA profiles, or long-running work.
5. **Enforce Identity, Permission, Pre-Approved Intent, Audience Privacy, and Truthful Outcomes in Code:** Authorization checks Identity, static RBAC/resource ACLs, *and* untainted Goal-Scoped `PreApprovedAction` grants; private memories check `audience_mode` (never assuming "who spoke" equals "who can see"); actions use a write-ahead lifecycle (`OutcomeUnknown` reconciled via `ObservedEntityState`); and streamed replies never claim tool success before validated receipts exist.
6. **Real Hardware Physics First:** Consistent GiB VRAM math, explicit `id_slot` pinning, Slot 0 prompt-prefix extension, pre-generation thinking budgets, and `llama-server` probes (`--kv-unified`, thinking caps, SSE abort) are verified before cognitive implementation.
7. **Evaluation-First & Scope-Disciplined:** Measure contention and build a multi-conversation replay harness + single-MoE baseline *first* (treating initial thresholds as provisional with confidence intervals), while explicitly documenting deferred capabilities (Section 14) to prevent scope creep.

### 1.2 Lineage from Whiteboard v0 to Frozen v2.2

| Whiteboard v0 Concept | Concrete `cat-ai` Subsystem | Key v2.2 Evolution |
| :--- | :--- | :--- |
| `Voice input (passive)` | `SensoryAdapter` + `PerceptAggregator` + `InternalEvent`s | Modality-agnostic `Percept` bus + typed internal wakeups + pre-capture `CapturePolicy`. |
| `Context Parser` (`Speaker`, `Target`, `Intent`) | **3-Stage Perception** + `AttentionAgenda` + `IdentityResolver` | Addressed-to-AI Stage 0 shortcuts (<1 ms) → Stage 1 1-token logprob Micro-Gate (Slot 0, seeing `AttentionAgenda`) → Stage 2 suffix-extended Full Parse (100% Slot 0 prefix reuse). |
| `Who is speaking to who about what` | `ParsedSituationEnvelope` + `WorldState` | Explicit `SituationalState` (with `audience_mode`) & `OperationalState`; Attend / Retain / Intervene separated; private `WatchItem`s deliver private DM nudges. |
| `Person_lookup / Person_db` | `PersonEntityStore` (Static RBAC + Resource ACLs) | Security-critical permissions strictly separated from LLM-learned attributes; paired with adapter-derived `identity_confidence`. |
| `Short term` / `Long term` + `merge` | 4-Tier 3-Time Memory + `DERIVATION_EDGES` + `PrivacyManager` | Event time vs. valid time vs. transaction time (all normalized UTC ISO-8601); competing `BELIEF_ASSERTIONS`; complete lineage across efference copies/goals/actions/watch items/traces in SQLite with `secure_delete=ON`. |
| `Task ID` → `Pick expert` → `Phrase context` | `ExecutiveFunction` + `GoalManager` + `ActionLedger` | Pre-gen thinking budgets; stream-safe tool vs. reply split; explicit `goal_op` + short prompt handles (`g1`, `g2`) + untainted `PreApprovedAction` grants; write-ahead `ActionRecord`s. |
| 5 App-Shaped Specialists | **Policy-Gated MCP Layer** + Broad Workers (`research`, `coding`) | Fast `home`/`personal` MCPs mounted permanently in fixed Executive prefix; noisy `research`/`coding` isolated as async workers that re-engage Executive via `InternalEvent`s. |

### 1.3 Empirical Literature Grounding

| Research / Engineering Source | Verified Finding / Observation | Concrete Safeguard in `cat-ai` |
| :--- | :--- | :--- |
| **MAST** (*Why Do Multi-Agent LLM Systems Fail?*, UC Berkeley) | 14-mode multi-agent failure taxonomy showing most failures stem from coordination, handoff context loss, role drift, and missing verification. | Centralized Executive, bounded isolated workers, explicit `ActionRecord` verification receipts, and Phase 0/1 single-MoE baseline A/B comparison. |
| **Google Research / DeepMind / MIT** (*Towards a Science of Scaling Agent Systems*, 2025–2026) | Independent swarms amplified errors **17.2×** vs. **4.4×** for centralized orchestrators; sequential multi-agent topologies degraded planning **-39% to -70%** vs. a single strong agent. | Centralized Executive handles conversation & fast MCPs directly (`streamable_reply`, `execute_tools`); workers reserved for parallelizable/context-quarantined subtasks. |
| **Cognition** (*Don't Build Multi-Agents*, 2025) | Parallel conflicting writers lose implicit shared state; isolated read-only research sub-agents consistently succeed. | `research` and `coding` workers run in quarantined contexts returning structured results to the single Executive thread. |
| **Tam et al.** (*Let Me Speak Freely?*, EMNLP) & **`llama.cpp` runtime engineering** | Tam et al. showed token-1 hard JSON constraints degrade multi-step reasoning. *Separately, as a `llama.cpp` runtime behavior,* `response_format: json_schema` masks from token 1 and collides with `<think>` blocks. | Non-thinking strict token/JSON for Stage 1/2; Phase 0 probe verifies custom `<think>` GBNF vs. validate-and-repair and thinking-cap mechanics on `llama-server`. |
| **Multi-Party Addressee Studies** & **CHI 2025** (*Inner Thoughts*) | ~80% of multi-party turns omit explicit addressees; passive bots suffer null-addressee bias or intrusive chatter. | 6–10 turn adjacency window + `AttentionAgenda` + calibrated pre-sampling logprobs measured in **false interruptions per hour** (with 95% CIs). |
| **LongMemEval / LoCoMo third-party audits** (Mem0, Zep, Letta) | Independent harness replications exposed large drops versus vendor-reported numbers when write-time summarization dropped exact details or LLMs drifted on self-edits. | Deterministic raw STM + SQLite FTS5 exact archive alongside 3-time bi-temporal `BELIEF_ASSERTIONS` and `LTM_EPISODES`. |
| **Letta** (*Sleep-Time Compute*, 2025) & **NVIDIA** (*SLMs for Agentic AI*, 2025) | Offline background consolidation lowers live latency; small models excel once specialized on logged domain traces. | Small-batch SSE-abortable idle consolidation + opt-in trace export for Phase 3 LoRA distillation if needed. |

---

## 2. System Architecture Overview

```mermaid
flowchart TD
    subgraph Sensory["1. Sensory Edge & Internal Events"]
        S_TXT["Text Adapters: CLI Sim / Chat Bridges (v1)"]
        S_AUD["Audio Adapter: VAD + STT + Diarization (v2)"]
        S_VIS["Vision Adapter: Diff + VLM Caption (v3)"]
        S_INT["InternalEvents (Timers / WorkerCompleted / Overdue / State / ConfirmExpiry)"]
    end

    S_TXT --> BUS
    S_AUD --> BUS
    S_VIS --> BUS
    S_INT -->|"Direct Internal Route (Rate-Limited)"| GOALS

    BUS["Async Event Bus"] --> AGG["Percept Aggregator"]

    subgraph Present["2. Explicit Present State (Deterministic, Persisted in SQLite)"]
        WS["WorldState: SituationalState (AudienceMode / Floor / Entities) + OperationalState"]
        AGENDA["AttentionAgenda (Persisted WATCH_ITEMS, <=12 Active)"]
        GOALS["GoalManager (Versioned Goals + PreApprovedActions + ActionLedger)"]
    end

    subgraph Perception["3. 3-Stage Perception & Pre-Capture Privacy (Pinned Slot 0)"]
        AGG --> PRE{"Stage 0: Addressed-to-AI Pre-Gate (<1ms)"}
        PRE -->|"Addressed Speech-Stop"| OUT
        PRE -->|"Addressed Cancel Goal"| GOALS
        PRE -->|"Addressed Exact Confirm / Mention / DM / Reply"| FULL
        PRE -->|"Ambient Turn"| MICRO["Stage 1: 1-Token Logprob Gate (Slot 0: S / N / E)"]
        WS -.->|"8-Turn Window + Floor"| MICRO
        AGENDA -.->|"All Active WatchItems (Incl. Private)"| MICRO
        MICRO -->|"P(S) High -> SILENT"| CAP{"Capture Policy Check"}
        MICRO -->|"NOTE or ENGAGE"| FULL["Stage 2: Suffix-Extended Full Parse (Slot 0 Prefix Reuse)"]
        ID["Identity Resolver + Static RBAC"] <--> PDB[("Person DB + Static Permissions")]
        ID --> FULL
        FULL -->|"NOTE only"| CAP
        FULL -->|"ENGAGE"| MERGE
    end

    subgraph Memory["4. 3-Time Bi-Temporal Memory, Lineage & Privacy (Single SQLite DB)"]
        CAP -->|"normal / private_only"| STM[("Raw STM + FTS5 + COGNITIVE_TRACES (secure_delete=ON)")]
        CAP -->|"no_store"| WS
        LTM[("Long-Term: BELIEF_ASSERTIONS + LTM_EPISODES + vec")]
        LINEAGE[("DERIVATION_EDGES (Events -> Efference / Goals / Actions / Watch / LTM)")]
        PRIV["PrivacyManager (Cascading Transactional Purge + WAL Truncate)"]
        SLEEP["Consolidation Daemon (Slot 2 Idle Micro-Batches)"]
        MERGE["Memory Merger (AudienceMode-Filtered Adaptive Recall)"]

        WS -->|"Bounded Present Snapshot"| EXEC
        STM --> MERGE
        PDB --> MERGE
        LTM --> MERGE
        STM -->|"Idle Micro-Batches"| SLEEP
        SLEEP --> LTM
        SLEEP --> LINEAGE
        PRIV -.->|"Cascading Forget / Expire"| WS
        PRIV -.->|"Single SQLite Tx"| STM
        PRIV -.->|"Single SQLite Tx"| LTM
        PRIV -.->|"Follows Full Lineage"| LINEAGE
    end

    subgraph Executive["5. Executive / General Cognition (Pinned Slot 1)"]
        MERGE --> EXEC["Executive Function (Fixed Prefix + Pre-Gen Thinking Cap + Goal Handles)"]
        GOALS <--> EXEC
        EXEC -->|"Tool-Free: respond / clarify / ack_and_work"| OUT
        EXEC -->|"execute_tools: DirectToolCallSpec"| POLICY{"MCPRegistry Policy Engine (Identity + RBAC + PreApproved + Taint)"}
        EXEC -->|"Async WorkerJobSpec"| W_RUN["Worker Runner (Pinned Slot 2 + Abortable SSE)"]
    end

    subgraph ToolsAndWorkers["6. Scoped MCP Layer & Isolated Workers"]
        POLICY -->|"ALLOW -> Write-Ahead ActionRecord"| MCP_FAST["Fast Fixed MCPs (home / personal)"]
        POLICY -->|"CONFIRM_REQUIRED"| CONF["Persisted PendingConfirmation (Bound Args + Version + Approvers)"]
        POLICY -->|"DENY"| EXEC
        MCP_FAST -->|"Receipt / OutcomeUnknown -> Read-Back"| GOALS
        GOALS -->|"Receipt Re-Entry"| EXEC
        CONF -->|"Ask Approver"| OUT

        W_RUN --> W_RES["Research Worker (<=12k Readability Budget, external_untrusted)"]
        W_RUN --> W_CODE["Coding Worker (Verbatim Code + Future LoRA)"]
        W_RES <--> MCP_RES["Isolated Noisy MCPs (Search / Readability Fetch)"]
        W_CODE <--> MCP_CODE["Isolated Dev MCPs (Docs / Read-Only Files)"]
        W_RES -->|"InternalEvent: WorkerCompleted"| S_INT
        W_CODE -->|"InternalEvent: WorkerCompleted"| S_INT
    end

    subgraph Motor["7. Deterministic Output Coordinator (Zero Extra LLM Calls)"]
        OUT["Output Coordinator (Safe Stream + Private DM Nudge Routing + Efference Copy)"]
        OUT --> ADAP_OUT["Output Adapters (CLI / Chat / Future TTS)"]
        OUT -->|"Efference Copy + Lineage Edge"| WS
        OUT -->|"Efference Copy + Lineage Edge"| CAP
    end
```

---

## 3. Cognitive Control Flows

### 3.1 Scenario A — Ambient Room + Private `WatchItem` DM Nudge

Alice has a private `WatchItem` (*"Alert me if I schedule conflicts with Wednesday's paper"*). Even when Bob is present in a shared room, Stage 1 keeps Alice's private `WatchItem` active—and delivers any match as a **private DM nudge to Alice** without leaking her deadline to Bob.

```mermaid
sequenceDiagram
    participant Room as Shared Room (Alice + Bob)
    participant Pre as Stage 0: Code Pre-Gate
    participant Micro as Stage 1: Logprob Gate (Slot 0)
    participant Exec as Executive (Slot 1)
    participant DM as Private DM Stream (Alice)

    Note over Micro: Active WatchItem(owner=alice, visibility="private:alice", delivery="private_dm_only")

    Room->>Pre: Alice -> Bob: "Did you grab oat milk?"
    Pre->>Micro: Prefix + Agenda + 8-turn window + utterance (id_slot=0, max_tokens=1)
    Micro-->>Pre: Token="S" -> SILENT (stored per CapturePolicy)

    Room->>Pre: Alice -> Bob: "Let's go out for drinks Wednesday evening!"
    Pre->>Micro: Prefix + Agenda + 8-turn window + utterance (id_slot=0, max_tokens=1)
    Micro-->>Pre: Token="E" (Matches WatchItem: Wednesday conflict!)
    Micro->>Exec: Stage 2 suffix-extended parse (reuses Slot 0 KV) -> Executive
    Note over Exec: WatchItem delivery_policy == "private_dm_only" -> stay SILENT in Room
    Exec-->>DM: Private nudge to Alice: "Heads up—your paper deadline is Wednesday evening."
```

### 3.2 Scenario B — Untainted `PreApprovedAction` Grants, Concurrent Goals & Taint Defense

Alice's untainted request explicitly pre-approves the exact conditional reminder and thermostat target (`70`). Later, when `research` returns `external_untrusted` data (`27F`), those exact pre-approved actions execute without nagging Alice—while any injected out-of-scope action (e.g., unlocking a door or changing the target to `85`) is blocked behind `CONFIRM_REQUIRED`.

```mermaid
sequenceDiagram
    participant Alice as Alice (owner)
    participant Bob as Bob (household)
    participant Exec as Executive (Slot 1)
    participant Goals as GoalManager + ActionLedger
    participant Res as Research Worker (Slot 2)
    participant Policy as MCPRegistry Policy Engine
    participant Out as OutputCoordinator

    Alice->>Exec: "Is it going to freeze tonight? If so remind me at 6pm to drip pipes and set living room heat to 70."
    Exec->>Goals: goal_op="create" -> goal_14 (v1, untainted PreApprovedActions=[reminders.create(18:00), home.set_thermostat(living_room, 70)])
    Exec->>Res: Spawn async Research Worker (goal_14, v1, id_slot=2)
    Exec-->>Out: stance="ack_and_work" -> Stream safe ack: "Checking tonight's forecast."

    Note over Exec,Res: Interleaved unrelated turn while goal_14 runs...
    Bob->>Exec: "@cat what's 17 * 24?"
    Exec->>Goals: goal_op="create" -> goal_15 (v1) -> stance="respond" (zero tools)
    Exec-->>Out: Stream reply to Bob: "408." (goal_14 remains active)

    Res-->>Goals: InternalEvent(WorkerCompleted, goal_14, v1, provenance="external_untrusted", low_temp_f=27)
    Goals->>Exec: Re-enter goal_14 (v1 valid, context_tainted=True)
    Exec->>Policy: stance="execute_tools" -> Propose pre-approved reminder + thermostat(living_room, 70)
    Policy->>Goals: Both match untainted PreApprovedActions (exact resource & args, non-HIGH_RISK) -> ALLOW -> Succeeded
    Note over Policy: If injected web page instead caused thermostat(85) or door.unlock -> CONFIRM_REQUIRED / DENY!
    Goals->>Exec: Return validated ActionRecord receipts
    Exec-->>Out: stance="respond" -> Stream receipt-grounded reply: "Forecast is 27F tonight. I set your 6 PM reminder and bumped the living room to 70."
```

### 3.3 Scenario C — Addressed Barge-In, Cancel Scoping & `OutcomeUnknown` Read-Back

```mermaid
sequenceDiagram
    participant Alice as Alice (owner)
    participant Pre as Stage 0: Code Pre-Gate (<1ms)
    participant Goals as GoalManager + ActionLedger
    participant Home as Home MCP (Read-Back)
    participant Out as OutputCoordinator

    Note over Goals: goal_14 (Alice, thermostat Action Executing -> timeout -> OutcomeUnknown) & goal_15 (Bob, active)
    Alice->>Pre: "@cat hold on, quiet"
    Pre->>Out: SpeechStopSignal (addressed to AI -> halts playback only; goals continue)

    Alice->>Pre: "@cat never mind, cancel that"
    Pre->>Goals: CancelGoalSignal(stream_id, speaker=alice, scope="most_recent_owned")
    Note over Goals: Cancels ONLY goal_14 (Alice's latest); Bob's goal_15 untouched!
    Goals->>Goals: Bump goal_14 v1 -> v2 (cancelled), abort Slot 2 SSE
    Goals->>Home: Reconcile OutcomeUnknown via read-only home.get_thermostat -> updates ObservedEntityState
    Goals->>Out: Report truthful state: "Cancelled. The living room thermostat did update to 70 before the timeout—want me to set it back to 66?"
```

---

## 4. Local Compute, Exact GiB VRAM Ledger & `llama.cpp` Runtime

### 4.1 Exact Decode Speeds & KV-Cache Arithmetic (RTX 4090 = 24.00 GiB)

All memory figures below use **binary GiB / KiB** ($1\text{ GiB} = 1024^3\text{ B}$; note that decimal GB GGUF listings such as `18.6 GB` equal `17.32 GiB`, while `18.6 GiB` equals `19.97 GB`).

$$\text{KV Bytes / Token} = 2 \times L \times n_{\text{kv}} \times d_{\text{head}} \times b_{\text{elem}}$$
*(In `llama.cpp`, `q8_0` uses 34 bytes per 32 elements ≈ **1.0625 B/elem**; `fp16` = 2.0 B/elem.)*

| Candidate Model | Architecture ($L \times n_{\text{kv}} \times d_{\text{head}}$) | Weights (`Q4_K_M`, GiB) | Approx. Decode (4090) | KV / Token (`q8_0`) | Total KV @ 32k | Total KV @ 48k |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Qwen3-4B-Instruct`** (dense) | $36 \times 8 \times 128$ | ~2.33–2.50 GiB | ~150–200 tok/s | ~76.5 KiB | ~2.39 GiB | ~3.59 GiB |
| **`Qwen3-30B-A3B`** (MoE, 3B active) | $48 \times 4 \times 128$ | ~16.10–17.35 GiB *(up to ~18.6 GiB on larger quants)* | **~120–180 tok/s** | **~51.0 KiB** | **~1.60 GiB** | **~2.39 GiB** |
| **Dense ~32B** (e.g., Qwen2.5/3-32B) | $64 \times 8 \times 128$ | ~17.20–18.50 GiB | ~35–45 tok/s | ~136.0 KiB | ~4.25 GiB | ~6.38 GiB |

### 4.2 Confirmed Hardware Profiles & Pinned Slot Layout

#### Profile A (Default Day 1) — Single RTX 4090 (**24.00 GiB**), Single-Process MoE

| Component | Typical Estimate (GiB) | Upper-Bound Estimate (GiB) | Notes |
| :--- | :--- | :--- | :--- |
| `Qwen3-30B-A3B` (`Q4_K_M`) weights | ~17.30 GiB | ~18.60 GiB | Upper bound reflects heavier imatrix / Q4_K_L quants |
| KV cache (`-c 49152 -np 3`, `q8_0`, 51 KiB/tok) | ~2.39 GiB | ~2.39 GiB | 16,384 tokens/slot static (or pooled via `--kv-unified`) |
| CUDA context + compute scratchpad (1 process) | ~0.80 GiB | ~1.00 GiB | Single server process avoids duplicate CUDA contexts |
| Desktop compositor headroom (if monitor on 4090) | ~0.50 GiB | ~1.00 GiB | ~0 GiB if headless / iGPU display |
| CPU Embedder (`bge-small-en-v1.5` ONNX) | **0.00 GiB** | **0.00 GiB** | ~150 MiB system RAM |
| **Estimated Peak VRAM** | **~20.99 GiB** | **~22.99 GiB** | **Upper bound sits right at the 23.0 GiB gate—Phase 0 `nvidia-smi` probe verifies exact quant choice** |

**Explicitly Pinned Logical Slots (`id_slot` sent on every request):**

| `id_slot` | Dedicated Role | Prompt / Cache Strategy |
| :--- | :--- | :--- |
| **`id_slot = 0`** | **Perception (Stage 1 + Stage 2)** | Stage 2 prompt is a **strict suffix extension** of Stage 1's prompt (same static instructions + `AttentionAgenda` + 8-turn window + new message, with Stage 2 JSON extraction instructions appended *after* the new message) so switching Stage 1 → Stage 2 achieves ~100% KV prefix reuse! |
| **`id_slot = 1`** | **Interactive Executive Reasoning** | Fixed canonical prefix (`persona + home MCPs + personal MCPs`); dynamic suffix holds `WorldState` snapshot + `MemoryMerger` packet + active goals. |
| **`id_slot = 2`** | **Async Workers OR Deferrable Sleep Consolidation** | Shared between `research`/`coding` workers (≤12k readability-stripped budget) and 5–10 event consolidation batches (aborted via SSE stream close when a worker or live traffic arrives). |

#### Profile B (Measurement-Gated Optional Upgrade) — RTX 4090 + Secondary Perception GPU
- **GPU 0 (`RTX 4090`, `:8080`):** 100% dedicated to `Qwen3-30B-A3B` (`id_slot=1,2` with larger context or `Q5_K_M`).
- **GPU 1 (`RTX 2080 Super 8 GiB` or `RTX 3060 12 GiB`, `:8081` via `CUDA_VISIBLE_DEVICES=1`):** Dedicated non-thinking `Qwen3-4B-Instruct` (~3.4–3.6 GiB total with 8k `q8_0` KV + CUDA) + embeddings + future `faster-whisper`/TTS.
- **Important Calibration Caveat:** Because Profile B switches Stage 1 from `Qwen3-30B-A3B` to `Qwen3-4B-Instruct`, it is a one-line endpoint swap in code, **not** zero-effort in thresholds—Stage 1 logprob thresholds must be recalibrated on the eval set after switching models.
- *Card notes:* RTX 2080 Super (`sm_75`, 496 GB/s, 8 GiB, 250W TDP — check 1000W+ PSU & airflow) is great if owned/cheap (<~\$200); RTX 3060 12 GiB (`sm_86`, 170W TDP, native BF16, 12 GiB) is better if buying used.

### 4.3 `llama.cpp` Launch Template & Phase 0 Verification Probes

```bash
# Profile A — Single 4090 (Phase 0 probes test both static slots and --kv-unified)
llama-server \
  -m ./models/Qwen3-30B-A3B-Q4_K_M.gguf \
  --host 127.0.0.1 --port 8080 \
  --gpu-layers 99 \
  --ctx-size 49152 \
  --parallel 3 \
  --flash-attn on \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --reasoning-format deepseek
```
*(Privacy invariant: `--slot-save-path` is intentionally omitted so raw conversation KV caches never persist on disk.)*

#### Five Mandatory Phase 0 `llama-server` Probes (`tests/probes/`)
1. **Static Partitioning vs. `--kv-unified` (+ `--kv-unified-per-slot`):** Verify whether your `llama-server` build uses unified KV pooling by default, whether explicit `id_slot` pinning honors Slot 0 admission, and measure actual `nvidia-smi` peak GiB.
2. **Contention Breakdown:** Separately measure (a) slot/batch wait time, (b) prompt-eval time on changing windows (and Stage 1 → Stage 2 prefix hit rate on Slot 0), (c) TTFT & first useful word under concurrent Slot 0 + Slot 1 + Slot 2 load, (d) cancel-to-slot-release latency on HTTP SSE close, and (e) output-stop vs. tool-cancellation latency. Treat 20–40 ms Micro-Gate latency as a *target to measure*, not a guarantee.
3. **Thinking-Budget Enforcement:** Test whether per-request `reasoning_budget` is accepted by your build's HTTP API (server-level `--reasoning-budget N` exists in recent builds). If per-request caps are not supported, implement and benchmark the Qwen-documented 3-step client fallback: **(1) stream `<think>` tokens → (2) abort stream at cap → (3) continue on the same `id_slot` with `</think>\n` appended**.
4. **Pre-Sampling Logprobs & Single-Token Labels:** Confirm `S`, `N`, `E` encode as single BPE tokens, verify `logprobs` capture pre-sampling distributions (temperature = 1.0, no top-k/top-p clipping), and inspect raw probability spread on held-out turns.
5. **Hybrid Thinking + Structured Output & LoRA Batching:** Verify `chat_template_kwargs: {"enable_thinking": false}` for Stage 1/2 and zero-think turns; compare custom `<think>` GBNF vs. validate-and-repair for Executive planning; check whether differing per-request LoRAs batch or serialize under `-np 3`.

---

## 5. Canonical Data Contracts (`Pydantic v2`)

**Strict Separation Rule:** LLM-generated schemas (`*LLMOutput`, `*Spec`) **never** contain system UUIDs, timestamps, or security policy flags. Short prompt-scoped handles (`"g1"`, `"g2"`) are mapped bijectively by runtime code (`goal_handle_map: dict[str, UUID]`). Every contract inherits `FrozenModel` (`ConfigDict(frozen=True)`) and uses `AwareDatetime`.

### 5.1 Present State (`WorldState`, `SituationalState`, `OperationalState`, `AttentionAgenda`)

```python
from enum import Enum
from typing import Any, Literal
from uuid import UUID, uuid4
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator


class FrozenModel(BaseModel):
    model_config = ConfigDict(frozen=True)


class CapturePolicy(str, Enum):
    NORMAL = "normal"                # standard retention & consolidation
    PRIVATE_ONLY = "private_only"    # visible only in verified private audience
    NO_STORE = "no_store"            # RAM-only WorkingMemory; never persisted to SQLite


class ObservedEntityState(FrozenModel):
    """Deterministic present snapshot of an external resource or device."""
    entity_id: str                   # e.g. "home.thermostat:living_room"
    state: dict[str, Any]            # e.g. {"temp_f": 66, "target_f": 70, "mode": "heat"}
    source: str                      # e.g. "home_mcp"
    observed_at: AwareDatetime
    stale_after_sec: int = 300
    uncertainty: Literal["authoritative", "estimated", "disconnected"] = "authoritative"


class SituationalState(FrozenModel):
    """'What is happening right now in this stream?' — deterministically maintained."""
    stream_id: str
    capture_policy: CapturePolicy = CapturePolicy.NORMAL
    audience_mode: Literal["private_dm", "complete_member_list", "partial_unknown"] = "partial_unknown"
    known_audience_ids: tuple[str, ...] = ()   # Full roster if complete_member_list / private_dm
    recent_speaker_ids: tuple[str, ...] = ()   # Distinct from who can see/hear!
    floor_holder_person_id: str | None = None
    last_ai_utterance_at: AwareDatetime | None = None
    observed_entities: dict[str, ObservedEntityState] = Field(default_factory=dict)
    updated_at: AwareDatetime


class WatchItem(FrozenModel):
    """Persisted commitment steering Stage 1 perception."""
    watch_id: UUID = Field(default_factory=uuid4)
    source_goal_id: UUID | None = None
    source_event_id: UUID | None = None
    owner_person_id: str
    visibility_scope: str                      # e.g. "private:alice" or "household"
    delivery_policy: Literal["private_dm_only", "current_stream"] = "private_dm_only"
    description: str = Field(max_length=160)
    match_hints: tuple[str, ...] = ()
    priority: Literal["low", "normal", "high"] = "normal"
    on_match: Literal["note", "engage"] = "engage"
    expires_at: AwareDatetime | None = None


class AttentionAgenda(FrozenModel):
    """Hard-capped active WatchItems injected into Stage 1 prefix (backed by WATCH_ITEMS table)."""
    items: tuple[WatchItem, ...] = Field(default=(), max_length=12)
    updated_at: AwareDatetime


class OperationalState(FrozenModel):
    """'What commitments, tasks, confirmations, and handles am I managing right now?'"""
    active_goal_ids: tuple[UUID, ...] = ()
    active_worker_job_ids: tuple[UUID, ...] = ()
    open_action_ids: tuple[UUID, ...] = ()
    pending_confirmation_ids: tuple[UUID, ...] = ()
    active_output_streams: tuple[str, ...] = ()  # Streams currently playing/streaming output
    attention_agenda: AttentionAgenda
    updated_at: AwareDatetime


class WorldState(FrozenModel):
    """Complete present-tense state maintained outside episodic memory and checkpointed to SQLite."""
    situational: dict[str, SituationalState] = Field(default_factory=dict)
    operational: OperationalState
    checkpointed_at: AwareDatetime
```

### 5.2 External Percepts, Typed Internal Events & 3-Stage Perception Contracts

```python
class Modality(str, Enum):
    TEXT = "text"
    AUDIO = "audio"
    VISION = "vision"


class PermissionTier(str, Enum):
    OWNER = "owner"
    HOUSEHOLD = "household"
    GUEST = "guest"
    UNTRUSTED = "untrusted"


class IntentType(str, Enum):
    DIRECT_REQUEST = "direct_request"
    QUESTION = "question"
    CASUAL_CHAT = "casual_chat"
    SIDE_CONVERSATION = "side_conversation"
    STATEMENT_OF_FACT = "statement_of_fact"
    CONFIRMATION_REPLY = "confirmation_reply"
    CORRECTION = "correction"
    FORGET_REQUEST = "forget_request"
    CANCEL_INTERRUPT = "cancel_interrupt"
    NOISE = "noise"


class SourceHint(FrozenModel):
    channel: str
    external_id: str | None = None
    display_name: str | None = None
    biometric_ref: str | None = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class AttentionSignals(FrozenModel):
    direct_mention: bool = False
    reply_to_self: bool = False
    reply_to_message_id: str | None = None
    is_private_channel: bool = False
    urgency_hint: Literal["low", "normal", "high", "interrupt"] = "normal"


class Percept(FrozenModel):
    percept_id: UUID = Field(default_factory=uuid4)
    trace_id: UUID = Field(default_factory=uuid4)
    timestamp: AwareDatetime
    stream_id: str
    modality: Modality
    source: SourceHint
    content: str
    structured_payload: dict[str, Any] = Field(default_factory=dict)
    signals: AttentionSignals = Field(default_factory=AttentionSignals)


class InternalEvent(FrozenModel):
    """Internal cognitive wakeups routed directly to GoalManager / Executive (rate-limited)."""
    event_id: UUID = Field(default_factory=uuid4)
    cause: Literal[
        "worker_completed",
        "timer_fired",
        "goal_overdue",
        "confirmation_expired",
        "entity_state_changed",
        "belief_conflict_detected",
        "watch_item_triggered",
    ]
    goal_id: UUID | None = None
    goal_version: int | None = None
    stream_id: str | None = None
    priority: Literal["low", "normal", "high"] = "normal"
    rate_limit_key: str
    payload: dict[str, Any] = Field(default_factory=dict)
    created_at: AwareDatetime


class MicroGateResult(FrozenModel):
    """Code-constructed from Slot 0 1-token pre-sampling logprobs (S / N / E)."""
    decision: Literal["S", "N", "E"]
    prob_silent: float = Field(ge=0.0, le=1.0)
    prob_note: float = Field(ge=0.0, le=1.0)
    prob_engage: float = Field(ge=0.0, le=1.0)
    matched_watch_indices: tuple[int, ...] = ()
    triggered_by: Literal["code_pregate", "logprob_gate"]
    latency_ms: int


class FullParseLLMOutput(FrozenModel):
    """Stage 2 LLM schema — runs ONLY on N or E as a suffix extension of Stage 1."""
    target_kind: Literal["self", "person", "group", "ambient", "unknown"]
    target_name: str | None = None
    intent: IntentType
    fact_worthiness: Literal["none", "low", "high"]
    complexity_hint: Literal["trivial", "tool_simple", "complex"]
    topic_summary: str = Field(max_length=200)
    memory_queries: tuple[str, ...] = Field(default=(), max_length=3)
    mentioned_entities: tuple[str, ...] = Field(default=(), max_length=6)


class ParsedSituationEnvelope(FrozenModel):
    """
    Code-stamped perception envelope.
    identity_confidence is computed deterministically by IdentityResolver:
      - 1.00: authenticated local CLI / verified private DM external_id match
      - 0.85: verified chat-bridge external_id in shared channel
      - 0.50-0.95: future voiceprint/face similarity score (capped per adapter)
      - 0.00-0.40: unresolved display_name / ambiguous alias / unknown speaker
    """
    episode_id: UUID
    trace_id: UUID
    timestamp: AwareDatetime
    stream_id: str
    speaker_person_id: str | None
    speaker_label: str
    speaker_permission: PermissionTier = PermissionTier.UNTRUSTED
    identity_confidence: float = Field(ge=0.0, le=1.0)
    gate: MicroGateResult
    parse: FullParseLLMOutput | None = None
```

### 5.3 Security, Executive Output, Goals & Write-Ahead Action Contracts

```python
ProvenanceLevel = Literal[
    "user_verified",
    "user_stated",
    "system_internal",
    "external_untrusted",
    "inferred",
    "self_output",
]


class ToolRiskTier(str, Enum):
    READ_ONLY = "read_only"                    # Check thermostat, list reminders
    LOW_IMPACT_WRITE = "low_impact_write"      # Create caller's reminder, toggle room light
    MEDIUM_IMPACT_WRITE = "medium_impact_write"# Set thermostat, shared calendar, send message
    HIGH_RISK_WRITE = "high_risk_write"        # Unlock doors, disarm alarm, bulk delete, external email


class PolicyDecision(str, Enum):
    ALLOW = "allow"
    CONFIRM_REQUIRED = "confirm_required"
    DENY = "deny"


class DirectToolCallSpec(FrozenModel):
    """LLM-proposed tool call (NO requires_confirmation — computed strictly by policy.py)."""
    toolset: Literal["home", "personal"]
    tool_name: str
    target_resource: str | None = None
    arguments: dict[str, Any] = Field(default_factory=dict)


class PreApprovedAction(FrozenModel):
    """
    Exact action+resource+arguments authorized by an UNTAINTED user turn and frozen onto GoalRecord.
    Untrusted worker results may trigger an exact match (unless HIGH_RISK_WRITE) but can never alter it.
    """
    toolset: Literal["home", "personal"]
    tool_name: str
    target_resource: str | None = None
    arguments: dict[str, Any] = Field(default_factory=dict)
    authorized_by_person_id: str
    authorized_at: AwareDatetime


class WorkerJobSpec(FrozenModel):
    worker: Literal["research", "coding"]
    phrased_context: str
    timeout_ms: int = Field(default=60000, ge=5000, le=180000)


class MemoryProposalSpec(FrozenModel):
    kind: Literal["belief_assertion", "watch_item", "episode_note"]
    subject: str
    predicate: str
    value: str
    valid_from_hint: str | None = None
    valid_until_hint: str | None = None
    valid_time_precision: Literal["exact", "day", "month", "year", "approx", "unknown"] = "exact"


class ExecutiveLLMOutput(FrozenModel):
    """
    LLM-generated schema ONLY (zero raw UUIDs; short handles 'g1', 'g2' mapped by runtime).
    Invariant enforced below: streamable_reply is allowed ONLY on tool-free stances.
    """
    stance: Literal[
        "respond",
        "clarify",
        "ack_and_work",
        "execute_tools",
        "ask_confirm",
        "observe_only",
        "escalate_think",
        "request_more_memory",
    ]
    streamable_reply: str | None = None        # Streamed ONLY when direct_tool_calls is empty!
    goal_op: Literal["create", "continue", "none"] = "none"
    target_goal_handle: str | None = None      # Short prompt handle e.g. "g1" (never a raw UUID)
    goal_summary: str | None = None
    proposed_preapproved_actions: tuple[DirectToolCallSpec, ...] = ()  # Accepted ONLY if untainted!
    direct_tool_calls: tuple[DirectToolCallSpec, ...] = ()
    worker_jobs: tuple[WorkerJobSpec, ...] = ()
    cancel_goal_handles: tuple[str, ...] = ()  # Short handles e.g. ("g1",) mapped by runtime
    memory_proposals: tuple[MemoryProposalSpec, ...] = ()
    extra_memory_query: str | None = None

    @model_validator(mode="after")
    def enforce_stream_safety(self) -> "ExecutiveLLMOutput":
        if self.direct_tool_calls and self.stance != "execute_tools":
            raise ValueError("direct_tool_calls only permitted when stance == 'execute_tools'")
        if self.stance == "execute_tools" and self.streamable_reply is not None:
            raise ValueError("streamable_reply forbidden on 'execute_tools' (no premature action claims)")
        return self


class ExecutivePlanEnvelope(FrozenModel):
    """Code-stamped envelope wrapping ExecutiveLLMOutput."""
    plan_id: UUID = Field(default_factory=uuid4)
    trace_id: UUID
    goal_id: UUID
    goal_version: int
    created_at: AwareDatetime
    context_tainted: bool
    taint_sources: tuple[str, ...] = ()
    reasoning_trace: str | None = None
    output: ExecutiveLLMOutput


class ActionState(str, Enum):
    PROPOSED = "proposed"
    AUTHORIZED = "authorized"
    EXECUTING = "executing"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    OUTCOME_UNKNOWN = "outcome_unknown"
    DENIED = "denied"
    CANCELLED = "cancelled"


class ActionRecord(FrozenModel):
    """Write-ahead durable lifecycle for every tool invocation (backed by ACTION_RECORDS table)."""
    action_id: UUID = Field(default_factory=uuid4)
    idempotency_key: str
    goal_id: UUID
    goal_version: int
    toolset: str
    tool_name: str
    target_resource: str | None = None
    arguments: dict[str, Any]
    state: ActionState
    receipt_summary: str | None = None
    reversible: bool = False
    reconciliation_hint: str | None = None     # e.g. "read_back:home.get_thermostat"
    created_at: AwareDatetime
    updated_at: AwareDatetime


class PendingConfirmation(FrozenModel):
    """Persisted in PENDING_CONFIRMATIONS so restarts never drop open approvals."""
    confirmation_id: UUID = Field(default_factory=uuid4)
    action_id: UUID
    goal_id: UUID
    goal_version: int
    stream_id: str
    toolset: str
    tool_name: str
    target_resource: str | None = None
    arguments: dict[str, Any]
    action_summary: str
    required_approver_ids: tuple[str, ...]
    reason: str
    created_at: AwareDatetime
    expires_at: AwareDatetime


class GoalRecord(FrozenModel):
    """Versioned independent goal lifecycle (backed by GOALS table)."""
    goal_id: UUID = Field(default_factory=uuid4)
    goal_version: int = 1
    stream_id: str
    owner_person_id: str | None
    visibility_scope: str
    summary: str
    preapproved_actions: tuple[PreApprovedAction, ...] = ()
    status: Literal[
        "active",
        "awaiting_worker",
        "awaiting_confirmation",
        "completed",
        "cancelled",
        "superseded",
    ]
    active_worker_job_ids: tuple[UUID, ...] = ()
    action_ids: tuple[UUID, ...] = ()
    created_at: AwareDatetime
    updated_at: AwareDatetime


class WorkerResult(FrozenModel):
    job_id: UUID
    goal_id: UUID
    goal_version: int
    worker: Literal["research", "coding"]
    status: Literal["ok", "partial", "failed", "cancelled"]
    provenance: ProvenanceLevel                # ALWAYS "external_untrusted" for research
    summary: str
    structured_data: dict[str, Any] = Field(default_factory=dict)
    verbatim_block: str | None = None
    latency_ms: int
    error: str | None = None


class OutgoingAction(FrozenModel):
    action_id: UUID = Field(default_factory=uuid4)
    trace_id: UUID
    goal_id: UUID
    target_stream_id: str                      # May be private DM stream for private WatchItem nudges!
    target_modality: Modality = Modality.TEXT
    text: str | None = None
    verbatim_block: str | None = None
    action_ids: tuple[UUID, ...] = ()
    created_at: AwareDatetime
```

---

## 6. Security, Trust Boundaries & Authorization Architecture

Security is enforced deterministically in Python (`src/cat_ai/security/policy.py`). Text delimiters around untrusted data are defense-in-depth only, never the security boundary.

### 6.1 Three-Question Authorization Gate
Before any MCP tool executes, `MCPRegistry` evaluates **three separate questions in code**:
1. **Identity:** Who is requesting or approving (`speaker_person_id`, `identity_confidence`)?
2. **Permission:** Does that person hold the required static `permission_tier` *and* per-resource ACL for `target_resource`?
3. **Intent (Pre-Approved Exact Grant):** Is the exact `(toolset, tool_name, target_resource, arguments)` present in `goal.preapproved_actions` frozen from an **untainted** user turn?

### 6.2 Complete Taint Model & Exact-Grant Execution Policy

- **When `context_tainted = True`:** A turn is marked tainted if **any** of the following enter Executive context:
  1. `WorkerCompleted` output with `provenance = "external_untrusted"` (all `research` outputs),
  2. Any recalled memory (`BELIEF_ASSERTIONS`, `LTM_EPISODES`, raw STM) with `provenance = "external_untrusted"`,
  3. Recent messages in the adjacency window from `guest` or `untrusted` speakers, or
  4. Unverified chat-bridge participants (`identity_confidence < 0.80`).
- **Transitive Provenance:** Derived summaries and assertions inherit the *lowest* trust level of their parents via `DERIVATION_EDGES`—untrusted content can never launder itself through consolidation.
- **Taint + Risk Matrix (Code-Computed `PolicyDecision`):**

| `ToolRiskTier` | Required Tier & Min `identity_confidence` | `context_tainted = False` | `context_tainted = True` (Exact `PreApprovedAction` Match) | `context_tainted = True` (Outside Pre-Approved Grants) |
| :--- | :--- | :--- | :--- | :--- |
| **`READ_ONLY`** | `guest` (≥0.50) + resource read ACL | `ALLOW` | `ALLOW` | `ALLOW` |
| **`LOW_IMPACT_WRITE`** | `household` (≥0.75) + resource write ACL | `ALLOW` | `ALLOW` | **`CONFIRM_REQUIRED`** |
| **`MEDIUM_IMPACT_WRITE`** | `household` (≥0.80) + resource write ACL | `ALLOW` | `ALLOW` | **`CONFIRM_REQUIRED`** |
| **`HIGH_RISK_WRITE`** | `owner` (≥0.90) + resource write ACL | **`CONFIRM_REQUIRED`** | **`CONFIRM_REQUIRED`** *(always confirms!)* | **`CONFIRM_REQUIRED`** |

- **Freezing Grants Safely:** `ExecutiveLLMOutput.proposed_preapproved_actions` is accepted by runtime code **only** when `context_tainted == False` and the speaker passes Permission checks for each proposed action. Tainted turns can **never** mint new pre-approvals.
- **Static Security Tables:** `persons.permission_tier` and per-resource ACLs live in static config/admin tables and are strictly read-only to LLMs and `ConsolidationDaemon`.
- **Worker Isolation:** `research` and `coding` workers have zero access to `home`/`personal` MCP credentials.

### 6.3 Audience-Mode Visibility & Private `WatchItem` Nudges
Because "who spoke" does **not** equal "who can see or hear", `MemoryMerger` gates `private:<person_id>` memories strictly on `SituationalState.audience_mode`:
- **`private_dm`:** `private:<peer_id>` allowed.
- **`complete_member_list` (e.g., Discord/Matrix roster):** `private:<person_id>` allowed **only** if `known_audience_ids == (person_id,)` (nobody else has channel read access).
- **`partial_unknown` (ambient room / audio):** `private:<person_id>` is **never** retrieved or spoken aloud!
- **Private `WatchItem`s:** Kept active inside Stage 1 even in shared rooms, tagged `delivery_policy = "private_dm_only"`, so matching Alice's private commitment in a room with Bob stays silent publicly and sends a private DM nudge to Alice.

---

## 7. Four-Tier 3-Time Memory, Complete Lineage & Privacy

### 7.1 Three Times (Normalized UTC ISO-8601) & Competing Beliefs

Every SQLite timestamp column is normalized to a full **UTC ISO-8601 string** (`YYYY-MM-DDTHH:MM:SSZ`, e.g., `2025-05-01T00:00:00Z`) so lexical SQL ordering is always exact; coarseness is stored separately in `valid_time_precision` (`exact | day | month | year | approx | unknown`).

1. **Event time (`source_event_time`):** When uttered/observed.
2. **Valid time (`valid_from`, `valid_until`, `valid_time_precision`):** When true in the world (*"I moved to Seattle in May 2025"* → `valid_from = '2025-05-01T00:00:00Z'`, `valid_time_precision = 'month'`; defaults to `source_event_time` only for present-tense statements).
3. **Transaction time (`recorded_at`, `invalidated_at`):** When recorded or retracted in the database.

```sql
SELECT * FROM belief_assertions
WHERE valid_from <= :world_time_utc
  AND (valid_until IS NULL OR valid_until > :world_time_utc)
  AND recorded_at <= :belief_time_utc
  AND (invalidated_at IS NULL OR invalidated_at > :belief_time_utc)
  AND tombstoned_at IS NULL
  AND visibility_scope IN (:allowed_scopes);
```

- **Competing Beliefs:** `assertion_status` (`active | contested | superseded | retracted`) retains competing evidence when uncertain rather than overwriting blindly.
- **Adaptive Retrieval + Bounded Escalation:** `MemoryMerger` shifts budget between exact raw FTS5 and `BELIEF_ASSERTIONS` based on query type; the Executive may issue `stance = "request_more_memory"` at most **once** per turn.

### 7.2 Complete Durable SQLite Schema (`erDiagram` — 100% Parity with Pydantic Models)

All tables live in one SQLite database (`WAL` mode + `PRAGMA secure_delete = ON;` + FTS5 `secure-delete`) so crashes recover every active goal, confirmation, watch item, and entity state cleanly—and `"forget that"` purges atomically inside **one transaction**:

```mermaid
erDiagram
    PERSONS ||--o{ PERSON_IDENTITIES : "recognized by"
    PERSONS ||--o{ BELIEF_ASSERTIONS : "subject of"
    PERSONS ||--o{ PERSON_RELATIONSHIPS : "relates to"
    SHORT_TERM_EVENTS ||--o{ DERIVATION_EDGES : "parent of"
    GOALS ||--o{ ACTION_RECORDS : "executes"
    GOALS ||--o{ PENDING_CONFIRMATIONS : "awaits"
    GOALS ||--o{ WATCH_ITEMS : "registers"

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

    SHORT_TERM_EVENTS {
        text event_id PK
        text trace_id
        text goal_id
        text stream_id
        text visibility_scope
        text speaker_person_id
        text raw_content
        text parsed_json
        text provenance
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
        text participant_ids_json
        text summary_text
        text provenance
        real importance_score
        text episode_start
        text episode_end
        text created_at
        text tombstoned_at
    }

    DERIVATION_EDGES {
        text parent_id
        text parent_kind
        text child_id
        text child_kind
        text created_at
    }

    GOALS {
        text goal_id PK
        integer goal_version
        text stream_id
        text owner_person_id
        text visibility_scope
        text summary
        text preapproved_actions_json
        text status
        text created_at
        text updated_at
        text tombstoned_at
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
        text expires_at
        text tombstoned_at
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
```

### 7.3 Complete Cascading Deletion & SQLite Privacy Hardening
1. **Pre-Capture Enforcement:** `CapturePolicy.NO_STORE` streams never write to SQLite (not even `COGNITIVE_TRACES`).
2. **Expanded `DERIVATION_EDGES`:** Links source `short_term_events` to **every derived representation**: AI efference copies (which may quote the secret), `GOALS`, `ACTION_RECORDS`, `WATCH_ITEMS`, `PENDING_CONFIRMATIONS`, `LTM_EPISODES`, `BELIEF_ASSERTIONS`, and `COGNITIVE_TRACES`.
3. **Atomic SQLite Purge (`PrivacyManager.purge()`):** Inside one transaction:
   - Evicts matching records from RAM (`WorkingMemory`, `WorldState`, `AttentionAgenda`).
   - Walks `DERIVATION_EDGES` recursively to tombstone/wipe derived rows across `short_term_events`, `short_term_events_fts`, `ltm_episodes`, `ltm_episodes_fts`, `ltm_episodes_vec`, `belief_assertions`, `goals`, `action_records`, `watch_items`, `pending_confirmations`, and `cognitive_traces`.
   - Registers purged IDs in an in-RAM **Purge Fence** so in-flight workers/consolidators cannot re-insert deleted data.
   - Commits with `PRAGMA secure_delete = ON;`, FTS5 `secure-delete`, and immediately runs **`PRAGMA wal_checkpoint(TRUNCATE);`**.
4. **Opt-In Export:** `trainable` defaults to `0`; JSONL dataset export queries strictly `WHERE trainable = 1 AND tombstoned_at IS NULL`.

---

## 8. 3-Stage Perception, Addressed Stage 0 Safety & State Machine

### 8.1 Stage 0 — Safe Multi-Party Shortcuts (<1 ms, Zero LLM)
Stage 0 shortcuts (`speech_stop`, `goal_cancel`, `confirmation_reply`) **never** fire on unaddressed room chatter. Every shortcut requires **both**:
1. **Addressed to the AI:** explicit `@mention`, explicit reply-to-AI, `audience_mode == "private_dm"`, **or** speaker is inside the active AI conversational latch window (`seconds_since_last_ai_turn <= latch_window_sec` in that stream), **AND**
2. **Active Target in That Exact `stream_id`:** an actively streaming output, an active `GoalRecord`, or an unexpired `PendingConfirmation`.

- **Speech-Stop (`"quiet"`, `"hold on"`):** Halts output playback only; active goals continue.
- **Goal-Cancel Targeting:**
  - Singular (`"never mind"`, `"stop that"`, `"cancel"`): cancels **only the most recently active goal owned by that speaker in that `stream_id`**.
  - Explicit plural (`"cancel all"`, `"cancel everything"`): cancels all active goals owned by that speaker in that `stream_id` (or all active stream goals if spoken by an `owner`).
- **Confirmation Allowlist:** Matches only a narrow exact-phrase allowlist (`"yes"`, `"confirm"`, `"yeah, go ahead"`, `"do it"`, `"approved"`) from an ID in `required_approver_ids` within the 60–120s TTL; ambiguous/longer replies fall through to Executive.

### 8.2 Stage 1 → Stage 2 Suffix-Extended Flow (Pinned Slot 0)
- **Stage 1 (`id_slot=0`, `enable_thinking=false`, `max_tokens=1`, `logprobs=true`):**
  - Prompt: `[Static Perception Instructions] + [All Active WatchItems (incl. private)] + [8-Turn Adjacency Window + Floor] + [New Burst]`.
  - Reads pre-sampling logprobs for single-token `{S, N, E}`.
- **Stage 2 (`id_slot=0`, runs ONLY on `N` or `E`, `enable_thinking=false`):**
  - Prompt is a **strict suffix extension** of Stage 1 (appending Stage 2 JSON extraction instructions *after* the new burst) for ~100% Slot 0 KV prefix reuse!
  - Emits `FullParseLLMOutput`, including `complexity_hint` used to select the Executive's **pre-generation thinking budget** (`trivial` → 0 tokens; `tool_simple` → ≤256; `complex` → ≤768).
- **Typed `InternalEvent` Fast-Track:** Worker completions, timers, overdue goals, confirmation expirations, and entity state changes bypass Stage 0–2 completely and route directly to `GoalManager` / Executive under per-key rate limits.

### 8.3 Cognitive State Machine

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> PRE_GATE : External Percept
    IDLE --> GOAL_RESUME : Typed InternalEvent (Worker / Timer / Overdue / Expiry)
    IDLE --> CONSOLIDATING : Idle Timeout (Slot 2, 5-10 Event Batch)
    CONSOLIDATING --> PRE_GATE : Live Traffic -> Abort Slot 2 SSE

    PRE_GATE --> SPEECH_STOP : Addressed Quiet / Hold On (<1ms)
    PRE_GATE --> CANCEL_GOAL : Addressed Cancel (<1ms)
    PRE_GATE --> MICRO_GATE : Ambient Turn (Slot 0)
    PRE_GATE --> FULL_PARSE : Addressed Mention / DM / Reply / Exact Confirm

    MICRO_GATE --> IDLE : P(S) -> SILENT (Respect CapturePolicy)
    MICRO_GATE --> FULL_PARSE : P(N) or P(E) (Suffix Extension on Slot 0)

    FULL_PARSE --> IDLE : NOTE only
    FULL_PARSE --> EXECUTIVE : ENGAGE (MemoryMerger + WorldState Snapshot)
    GOAL_RESUME --> EXECUTIVE : goal_version Check OK

    EXECUTIVE --> IDLE : observe_only
    EXECUTIVE --> STREAM_OUT : Tool-Free respond / clarify / ack_and_work
    EXECUTIVE --> ACTION_EXEC : execute_tools (Write-Ahead ActionRecord + Policy)
    EXECUTIVE --> ASYNC_WORKER : WorkerJobSpec (Slot 2)

    ACTION_EXEC --> RECONCILE : Timeout -> OutcomeUnknown (Read-Back Entity State)
    RECONCILE --> EXECUTIVE : Reconciled / Uncertain Receipt
    ACTION_EXEC --> EXECUTIVE : Validated Receipts / Confirm Needed
    ASYNC_WORKER --> GOAL_RESUME : InternalEvent(WorkerCompleted)
    CANCEL_GOAL --> STREAM_OUT : Abort SSE + Report ActionLedger Truthfully
    SPEECH_STOP --> IDLE : Playback Stopped (Goals Preserved)

    STREAM_OUT --> IDLE : Output Emitted (or Private DM Nudge) + Efference Copy
```

---

## 9. Executive, Scoped MCP Layer, Workers & Receipt-Grounded Output

- **Fixed Executive Prefix (`id_slot=1`):** Static persona + fixed canonical definitions of `home` and `personal` MCPs never reorder or toggle between turns.
- **Receipt-Grounded Output & `OutcomeUnknown` Reconciliation:**
  - `ExecutiveLLMOutput` validator forbids `streamable_reply` when `stance == "execute_tools"`.
  - When a write-ahead `ActionRecord` hits a timeout (`OUTCOME_UNKNOWN`), the runtime executes its `reconciliation_hint` (e.g., read-only `home.get_thermostat` updating `OBSERVED_ENTITIES`) before reporting back. Because most MCP tools ignore idempotency keys—and creations like `reminders.create` aren't naturally idempotent—non-reconcilable timeouts are reported as uncertain rather than blindly retried!
- **Isolated Async Workers (`id_slot=2`):**
  - `research`: Readability-stripped fetch (≤2k tokens/page, ≤12k active tokens inside the 16k slot), output forced to `provenance = "external_untrusted"`.
  - `coding`: Isolated `dev_tools` MCPs, returns `verbatim_block` preserved untouched.
- **Deterministic `OutputCoordinator` (Zero LLM Calls):** Streams safe replies via SSE, routes private `WatchItem` nudges to `dm:<owner>`, appends `verbatim_block`, honors `SpeechStop`, and writes Efference Copies with `DERIVATION_EDGES`.

---

## 10. Multi-Modal Extensibility (Text-First → Audio & Vision Later)

- **v1 Text:** Multi-speaker CLI room simulator (`alice: ...`, `bob -> cat: ...`, `/dm alice: ...`, `/time +20m`, `/sleep`, `/forget ...`, `/quiet`, `/cancel`, `/trace`) + future Matrix/Discord/local web bridges (populating `audience_mode = "complete_member_list"` from channel rosters).
- **v2 Passive Audio (Profile B GPU 1):** Silero VAD → `faster-whisper` + speaker embeddings → `Percept(modality=AUDIO, audience_mode="partial_unknown")` + Kokoro/Piper TTS with immediate `SpeechStop` on VAD barge-in. `HIGH_RISK_WRITE` requires strong out-of-band auth, never voiceprint confidence alone.
- **v3 Passive Vision:** CPU frame-diff/CLIP filter → local VLM scene captions updating `OBSERVED_ENTITIES` + emitting `Percept(modality=VISION)`. Raw frames stay ephemeral in RAM.

---

## 11. Failure Modes & Resilience Matrix

| Failure Mode | Risk | Concrete Mitigation in `cat-ai` v2.2 |
| :--- | :--- | :--- |
| **Ambient shortcut misfire** | *"Yeah, go ahead"* to Bob approves a home action | Stage 0 shortcuts strictly require addressed-to-AI + matching active stream target + narrow exact-phrase confirmation allowlist. |
| **Silent bystander privacy leak** | Private DM secret repeated in front of silent user | `audience_mode` defaults to `partial_unknown` (blocks private recall); private `WatchItem`s deliver private DM nudges. |
| **Premature or false action claims** | Claims *"I set the thermostat"* without executing or before denial | Validator blocks `streamable_reply` on `execute_tools`; Phase 1 adversarial suite also tests tool-free `respond` turns for hallucinated action claims. |
| **Indirect prompt injection via web/guests** | Untrusted content triggers reminders or home actions | Full taint tracking (`research`, untrusted memories, guests/bridges) + untainted exact `PreApprovedAction` grants + `CONFIRM_REQUIRED` on anything out-of-grant. |
| **Action timeout ambiguity** | Device applied change before timeout | Write-ahead `ActionRecord` (`OUTCOME_UNKNOWN`) + read-back into `OBSERVED_ENTITIES` + truthful reporting without blind retries. |
| **Crash loses confirmations or watch items** | Restart orphans open tasks | `GOALS`, `ACTION_RECORDS`, `PENDING_CONFIRMATIONS`, `WATCH_ITEMS`, `OBSERVED_ENTITIES`, and `COGNITIVE_TRACES` all persist in one SQLite DB. |
| **Deletion leaks via traces / WAL / efference** | Forgotten secret survives in traces or AI quote | Full `DERIVATION_EDGES` (incl. efference copies, goals, watch items, traces) + single SQLite tx + `secure_delete=ON` + FTS5 `secure-delete` + `wal_checkpoint(TRUNCATE)`. |

---

## 12. Repository Layout

```text
cat-ai/
├── pyproject.toml
├── config/
│   ├── models.yaml               # Profile A (Single MoE, id_slot 0/1/2) / Profile B (recalibrated)
│   ├── mcp_servers.yaml          # Fixed fast MCPs + isolated worker MCPs
│   ├── security.yaml             # Static RBAC, per-resource ACLs, ToolRiskTier map, retention defaults
│   └── salience.yaml             # Provisional logprob thresholds, latch window, confirm allowlist
├── docs/
│   └── ARCHITECTURE.md           # This specification (v2.2 — Frozen Pre-Implementation)
├── src/cat_ai/
│   ├── main.py                   # Async runtime bootstrap, SQLite recovery & graceful shutdown
│   ├── bus/
│   │   ├── event_bus.py          # Typed asyncio pub/sub bus (Percepts + InternalEvents)
│   │   └── events.py             # InternalEvent & control signal definitions
│   ├── schemas/                  # Frozen Pydantic v2 contracts (zero raw UUIDs in LLM outputs)
│   ├── state/
│   │   ├── world_state.py        # WorldState (SituationalState + OperationalState, SQLite checkpointed)
│   │   └── attention_agenda.py   # Persisted WATCH_ITEMS manager (<=12 active)
│   ├── runtime/
│   │   ├── llama_client.py       # llama-server client (id_slot, SSE, raw logprobs, thinking-cap fallback)
│   │   ├── inference_queue.py    # Slot-pinned scheduler (0/1/2) + SSE stream-close preemption
│   │   ├── json_streamer.py      # Incremental SSE extractor for tool-free streamable_reply
│   │   └── embeddings.py         # CPU ONNX / FastEmbed wrapper
│   ├── sensory/
│   │   ├── base.py               # SensoryAdapter protocol
│   │   ├── aggregator.py         # Burst debouncing & turn framing
│   │   └── text_sim.py           # Multi-speaker + DM ambient CLI simulator (v1)
│   ├── perception/
│   │   ├── pre_gate.py           # Stage 0: <1ms addressed-to-AI shortcuts (speech-stop/cancel/confirm)
│   │   ├── micro_gate.py         # Stage 1: Slot 0 1-token logprob gate + AttentionAgenda
│   │   ├── full_parser.py        # Stage 2: Slot 0 suffix-extended parse + pre-gen thinking budget
│   │   └── identity.py           # Person_lookup, static RBAC & identity_confidence computation
│   ├── security/
│   │   └── policy.py             # 3-question MCPRegistry policy (Identity + RBAC + PreApproved + Taint)
│   ├── memory/
│   │   ├── repositories.py       # Storage protocols (SQLite now, Postgres-ready)
│   │   ├── sqlite_store.py       # Single SQLite WAL (secure_delete, FTS5, 3-time beliefs, lineage, traces, vec)
│   │   ├── privacy.py            # Pre-capture check, cascading purge, purge fence, WAL truncate
│   │   ├── merger.py             # AudienceMode-filtered adaptive recall + bounded 1-step escalation
│   │   └── consolidator.py       # Slot 2 small-batch (5-10 events) SSE-abortable sleep daemon
│   ├── executive/
│   │   ├── goals.py              # Versioned GoalManager + PreApprovedAction freezing + handle mapping
│   │   ├── actions.py            # Write-ahead ActionLedger + OutcomeUnknown read-back reconciliation
│   │   └── planner.py            # ExecutiveFunction (Slot 1, fixed prefix, receipt re-entry)
│   ├── mcp/
│   │   ├── registry.py           # MCP client manager wired through security/policy.py & ActionLedger
│   │   └── builtin_servers/      # Built-in v1 MCPs (personal scheduler, virtual home, readability fetch)
│   ├── workers/
│   │   ├── base.py               # Isolated async worker runner (Slot 2) + SSE abort support
│   │   ├── research.py           # <=12k readability worker (external_untrusted)
│   │   └── coding.py             # Technical/coding worker (verbatim_block + future LoRA)
│   ├── output/
│   │   ├── coordinator.py        # Deterministic stream-safe coordinator + DM nudge routing + Efference Copy
│   │   └── adapters.py           # CLI / Chat output (future TTS)
│   ├── eval/
│   │   ├── harness.py            # Full-conversation replay, FP/hr w/ 95% CIs, Cohen's kappa, adversarial suite
│   │   └── single_moe_baseline.py# Prefix-cached single-MoE SILENT baseline for A/B comparison
│   └── observability/
│       └── trace_store.py        # SQLite COGNITIVE_TRACES writer + opt-in non-tombstoned JSONL export
└── tests/
    ├── probes/                   # Phase 0 llama-server contention, --kv-unified, thinking-cap & logprob probes
    └── eval_conversations/       # 8-12 complete multi-party conversations (~300 turns, split cal/test)
```

---

## 13. Evaluation-First Phased Build Roadmap

### Phase 0 — `llama-server` Probes, Eval Harness & Prefix-Cached MoE Baseline *(Measure First!)*
- **Build:**
  1. `pyproject.toml`, frozen Pydantic v2 contracts, `llama_client.py` (explicit `id_slot`, SSE streaming, pre-sampling `logprobs`, stream-abort, client thinking-cap fallback), and SQLite `COGNITIVE_TRACES`.
  2. **5 `llama-server` Hardware Probes (`tests/probes/`):** Measure actual RTX 4090 `nvidia-smi` peak GiB (<23.0 GiB target), static slots vs. `--kv-unified`, Slot 0 Stage 1 → Stage 2 prefix hit rate, contention latency breakdown (wait / prefill / TTFT / abort), thinking-budget enforcement, `<think>` + GBNF vs. validate-and-repair, and pre-sampling `S/N/E` BPE logprobs.
  3. **Multi-Party Conversation Benchmark (`tests/eval_conversations/`):** 8–12 complete conversations (~300 turns, split by conversation into calibration vs. held-out test), reporting **false interruptions per hour with 95% confidence intervals** and **inter-annotator agreement ($\kappa$)** on ambiguous turns. Thresholds produced in Phase 0 are explicitly treated as **provisional** until expanded in Phases 1–2.
  4. **Prefix-Cached Single-MoE `SILENT` Baseline** vs. Stage 0/1 Micro-Gate A/B comparison.
- **Exit Gate:** Verified peak GiB, measured contention latency, working thinking-cap + structured-output path, and provisional Stage 1 thresholds on held-out conversations.

### Phase 1 — Core Stateful Loop, Security-Gated MCPs & Durable Actions
- **Build:** `EventBus` (external + `InternalEvent`s), SQLite-checkpointed `WorldState` & `AttentionAgenda`, Stage 0–2 Perception, `PersonEntityStore` (static RBAC), `Raw STM` + `DERIVATION_EDGES` + `PrivacyManager` (`secure_delete=ON`, FTS5 `secure-delete`, `wal_checkpoint(TRUNCATE)`), `ExecutiveFunction` (Slot 1, fixed prefix, `goal_op` + handles, stream-safe validator), versioned `GoalManager`, write-ahead `ActionLedger` + read-back reconciliation, `MCPRegistry` + 3-question `policy.py`, built-in `personal` + `home` (virtual sandbox) MCPs, deterministic `OutputCoordinator`, and `TextSimAdapter`.
- **Exit Gate:**
  - Matches or beats Phase 0 baseline on held-out conversations.
  - Security, privacy & fault-injection suite passes: ambient *"yeah, go ahead"* to Bob does NOT approve a confirmation; private DM memories never leak in `partial_unknown` rooms; private `WatchItem` delivers DM nudge silently; tool-free `respond` adversarial check catches hallucinated action claims; `OutcomeUnknown` timeout reconciles via `home.get_thermostat`; crash/restart restores `GOALS`, `PENDING_CONFIRMATIONS`, and `WATCH_ITEMS`; `"forget that"` atomically purges STM, FTS5, efference copies, goals, watch items, and `COGNITIVE_TRACES`.

### Phase 2 — 3-Time Bi-Temporal Beliefs, Preemptible Sleep & Async Workers
- **Build:** `LongTermStore` (3-time UTC ISO-8601 `BELIEF_ASSERTIONS` + `contested` status + `LTM_EPISODES` FTS5 + `sqlite-vec` + CPU embeddings), audience-filtered adaptive `MemoryMerger` (+ 1-step bounded recall escalation), Slot 2 small-batch SSE-abortable `ConsolidationDaemon`, plus async `research` (≤12k readability worker, `external_untrusted`) and `coding` workers with `InternalEvent(WorkerCompleted)` re-entry.
- **Exit Gate:**
  - Concurrent `goal_14` (async research with untainted `PreApprovedAction`s) + interleaved `goal_15` both succeed; pre-approved exact actions execute cleanly while injected out-of-grant actions are blocked behind named-approver `PendingConfirmation`.
  - Taint propagation verified across all four sources (workers, untrusted memories, guests in window, unverified bridges).
  - 3-time bi-temporal & cascading lineage test passes across all tables, FTS5, vectors, and traces with purge fence active.

### Phase 3 — Trace-Driven Specialization, Chat Bridges & Profile B Multi-Modal Expansion
- **Build:** Opt-in LoRA specialization *only* where held-out error analysis warrants it; live trace inspector UI; Matrix/Discord/WebSocket chat bridges (supplying `complete_member_list`) + real Home Assistant MCP; optional **Profile B** secondary GPU (with Stage 1 recalibration) + `AudioRoomAdapter` (Silero VAD + `faster-whisper` + voiceprint `identity_confidence` + Kokoro/Piper TTS) and `VisionSceneAdapter`.

---

## 14. Explicitly Deferred / Non-Goals (Scope-Creep Guardrails)

To keep `cat-ai` buildable and measurable rather than stalling under premature infrastructure, the following items are **deliberately left out of Phases 0–2**, along with the concrete trigger that justifies revisiting each:

| Deferred Item | Why Left Out of Phases 0–2 | Trigger to Revisit |
| :--- | :--- | :--- |
| **1. Physical Disk / Backup / OS Swap Erasure** | Logical exclusion, `PRAGMA secure_delete=ON`, FTS5 `secure-delete`, `wal_checkpoint(TRUNCATE)`, in-RAM KV cache, and transactional SQLite trace purging cover realistic single-user privacy without OS/SSD block-shredding complexity. | Deploying on shared multi-tenant hardware or storing regulated sensitive data. |
| **2. Large Multi-Week Synthetic Benchmark Corpus Upfront** | 8–12 complete conversations (~300 turns, reporting 95% CIs & Cohen's $\kappa$) + adversarial/fault-injection suites unblock real measurements immediately; thresholds are explicitly marked provisional. | Once Phase 1 runs live and real multi-day interaction traces reveal rare false-interrupt modes. |
| **3. Dedicated Graph DB (Neo4j / Kuzu) & Multi-Hop Graph Walks** | Heavy graph traversals add latency and operational churn; SQLite relational tables + `DERIVATION_EDGES` + FTS5 + `sqlite-vec` cover v1–v2 cleanly in one transactional DB. | Entity scale grows past hundreds of thousands of nodes where SQLite joins visibly lag. |
| **4. Formal Probabilistic Belief-Revision Calculus** | Full Bayesian/Dempster-Shafer truth-maintenance engines are brittle; storing `BELIEF_ASSERTIONS` with provenance, 3-time intervals, and `contested` status lets the Executive reason flexibly. | Empirically observing frequent unresolved multi-source belief contradictions in Phase 2 evals. |
| **5. Continuous Idle "Inner Monologue" LLM Polling** | Continuously prompting an LLM with no external or internal trigger burns power/GPU and causes hallucinated drift. Cognition wakes *only* on external `Percept`s, typed `InternalEvent`s, or idle micro-batch consolidation. | Never planned as an unbounded idle loop; proactive behavior stays event- or schedule-driven. |
| **6. Automatic LoRA Fine-Tuning & Multi-LoRA Batching** | Zero-shot prompt + logprob behavior on `Qwen3-30B-A3B` must be measured first; fine-tuning before trace error analysis is premature optimization. | Phase 1–2 held-out eval shows an unfixable accuracy/latency ceiling on Stage 1/2 perception or `coding`. |
| **7. Purchasing a Secondary GPU (Profile B) Upfront** | Buying hardware before running Phase 0 shared-GPU contention probes risks spending money on a bottleneck that may not materialize for text-first usage. | Phase 0 contention probes show unacceptable p95 latency on one 4090, or when moving to v2 always-on local Audio. |
| **8. Live External Integrations in Phase 0–1 (Home Assistant, Discord/Matrix, Audio/Vision)** | Simulated CLI room (with DM channels) + local sandbox MCP servers keep testing deterministic, fast, and physically safe while validating the cognitive core. | Passing Phase 1–2 exit gates (specifically security, memory, and interruption suites). |

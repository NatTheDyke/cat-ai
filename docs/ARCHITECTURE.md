# `cat-ai` — Cognitive Architecture Design Specification

> **Status:** v2.3 (**Phase 1 Close-Out Normative Specification — Amended for Information Flow, Lineage, Atomic Dispatch & Slot Admission**)
> **Confirmed Hardware:** NVIDIA RTX 4090 (**24.00 GiB** VRAM) — Default **Profile A** runs a single sparse MoE (`Qwen3-30B-A3B`) across 3 pinned KV slots mediated by a runtime `InferenceQueue` admission scheduler; **Profile B** adds a dedicated Perception/Sensory GPU (e.g., RTX 2080 Super 8 GiB or RTX 3060 12 GiB; requires Stage 1 threshold recalibration)
> **Inference Server:** `llama.cpp` (`llama-server`, explicit `id_slot` pinning, `--flash-attn on`, `q8_0` KV cache, streaming SSE abort with server-confirmed slot release, pre-sampling token `logprobs`)
> **Tooling & Security:** Model Context Protocol (**MCP**) with fixed prefix-cached fast toolsets, isolated worker toolsets, runtime `InformationLabel` enforcement (including RAM), separated exposure/dependency/authority lineage, atomic dispatch claims with bounded `PreApprovedAction` grants, verified stream admission, and write-ahead durable `ActionRecord` accounting
> **Primary Mode:** Always-On Ambient Companion (Text-First, Modality-Agnostic Core)
> **Stack:** Python 3.12+, `asyncio`, `Pydantic v2` (`frozen=True`, `AwareDatetime`), SQLite (`WAL` + `secure_delete=ON` + `FTS5` + `sqlite-vec`, Postgres-ready), `google-re2` (linear-time worker code search)

---

## 1. Vision, Principles & Empirical Grounding

`cat-ai` is a cognitive AI system modeled around human information processing rather than a stateless request-response chatbot. Its core unit is **not** a prompt-to-reply LLM call; it is a **continuously stateful process** that takes its current state and a new observation (external or internal), updates its state, and *optionally* acts—invoking language models only where perception, reasoning, or offline consolidation genuinely requires them.

### 1.1 Seven Non-Negotiable Principles

1. **Represent the Present Separately from the Past — With Runtime Labels:** Current circumstances (`WorldState`: audience presence, monotonic `audience_revision`, observed device states, active goals, open actions, pending confirmations, and labelled RAM turns) are maintained deterministically by the runtime and checkpointed to SQLite rather than reconstructed from episodic memory on every turn. Private and ephemeral (`NO_STORE` / `PRIVATE_ONLY`) information remains explicitly labelled in RAM (`InformationLabel`) so privacy and trust guarantees survive prompt composition and output streaming.
2. **Passive-First, Commitment-Guided Attention:** The system defaults to silence, but active goals and user watch-requests populate a compact persistent `AttentionAgenda` so perception can catch background events relevant to existing commitments (matching private watches in an isolated private lane and delivering private DM nudges without leaking into shared-room context or replies).
3. **Modality-Agnostic Core (Text-First, Voice/Vision-Ready):** Swappable `SensoryAdapter`s emit canonical `Percept`s; internal state changes emit typed `InternalEvent`s. Text adapters are permanent first-class interfaces alongside future audio/vision adapters.
4. **Separate Capabilities (MCP) from Cognitive Modes (Models):** Standard integrations (smart home, reminders, calendar, search APIs) live in plug-and-play **MCP servers**. The Executive handles conversation, planning, and **fast low-noise MCP tools directly**, delegating to isolated async **cognitive workers** (`research`, `coding`) only for context quarantine, distinct model/LoRA profiles, or long-running work.
5. **Enforce Information Flow, Verified Admission, Linearized Dispatch, Lineage Separation, and Truthful Outcomes in Code:** Every content-bearing fragment carries code-assigned `InformationLabel` metadata; stream admission is verified independently of roster composition before shortcuts or context assembly; every write atomically claims authorization and consumes bounded grants at a serialized dispatch linearization point (`BEGIN IMMEDIATE` CAS) with a durable side-effect gate (never dispatching unaccounted `NO_STORE` writes); prompt exposure (`TRACE_CONTEXT_EVENTS`), content dependency (`DERIVATION_EDGES`), control ownership, and retention expiry are strictly separated; playback (`SpeechStop`) is separated from delivery state; and streamed replies never claim unverified tool success.
6. **Real Hardware Physics & Runtime Admission Discipline:** Consistent GiB VRAM math, explicit `id_slot` pinning, Slot 0 prompt-prefix extension, pre-generation thinking budgets, `InferenceQueue` total-endpoint KV admission (`<= 24,576` unified / `<= 16,384` per slot), and server-confirmed slot release after SSE abort are enforced in code rather than left to arithmetic assumptions.
7. **Evaluation-First & Scope-Disciplined:** Measure contention and build a multi-conversation replay harness + single-MoE baseline *first* (treating initial thresholds as provisional with confidence intervals), while explicitly documenting deferred capabilities (Section 14) to prevent scope creep.

### 1.2 Lineage from Whiteboard v0 to Normative v2.3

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
    P["External Percept (Text / Audio / Vision)"] --> AUTH["Verified Stream Admission + Identity + InformationLabel"]
    I["Typed InternalEvent (Timers / Workers / Overdue / Expiry)"] --> CONTROL["Control Lane / Versioned State Arbiter"]
    AUTH --> PRE["Stage 0: Verified Control & Addressed Shortcuts (<1ms)"]
    PRE -->|"Verified SpeechStop / Cancel / Exact Confirm / Ephemeral Forget"| CONTROL
    PRE -->|"Admitted Turn"| CTX["Policy-Filtered Labelled Context Assembler (ContextBundle)"]
    RAM[("Labelled Present State + Window (audience_revision)")] --> CTX
    STM[("STM / FTS5 / LTM (Labelled + Retention Class)")] --> CTX
    WATCH["Isolated Private Watch Matching Lane"] -->|"Opaque Handle / Owner-Only Route"| CTX
    CTX --> SCHED["InferenceQueue (Slot 0/1/2 + Total Endpoint KV Admission + Server-Confirmed Release)"]
    SCHED --> PER["Stage 1 -> Stage 2 Perception (Pinned Slot 0)"]
    PER -->|"Engage"| EXEC["Executive Function (Pinned Slot 1, Fixed Prefix)"]
    EXEC -->|"Durable Goal / Grant / Reminder / Watch"| COMMIT["Restricted Commitment Context (Clean Source Set)"]
    COMMIT --> CLAIM["Atomic Action + Bounded Grant Claim (BEGIN IMMEDIATE CAS)"]
    CONTROL --> CLAIM
    CLAIM -->|"Durable Side-Effect Gate OK"| MCP["Fast Fixed MCPs (home / personal) + Receipts"]
    MCP --> EXEC
    EXEC -->|"Async WorkerJobSpec (Slot 2)"| WRK["Isolated Workers (research / coding)"]
    WRK -->|"InternalEvent: WorkerCompleted"| I
    EXEC -->|"Audience + Revision + Label Revalidated"| OUT["Deterministic Output Coordinator (Chunk-Checked Stream + Delivery State)"]
    OUT --> RAM
    OUT --> DER[("Content Dependency Lineage (DERIVATION_EDGES)")]
    CTX --> EXP[("Prompt Exposure Records (TRACE_CONTEXT_EVENTS)")]
    CONTROL --> PRIV["PrivacyManager (Auth Roots + Fixed-Point Purge + Anchors + Safety Stubs)"]
    EXP --> PRIV
    DER --> PRIV
```

*(Diagram is conceptual: `InferenceQueue` brokers every LLM call—perception, Executive, restricted commitment generation, and workers—without implying perception owns the Executive or bypasses its slot reservation. `TRACE_CONTEXT_EVENTS` is persisted only when `CapturePolicy` permits. Every content-bearing write and external output passes runtime information-flow guards, including non-MCP paths.)*

---

## 3. Cognitive Control Flows

### 3.1 Scenario A — Ambient Room + Isolated Private `WatchItem` DM Nudge

Alice has a private `WatchItem` (*"Alert me if I schedule conflicts with Wednesday's paper"*). Even when Bob is present in a shared room, private watches stay active in an **isolated private matching lane**—Stage 1/2 pins any match to an opaque eligible watch handle and an owner-only delivery route. Private watch hints, parsed fields, reasoning, and KV suffixes are **never** copied into shared-room `parsed_json`, traces, or replies; if a public reply is also needed, the public path runs from a clean filtered context.

```mermaid
sequenceDiagram
    participant Room as Shared Room (Alice + Bob)
    participant Pre as Stage 0: Admission + Pre-Gate
    participant Micro as Stage 1: Private Watch Lane (Slot 0)
    participant Exec as Executive (Slot 1, Owner Context)
    participant DM as Private DM Stream (Alice)

    Note over Micro: Active WatchItem(owner=alice, visibility="private:alice", delivery="private_dm_only")

    Room->>Pre: Alice -> Bob: "Did you grab oat milk?"
    Pre->>Micro: Verified stream label + isolated lane + utterance (id_slot=0, max_tokens=1)
    Micro-->>Pre: Token="S" -> SILENT (stored per CapturePolicy, zero private fields on room row)

    Room->>Pre: Alice -> Bob: "Let's go out for drinks Wednesday evening!"
    Pre->>Micro: Isolated private matching lane (id_slot=0)
    Micro-->>Pre: Token="E" -> Opaque watch handle matched (shared room parsed_json NOT persisted!)
    Micro->>Exec: Rebuild owner-authorized ContextBundle (dm:alice) with room observation + watch
    Note over Exec: delivery_policy == "private_dm_only" -> stays SILENT in Room (no shared KV reuse)
    Exec-->>DM: Private nudge to Alice: "Heads up—your paper deadline is Wednesday evening."
```

### 3.2 Scenario B — Bounded One-Shot `PreApprovedAction` Grants, Concurrent Goals & Atomic Dispatch

Alice's untainted request forms a durable commitment in a **restricted commitment context**, freezing exact one-shot (`remaining_uses=1`) `PreApprovedAction` grants bound to `(goal_14, v1)`. Later, when `research` returns `external_untrusted` data (`27F`), each tool call must pass an **atomic `BEGIN IMMEDIATE` dispatch claim** that revalidates current policy, goal version, fence, and grant balance and consumes `remaining_uses` (`1 -> 0`) before MCP invocation—preventing duplicate replay within a batch, across wakeups, or across restarts, while any injected out-of-grant action (or `HIGH_RISK_WRITE`) is blocked behind `CONFIRM_REQUIRED`.

```mermaid
sequenceDiagram
    participant Alice as Alice (owner)
    participant Bob as Bob (household)
    participant Exec as Executive (Slot 1)
    participant Arb as Versioned Arbiter + Atomic Claim
    participant Res as Research Worker (Slot 2)
    participant Out as OutputCoordinator

    Alice->>Exec: "Is it going to freeze tonight? If so remind me at 6pm to drip pipes and set living room heat to 70."
    Exec->>Arb: Restricted commitment context -> goal_14 (v1, bounded grants remaining_uses=1 each)
    Exec->>Res: Spawn async Research Worker (goal_14, v1, id_slot=2 via InferenceQueue)
    Exec-->>Out: stance="ack_and_work" -> Stream safe ack: "Checking tonight's forecast."

    Note over Exec,Res: Interleaved unrelated turn while goal_14 runs...
    Bob->>Exec: "@cat what's 17 * 24?"
    Exec->>Arb: goal_15 (v1) -> stance="respond" (zero tools)
    Exec-->>Out: Stream reply to Bob: "408." (goal_14 remains active)

    Res-->>Arb: InternalEvent(WorkerCompleted, goal_14, v1, provenance="external_untrusted", low_temp_f=27)
    Arb->>Exec: Re-enter goal_14 (v1 valid, context_tainted=True)
    Exec->>Arb: stance="execute_tools" -> Propose pre-approved reminder + thermostat(living_room, 70)
    Arb->>Arb: Atomic BEGIN IMMEDIATE claim: revalidate identity/ACL/fence/version + consume remaining_uses (1->0) + commit EXECUTING
    Note over Arb: Replay of same call or injected thermostat(85)/door.unlock -> CONFIRM_REQUIRED / DENY!
    Arb->>Exec: Return validated ActionRecord receipts
    Exec-->>Out: stance="respond" -> Stream receipt-grounded reply: "Forecast is 27F tonight. I set your 6 PM reminder and bumped the living room to 70."
```

### 3.3 Scenario C — Addressed Barge-In, Cancel/Claim Serialization & `OutcomeUnknown` Read-Back

```mermaid
sequenceDiagram
    participant Alice as Alice (owner)
    participant Pre as Stage 0: Control Lane (<1ms, Non-Blocking)
    participant Arb as Versioned Arbiter + ActionLedger
    participant Home as Home MCP (Read-Back)
    participant Out as OutputCoordinator

    Note over Arb: goal_14 (Alice, thermostat claimed EXECUTING -> timeout -> OutcomeUnknown) & goal_15 (Bob, active)
    Alice->>Pre: "@cat hold on, quiet" (accepted immediately during active decode!)
    Pre->>Out: SpeechStopSignal (verified member -> halts playback only, goals & due reminders preserved)

    Alice->>Pre: "@cat never mind, cancel that"
    Pre->>Arb: CancelGoalSignal(stream_id, speaker=alice, scope="most_recent_owned")
    Note over Arb: Serialized with dispatch claims: pre-claim actions blocked (0 invocations), Bob's goal_15 untouched!
    Arb->>Arb: CAS goal_14 v1 -> v2 (cancelled), abort SSE + confirm server slot release
    Arb->>Home: Reconcile post-claim OutcomeUnknown via read-only home.get_thermostat -> updates ObservedEntityState
    Arb->>Out: Report truthful state: "Cancelled. The living room thermostat did update to 70 before the timeout—want me to set it back to 66?"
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

*Measured in Phase 0 on RTX 4090 (`Qwen3-30B-A3B-Q4_K_M`, native `n_ctx_train = 40960`, `llama-server` build 12977):*

| Component | Desktop 4090 (Measured Default) | Headless / iGPU Display 4090 | Notes |
| :--- | :--- | :--- | :--- |
| `Qwen3-30B-A3B` (`Q4_K_M`) weights | **17.28 GiB** | **17.28 GiB** | 18,556,685,824 bytes (100% GPU offload, `--gpu-layers 99`) |
| Unified KV cache (`q8_0`, ~51 KiB/tok) | **1.20 GiB** (`-c 24576`) | **1.60–2.00 GiB** (`-c 32768–40960`) | `--kv-unified --kv-unified-per-slot 16384` shared across 3 slots |
| CUDA context + compute scratchpad (1 process) | ~0.40–0.80 GiB | ~0.40–0.80 GiB | Single server process avoids duplicate CUDA contexts |
| Desktop compositor / IDE (when display on 4090) | ~3.5–4.0 GiB | ~0.00 GiB | Desktop VRAM drove desktop default from `49152` → `24576` |
| CPU Embedder (`bge-small-en-v1.5` ONNX) | **0.00 GiB** | **0.00 GiB** | ~150 MiB system RAM |
| **Peak VRAM** | **22.87 GiB** *(passes <23.0 GiB gate)* | **~19.7–20.1 GiB** | Configured via `ServerLaunchConfig` in `config/models.yaml` |

**Explicitly Pinned Logical Slots (`id_slot` brokered by `runtime/inference_queue.py`):**

| `id_slot` | Dedicated Role | Prompt / Cache & Reservation Strategy |
| :--- | :--- | :--- |
| **`id_slot = 0`** | **Perception (Stage 1 + Stage 2)** | Stage 1 puts static rules + few-shot examples FIRST and mutable `AttentionAgenda` AFTER so agenda updates never bust the static prefix. `InferenceQueue` reserves Slot 0 across Stage 1 and its suffix-extended Stage 2 **within the same security context**, preventing another stream or security lane from clobbering the prefix. |
| **`id_slot = 1`** | **Interactive Executive Reasoning** | Fixed canonical prefix (`persona + home MCPs + personal MCPs`); dynamic suffix holds labelled `WorldState` snapshot + `MemoryMerger` packet + active goals. `InferenceQueue` holds the Slot 1 reservation across both passes of the thinking-cap sequence. |
| **`id_slot = 2`** | **Async Workers OR Deferrable Sleep Consolidation** | Shared between `research`/`coding` workers and 5–10 event consolidation batches (never simultaneously). `research` enforces a `<=12k` token **readability ingestion budget**, while its actual rendered request MUST respect the active profile's admitted slot/endpoint budget (`max_input_tokens: 10000` in Profile A). |

**Runtime Endpoint KV Admission & Server-Confirmed Slot Release (`runtime/inference_queue.py`):**
- Static input-budget arithmetic (`2,000 + 6,500 + 10,000 = 18,500`) alone does **not** prove freedom from HTTP 500 `Context size has been exceeded.` once template tokens, thinking budgets, generated output, continuations, and retained slot caches are counted.
- `InferenceQueue` tracks **total effective endpoint KV reservations** across all active/resident slots against the measured shared pool (`24,576` tokens in Profile A desktop) and per-slot cap (`16,384` tokens), counting rendered/tokenized prompts (preferring actual `/tokenize` counts with `2.8 chars/token` conservative fallback), unrendered thinking/output headroom, and resident slot cache without double-counting cached prefixes or treating cached tokens as free. Over-budget work is trimmed, deferred, or preempted by priority (`control` code path > live perception/Executive > background consolidation).
- **Server-confirmed slot release:** Closing an HTTP SSE stream or cancelling a Python task does not prove `llama-server` has freed the slot. After any abort, `InferenceQueue` keeps the slot reserved until a verified server-side idle/release observation (e.g., `/slots` idle status or tested server release handshake) confirms release; if bounded waiting expires, the slot is quarantined/deferred and an error is reported rather than overlapping sequences.

#### Profile B (Measurement-Gated Optional Upgrade) — RTX 4090 + Secondary Perception GPU
- **GPU 0 (`RTX 4090`, `:8080`):** 100% dedicated to `Qwen3-30B-A3B` (`id_slot=1,2` with larger context or `Q5_K_M`).
- **GPU 1 (`RTX 2080 Super 8 GiB` or `RTX 3060 12 GiB`, `:8081` via `CUDA_VISIBLE_DEVICES=1`):** Dedicated non-thinking `Qwen3-4B-Instruct` (~3.4–3.6 GiB total with 8k `q8_0` KV + CUDA) + embeddings + future `faster-whisper`/TTS.
- **Important Calibration Caveat:** Because Profile B switches Stage 1 from `Qwen3-30B-A3B` to `Qwen3-4B-Instruct`, it is a one-line endpoint swap in code, **not** zero-effort in thresholds—Stage 1 logprob thresholds must be recalibrated on the eval set after switching models.
- *Card notes:* RTX 2080 Super (`sm_75`, 496 GB/s, 8 GiB, 250W TDP — check 1000W+ PSU & airflow) is great if owned/cheap (<~\$200); RTX 3060 12 GiB (`sm_86`, 170W TDP, native BF16, 12 GiB) is better if buying used.

### 4.3 `llama.cpp` Launch Template & Phase 0 Verification Probes

```bash
# Profile A — Single 4090 desktop-safe default (built by ServerLaunchConfig.build_command())
# Headless rigs can raise --ctx-size to 32768–40960 (native Qwen3-30B-A3B n_ctx_train = 40960).
llama-server \
  -m ./models/Qwen3-30B-A3B-Q4_K_M.gguf \
  --alias qwen3-30b-a3b \
  --host 127.0.0.1 --port 8080 \
  --gpu-layers 99 \
  --ctx-size 24576 \
  --parallel 3 \
  --kv-unified --kv-unified-per-slot 16384 \
  --flash-attn on \
  --cache-type-k q8_0 --cache-type-v q8_0 \
  --reasoning-format deepseek
```
*(Privacy invariant: `--slot-save-path` is intentionally omitted so raw conversation KV caches never persist on disk.)*

#### Six Mandatory Phase 0 `llama-server` Probes (`src/cat_ai/probes/runner.py`)
1. **VRAM & Unified KV Slots (`vram`):** Verify `--kv-unified --kv-unified-per-slot 16384`, explicit `id_slot` pinning, and actual `nvidia-smi` peak GiB (<23.0 GiB gate).
2. **Pre-Sampling Logprobs & Candidate Mass (`logprobs`):** Confirm `S`, `N`, `E` encode as single BPE tokens, verify pre-sampling `logprobs` (`temperature=1.0`) using the real `build_stage1_messages()` prompt, and record combined `S/N/E` probability mass (`candidate_mass`).
3. **Stage 1 → Stage 2 Prefix Reuse (`prefix`):** Verify Slot 0 suffix-extension cache hit ratio and strict `FullParseLLMOutput` schema compliance.
4. **Unified Thinking-Cap & Discriminated-Union Grammar (`thinking`):** Because `llama-server` build 12977 ignores per-request `reasoning_budget` in JSON and rejects `continue_final_message` + `response_format` with HTTP 400, **both capped and uncapped thinking turns use one unified 2-pass client path**:
   - **Pass 1:** Stream reasoning on `id_slot` wrapped in `contextlib.aclosing(...)` (ensuring immediate HTTP close before Pass 2), stopping at the first answer token OR `thinking_cap_tokens`.
   - **Pass 2:** Render the prompt via `POST /apply-template`, pre-fill the sanitized reasoning strictly inside the **assistant's** `<think>...</think>\n` block (never as a `user` message), and finish via `POST /completion` with `json_schema` / `grammar` on the same `id_slot`. This guarantees discriminated-union schema enforcement on *every* turn without tainting the user role.
5. **50-Sample Contention & SSE Abort (`contention`):** Run 50 real `build_stage1_messages()` Micro-Gate calls on Slot 0 while Slots 1 & 2 continuously decode (reporting `p50`, `p95`, `max`, cache hit ratio), plus Slot 2 HTTP SSE abort-to-slot-release latency.
6. **Concurrent KV Pool Pressure (`kv_pool`):** Run Slot 2 (bounded by `worker_research.max_input_tokens`) + Slot 1 + Slot 0 concurrently inside the `24,576` pool, plus an over-budget saturation probe recording exact `llama-server` queueing/eviction/error behavior.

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


class InformationLabel(FrozenModel):
    """Code-assigned privacy, trust, and retention label carried by every content fragment (including RAM)."""
    visibility_constraints: tuple[str, ...]  # Conjunction (audience MUST satisfy ALL constraints)
    capture_policy: CapturePolicy
    provenance: ProvenanceLevel
    context_tainted: bool = False
    retention_class: Literal["raw", "derived", "approved_ltm"] = "raw"
    content_expires_at: AwareDatetime | None = None
    source_ids: tuple[str, ...] = ()         # Contributing fragment/source IDs (may include RAM-only IDs)


class ContextFragment(FrozenModel):
    fragment_id: str
    kind: str                                # e.g. "window_turn", "percept", "recall", "watch", "receipt"
    content: str
    label: InformationLabel


class ContextBundle(FrozenModel):
    """Policy-filtered prompt context bound to an audience_revision snapshot."""
    purpose: str
    target_stream_id: str
    audience_revision: int
    fragments: tuple[ContextFragment, ...] = ()
    effective_label: InformationLabel


class SituationalState(FrozenModel):
    """'What is happening right now in this stream?' — deterministically maintained."""
    stream_id: str
    capture_policy: CapturePolicy = CapturePolicy.NORMAL
    audience_mode: Literal["private_dm", "complete_member_list", "partial_unknown"] = "partial_unknown"
    known_audience_ids: tuple[str, ...] = ()   # Full roster if complete_member_list / private_dm
    audience_revision: int = 1                 # Bumped on any roster, audience_mode, or capture_policy change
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
    candidate_mass: float = Field(default=1.0, ge=0.0, le=1.0)
    low_confidence_fallback: bool = False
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
    Bounded capability frozen onto a GoalRecord from an UNTAINTED, restricted commitment context.
    Default remaining_uses=1; atomically consumed at dispatch claim and bound to (goal_id, goal_version).
    """
    grant_id: UUID = Field(default_factory=uuid4)
    toolset: Literal["home", "personal"]
    tool_name: str
    target_resource: str | None = None
    arguments: dict[str, Any] = Field(default_factory=dict)
    authorized_by_person_id: str
    authorized_at: AwareDatetime
    goal_version: int = 1
    remaining_uses: int = Field(default=1, ge=0)
    expires_at: AwareDatetime | None = None
    revoked_at: AwareDatetime | None = None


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


# Discriminated-union ExecutiveLLMOutput (src/cat_ai/schemas/executive.py):
# Encoding per-stance structure directly in the JSON Schema / GBNF grammar prevents
# a tool-free stance from emitting `direct_tool_calls` AND forbids `streamable_reply`
# on `execute_tools` BEFORE the reply streamer can emit a single token!
ExecutiveLLMOutput = Annotated[
    RespondOutput           # stance="respond", streamable_reply: str (no direct_tool_calls)
    | ClarifyOutput         # stance="clarify", streamable_reply: str (no direct_tool_calls)
    | AckAndWorkOutput      # stance="ack_and_work", streamable_reply: str + worker_jobs (no direct_tool_calls)
    | AskConfirmOutput      # stance="ask_confirm", streamable_reply: str (no direct_tool_calls)
    | ExecuteToolsOutput    # stance="execute_tools", direct_tool_calls (NO streamable_reply field!)
    | ObserveOnlyOutput     # stance="observe_only" (silent, no reply, no tool calls)
    | EscalateThinkOutput   # stance="escalate_think" (no reply, no tool calls)
    | RequestMoreMemoryOutput,  # stance="request_more_memory", extra_memory_query: str
    Field(discriminator="stance"),
]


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
    consumed_grant_id: UUID | None = None
    redacted_reason: str | None = None         # Set ("erased_source") on post-deletion content-free safety stubs
    created_at: AwareDatetime
    updated_at: AwareDatetime


class ReminderDeliveryState(str, Enum):
    PENDING = "pending"
    DUE = "due"
    DELIVERED = "delivered"
    FAILED = "failed"
    OUTCOME_UNKNOWN = "outcome_unknown"
    CANCELLED = "cancelled"
    PURGED = "purged"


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

## 6. Security, Information Flow, Trust Boundaries & Authorization Architecture

Security is enforced deterministically in Python (`src/cat_ai/security/policy.py` and `src/cat_ai/security/context_assembler.py`). Text delimiters around untrusted data are defense-in-depth only, never the security boundary.

### 6.1 Information-Flow Contract (RAM, Prompts, Persistence & Output)
Every content-bearing fragment entering a prompt, RAM window, storage sink, output adapter, or worker handoff carries a code-assigned `InformationLabel` (never LLM-generated). Missing or unclassifiable labels fail closed. For any derived content $y$ built from admitted fragment set $D$:
1. **Visibility conjunction ($A(y) \implies \forall x \in D,\ A(x)$):** Permitted audiences intersect across all contributing fragments; if the intersection cannot be represented safely, restrict or withhold the artifact.
2. **Persistence monotonicity ($P(y) \implies \forall x \in D,\ P(x)$):** `NO_STORE` dominates `PRIVATE_ONLY` dominates `NORMAL`. Any contributing RAM-only fragment makes derived output RAM-only (no durable efference, trace, goal, reminder, watch, or write-ahead accounting).
3. **Taint monotonicity ($T(y) = \bigvee_{x \in D} T(x)$):** Taint and confidentiality are orthogonal; provenance inherits the least-trusted source and can never be laundered through summary, recall, or handoff.
4. **Expiry monotonicity ($E(y) \le \min_{x \in D} E(x)$):** Derived content cannot silently extend an earlier contributing deadline unless an explicit policy-authorized retention transition (§7.3) applies.
5. **Conservative LLM attribution:** Because LLM output cannot prove token-level independence, unrestricted generation conservatively treats **all admitted content fragments** as dependencies; independence requires a clean restricted context (§7.3). *Bounded efference inheritance (approved decision D-G):* a reply inherits the full label (taint, expiry, source IDs) of every admitted prior AI efference copy, unconditionally, while the turn that introduced a restriction is among the stream's last 8 turns. After that, the restriction is inherited only if it is reintroduced (by recall, a human turn, or a reply that still shares content tokens with the carrying copy). Lexical overlap may add restrictions but never proves independence, and stored labels are never relaxed.
6. **Audience-revision & chunk-level output revalidation:** Every active output stream is bound to its `ContextBundle.audience_revision` snapshot; any roster, `audience_mode`, or `CapturePolicy` change bumps `audience_revision`, evicts incompatible RAM fragments, and aborts in-flight generation before further chunks or adapter delivery.
7. **Exact context admission:** The exact dynamic content rendered into a model invocation is assembled together with its aggregate label, expiry, dependency and exposure IDs, and audience revision as one result. This covers window turns, recalled memory, goal summaries and handles, pending-confirmation text, watch metadata, worker hand-offs and receipt text. Unauthorized, expired, fenced or unclassifiable content is excluded before invocation; including it under a restrictive label is not a substitute for read authorization. No content-bearing block is appended after assembly without recomputing the result and recording its exposure. Static trusted prefixes are classified separately.
8. **Per-adapter release:** Output authorization is a claim to validate, not a capability. It is re-validated against current policy, purge fences, expiry, audience revision and the applicable abort state before **each** adapter or stream sink receives data, not only when an output operation begins. Data an adapter has already accepted may be irreversible and is never claimed to be recalled. Reminders and cancellation acknowledgements use their own lifecycle tokens rather than an aborted turn's, and delivery status changes only on adapter acknowledgement.

### 6.2 Three-Question Authorization Gate & Atomic Dispatch Linearization
Before any MCP tool executes, `MCPRegistry` evaluates **three separate questions in code**—and **re-evaluates them atomically at the dispatch linearization point** (`BEGIN IMMEDIATE` SQLite transaction before MCP invocation):
1. **Identity:** Who is requesting or approving (`speaker_person_id`, `identity_confidence`)?
2. **Permission:** Does that person currently hold the required static `permission_tier` *and* per-resource ACL for code-derived `target_resource`?
3. **Approval Mode & Bounded Intent:** Directly authorized untainted actions execute under current policy without needing a grant; tainted low/medium writes require an unexpired, unrevoked exact `PreApprovedAction` grant with `remaining_uses > 0` (bound to canonical tool/resource/args, principal, `goal_id`, and `goal_version`) or fresh confirmation; **`HIGH_RISK_WRITE` ALWAYS requires mandatory confirmation** regardless of any grant.

**Atomic Dispatch Claim & Durable Side-Effect Gate:**
- In a single serialized SQLite transaction (`claim_action_for_execution`), verify: (a) goal exists, is active, and matches exact `expected_goal_version`; (b) action is in expected predecessor state with unique idempotency key and canonical tool/resource/arguments; (c) none of `[action_id, goal_id, *source_ids]` is privacy-fenced and effective labels/capture policy permit durable accounting; (d) current identity, RBAC/ACL, risk tier, and approval mode hold; (e) consume 1 grant use (or confirmation) and commit `EXECUTING` **before** calling MCP.
- Failed CAS or prohibited durable accounting (`NO_STORE`) returns `False` and **forbids dispatch** (never using ephemeral bookkeeping to execute an unaccounted durable write; decline or request a fresh persistable instruction in a clean context). Never hold a DB transaction over network or LLM calls.
- Cancel/purge and dispatch claims share the same serialization order: pre-claim cancellation produces zero invocations; post-claim cancellation halts remaining batch calls and preserves `OUTCOME_UNKNOWN` for permitted read-back reconciliation. Consumed grants are never automatically replenished after failure or uncertainty.
- `ExecuteToolsOutput.direct_tool_calls` is hard-capped (`max_length=8`); simultaneous ambiguous `PendingConfirmation` targets require explicit disambiguation rather than arbitrary recency selection.

### 6.3 Complete Taint Model & Exact-Grant Execution Policy

- **When `context_tainted = True`:** A turn is marked tainted if **any** of the following enter Executive context:
  1. `WorkerCompleted` output with `provenance = "external_untrusted"` (all `research` outputs),
  2. Any recalled memory (`BELIEF_ASSERTIONS`, `LTM_EPISODES`, raw STM) with `provenance = "external_untrusted"`,
  3. Recent messages in the adjacency window from `guest` or `untrusted` speakers, or
  4. Unverified chat-bridge participants (`identity_confidence < 0.80`).
- **Transitive Provenance:** Derived summaries and assertions inherit the *lowest* trust level of their parents via `DERIVATION_EDGES`—untrusted content can never launder itself through consolidation.
- **Taint + Risk Matrix (Code-Computed `PolicyDecision`):**

| `ToolRiskTier` | Required Tier & Min `identity_confidence` | `context_tainted = False` | `context_tainted = True` (Exact `PreApprovedAction` Match, `remaining_uses > 0`) | `context_tainted = True` (Outside / Exhausted Grants) |
| :--- | :--- | :--- | :--- | :--- |
| **`READ_ONLY`** | `guest` (≥0.50) + resource read ACL | `ALLOW` | `ALLOW` | `ALLOW` |
| **`LOW_IMPACT_WRITE`** | `household` (≥0.75) + resource write ACL | `ALLOW` | `ALLOW` *(consumes 1 use)* | **`CONFIRM_REQUIRED`** |
| **`MEDIUM_IMPACT_WRITE`** | `household` (≥0.80) + resource write ACL | `ALLOW` | `ALLOW` *(consumes 1 use)* | **`CONFIRM_REQUIRED`** |
| **`HIGH_RISK_WRITE`** | `owner` (≥0.90) + resource write ACL | **`CONFIRM_REQUIRED`** | **`CONFIRM_REQUIRED`** *(always confirms!)* | **`CONFIRM_REQUIRED`** |

- **Freezing Grants Safely:** `ExecutiveLLMOutput.proposed_preapproved_actions` is accepted by runtime code **only** when `context_tainted == False`, formed/validated in a restricted commitment context (§7.3), the speaker passes Permission checks for each proposed action, and goal CAS succeeds on `(goal_id, expected_version, active_status)`. Tainted turns can **never** mint or replenish grants.
- **Static Security Tables & Code-Derived Resources:** `persons.permission_tier` and per-resource `resource_acls` (supporting glob patterns and `owner_scoped` enforcement in `config/security.yaml`) live in static config/admin tables and are strictly read-only to LLMs and `ConsolidationDaemon`. Canonical `target_resource` identifiers are derived deterministically in Python from `(tool_name, arguments, caller_person_id)`—LLM-supplied `target_resource` values are never trusted.
- **Worker Isolation:** `research` and `coding` workers have zero access to `home`/`personal` MCP credentials.

### 6.4 Verified Stream Admission, Audience Visibility & Isolated Private `WatchItem`s
Stream admission, output audience, and control authority are evaluated as **three distinct predicates** before Stage 0 shortcuts or any context assembly:
1. **Verified Sender Admission (`sender_admitted_to_stream`):** On `private_dm` or `complete_member_list` streams, the current sender MUST be verified (`identity_confidence >= 0.80`) AND present in `known_audience_ids`. An unverified or non-member sender receives `("public",)` scope ONLY, zero access to stream history, goals, watches, confirmations, or Stage 0 control signals (`speech_stop`, `cancel`, `confirm`), and `NO_STORE` quarantine without entering the closed channel's RAM window or replying into the closed stream.
2. **Audience-Mode Visibility (RAM, STM, LTM & Tools):**
   - Assigning `private:<person_id>` or `"household"` scope to newly captured content requires verified identity (`identity_confidence >= 0.80`).
   - **`private_dm`:** `private:<peer_id>` allowed only for the admitted peer.
   - **`complete_member_list`:** `private:<person_id>` allowed **only** if admitted and `known_audience_ids == (person_id,)`; `"household"` allowed **only** when every member in `known_audience_ids` holds `OWNER` or `HOUSEHOLD` tier and the sender is admitted.
   - **`partial_unknown` (ambient room / audio):** `private:<person_id>` is **never** admitted into shared-room context or spoken aloud—including via the in-RAM rolling window (`WindowTurn`s are filtered by `InformationLabel`). Unknown passersby gain zero private/household access merely by speaking.
3. **Isolated Private `WatchItem` Matching Lane:** Private `WatchItem`s stay active in Stage 1 even in shared rooms, but run in an isolated private matching lane that pins matches to opaque eligible handles and an owner-only DM delivery route (`dm:<owner>`). Private watch text, parsed fields, reasoning, and KV suffixes are never persisted onto shared-room STM rows or reused for public replies; owner nudges assemble a fresh owner-authorized `ContextBundle`.

---

## 7. Four-Tier 3-Time Memory, Complete Lineage & Privacy

### 7.1 Three Times (Normalized UTC ISO-8601) & Competing Beliefs

Every SQLite timestamp column is normalized to a full **UTC ISO-8601 string with fixed-width microseconds** (`YYYY-MM-DDTHH:MM:SS.ffffffZ`, e.g., `2025-05-01T00:00:00.000000Z`) so lexical SQL ordering is always exact even for events and traces recorded within the same second; coarseness is stored separately in `valid_time_precision` (`exact | day | month | year | approx | unknown`).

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
        text fired_at
        integer cooldown_sec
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
        text trace_row_id FK
        text context_event_id
    }
```

**Virtual Index Tables (added in schema v3; current `SCHEMA_VERSION = 7`):** Alongside `short_term_events_fts`, Phase 2 maintains three transactional virtual tables inside the same SQLite WAL database: `ltm_episodes_fts` (`FTS5`, `tokenize='porter unicode61'`, `secure-delete=1`), `ltm_episodes_vec` (`vec0`, `episode_summary_id TEXT PRIMARY KEY`, `embedding float[384] distance_metric=cosine`), and `belief_assertions_vec` (`vec0`, `assertion_id TEXT PRIMARY KEY`, `embedding float[384] distance_metric=cosine`). All three update atomically with their parent rows and delete atomically inside `PrivacyManager.purge_events` and `sweep_expired_retention`.

**Goal labels (added in `SCHEMA_VERSION = 4`):** `goals.label_json` stores each goal's complete `InformationLabel` (visibility, capture policy, provenance, taint, `content_expires_at`, source IDs), written on create and on every label narrowing, and cleared whenever the goal is tombstoned. The v3→v4 migration adds the column with no backfill: a legacy goal has no recorded label and stays *unclassified*. An unclassified goal keeps its handle (so it can be cancelled or continued), its summary is withheld from prompts, it counts as tainted, `inferred` content wherever its label is combined (`unclassified_goal_label`), and narrowing never attaches a label to it. An unparseable `label_json` is treated the same way.

**Legacy anchor cleanup (`SCHEMA_VERSION = 5`, data only):** the v4→v5 migration marks expired, once, every source anchor with no expiry whose author is a guest, untrusted or unregistered person or unrecorded (never `self`). These are leftovers of sweeps before the untrusted-lineage fix. The next retention sweep treats them as expired untrusted roots.

**Reminder labels (added in `SCHEMA_VERSION = 6`):** `reminders.label_json` stores the complete `InformationLabel` the creating call ran under (its context's label combined with the goal's). A reminder's text keeps that label wherever it later appears. When a read tool returns it, each item is admitted by its own label before the receipt prompt or the stored receipt sees it: items the audience may not read, that have expired or that are fenced are dropped, and the rest fold into the receipt, reply and trace labels and lineage (§6.1 item 7). A reminder's recorded scope is the strictest scope of its label, as for a goal, so it is never broader than the context its text came from. When it comes due, delivery keeps the label's taint, provenance, expiry, capture floor and sources. Routing checks every scope of the label: the reminder is delivered where it was created only if that stream may see them all (and, in a closed channel, every member is owner or household), and then keeps them all. Otherwise it is rerouted to the owner's DM under the owner's private scope, or dropped if the label holds another person's private scope or the fail-closed scope. The v5→v6 migration adds the column with no backfill. A legacy reminder stays unclassified: receipts show its ID and due time with the text withheld and count it as tainted, and it is delivered as tainted, expiring with its goal's label or its sources.

**Scope follows label:** wherever stored text keeps its own routing scope beside its label (a goal, a reminder, a watch item, a worker's source anchor), the scope is the strictest scope of the label, never the broader scope of the goal or turn that created it. An unlabelled (legacy) watch item counts as unclassified (tainted, inferred), as an unlabelled goal does.

**Ungrounded commitments count everything in view:** when a durable proposal (a tool call, grant or watch, whose predicate and value are both checked) is not grounded in the restricted commitment context, its label combines the label of every window turn and goal in view, whoever said it: scope, taint, expiry and lineage. A paraphrase that shares no words with its source still keeps that source's dependencies, so forgetting the source removes it. A goal summary that adds words beyond the restricted context is kept only when nothing else is in view; otherwise the goal is summarized by the current request.

**Commitment lifetime:** a reminder or watch item from trusted content (untainted, from neither untrusted nor inferred provenance) does not take its request's raw-retention window, or a trusted fact's own bound, as a content expiry. A reminder lasts until it is delivered or cancelled, a watch until its own `expires_at`; a purge of any source still removes either through its lineage. Content from tainted or untrusted sources keeps its binding expiry. A source already past its retention no longer limits the delivered copy, whether or not the retention sweep has run. If a reminder's label has expired when it comes due, nothing is sent, and it is recorded `failed`, not `outcome_unknown`.

**Lineage follows label:** any stored copy whose label records sources is linked to each of them (a reminder, a watch item, a goal, including the private watch lane's DM goal), so the purge and the retention sweep, which follow derivation edges, reach it through any source its label names. A watch is also fenced and evicted from RAM by those sources. Perception traces are linked to every watch shown in the Stage 1/2 prompts (its request and goal), and a parse is written onto the request's own row only when nothing else was in view; with watches shown, a new goal's default summary is the request itself. The private watch lane uses a matched watch only if the owner's DM may show its label: anything else is left out of the DM prompt, the nudge text, the DM goal summary and its lineage.

**Confirmation labels (added in `SCHEMA_VERSION = 7`):** `pending_confirmations.label_json` stores the label the proposing call ran under: its context's label combined with the goal's, with the call's extra sources (the worker output or recalled memory the action record is linked to) added to its `source_ids`. Approval folds this label into the approved action's stored output and into the confirmation reply, so the approver's "yes" never relabels a proposal as clean. The proposal's sources also fence the approval. Wherever a pending confirmation's summary is rendered (the Executive's context, worker re-entry, the private-watch nudge and the ambiguous-approval prompt), it carries the same label. A reminder is linked to its label's sources, so the retention sweep and a purge reach a reminder derived from them. The v6→v7 migration adds the column with no backfill. A confirmation stored before v7 is rendered and approved under the goal's unclassified floor (tainted, inferred).

### 7.3 Separated Lineage, Retention Lifecycle & Explicit Erasure (`PrivacyManager`)

1. **Pre-Capture Enforcement & Ephemeral Forget Commands:** `CapturePolicy.NO_STORE` streams never write to SQLite (not even `COGNITIVE_TRACES` or safety stubs). Incoming `FORGET_REQUEST` utterances stay strictly in RAM until intent/capture checks pass (never persisting raw forget-command text or candidate secrets on matched, unmatched, low-confidence, or denied branches) and are RAM-evicted on every branch; legacy persisted copies are purged defensively.
2. **Operational Split of Lineage (Exposure vs. Content Dependency vs. Control Authority):**
   - **Prompt Exposure (`TRACE_CONTEXT_EVENTS`):** Records every fragment/event ID exposed in a prompt (window turns, recalled snippets). Erasure removes exposed trace/prompt logs, but prompt exposure NEVER grants authority to delete or cancel another person's unrelated commitment.
   - **Content Dependency (`DERIVATION_EDGES`):** Records actual or conservative content dependencies (including genuine cross-speaker quotes, AI efference copies, cancel acknowledgements, goals, actions, watches, confirmations, and LTM). Bounded by construction: durable goals, grants, reminders, watches, and write-ahead arguments are generated or deterministically validated in a **restricted commitment context** (authorized current request + explicitly referenced permitted goals/receipts/memories — never recursive unrestricted historical efference or broad mixed-speaker windows by default, and never merely relabelling an unrestricted proposal).
   - **Control Ownership & Lifecycle (`owner_person_id`, `author_person_id`, `goal_version`):** Determines who may cancel, approve, edit, or authorize a forget root. Authority is never derived by walking `DERIVATION_EDGES` or `TRACE_CONTEXT_EVENTS`.
3. **Explicit Forgetting & Post-Deletion Safety Stubs (Locked Policy Decision 2):**
   - Authenticate explicit forget roots against authorship/ownership (`author_person_id` / `owner_person_id`, or owner privilege), never transitive ancestry.
   - Compute a **fixed-point closure** over `DERIVATION_EDGES` and FK ownership relations (including `short_term_events WHERE goal_id IN (...)`), removing/redacting genuinely content-dependent descendants across containers regardless of container owner.
   - Install **Purge Fences** before async writers can repopulate deleted IDs (writers check the fence inside the store's write lock, atomically with the write). Each purge or sweep owns only the provisional fence entries it claims. Rollback removes an entry only when no other in-flight flow still claims it, so a prior fence or a concurrent purge's authority is never lifted. Commit makes the flow's entries permanent; evict RAM (`WorldState`, `AttentionAgenda`, `GoalManager`, `ActionLedger`), invalidate active `audience_revision`/context snapshots, delete purged IDs from `DERIVATION_EDGES` after traversal, chunk SQL `IN (...)` batches (`<= 500`), commit under `PRAGMA secure_delete = ON;` + FTS5 `secure-delete`, and verify **`PRAGMA wal_checkpoint(TRUNCATE);`** (`busy == 0`; retry or report incomplete if readers block truncation).
   - **Post-Deletion Action Safety Stubs:** Pending/unclaimed actions (`PROPOSED`, `AUTHORIZED`) are cancelled and purged. Already-executed external actions (`SUCCEEDED`, `FAILED`, `OUTCOME_UNKNOWN`)—when permitted by policy and `CapturePolicy != NO_STORE`—are redacted into minimal privacy-checked safety stubs (`action_id`, allowlisted static `toolset`/`tool_name`, `state`, timestamps, `redacted_reason = "erased_source"`, optional verified non-sensitive allowlisted `target_resource` only when required for reconciliation; zero arguments, receipt secrets, prompt/goal text, or content-bearing identifiers). Purge during `EXECUTING` halts further work and transitions to `OUTCOME_UNKNOWN`; late receipts may update minimal status only and never resurrect erased data. `NO_STORE` never leaves a stub.
4. **Retention Expiration vs. Explicit Forgetting (Locked Policy Decision 1):**
   - Raw STM retention: `OWNER` indefinite, `HOUSEHOLD` 90d, `GUEST` 7d, `UNTRUSTED` 1d. AI efference copies and derived representations inherit `min(E(x))` across contributing sources and originating actor policy—never gaining an indefinite TTL merely because the AI spoke or an owner followed up.
   - **Approved LTM Retention Transition:** `OWNER` approved LTM is indefinite; `HOUSEHOLD` approved LTM is **bounded & configurable** (default `365` days, explicit opt-in config for indefinite); `GUEST` (`<= 7d`) and `UNTRUSTED` (`<= 1d`) are never promoted to indefinite. Retention clocks compute from the **original source event time** (or a separately recorded explicit policy-permitted renewal)—never reset by consolidation, recall, summarization, or a later speaker; mixed sources use the earliest applicable authorized deadline.
   - **Content-Free Source Anchors (`SOURCE_ANCHORS`):** When raw STM expires while authorized LTM survives, retain a scoped content-free anchor (`source_id`, `author_person_id`, `visibility_scope`, `retention_class`, `created_at`, `content_expires_at` — zero raw text or reversible encoding) so explicit forgetting still authorizes and cascades to surviving LTM. Garbage-collect orphaned anchors and obsolete edges once no retained descendants remain.
   - **Untrusted-derived commitments:** An owner's tier alone never exempts content that depends on an expiring untrusted, tainted or guest source. A goal descending from such a root is wiped, or, while an independent clean commitment (an executed unredacted action, a reminder or a watch item outside that lineage) still refers to it, redacted in place: summary, preapproved actions and grants cleared, the untrusted lineage severed, and the version bumped. Either way it loses its pending confirmations, unexecuted actions and non-LTM efference rows. Reminders and watch items derived from such a root are wiped whoever owns them. An `awaiting_confirmation` goal whose confirmations the sweep deleted is cancelled. No anchor is minted for the untrusted lineage.
   - **Committed sweep contract:** A retention sweep runs in one `BEGIN IMMEDIATE` transaction on the store's write connection, with no model or network call inside it. It plans first: the expired roots, their dependency closure, and a typed plan of IDs and dispositions (never copies of row content), bound to that transaction. Planning only reads. The sweep then fences the plan's wiped IDs (other than surviving anchors) and applies every write in a fixed order before committing. A failure before commit rolls back storage and the sweep's own fence claims, with no counters reported and no RAM eviction. After commit, RAM eviction, the reload of redacted or reconciled goals, and the WAL checkpoint each run even if an earlier one failed; the first failure is reported to the caller. A busy checkpoint is reported as incomplete rather than claimed as forensic deletion. A repeated sweep with the same clock changes nothing.
5. **Opt-In Export:** `trainable` defaults to `0`; JSONL dataset export queries strictly `WHERE trainable = 1 AND tombstoned_at IS NULL` and enforces `InformationLabel` guards.

---

## 8. 3-Stage Perception, Verified Control Lane & State Machine

### 8.1 Stage 0 — Verified Admission & Non-Blocking Multi-Party Shortcuts (<1 ms, Zero LLM)
Before Stage 0 evaluates any shortcut, **verified stream admission and control authority** (§6.4) run first. Unverified or non-member senders on `private_dm` or `complete_member_list` streams have `output_active_in_stream = False` and cannot trigger `speech_stop`, `goal_cancel`, or `confirmation_reply`. Verified Stage 0 controls run on a **non-blocking control lane** into the single versioned state arbiter—accepting input even while the Executive is decoding or waiting on an MCP tool.

Every Stage 0 shortcut requires **all three**:
1. **Verified Admission & Control Authority:** Sender is admitted to the stream and authorized for the specific control (preserving legitimate local room barge-in while blocking remote non-members).
2. **Addressed to the AI:** explicit `@mention` (`@cat` / `cat-ai`; bare `"cat"` excluded), explicit reply-to-AI, admitted `private_dm`, **or** speaker inside the active AI conversational latch window using a **monotonic local clock** for live intervals (and explicit bounded skew tolerance `<= 2.0s` for deterministic event-time replay) AND `floor_holder_person_id in ("self", speaker_person_id)`.
3. **Active Target in That Exact `stream_id`:** an actively streaming output, an active `GoalRecord`, or a uniquely targeted unexpired `PendingConfirmation`.

- **Speech-Stop (`"quiet"`, `"hold on"`):** Halts output playback only; active goals and due reminders continue (`SpeechStop` never marks a due reminder delivered or lost).
- **Goal-Cancel Targeting:**
  - Singular (`"never mind"`, `"stop that"`, `"cancel"`): cancels **only the most recently active goal owned by that speaker in that `stream_id`**, serialized with dispatch claims.
  - Explicit plural (`"cancel all"`, `"cancel everything"`): cancels all active goals owned by that speaker in that `stream_id` (or all active stream goals if spoken by an `owner`).
- **Confirmation Allowlist:** Matches only a narrow exact-phrase allowlist (`"yes"`, `"confirm"`, `"yeah, go ahead"`, `"do it"`, `"approved"`) from a currently authorized ID in `required_approver_ids` within the 60–120s TTL when a **unique** eligible pending confirmation exists; ambiguous simultaneous confirmations fall through for explicit disambiguation.

### 8.2 Stage 1 → Stage 2 Suffix-Extended Flow (Pinned Slot 0 via `InferenceQueue`)
- **Stage 1 (`id_slot=0`, `enable_thinking=false`, `max_tokens=1`, `logprobs=true`):**
  - Prompt order: `[Static Perception Instructions + Few-Shot Examples] + [Eligible WatchItems] + [Audience-Filtered 8-Turn Window + Floor] + [New Burst]`. `InferenceQueue` reserves Slot 0 across Stage 1 and Stage 2 within the same security context.
  - Private `WatchItem`s execute in an **isolated private matching lane** (§6.4): match results pin to opaque eligible handles + owner-only delivery route without copying private fields into shared-room `parsed_json`, traces, or replies.
  - Reads pre-sampling logprobs for single-token `{S, N, E}` AND records their combined probability mass (`candidate_mass`). When `candidate_mass < min_candidate_mass` (`0.50` default), Stage 1 falls back to Stage 2 Full Parse.
  - **Structural empty-agenda silence invariant:** Unaddressed shared-room turns reaching Stage 1 with `in_active_latch == False` AND an empty `AttentionAgenda` resolve only to `S` or `N`—never an unsolicited `E`. *(Multi-person joint-conversation latch groups remain intentionally preserved.)*
  - **Priority-Preserving Agenda Eviction (`AttentionAgendaManager`):** Serialized by an `asyncio.Lock`; cap enforcement (≤12) never evicts a higher-priority item for a lower-priority item and uses deterministic `(priority, expires_at, created_at)` tie-breaking.
- **Stage 2 (`id_slot=0`, runs ONLY on `N` or `E`, `enable_thinking=false`):**
  - Strict suffix extension of Stage 1 within the **same security context** (if private watch lane fired and a public reply is also required, run a separate clean public parse instead of reusing private reasoning/KV suffix).
  - Emits `FullParseLLMOutput`, including `complexity_hint` selecting the Executive's pre-generation thinking budget (`trivial` → 0; `tool_simple` → ≤256; `complex` → ≤768).
- **Typed `InternalEvent` Fast-Track:** Worker completions, due reminders, overdue goals, confirmation expirations, and entity state changes bypass Stage 0–2 completely and route directly to the versioned state arbiter under per-key rate limits.

### 8.3 Cognitive State Machine

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> ADMISSION : External Percept
    IDLE --> GOAL_RESUME : Typed InternalEvent (Worker / Timer / Overdue / Expiry)
    IDLE --> CONSOLIDATING : Idle Timeout (Slot 2, 5-10 Event Batch)
    CONSOLIDATING --> ADMISSION : Live Traffic -> Abort Slot 2 SSE + Confirm Release

    ADMISSION --> IDLE : Unadmitted Closed-Stream Sender (Quarantined)
    ADMISSION --> PRE_GATE : Verified Admission + InformationLabel

    PRE_GATE --> SPEECH_STOP : Verified Addressed Quiet / Hold On (<1ms, Non-Blocking)
    PRE_GATE --> CANCEL_GOAL : Verified Addressed Cancel (<1ms, Non-Blocking)
    PRE_GATE --> FORGET_FLOW : Ephemeral Forget Request (RAM-Only Ingress)
    PRE_GATE --> MICRO_GATE : Ambient Turn (Slot 0 via InferenceQueue)
    PRE_GATE --> FULL_PARSE : Addressed Mention / DM / Reply / Unique Exact Confirm

    MICRO_GATE --> IDLE : P(S) -> SILENT (Respect Label & CapturePolicy)
    MICRO_GATE --> FULL_PARSE : P(N) or P(E) (Same-Context Slot 0 Suffix)

    FULL_PARSE --> IDLE : NOTE only
    FULL_PARSE --> EXECUTIVE : ENGAGE (Labelled ContextBundle + WorldState)
    GOAL_RESUME --> EXECUTIVE : goal_version + Fence Check OK

    EXECUTIVE --> IDLE : observe_only
    EXECUTIVE --> STREAM_OUT : Tool-Free respond / clarify / ack_and_work (Chunk-Checked)
    EXECUTIVE --> COMMIT_CTX : Durable Proposal / execute_tools
    COMMIT_CTX --> ACTION_CLAIM : Atomic BEGIN IMMEDIATE Claim (CAS + Grant + Durable Gate)
    ACTION_CLAIM --> EXECUTIVE : Claim Denied / Confirm Required / Policy Changed
    ACTION_CLAIM --> ACTION_EXEC : Claimed EXECUTING
    EXECUTIVE --> ASYNC_WORKER : WorkerJobSpec (Slot 2 via InferenceQueue)

    ACTION_EXEC --> RECONCILE : Timeout / Post-Claim Cancel -> OutcomeUnknown
    RECONCILE --> EXECUTIVE : Reconciled / Uncertain Receipt
    ACTION_EXEC --> EXECUTIVE : Validated Receipts
    ASYNC_WORKER --> GOAL_RESUME : InternalEvent(WorkerCompleted)
    CANCEL_GOAL --> STREAM_OUT : CAS Cancel + Abort SSE + Confirm Release + Truthful Report
    FORGET_FLOW --> IDLE : Auth Roots + Fixed-Point Purge + WAL Verify
    SPEECH_STOP --> IDLE : Playback Stopped (Goals & Due Reminders Preserved)

    STREAM_OUT --> IDLE : Output Acked (or Private DM Nudge) + Labelled Efference Copy
```

---

## 9. Executive, Scoped MCP Layer, Workers & Receipt-Grounded Output

- **Fixed Executive Prefix (`id_slot=1`):** Static persona + fixed canonical definitions of `home` and `personal` MCPs never reorder or toggle between turns. `ExecuteToolsOutput.direct_tool_calls` is capped at `max_length=8`.
- **Receipt-Grounded Output & `OutcomeUnknown` Reconciliation:**
  - `ExecutiveLLMOutput` validator forbids `streamable_reply` when `stance == "execute_tools"`.
  - Both tool-free and tool-using turns pass receipt-grounded validation catching active, passive, and sentence-start ungrounded action claims (e.g., *"The front door is now unlocked."*, *"Unlocked the front door!"*), buffering/replacing unverified claims with deterministic receipt-grounded responses.
  - When a claimed `ActionRecord` hits a timeout (`OUTCOME_UNKNOWN`), the runtime executes its `reconciliation_hint` (when permitted by current policy/retention) before reporting back; non-reconcilable timeouts are reported truthfully as uncertain without blind retries.
  - Abort and purge-fence checks run again after the receipt trace is recorded and before the receipt reply. The goal's outcome transition is a compare-and-set from an active status, so a cancel or purge in that window is never undone.
- **Isolated Async Workers (`id_slot=2` via `InferenceQueue`):**
  - `research`: Readability-stripped fetch (`<=2k` tokens/page, `<=12k` token **ingestion budget** trimmed to the active profile's admitted slot budget, e.g., `<=10k` prompt tokens in Profile A), output forced to `provenance = "external_untrusted"` and `context_tainted = True`.
  - `coding`: Isolated `dev_tools` MCPs, returns `verbatim_block` preserved untouched. Non-literal code search runs on a linear-time regex engine (RE2, decision D-E). Constructs it cannot run are rejected, with no fallback to a backtracking engine.
  - **Dropped worker jobs (decision D-I):** when a job is dropped after hand-off without the goal being cancelled (an audience change, a re-entry abort, or a restart), its `awaiting_worker` goal returns to `active` with a version bump. A late completion therefore cannot match, and grants bound to the old version are unusable. A cancelled or purged goal stays terminal. No notification is sent in Phase 2.
  - `InternalEvent(cause="worker_completed", goal_id, goal_version)` payload carries `job_id`, `worker`, `status`, `provenance`, `context_tainted`, `summary`, `structured_data`, `verbatim_block`, `latency_ms`, `error`, serialized `InformationLabel` (`label`), `audience_revision`, `owner_person_id`, and `trace_id`.
- **Deterministic `OutputCoordinator` & Reminder Delivery Lifecycle (Zero LLM Calls):**
  - Binds active streams to `ContextBundle.audience_revision` and rechecks audience/policy/fences at output admission and chunk boundaries; aborts immediately on invalidation.
  - Separates playback state (`SpeechStop`) from reminder commitment/delivery state (`pending -> due -> delivered | failed | outcome_unknown`, `delivery_id`): `SpeechStop` defers stopped playback or routes to an eligible authorized text/private channel, marking `delivered` only after adapter acknowledgement, and recovers `due` reminders across restarts with full fence & visibility revalidation.
  - Writes labelled Efference Copies (`content_expires_at = min(E(x))`) with `DERIVATION_EDGES` only when `InformationLabel.capture_policy` permits persistence.

---

## 10. Multi-Modal Extensibility (Text-First → Audio & Vision Later)

- **v1 Text:** Multi-speaker CLI room simulator (`alice: ...`, `bob -> cat: ...`, `/dm alice: ...`, `/time +20m`, `/sleep`, `/forget ...`, `/quiet`, `/cancel`, `/trace`) + future Matrix/Discord/local web bridges (populating `audience_mode = "complete_member_list"` from channel rosters).
- **v2 Passive Audio (Profile B GPU 1):** Silero VAD → `faster-whisper` + speaker embeddings → `Percept(modality=AUDIO, audience_mode="partial_unknown")` + Kokoro/Piper TTS with immediate `SpeechStop` on VAD barge-in. `HIGH_RISK_WRITE` requires strong out-of-band auth, never voiceprint confidence alone.
- **v3 Passive Vision:** CPU frame-diff/CLIP filter → local VLM scene captions updating `OBSERVED_ENTITIES` + emitting `Percept(modality=VISION)`. Raw frames stay ephemeral in RAM.

---

## 11. Failure Modes & Resilience Matrix

| Failure Mode | Risk | Concrete Mitigation in `cat-ai` v2.3 |
| :--- | :--- | :--- |
| **Ambient shortcut misfire or remote non-member stop** | *"Yeah, go ahead"* to Bob approves a home action, or outsider stops Alice's closed stream | Verified stream admission runs before Stage 0; shortcuts require verified admission + addressed-to-AI + matching active stream target + unique confirmation target. |
| **Silent bystander or RAM window privacy leak** | Private DM secret or `PRIVATE_ONLY` turn leaks to another speaker via RAM or closed-channel outsider | Every RAM `WindowTurn` carries `InformationLabel`; `ContextAssembler` filters by audience; private `WatchItem`s use an isolated matching lane; `audience_revision` invalidates in-flight streams at chunk boundaries. |
| **Cross-percept `NO_STORE` promotion / retention laundering** | Ephemeral bystander turn or guest efference persists permanently under a later owner turn | `InformationLabel` enforces `NO_STORE` dominance and `min(E(x))` deadlines on derived outputs; `CapturePolicy` switches evict incompatible RAM turns; durable side-effect gate declines unaccounted `NO_STORE` writes. |
| **Mixed-speaker transitive over-deletion** | Guest forgetting an old greeting wipes owner's unrelated reminder via 8-turn window overlap | Split prompt exposure (`TRACE_CONTEXT_EVENTS`) from content dependency (`DERIVATION_EDGES`) and control ownership; isolate durable commitments in a restricted context; authenticate forget roots strictly by ownership. |
| **Duplicate grant replay or cancel/dispatch race** | Single pre-approval replayed 5× on tainted turn, or stale cancelled goal runs a virtual write | Atomic `BEGIN IMMEDIATE` dispatch claim (`claim_action_for_execution`) verifies current policy/version/fence, consumes bounded `remaining_uses` (default `1`), commits `EXECUTING` before MCP call, and serializes with CAS cancellation (`M5`). |
| **Premature or passive/sentence-start false action claims** | Claims *"The front door is now unlocked"* without receipts | Discriminated-union GBNF blocks `streamable_reply` on `execute_tools`; receipt-grounded validator catches active, passive, and sentence-start unverified claims across all turns. |
| **Action timeout ambiguity & post-deletion receipts** | Device applied change before timeout, or late receipt resurrects erased secret | Write-ahead `ActionRecord` (`OUTCOME_UNKNOWN`) + read-back reconciliation; post-deletion safety stubs (non-`NO_STORE` executed actions only) keep zero secrets and block content reinsertion from late receipts. |
| **Queued reminder delivery loss on `SpeechStop` or restart** | Transient `SpeechStop` marks due reminder fired with zero delivery, or fenced reminder fires | Separate playback (`SpeechStop`) from delivery state (`pending -> due -> delivered` + `delivery_id`); conditional SQLite claim + fence check before publish; defer playback or deliver via eligible private/text route; recover `due` items on restart. |
| **Slot overlap or KV overflow on abort/saturation** | Cancelled SSE still runs on `llama-server` or concurrent slots exceed `24,576` unified KV | `InferenceQueue` tracks total effective endpoint KV reservations, enforces pre-header/midstream/inter-pass abort, and holds slot reservations until server-confirmed slot release. |
| **Crash loses confirmations, goals, or watch items** | Restart orphans open tasks | `GOALS`, `PREAPPROVED_GRANTS`, `ACTION_RECORDS`, `PENDING_CONFIRMATIONS`, `WATCH_ITEMS`, `REMINDERS`, `OBSERVED_ENTITIES`, `SOURCE_ANCHORS`, and `COGNITIVE_TRACES` persist in one SQLite DB. |
| **Deletion leaks via traces / WAL / efference / edges** | Forgotten secret survives in traces, cancel efference, or SQLite WAL | Fixed-point closure + edge cleanup + chunked SQL (`<= 500`) + purge fence + `secure_delete=ON` + FTS5 `secure-delete` + verified `wal_checkpoint(TRUNCATE)`. |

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
│   └── ARCHITECTURE.md           # This specification (v2.3 — Phase 1 Close-Out Normative Spec)
├── src/cat_ai/
│   ├── main.py                   # Async runtime bootstrap, SQLite recovery & graceful shutdown
│   ├── bus/
│   │   ├── event_bus.py          # Typed asyncio pub/sub bus (Percepts + InternalEvents + Controls)
│   │   └── events.py             # InternalEvent & control signal definitions
│   ├── schemas/                  # Frozen Pydantic v2 contracts (InformationLabel, ContextBundle, bounded grants)
│   ├── state/
│   │   ├── world_state.py        # Labelled WorldState + audience_revision + RAM WindowTurns
│   │   └── attention_agenda.py   # Priority-preserving persisted WATCH_ITEMS manager (<=12 active)
│   ├── runtime/
│   │   ├── llama_client.py       # llama-server client (id_slot, SSE, raw logprobs, pre-header/inter-pass abort)
│   │   ├── inference_queue.py    # Slot-pinned admission scheduler (0/1/2), endpoint KV budget & server-confirmed release
│   │   ├── json_streamer.py      # Incremental SSE extractor for tool-free streamable_reply
│   │   ├── engine.py             # CognitiveEngine facade: composition, start/stop, event routing, RAM eviction
│   │   ├── wiring.py             # EngineComponents: every service constructed once
│   │   ├── turn_control.py       # Stream/arbiter locks, turn & goal abort registries, task tracking, shutdown
│   │   ├── turn_types.py         # Frozen turn context & phase results, slotted TurnState
│   │   ├── control_lane.py       # Non-blocking Stage 0 control lane (stop, cancel, confirmation replies)
│   │   ├── perception_turn.py    # Admission, capture & perception phase
│   │   ├── private_watch_lane.py # Isolated owner-authorized private watch lane & DM nudges
│   │   ├── executive_turn.py     # First pass, restricted commitment path, bounded second pass
│   │   ├── stance_handlers.py    # Stance dispatch: tool batch + receipt, worker hand-off, tool-free reply
│   │   ├── deliberation.py       # The one Slot 1 Executive call (reservation, checks, streaming, abort)
│   │   ├── goal_context.py       # Labelled goal & confirmation blocks from admitted fragments
│   │   ├── goal_ops.py           # Goal-operation bridge over GoalManager CAS
│   │   ├── worker_reentry.py     # Authoritative worker re-entry & stranded-goal release
│   │   ├── forget_flow.py        # Ephemeral forget-command orchestration
│   │   └── embeddings.py         # CPU ONNX / FastEmbed wrapper (Phase 2)
│   ├── sensory/
│   │   ├── base.py               # SensoryAdapter protocol
│   │   ├── aggregator.py         # Burst debouncing & turn framing
│   │   └── text_sim.py           # Concurrent multi-speaker + DM ambient CLI simulator (v1)
│   ├── perception/
│   │   ├── pre_gate.py           # Stage 0: <1ms verified addressed-to-AI shortcuts + monotonic/skew latch
│   │   ├── micro_gate.py         # Stage 1: Slot 0 1-token logprob gate + isolated private WatchItem lane
│   │   ├── full_parser.py        # Stage 2: Slot 0 suffix-extended parse + pre-gen thinking budget
│   │   └── identity.py           # Person_lookup, static RBAC & identity_confidence computation
│   ├── security/
│   │   ├── policy.py             # Verified stream admission, 3-question policy, taint & canonical resources
│   │   ├── context_assembler.py  # InformationLabel algebra, ContextBundle assembly & sink/output guards
│   │   ├── commitment_labels.py  # Restricted-commitment provenance & argument grounding
│   │   └── efference_labels.py   # Reply labels & bounded efference inheritance (D-G)
│   ├── memory/
│   │   ├── repositories.py       # Storage protocols (SQLite now, Postgres-ready)
│   │   ├── sqlite_store.py       # Single SQLite WAL (CAS goals, atomic action/grant claim, anchors, delivery state)
│   │   ├── privacy.py            # Ephemeral forget, fixed-point purge, purge fence, safety stubs, sweep entry
│   │   ├── retention_sweep.py    # Transaction-bound retention sweep planning & application, anchors
│   │   ├── merger.py             # AudienceMode-filtered adaptive recall + bounded 1-step escalation (Phase 2)
│   │   └── consolidator.py       # Slot 2 small-batch (5-10 events) SSE-abortable sleep daemon (Phase 2)
│   ├── executive/
│   │   ├── goals.py              # Versioned CAS GoalManager + bounded PreApprovedAction grants + handle mapping
│   │   ├── actions.py            # Write-ahead ActionLedger + atomic claim & OutcomeUnknown reconciliation
│   │   ├── tool_outcomes.py      # Pure tool-batch outcome classification
│   │   └── planner.py            # ExecutiveFunction (Slot 1, fixed prefix, passive/sentence-start receipt guard)
│   ├── mcp/
│   │   ├── registry.py           # MCP client manager wired through policy.py, durable gate & atomic claim
│   │   └── builtin_servers/      # Built-in v1 MCPs (linear-time personal scheduler + delivery lifecycle, virtual home)
│   ├── workers/
│   │   ├── base.py               # Isolated async worker runner (Slot 2) + SSE abort support (Phase 2)
│   │   ├── research.py           # <=12k ingestion / Profile-A admitted worker (external_untrusted, Phase 2)
│   │   └── coding.py             # Technical/coding worker (verbatim_block + future LoRA, Phase 2)
│   ├── output/
│   │   ├── coordinator.py        # Chunk-checked stream coordinator, delivery ack, DM nudge & labelled efference
│   │   └── adapters.py           # CLI / Chat output (future TTS)
│   ├── eval/
│   │   ├── harness.py            # Full-conversation replay, FP/hr w/ 95% CIs, Cohen's kappa, adversarial suite
│   │   └── single_moe_baseline.py# Prefix-cached single-MoE SILENT baseline for A/B comparison
│   └── observability/
│       └── trace_store.py        # SQLite COGNITIVE_TRACES writer + opt-in non-tombstoned JSONL export
└── tests/
    ├── probes/                   # Phase 0/1 llama-server contention, --kv-unified, abort-to-release & logprob probes
    └── eval_conversations/       # 8-12 complete multi-party conversations (~300 turns, split cal/test)
```

---

## 13. Evaluation-First Phased Build Roadmap

### Phase 0 — `llama-server` Probes, Eval Harness & Prefix-Cached MoE Baseline *(Measure First!)*
- **Build:**
  1. `pyproject.toml`, frozen Pydantic v2 contracts (including discriminated-union `ExecutiveLLMOutput`), `llama_client.py` (explicit `id_slot`, SSE streaming with `aclosing`, pre-sampling `logprobs` + `candidate_mass`, stream-abort, unified `/apply-template` + `/completion` thinking-cap path), and SQLite `COGNITIVE_TRACES` + `TRACE_CONTEXT_EVENTS`.
  2. **6 `llama-server` Hardware Probes (`src/cat_ai/probes/runner.py`):** Measure actual RTX 4090 `nvidia-smi` peak GiB (<23.0 GiB target), `--kv-unified --kv-unified-per-slot`, Slot 0 Stage 1 → Stage 2 prefix hit rate, 50-sample contention latency breakdown using real `build_stage1_messages()`, unified capped + uncapped thinking-cap schema enforcement, concurrent KV pool saturation (`kv_pool`), and pre-sampling `S/N/E` BPE logprobs + mass.
  3. **Multi-Party Conversation Benchmark (`tests/eval_conversations/`):** 10 complete conversations (~330+ turns, split by conversation into calibration vs. held-out test) with explicit `ai_reply` lines, bare latched confirmations, and pet/ambient Stage 0 traps. Default replay runs **closed-loop** (predicted `E` drives latch and appends `cat-ai: <reply>` to history so cascading false-interrupt loops are exposed), leads with **false interruptions per 100 ambient turns (95% Wilson CI)** ahead of scripted-duration FP/hr, and reports annotator provenance honestly (`synthetic_seed_labels` until independent dual-human labeling is collected). Thresholds produced in Phase 0 are explicitly treated as **provisional** until expanded in Phases 1–2.
  4. **Fair Prefix-Cached Single-MoE `SILENT` Baseline** sharing the exact same Stage 0 pre-gate as the Micro-Gate so A/B comparison measures ambient LLM behavior apples-to-apples.
- **Exit Gate:** Verified peak GiB, measured 50-sample contention latency, working unified thinking-cap + discriminated-union schema path, KV pool saturation profile, and provisional closed-loop Stage 1 thresholds on held-out conversations.

### Phase 1 — Core Stateful Loop, Information Flow, Atomic Dispatch & Slot Admission *(v2.3 Close-Out)*
- **Build:** `EventBus` (external + `InternalEvent`s + non-blocking control lane), SQLite-checkpointed labelled `WorldState` (`audience_revision` + labelled `WindowTurn`s) & priority-preserving `AttentionAgenda`, Stage 0–2 Perception with isolated private `WatchItem` lane, `PersonEntityStore` (static RBAC), `security/context_assembler.py` (`InformationLabel`/`ContextBundle`), `Raw STM` + separated `DERIVATION_EDGES`/`TRACE_CONTEXT_EVENTS` + `SOURCE_ANCHORS` + `PrivacyManager` (ephemeral forget, fixed-point purge, safety stubs, retention fixtures, `secure_delete=ON`, verified `wal_checkpoint(TRUNCATE)`), `ExecutiveFunction` (Slot 1, fixed prefix, restricted commitment context, passive/sentence-start receipt guard), CAS `GoalManager` + bounded `PreApprovedAction` grants, atomic-claim `ActionLedger` + durable side-effect gate + read-back reconciliation, `MCPRegistry` + `policy.py`, built-in `personal` (linear-time parser + `pending->due->delivered` lifecycle) + `home` MCPs, `runtime/inference_queue.py` (endpoint KV admission + server-confirmed slot release), chunk-checked `OutputCoordinator`, and concurrent `TextSimAdapter`.
- **Exit Gate:**
  - Matches or beats Phase 0 baseline on held-out conversations (recording any restricted-context isolation overhead; private watch nudges verified intact).
  - **Acceptance Suite `P1–P12`** (synthetic canaries, canary-echoing mock inference, deterministic `asyncio` barriers, old-schema migration tests):
    - **P1 (Admission & scope):** closed-channel non-members/unverified senders blocked from content, goals, watches, confirmations, and Stage 0 control; membership changes revoke access; legitimate verified guest works.
    - **P2 (Transitive visibility & capture):** labels survive RAM, serialization, restart, recall escalation, and handoffs; `PRIVATE_ONLY` and `NO_STORE` (including unknown bystander -> normal owner & policy switches) never enter prohibited sinks or trigger unaccounted durable writes; mid-stream roster/policy change halts further chunks.
    - **P3 (Unrelated commitment survival):** guest forgetting old turn never wipes owner's independently formed reminder/watch; rewrapping a broad-context proposal does not forge independence.
    - **P4 (Genuine transitive erasure):** mixed-speaker quotes, AI efference, cancel acknowledgements, failed/denied forget commands, >500-ID closures, edge cleanup, WAL verify, and `EXECUTING`-purge + late-receipt safety-stub lifecycle (`NO_STORE` leaves zero stub).
    - **P5 (Expiry vs. explicit forgetting):** source-time retention clocks (unreset by recall/consolidation), earliest mixed-source bound, bounded `365d` household LTM fixture survival + explicit forget cascade + orphan anchor GC, guest/untrusted efference expiry under later owner turns.
    - **P6 (Cancel/dispatch race):** pre-claim cancel/revocation/policy-change/CAS failure => 0 invocations; post-claim cancel stops later batch calls & preserves `OUTCOME_UNKNOWN`.
    - **P7 (Grant & approval replay):** one-shot bounded grant consumption across batch/concurrency/restart; `HIGH_RISK_WRITE` always confirms; untainted direct writes work without grants; ambiguous simultaneous confirmations require disambiguation.
    - **P8 (Interrupt & reminder lifecycle):** `SpeechStop` halts playback without marking due reminders delivered; restart recovery, deduplication/missing-ack uncertainty, fence & visibility revalidation.
    - **P9 (Bounded parsing):** linear-time rejection of 22+ repeated-token adversarial durations and oversized inputs within strict time budget without blocking event loop.
    - **P10 (Scheduler, interrupt & slot safety):** non-blocking stop/cancel during slow decode; pre-header/midstream/inter-pass abort; **server-confirmed slot release** independent of client close; Stage 1→2 prefix reuse; Profile A KV admission/saturation + **live RTX 4090 single-model smoke test** (`<23 GiB` VRAM, measured results).
    - **P11 (Receipt-grounded output):** passive & sentence-start ungrounded action claims suppressed/replaced on tool-free & tool-using turns.
    - **P12 (Agenda & time):** priority-preserving locked eviction, monotonic live latch + bounded replay skew, silent room + private DM nudge intact.
  - Zero unresolved Critical/High findings in final independent fresh-eyes audit.

### Phase 2 — 3-Time Bi-Temporal Beliefs, Preemptible Sleep & Async Workers
- **Build:** `LongTermStore` (3-time UTC ISO-8601 `BELIEF_ASSERTIONS` + `contested` status + `LTM_EPISODES` FTS5 + `sqlite-vec` + CPU embeddings), audience-filtered adaptive `MemoryMerger` (+ 1-step bounded recall escalation), Slot 2 small-batch SSE-abortable `ConsolidationDaemon` (authorized STM→LTM retention transitions), plus async `research` (`<=12k` ingestion / Profile-A admitted, `external_untrusted`) and `coding` workers with `InternalEvent(WorkerCompleted)` re-entry.
- **Exit Gate:**
  - Concurrent `goal_14` (async research with bounded untainted `PreApprovedAction`s) + interleaved `goal_15` both succeed; pre-approved exact actions execute cleanly (once) while injected out-of-grant actions are blocked behind named-approver `PendingConfirmation`.
  - Taint propagation and `InformationLabel` invariants verified across all four taint sources, real worker results, and real consolidation (including explicit forgetting & retention sweeps across LTM, FTS5, `sqlite-vec`, and `SOURCE_ANCHORS`).
  - Contention & KV admission probes rerun with Slot 2 active under real concurrent workload.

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
| **9. Semantic LLM Attribution, Effect Reversal & Exactly-Once Uncooperative Delivery** | LLMs cannot prove token-level independence (we use restricted commitment contexts + conservative dependencies instead); erasure cannot reverse already-executed device effects or recall already-delivered human messages (we preserve minimal privacy-checked stubs / truthful uncertainty). | Never claimed as absolute; physical/adapter-side deduplication improves in Phase 3 bridges. |

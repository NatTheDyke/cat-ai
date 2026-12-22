# `cat-ai` — Remaining Work & Phase Advancement Tracker

> **Last Updated:** December 22, 2026  
> **Current Position:** **Phase 2 + Phase 2.5 Signed Off (`EXIT RECOMMENDED`) and Phase 3.3 Local Audio Pipeline Milestones `A0`–`A3` Complete (`e21535a`..`217560b`, `1,092` tests green under `pytest -W error`, `ruff` clean, local Glimmer pre-commit reviewed).** All CPU/mock audio security, real-time SPSC seam, end-to-end finalized TTS loop, and `PriorityResourceAllocator` audio pool milestones are done; live hardware / RTX 5070 bring-up (`A4`–`A5`), native Glimmer `mmproj` vision (`A6`), trace inspector (`3.1`), and chat bridges (`3.2`) remain.
> **Related Docs:** [ARCHITECTURE.md](ARCHITECTURE.md) · [API.md](API.md) · [OUTSTANDING_ISSUES.md](OUTSTANDING_ISSUES.md) · [POSTMORTEM_ALLOCATOR_AUDIT_LOOP.md](POSTMORTEM_ALLOCATOR_AUDIT_LOOP.md)

---

## 1. Project Milestone Scorecard

| Phase | Milestone Scope | Status | Test / Audit / Hardware Evidence |
| :--- | :--- | :---: | :--- |
| **Phase 0** | `llama-server` physics probes (`vram`, `logprobs`, `prefix`, `thinking`, `contention`, `kv_pool`), 10-conv closed-loop eval harness, prefix-cached single-MoE `SILENT` baseline | **COMPLETE** (`263e47c`) | `Qwen3-30B-A3B-Q4_K_M` verified `< 23.0 GiB` on RTX 4090; provisional closed-loop Stage 1 thresholds calibrated (`2.80`–`3.50` FP/100). |
| **Phase 1** | Core stateful cognitive loop, v2.3 `InformationLabel` runtime flow, separated lineage, atomic `BEGIN IMMEDIATE` dispatch & 1-shot grants, `InferenceQueue` + `/slots` release, `P1`–`P12` suite | **COMPLETE** (`7ec294b`) | `215/215` tests green; Pass 6 independent sign-off (`0C · 0H · 0M`); live RTX 4090 `P10` smoke verified (`21.13 GiB` peak, `55.4 ms` server-confirmed release). |
| **Phase 2** | 3-time bi-temporal LTM (`FTS5` + `sqlite-vec` + CPU ONNX `bge-small-en-v1.5`), adaptive RRF `MemoryMerger` + 1-step escalation, Slot 2 `ConsolidationDaemon`, isolated `ResearchWorker` & `CodingWorker` + sandboxed tools, `P2-1`–`P2-10` | **COMPLETE** (`9536277` on `main`) | Pass 4 re-run 9 `EXIT RECOMMENDED` (`0C · 0H · 0M · 1L`, `P4J-1` fixed); live RTX 4090 `P2-10` gate passed (`21.29 GiB` peak on Qwen3). |
| **Phase 2.5 (Scheduler & Glimmer)** | Domain-agnostic `PriorityResourceAllocator`, dynamic pooled unified-KV `InferenceQueue`, strict live `/apply-template` + `/tokenize` admission, `Muse-Glimmer-1.5-30B` + `DFlash-2` default profile (`profile_a_4090_glimmer`), Phase 2 housekeeping & `virtual_home` toggle | **COMPLETE & SIGNED OFF** (Re-Audit 15 `EXIT RECOMMENDED`) | `1058/1058` tests green (`-W error`), `ruff` clean; Re-Audit 15 `0C · 0H · 0M · 1L` (`0` anomalies across `3,550+` oracle/stress trials); live RTX 4090 probes (`20.26 GiB` peak, `131,072` unified KV, `0/143` blind FP). |
| **Phase 3.3 Audio (`A0`–`A3`)** | Four-plane local audio pipeline on CPU/mocks: security/audience/delivery contracts (`A0`, `SCHEMA_VERSION = 8`), real-time SPSC rings + VAD + verified-AEC / half-duplex seam (`A1`), end-to-end `AudioRoomAdapter` + finalized-only `AudioOutputSink` + `VoiceTemplateStore` / `cat-ai-voice-enroll` (`A2`), and `PriorityResourceAllocator` audio pool adapter with bounded native executors (`A3`) | **COMPLETE** (`217560b`) | `1,092/1,092` tests green (`-W error`), `ruff` clean, zero `asyncio.Queue` in `src/cat_ai/audio/`, zero edits to `PriorityResourceAllocator` core; every milestone passed 2-pass local Glimmer pre-commit review (`READY TO COMMIT`). |
| **Phase 3 (Remaining)** | Live audio hardware/PipeWire/AEC & RTX 5070 isolated STT bring-up (`A4`), dual-GPU single-variable tuning & `RoomQuietHint` elastic budgets (`A5`), native Glimmer `mmproj` vision (`A6`), live trace inspector UI & opt-in LoRA audit (`3.1`), Matrix/Discord/WebSocket bridges (`3.2`), *(Home Assistant MCP `3.4` parked until HA server/devices are configured)* | **IN PROGRESS** | `A0`–`A3` complete; awaiting live audio stack probe (`A4`) and RTX 5070 hardware arrival (`A4`–`A6`). |

---

## 2. Work Remaining to Close Phase 2 & Advance to Phase 3

```mermaid
flowchart LR
    S1["1. Fix H1-P3 (High)<br/>Untrusted Goal Sweep &<br/>Restart Taint Rehydration"] --> S4
    S2["2. Fix M1-P3 (Medium)<br/>Linear-Time RE2 (or AST Cap)<br/>in dev_readonly.py"] --> S4
    S3["3. Fix L1-P3 (Low)<br/>Post-Trace turn_abort Check<br/>in engine.py"] --> S4
    S4["4. Regression Gate<br/>pytest -W error (857 green)<br/>+ ruff check clean<br/>+ C13 architect diff sign-off"] --> S5
    S5["5. Idle-GPU P2-10 Refresh (L2-P3)<br/>cat-ai-probes vram slot2_contention<br/>(when desktop VRAM < 3 GiB)"] --> S6
    S6["6. Pass 4 Fresh-Eyes Sign-Off<br/>Verdict: EXIT RECOMMENDED<br/>(0 Critical / 0 High / 0 Inv. Medium)"] --> S7
    S7["7. Commit & Push Phase 2<br/>Unlock Phase 3"]
```

### Ordered Phase 2 Close-Out Checklist

Steps 1–3 were carried out by the Phase 2 runtime refactor ([phase2_runtime_refactor_plan.md](phase2_runtime_refactor_plan.md)), which also fixed the further defects it reproduced (`R-ISO1`, `R-IF1`, `R-IF2`, `R-OUT1`, `R-WK1`, `R-RCP1`, `R-FN1`, `R-PC1`). The original step text is kept below as the acceptance record.

- [x] **Step 1 — Resolve `H1-P3` (`High`): Untrusted `goals.summary` Retention & Post-Restart Taint Integrity**  
  *(Full root cause in [OUTSTANDING_ISSUES.md §2.1](OUTSTANDING_ISSUES.md#21-high-h1-p3--untrusted-goalssummary-survival-permanent-source_anchors--post-restart-taint-laundering))*
  - **Target files:** `src/cat_ai/runtime/engine.py`, `src/cat_ai/memory/privacy.py`, `src/cat_ai/executive/goals.py` (+ `tests/test_phase2_ltm_store.py`, `tests/test_phase2_acceptance.py`)
  - **Required changes:**
    1. In `engine.py` (`_apply_goal_ops`), set `owner_person_id = ident.person_id if ident.identity_confidence >= 0.80 else None` so unverified `< 0.80` speakers never claim protected `OWNER`/`HOUSEHOLD` goal exemption.
    2. In `privacy.py` (`sweep_expired_retention`), evaluate `untrusted_cand_goals = set(untrusted_desc.get("goal", set()))`: wipe & tombstone untrusted-derived goals that hold no clean executed commitments (preventing indefinite `source_anchors`), or redact `goals.summary = ''` and sever expired untrusted parent edges when clean confirmed commitments exist.
    3. In `goals.py` (`load_from_store`), rehydrate conservative taint/expiry on reloaded active goals (and cancel orphaned `awaiting_confirmation` goals whose `pending_confirmations` were swept) so restarting the process never injects untrusted goal text into a clean `context_tainted = False` prompt.
  - **Done:** C2 `75fda30`, C3 `d3847be` / `0d24f17`, follow-up `f8e23d1` (schema v5). Evidence: `test_h1_p3_*`, `tests/test_c3_untrusted_goal_retention.py`, `tests/test_c3_goal_label_persistence.py`, `tests/test_c3_untrusted_commitment_retention.py`.
  - **Acceptance proof:** All 4 Pass 3 reproduction cases (`D1`–`D4`) leave `0` leaked canary bytes in `.db`/`.db-wal`/`.db-shm`, `0` orphan `source_anchors`, and `0` post-restart untainted prompt injections, while Alice's clean `OWNER` goals with `ResearchWorker` pre-approved grants remain 100% intact.

- [x] **Step 2 — Resolve `M1-P3` (`Medium`, Invariant-Touching): Eliminate Fixed-Repeat ReDoS in `DevReadonlyToolset.search_code`**  
  *(Full root cause & options in [OUTSTANDING_ISSUES.md §2.2](OUTSTANDING_ISSUES.md#22-medium--invariant-touching-m1-p3--multi-atom-fixed-repeat-redos-bypass-in-devreadonlytoolsetsearch_code))*
  - **Done:** Option A (decision D-E), C4 `dec5d0e`. Evidence: `test_m1_p3_*`, `tests/test_c4_regex_search_bounds.py`.
  - **Decision check:** Choose **Option A (Recommended)** — add `google-re2` (`google_re2-1.1.20261208`, verified zero-sub-dependency `cp314` Linux wheel) for guaranteed $O(n)$ linear-time regex search in `dev_readonly.py` — **or Option B** (zero-dependency tightening of `_validate_safe_regex_ast`: total fixed-repeat cap `<= 32`, multi-atom fixed-repeat cap `<= 8`, fixed-repeat `trailing` overlap check, `_MAX_LOOP_CHOICE_PRODUCT <= 4`).
  - **Target files:** `src/cat_ai/mcp/builtin_servers/dev_readonly.py` (+ `pyproject.toml` if Option A, `tests/test_phase2_worker_tools.py`, `tests/test_phase2_acceptance.py`)
  - **Acceptance proof:** All 6 Pass 3 fixed-repeat patterns (`a+(?:aa){256}$`, `a+(?:aa){512}a?a?a?a?$`, `\w+?(?:\w\w){32}{4}$`, etc.) complete or reject in `< 50 ms` on a 4096-byte adversarial line while standard code-search patterns (`def\s+[a-z_]+\(`, `class\s+\w+`, `TODO|FIXME`) match cleanly.

- [x] **Step 3 — Resolve `L1-P3` (`Low`): Post-Trace `turn_abort` Re-Check on Main-Turn Receipt Reply**
  - **Done:** C1 `f7e561e`. Evidence: `test_l1_p3_*`, `test_c1_roster_change_during_receipt_trace_*`.
  - **Target files:** `src/cat_ai/runtime/engine.py` (`line ~3238`), `tests/test_phase2_acceptance.py`
  - **Required change:** Re-check `turn_abort.is_set()` and `privacy.any_parent_fenced(...)` immediately after `record_trace(stage="executive_receipt_reply")` and before `self.output.emit(...)`.

- [x] **Step 4 — Automated Regression & Lint Gate**
  - Run `.venv/bin/pytest -W error -q` -> **100% pass, 0 warnings**. *Current: `857 passed`.*
  - Run `.venv/bin/ruff check src tests tools` -> **`All checks passed!`**. *Current: clean.*
  - Architect diff sign-off (`0` spec drift, `0` §14 scope creep). *Done: C13 (`3268eb1`).*

- [x] **Step 5 — Refresh Live RTX 4090 `P2-10` Probe Artifact (`L2-P3`, Idle GPU Only)**
  - **Done (C14):** At `3268eb1` (clean tree), December 19, 2026, `tools/live_gate.sh`, llama-server build 12977, `Qwen3-30B-A3B-Q4_K_M`, Profile A launch (`--ctx-size 24576 --parallel 3 --kv-unified --kv-unified-per-slot 16384`, flash-attn, q8_0 KV): peak `21.29 GiB` (probe; independent 1 Hz sampler `21,828 MiB`), `12,787` concurrent prompt tokens inside `24,576`, server-confirmed Slot 2 preemption `13.26 ms`, Slot 0 p50/p95 `36.20 / 38.13 ms`; `passes_23_gib_gate`, `concurrent_slots_ok`, `preemption_server_confirmed` and `passes_500ms_p95_gate` all true. Desktop VRAM `2,385 MiB` before, `2,384 MiB` after teardown, no `llama-server` left. Raw JSON and logs: `data/phase2_c14_live_gate/` (gitignored).
  - **Precondition:** `nvidia-smi` shows desktop GPU usage `< 3,000 MiB` (`> 21,000 MiB` free) and zero running `llama-server` processes.
  - **Action:** Launch `llama-server` under a `trap` teardown harness, run `.venv/bin/cat-ai-probes --probe vram slot2_contention`, confirm `passes_23_gib_gate == true`, `concurrent_slots_ok == true`, `preemption_server_confirmed == true`, `passes_500ms_p95_gate == true`, and verify post-teardown VRAM returns to desktop baseline.

- [x] **Step 6 — Pass 4 Fresh-Eyes Independent Sign-Off Audit**
  - **First run (December 19, 2026): `HOLD`** ([OUTSTANDING_ISSUES.md §7](OUTSTANDING_ISSUES.md#7-pass-4-fresh-eyes-read-only--december-19-2026)). All four findings are fixed: `P4-1` (High), `P4-2` (invariant-touching Medium), `P4-3` and `P4-4` (Low).
  - **Re-run (December 20, 2026): `HOLD`** ([OUTSTANDING_ISSUES.md §7.1](OUTSTANDING_ISSUES.md#71-pass-4-re-run--december-20-2026)). One High, `P4B-1`, is fixed with schema v7 (`7eb5c30`).
  - **Re-run 2 (December 20, 2026): `HOLD`** ([OUTSTANDING_ISSUES.md §7.2](OUTSTANDING_ISSUES.md#72-pass-4-re-run-2--december-20-2026)). `P4C-1` (High) and `P4C-2` (invariant-touching Medium) are fixed (`97881e2`).
  - **Re-run 3 (December 20, 2026): `HOLD`** ([OUTSTANDING_ISSUES.md §7.3](OUTSTANDING_ISSUES.md#73-pass-4-re-run-3--december-20-2026)). One High, `P4D-1`, is fixed (`4ceae6d`).
  - **Label-class sweep (author, December 20, 2026)** ([OUTSTANDING_ISSUES.md §7.4](OUTSTANDING_ISSUES.md#74-label-class-sweep-author-before-the-next-re-run--december-20-2026)): four more sites fixed (`2121756`).
  - **Re-run 4 (December 20, 2026): `HOLD`** ([OUTSTANDING_ISSUES.md §7.5](OUTSTANDING_ISSUES.md#75-pass-4-re-run-4--december-20-2026)). `P4E-1` (High) and `P4E-2` (invariant-touching Medium) are fixed (`6503122`).
  - **Re-run 5 (December 20, 2026): `HOLD`** ([OUTSTANDING_ISSUES.md §7.6](OUTSTANDING_ISSUES.md#76-pass-4-re-run-5--december-20-2026)). `P4F-1` (High), `P4F-2` and `P4F-3` (invariant-touching Mediums) are fixed (`65a0737`).
  - **Re-run 6 (December 20, 2026): `HOLD`** ([OUTSTANDING_ISSUES.md §7.7](OUTSTANDING_ISSUES.md#77-pass-4-re-run-6--december-20-2026)). `P4G-2` (High) and `P4G-1` (invariant-touching Medium) are fixed (`5a69a31`); by architect decision, a watch from trusted content now outlives a trusted fact's own expiry, as a reminder does (`71f0817`).
  - **Re-run 7 (December 20, 2026): `HOLD`** ([OUTSTANDING_ISSUES.md §7.8](OUTSTANDING_ISSUES.md#78-pass-4-re-run-7--december-20-2026)). No Critical or High. One invariant-touching Medium, `P4H-1`, is fixed (`cb3e952`).
  - **Re-run 8 (December 20, 2026): `HOLD`** ([OUTSTANDING_ISSUES.md §7.9](OUTSTANDING_ISSUES.md#79-pass-4-re-run-8--december-20-2026)). No Critical or High. One invariant-touching Medium, `P4I-1`, is fixed (`a94b7c5`).
  - **Re-run 9 (December 20, 2026): `EXIT RECOMMENDED`** ([OUTSTANDING_ISSUES.md §7.10](OUTSTANDING_ISSUES.md#710-pass-4-re-run-9--december-20-2026)). `0 Critical · 0 High · 0 Medium · 1 Low`; the Low, `P4J-1` (a duplicate reminder delivery on resume), is since fixed (in-flight guard in `_fire_reminder`; `tests/test_p4j_1_resume_duplicate.py`, not yet re-audited).
  - Run a read-only fresh-eyes Auditor pass verifying `H1-P3`, `M1-P3`, `L1-P3`, `L2-P3`, the refactor-found fixes (`R-ISO1`, `R-IF1`, `R-IF2`, `R-OUT1`, `R-WK1`, `R-RCP1`, `R-FN1`, `R-PC1`), the open residuals (`R-EXC1`, `R-TOP1`), and full repository non-regression.
  - **Required verdict:** **`EXIT RECOMMENDED`** (`0 Critical · 0 High`, `0` invariant-touching `Medium`s).

- [x] **Step 7 — Commit & Push Phase 2 Milestone**
  - Merged to `main` and pushed to `origin/main` (through `07dda2b`, including `PriorityResourceAllocator`, dynamic context scheduling, and default `profile_a_4090_glimmer`).

---

## 3. What Comes Next: Phase 3 Sequenced Workstreams

**Phase 3** (`ARCHITECTURE.md` §11, §13) expands `cat-ai` from the deterministic local CLI sandbox into real-world integrations and multi-modal adapters—strictly one measured boundary at a time so core safety invariants (`InformationLabel`, atomic `BEGIN IMMEDIATE` claims, Decision 1/2 privacy, and dynamic pooled slot admission) never regress. *(Note: **Home Assistant MCP** is parked until the HA server and smart devices are configured; `virtual_home.py` is disabled in default runtime config and retained strictly for automated tests.)*

| Phase 3 Workstream | Status / Entry Precondition | Core Deliverables & Scope Guardrails |
| :--- | :--- | :--- |
| **3.3 Local Audio Pipeline (`A0`–`A3`: CPU/Mock Core)** | **COMPLETE** (`e21535a`, `c85dfec`, `7d83e0a`, `217560b`) | `A0` (`SCHEMA_VERSION = 8` `physical_audience_unverified`, `IdentityBasis` + `AudioIngressVerifier` + `0.85` voice cap, voice-only write/confirm/cancel denials, `PlaybackTicket`/`LocalPlaybackInterruptSignal`, spoken wake-phrase normalization), `A1` (SPSC capture/playback rings with zero `asyncio.Queue`, CPU VAD + two-stage barge-in, verified-AEC gate failing closed to half-duplex/PTT, 6 latency metrics), `A2` (`AudioRoomAdapter`, finalized-only `AudioOutputSink`, `VoiceTemplateStore` + `cat-ai-voice-enroll`, multi-signal silence filter), and `A3` (`AudioResourceManager` dedicated audio pool pairs on `PriorityResourceAllocator` with bounded `ThreadPoolExecutor(max_workers=1)` native-completion hooks, separate resident accounting, and explicit `CUDA_VISIBLE_DEVICES` mapping). |
| **3.3 Local Audio & Vision (`A4`–`A6`: Live Hardware & Dual-GPU RTX 5070)** | **NEXT** (`A4` host audio probe ready now; GPU offload awaits RTX 5070) | **Controlled single-variable bring-up:** `A4` adds live Linux audio-stack / PipeWire / `sounddevice` adapter & live AEC loopback probe and offloads **STT only** onto the RTX 5070 while keeping `profile_a_4090_glimmer` untouched on the 4090; `A5` independently benchmarks Kokoro CPU vs. GPU vs. Piper, DFlash `-devd CUDA1`, `Q6_K` layer split, and freshness-stamped `RoomQuietHint` elastic background budgets (`WORKER`/`CONSOLIDATION`); `A6` wires `Muse-Glimmer-1.5-30B`'s native `1.9B` ViT `mmproj` on GPU 1 with multimodal token counting, RAM-only labeled image attachments (zero SQLite/trace/WAL blob persistence), and a CPU frame-diff/motion gate. |
| **3.1 Live Trace Inspector & Error-Driven Specialization Audit** | Ready once multi-session live traces (`trainable = 1` opt-in) are collected | Read-only local trace inspector UI over `COGNITIVE_TRACES` / `BELIEF_ASSERTIONS` / `GOALS`; empirical error analysis on held-out + live conversations **before** deciding whether any Stage 1/2 or `coding` LoRA is warranted (§14 Item 6: zero premature fine-tuning). |
| **3.2 Chat Bridges (`Matrix` / `Discord` / Local WebSocket)** | Ready to schedule alongside or after `A4` | `SensoryAdapter` + output sink implementations populating `audience_mode = "complete_member_list"` and `known_audience_ids` dynamically from live room rosters, bumping `audience_revision` on join/leave events, capping bridge `identity_confidence` (`0.85` verified external ID vs. `< 0.40` unverified alias), supporting adapter-level `delivery_id` deduplication, and unblocking `R-WK1`/`D-I` private owner DM notices. |
| **3.4 Home Assistant MCP Integration *(Parked)*** | Local Home Assistant server + smart devices configured | Re-enable `home` toolset with scoped live HA MCP behind the `MCPRegistry` 3-question gate, Python-derived canonical `target_resource` ACLs, mandatory `HIGH_RISK_WRITE` owner confirmations, and `OUTCOME_UNKNOWN` read-back reconciliation. |

## 4. Deferred TODOs

- **Phase 2 housekeeping & Pass 4 backlog (mostly resolved):** `R-PC1` post-commit parity on `PrivacyManager.purge_events` and 13 Pass 4 non-blocking backlog items are now implemented and verified (see [OUTSTANDING_ISSUES.md §7.11](OUTSTANDING_ISSUES.md#711-phase-2-housekeeping--pass-4-backlog-cleanup)); two characterization-pinned items (`worker_reentry.py` `AskConfirmOutput` status and `PrivateWatchLane.handle_ambient` `Clarify`/`AskConfirm` active DM goal) and the architect-deferred 90-day household goal expiry remain intentionally unchanged.
- **TODO (post-Phase 2): private notice for released worker goals (R-WK1, decision D-I).** When C3 returns a stranded `awaiting_worker` goal to `active` after an audience change or a restart, the person who heard "On it." gets no follow-up. Add a private notice to the goal owner only (`dm:<owner>`, never the changed room), without the goal summary or worker output, saying the background task stopped and can be asked for again. It must pass the §5.3 delivery-authorization contract, respect NO_STORE and PRIVATE_ONLY capture, and be suppressed when the goal has meanwhile been cancelled, purged or superseded. Owner: Phase 3 (needs the chat-bridge DM routing from workstream 3.2).

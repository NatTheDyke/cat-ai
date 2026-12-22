# `cat-ai` Documentation Index

This directory maintains the active architecture specification, SDK/MCP/CLI reference, and historical Phase 1–2 audit and refactor records for `cat-ai`.

## Active Documentation

| Document | Purpose & Audience |
| :--- | :--- |
| **[../GEMINI.md](../GEMINI.md)** | **AI Agent Context:** High-density (`< 150` lines) codebase reference covering tech stack, exact verification/build/CLI commands, schema and `InformationLabel` invariants, forbidden anti-patterns, and key source file locations. |
| **[ARCHITECTURE.md](ARCHITECTURE.md)** | **Architecture & Normative Design Specification (v2.3):** Unified system overview, component & sequence topologies, verified as-built directory/file map (including the 12-module `src/cat_ai/audio/` pipeline), core execution data flows, architectural trade-offs, RTX 4090 / `llama-server` GiB VRAM & KV physics, frozen Pydantic v2 contracts, `InformationLabel` lattice, voice attribution vs. authentication (`A-C1`–`A-C4`), 3-question `BEGIN IMMEDIATE` dispatch, 4-tier 3-time SQLite `SCHEMA_VERSION = 8` ER schema & Decision 1/2 privacy rules, state machines, failure matrix, acceptance gates (`P1`–`P12`, Phase 2, Phase 3.3 `A0`–`A3`), and `§14` scope-creep guardrails (consolidates legacy `ARCHITECTURE.md` and `SUBSYSTEM_ARCHITECTURE.md`). |
| **[API.md](API.md)** | **API, MCP & CLI Reference:** Initialization & speaker/voice-attribution/RBAC admission model, method/tool index, and detailed signatures, parameter tables, response schemas, error codes, and runnable examples for the Python SDK (`CognitiveEngine`, `MemoryMerger`, `ConsolidationDaemon`, `PrivacyManager`, `PriorityResourceAllocator`, `InferenceQueue`, `LlamaServerClient`), the local audio & audio-allocator SDK (`OutputCoordinator` `PlaybackTicket`/`PlaybackAck`, `AudioIngressVerifier`, `RealtimeAudioSeam`, `AudioRoomAdapter`, `AudioOutputSink`, `VoiceTemplateStore`, `AudioResourceManager`, `validate_audio_device_mapping`), fast Executive MCP tools (`personal`, `home`), quarantined Slot 2 Worker MCP tools (`web_research`, `dev_tools`), and CLI entry points (`cat_ai.main`, `cat-ai-sim`, `cat-ai-eval`, `cat-ai-probes`, `cat-ai-voice-enroll`). |

## Historical Audit & Refactor Artifacts

| Document | Purpose & Audience |
| :--- | :--- |
| **[OUTSTANDING_ISSUES.md](OUTSTANDING_ISSUES.md)** | **Phase 2 & 2.5 Audit Ledger:** Historical audit record tracking Pass 3/Pass 4 findings (`H1-P3`, `M1-P3`, `L1-P3`, `L2-P3`, `R-*`, `P4-*`) and Phase 2.5 fresh-eyes audits (`AUD`–`REA15`, `EXIT RECOMMENDED`). |
| **[POSTMORTEM_ALLOCATOR_AUDIT_LOOP.md](POSTMORTEM_ALLOCATOR_AUDIT_LOOP.md)** | **Allocator Audit-Loop Post-Mortem (`AUD`–`REA15`):** Root-cause analysis of the 16-pass `PriorityResourceAllocator` review loop, empirical growth/phase breakdown, Phase 3+ engineering guardrails, and deferred cleanup triggers. |
| **[REMAINING_WORK.md](REMAINING_WORK.md)** | **Phase 2 Close-Out & Phase 3 Entry Tracker:** Historical Phase 2 close-out checklist, Pass 4 re-run exit log, deferred TODOs, and sequenced Phase 3 entry plan. |
| **[phase2_runtime_refactor_plan.md](phase2_runtime_refactor_plan.md)** | **Phase 2 Runtime & Privacy Refactor Plan (`C0`–`C14`):** Historical commit-by-commit plan and close-out record decomposing `runtime/engine.py` and `PrivacyManager.sweep_expired_retention` under invariants `I-01`–`I-10` and decision register `D-A`–`D-I`. |
| **[phase2_refactor_c0_branch_inventory.md](phase2_refactor_c0_branch_inventory.md)** | **C0 Baseline Record & Branch-Difference Inventory:** Historical baseline revision/coverage metrics, foreground vs. worker re-entry branch-difference inventory, characterization test map, and `C8` alignment decisions. |

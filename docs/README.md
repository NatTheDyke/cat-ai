# `cat-ai` Documentation Index

This directory maintains the normative design specification, as-built subsystem architecture manual, audit & open-issue ledger, and phase-advancement tracker for `cat-ai`.

| Document | Purpose & Audience |
| :--- | :--- |
| **[ARCHITECTURE.md](ARCHITECTURE.md)** | **Normative Design Specification (v2.3):** Authoritative contract governing the seven core principles, RTX 4090 / `llama-server` VRAM & KV physics, frozen Pydantic v2 schemas, `InformationLabel` information-flow rules, 3-question tool authorization & atomic `BEGIN IMMEDIATE` dispatch, 4-tier 3-time SQLite memory & Decision 1/2 privacy rules, acceptance gates (`P1`–`P12`, Phase 2), and §14 scope-creep guardrails. |
| **[SUBSYSTEM_ARCHITECTURE.md](SUBSYSTEM_ARCHITECTURE.md)** | **As-Built Subsystem Layouts, Intended Behaviors & Design Manual:** Deep technical reference mapping the actual Phase 0–2 codebase (`src/cat_ai/*`, 13 packages, SQLite `SCHEMA_VERSION = 3` + `FTS5` + `sqlite-vec` + CPU ONNX embeddings) with visual Mermaid layouts, state machines, sequence flows, and runtime enforcement mechanics for every subsystem. |
| **[OUTSTANDING_ISSUES.md](OUTSTANDING_ISSUES.md)** | **Outstanding Issues & Phase 2 Audit Ledger:** Detailed engineering breakdown of the open Phase 2 Pass 3 audit items (`H1-P3`, `M1-P3`, `L1-P3`, `L2-P3`) with exact `file:line` pointers, empirical reproductions, and concrete fix options, plus a complete ledger of all 17 spec-drift and audit findings resolved across Phase 2 (`D1`–`D3`, `R1`–`R13`). |
| **[REMAINING_WORK.md](REMAINING_WORK.md)** | **Remaining Work & Phase Advancement Tracker:** Actionable step-by-step checklist of the remaining gates required to close Phase 2 and commit the milestone, followed by the sequenced Phase 3 entry & workstream plan. |

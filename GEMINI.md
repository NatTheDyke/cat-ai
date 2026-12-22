# cat-ai — AI Agent Context (`GEMINI.md`)

Hardware-calibrated, security-hardened local cognitive AI companion (`v0.1.0`, normative spec v2.3). Stateful async Python runtime coupling deterministic present-tense state, code-enforced `InformationLabel` lattices, policy-gated MCP dispatch, and 4-tier bi-temporal SQLite memory to a single `llama-server` process (`Muse-Glimmer-1.5-30B` + `DFlash-2` speculative default `profile_a_4090_glimmer`, or `Qwen3-30B-A3B` via `--profile profile_a_4090_moe`, across a 3-slot dynamic pooled unified-KV scheduler backed by `PriorityResourceAllocator`).

## Tech Stack & Verification Commands

- **Runtime Stack:** Python `>=3.12` (`.venv` uses CPython `3.14`), `asyncio`, `pydantic>=2.10`, `aiosqlite` + `sqlite-vec` (`SCHEMA_VERSION = 8`, WAL, `secure_delete=ON`, `FTS5`), `fastembed` (`BAAI/bge-small-en-v1.5`, 384-dim CPU ONNX), `httpx`, `google-re2`, `pyyaml`, `rich`, `hatchling`.
- **Install (editable + dev):** `.venv/bin/pip install -e ".[dev]"`
- **Unit & Acceptance Tests:** `.venv/bin/pytest` (targeted: `.venv/bin/pytest -q tests/test_<name>.py`; `asyncio_mode = "auto"`)
- **Pre-Commit Local Code Review:** Spin up local `Muse-Glimmer-1.5-30B` (`profile_a_4090_glimmer`, RAM-only KV, no `--slot-save-path`) as an agentic pre-commit code reviewer over each milestone diff before committing/pushing, then tear `llama-server` down cleanly to free desktop VRAM.
- **Lint & Format Check:** `.venv/bin/ruff check src tests tools && .venv/bin/ruff format --check src tests tools` (`line-length = 100`, `target-version = "py312"`; no standalone `mypy`/`pyright` configured)
- **Branch-Arm Coverage (CPython 3.14+ `sys.monitoring`):** `.venv/bin/python tools/branch_coverage.py` (custom target: `--target src/cat_ai/output/coordinator.py`)
- **Build Wheel:** `.venv/bin/pip wheel --no-deps -w dist .`
- **Runtime & CLI Entry Points:**
  - Headless / Sim runtime: `.venv/bin/python -m cat_ai.main [--db data/cat_ai.db] [--config-dir config] [--profile <name>] [--no-consolidation] [--sim] [--log-level {DEBUG,INFO,WARNING,ERROR}]`
  - Interactive room & DM simulator: `.venv/bin/cat-ai-sim [--db data/cat_ai_sim.db] [--config-dir config] [--profile <name>]`
  - Replay eval harness: `.venv/bin/cat-ai-eval [--runner {mock,micro_gate,baseline,both}] [--split {calibration,test}] [--mode {closed_loop,teacher_forced}] [--dataset-dir tests/eval_conversations] [--config-dir config] [--profile <name>] [--base-url http://127.0.0.1:8080] [--model qwen3-30b-a3b] [--show-errors] [--allow-test-error-inspection] [--json-out <path>]`
  - Live `llama-server` probes: `.venv/bin/cat-ai-probes [--config-dir config] [--profile <name>] [--base-url <url>] [--model <name>] [--probe {all,vram,logprobs,prefix,thinking,contention,kv_pool,slot2_contention,dynamic_context} ...] [--contention-samples 50] [--json-out <path>]`
  - Trap-guarded live GPU gate (requires no running `llama-server` and desktop VRAM `< 3000 MiB`): `tools/live_gate.sh [OUT_DIR] [PROFILE]` (optional `PROBES=...`, `RUN_CALIBRATION_EVAL=1`)

## Codebase Conventions & Invariants

- **Immutable Schemas & LLM/Envelope Boundary:**
  - Every schema inherits `FrozenModel` (`ConfigDict(frozen=True, extra="forbid")`) in `src/cat_ai/schemas/`.
  - All timestamps use timezone-aware `AwareDatetime` normalized via `utc_now()` and `to_utc_iso()`; naive datetimes raise `ValueError`.
  - LLM-generated schemas (`*LLMOutput`, `*Spec`) never include UUIDs, timestamps, `requires_confirmation`, `provenance`, or `InformationLabel`. Prompts expose short goal handles (`g1`, `g2`) mapped in Python via `GoalManager.assign_handles`.
  - In `ExecutiveLLMOutput` (`executive_output_json_schema()`), `stance` is strictly first and `streamable_reply` strictly second on streamable branches; `ExecuteToolsOutput` omits `streamable_reply` so GBNF prevents unverified tool-success claims during streaming.
- **Facade Composition & Module Boundaries:**
  - `CognitiveEngine` (`src/cat_ai/runtime/engine.py`) is a facade; `build_engine_components` (`runtime/wiring.py`) constructs `EngineComponents` once without starting tasks; `TurnControl` (`runtime/turn_control.py`) owns per-stream locks, turn/goal abort registries, and task tracking.
  - Turn lanes (`control_lane.py`, `perception_turn.py`, `private_watch_lane.py`, `executive_turn.py`, `stance_handlers.py`, `worker_reentry.py`, `forget_flow.py`) must never import `CognitiveEngine` or access sibling private attributes.
  - Pure security modules (`src/cat_ai/security/*`) must never import `src/cat_ai/runtime/*`.
  - Preserve public attributes and compatibility delegates on `CognitiveEngine` pinned by `tests/test_c0_facade_contract.py`.
- **Fail-Closed Information Flow (`InformationLabel`):**
  - Every content-bearing fragment in RAM (`WindowTurn`), prompts (`ContextFragment` / `ContextBundle`), goals, confirmations, reminders, watch items, traces, and outputs carries a code-computed `InformationLabel`.
  - Derived artifacts combine parent labels monotonically via `combine_labels(...)`: visibility conjunction, `CapturePolicy` dominance (`NO_STORE > PRIVATE_ONLY > NORMAL`), lowest-trust provenance, logical-OR `context_tainted`, `min(content_expires_at)`, and union of `source_ids`.
  - Empty/unknown visibility scopes or sentinel `private:__none__` (`FAIL_CLOSED_SCOPE`) fail closed for every audience. Never append content-bearing text to a prompt after computing its `ContextBundle` label.
  - Output emission requires a `DeliveryAuthorization` re-validated by `OutputCoordinator.emit` against current purge fences, `audience_revision`, expiry, and abort events before each sink call.
- **State Management, CAS & Linearized Tool Dispatch:**
  - Present state lives in `WorldStateManager` (tracking monotonic `audience_revision`) and `AttentionAgendaManager` (`<= 12` `WatchItem`s), never inferred from raw transcripts.
  - Goal mutations use SQLite compare-and-set (`GoalManager` / `upsert_goal_cas` on `(expected_version, allowed_statuses)`).
  - Every MCP write tool must claim execution through `SqliteCognitiveStore.claim_action_for_execution` (`BEGIN IMMEDIATE` CAS verifying active goal version, idempotency key, zero purge fences, unchanged `audience_revision`, live RBAC/ACL on Python-derived `derive_target_resource`, durable side-effect gate rejecting `NO_STORE` writes, and `PreApprovedAction.remaining_uses` `1 -> 0` consumption).
  - Separate prompt exposure (`trace_context_events`, tombstoning traces only) from content dependency (`derivation_edges`, cascading `PrivacyManager.purge_events`).
  - Never perform LLM or network calls inside an open SQLite write, purge, or retention-sweep transaction.
  - `sqlite-vec` `vec0` tables with `TEXT PRIMARY KEY` require explicit `DELETE` + `INSERT` inside `BEGIN IMMEDIATE` (do not use `INSERT OR REPLACE`).
- **Forbidden Anti-Patterns:**
  - Never cross-mount `executive_fixed_toolsets` (`personal`, `home`) with `worker_toolsets` (`web_research`, `dev_tools`), and never import `MCPRegistry`, `SqliteCognitiveStore`, `personal`, or `virtual_home` inside `src/cat_ai/workers/*` or worker toolsets.
  - Never fall back to CPython `re` for non-literal code-search patterns in `dev_readonly.py` (compile exclusively with linear-time `google-re2`).
  - Never set `--slot-save-path` on `llama-server` (KV caches remain RAM-only), load embeddings on CUDA (`providers=["CPUExecutionProvider"], cuda=False` only), or bypass `InferenceQueue.slot_session` and `/slots` server-confirmed slot release after SSE abort.
  - Never inspect or tune prompts/thresholds against `--split test` (`--allow-test-error-inspection` is restricted to final post-mortem audits), and never commit `data/`, `models/`, `*.db*`, `*.gguf`, or non-eval `*.jsonl`.

## Key File Locations

- **Config & Manifest:** `pyproject.toml`, `src/cat_ai/config.py`, `config/models.yaml`, `config/salience.yaml`, `config/security.yaml`, `config/mcp_servers.yaml`
- **Documentation:** `docs/ARCHITECTURE.md`, `docs/API.md`, `docs/README.md`
- **Schemas:** `src/cat_ai/schemas/common.py`, `src/cat_ai/schemas/perception.py`, `src/cat_ai/schemas/state.py`, `src/cat_ai/schemas/executive.py`
- **Bootstrap & Ingress:** `src/cat_ai/main.py`, `src/cat_ai/bus/event_bus.py`, `src/cat_ai/sensory/text_sim.py`, `src/cat_ai/audio/{types,ring_buffer,resampler,aec_gate,vad,devices,realtime_seam,enrollment,engines,output_sink,room_adapter,allocator}.py`
- **Engine, Lanes & Scheduler:** `src/cat_ai/runtime/engine.py`, `src/cat_ai/runtime/wiring.py`, `src/cat_ai/runtime/turn_control.py`, `src/cat_ai/runtime/turn_types.py`, `src/cat_ai/runtime/control_lane.py`, `src/cat_ai/runtime/perception_turn.py`, `src/cat_ai/runtime/private_watch_lane.py`, `src/cat_ai/runtime/executive_turn.py`, `src/cat_ai/runtime/stance_handlers.py`, `src/cat_ai/runtime/worker_reentry.py`, `src/cat_ai/runtime/forget_flow.py`, `src/cat_ai/runtime/deliberation.py`, `src/cat_ai/runtime/resource_allocator.py`, `src/cat_ai/runtime/inference_queue.py`, `src/cat_ai/runtime/llama_client.py`, `src/cat_ai/runtime/json_streamer.py`, `src/cat_ai/runtime/embeddings.py`
- **Perception & State:** `src/cat_ai/perception/pre_gate.py`, `src/cat_ai/perception/micro_gate.py`, `src/cat_ai/perception/full_parser.py`, `src/cat_ai/perception/identity.py`, `src/cat_ai/state/world_state.py`, `src/cat_ai/state/attention_agenda.py`
- **Security & Policy:** `src/cat_ai/security/policy.py`, `src/cat_ai/security/context_assembler.py`, `src/cat_ai/security/commitment_labels.py`, `src/cat_ai/security/efference_labels.py`
- **Executive, MCP & Workers:** `src/cat_ai/executive/planner.py`, `src/cat_ai/executive/goals.py`, `src/cat_ai/executive/actions.py`, `src/cat_ai/executive/tool_outcomes.py`, `src/cat_ai/mcp/registry.py`, `src/cat_ai/mcp/builtin_servers/{personal,virtual_home,readability_fetch,dev_readonly}.py`, `src/cat_ai/workers/{base,research,coding}.py`
- **Memory, Privacy & Output:** `src/cat_ai/memory/sqlite_store.py`, `src/cat_ai/memory/merger.py`, `src/cat_ai/memory/consolidator.py`, `src/cat_ai/memory/privacy.py`, `src/cat_ai/memory/retention_sweep.py`, `src/cat_ai/output/coordinator.py`, `src/cat_ai/observability/trace_store.py`
- **Eval, Probes & Tools:** `src/cat_ai/eval/harness.py`, `src/cat_ai/eval/single_moe_baseline.py`, `src/cat_ai/probes/runner.py`, `tools/branch_coverage.py`, `tools/live_gate.sh`

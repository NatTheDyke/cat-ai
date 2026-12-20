"""
Phase 1 CognitiveEngine (ARCHITECTURE.md v2.3 §2-9, P1-P12).

Integrates all v2.3 normative amendments:
- A1 (Information Flow & Verified Admission): verified sender admission and control authority
  before Stage 0, labelled RAM windows & ContextBundles, NO_STORE dominance, audience_revision
  stream invalidation, and isolated private WatchItem matching lanes (CRITICAL-2, HIGH-5, ADD-2,
  ADD-3, M1, M2, M7).
- A2 (Lineage, Retention & Erasure): exposure (TRACE_CONTEXT_EVENTS) vs. content dependency
  (DERIVATION_EDGES) split, restricted commitment context with anti-rewrap validation, always-
  ephemeral pre-capture forget commands, direct-authorship forget root authorization, and
  derived efference retention deadlines (CRITICAL-1, HIGH-2, HIGH-3, M4).
- A3 (Atomic Dispatch, Bounded Grants & Delivery Lifecycle): durable side-effect gate, atomic
  BEGIN IMMEDIATE action claims & bounded grant consumption via MCPRegistry/ActionLedger,
  ambiguous simultaneous confirmation disambiguation, and SpeechStop-separated reminder
  delivery acknowledgement & recovery (ADD-1, HIGH-4, HIGH-6, M5).
- A4 (Scheduler, Concurrent Interrupt Lane & Grounded Output): InferenceQueue pinned slot
  sessions with server-confirmed release, non-blocking submit_percept fast control lane with
  serialized state arbiter, monotonic latch timing, and receipt-grounded output validation
  (ADD-4, M3, M6, M8, M9, M10).
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import Awaitable, Callable, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, Self
from uuid import UUID, uuid4

from cat_ai.bus.event_bus import EventBus
from cat_ai.config import AppConfig
from cat_ai.executive.actions import ActionLedger
from cat_ai.executive.goals import (
    ACTIVE_GOAL_STATUSES,
    GoalManager,
    goal_label_or_floor,
)
from cat_ai.executive.planner import (
    ExecutiveFunction,
)
from cat_ai.executive.tool_outcomes import classify_tool_batch
from cat_ai.mcp.builtin_servers.personal import PersonalMcpServer, ReminderEntry
from cat_ai.mcp.builtin_servers.virtual_home import VirtualHomeMcpServer
from cat_ai.mcp.registry import MCPRegistry, ToolExecutionOutcome
from cat_ai.memory.consolidator import ConsolidationDaemon
from cat_ai.memory.merger import (
    MemoryMerger,
)
from cat_ai.memory.privacy import PrivacyManager, PurgeReport
from cat_ai.memory.sqlite_store import SourceAnchor, SqliteCognitiveStore
from cat_ai.output.coordinator import (
    OutputCoordinator,
    OutputSink,
    StreamDeltaSink,
    StreamEndSink,
)
from cat_ai.perception.full_parser import FullParser
from cat_ai.perception.identity import IdentityResolver, ResolvedIdentity
from cat_ai.perception.micro_gate import (
    MicroGate,
)
from cat_ai.runtime.control_lane import ControlLane
from cat_ai.runtime.deliberation import ExecutiveDeliberation
from cat_ai.runtime.embeddings import (
    EmbeddingProvider,
)
from cat_ai.runtime.executive_turn import ExecutiveTurn
from cat_ai.runtime.goal_context import GoalContextRenderer
from cat_ai.runtime.inference_queue import (
    InferenceQueue,
    SlotReleaseChecker,
)
from cat_ai.runtime.llama_client import LlamaServerClient
from cat_ai.runtime.perception_turn import PerceptionTurn, is_forget_candidate
from cat_ai.runtime.private_watch_lane import PrivateWatchLane, ensure_private_dm_situation
from cat_ai.runtime.stance_handlers import StanceHandlers, grounded_reply_text, receipt_reply_text
from cat_ai.runtime.turn_control import TurnControl
from cat_ai.runtime.turn_types import (
    CONTINUE_TURN,
    ExecutiveContext,
    PerceptionResult,
    TurnContext,
    TurnState,
    WorkerDeliberation,
    WorkerReentryAdmission,
    WorkerReentryContext,
    WorkerTurnContext,
)
from cat_ai.runtime.wiring import build_engine_components
from cat_ai.schemas.common import (
    CapturePolicy,
    ContextBundle,
    ContextFragment,
    InformationLabel,
    PermissionTier,
    ReminderDeliveryState,
    to_utc_iso,
)
from cat_ai.schemas.executive import (
    AskConfirmOutput,
    ExecuteToolsOutput,
    GoalRecord,
    ObserveOnlyOutput,
    OutgoingAction,
    RespondOutput,
)
from cat_ai.schemas.perception import FullParseLLMOutput, InternalEvent, Percept
from cat_ai.schemas.state import SituationalState, WatchItem
from cat_ai.security.context_assembler import (
    FAIL_CLOSED_SCOPE,
    assemble_context_bundle,
    combine_labels,
    goal_visible_to_audience,
    label_not_expired,
    label_permits_persistence,
    label_permitted_for_audience,
    owner_scoped_observation_label,
    untrusted_worker_floor,
)
from cat_ai.security.efference_labels import compute_efference_label
from cat_ai.security.policy import (
    SecurityPolicyEngine,
    add_label_taint,
    audience_capped_read_tier,
    compute_turn_taint,
    evaluate_stream_scopes,
    is_sender_admitted_for_turn,
    is_sender_admitted_to_stream,
)
from cat_ai.state.attention_agenda import AttentionAgendaManager
from cat_ai.state.world_state import WindowTurn, WorldStateManager
from cat_ai.workers import (
    CodingWorker,
    ResearchWorker,
    WorkerRunner,
    WorkerToolset,
)
from cat_ai.workers.base import (
    SubmittedWorkerJob,
    WorkerExecutionRecord,
    wrap_untrusted_external_data,
)

logger = logging.getLogger(__name__)

_MAX_CONFLICT_NOTES_PER_STREAM: int = 32



class CognitiveEngine:
    """End-to-end Phase 2 cognitive runtime (v2.3) with restart persistence and full observability."""

    def __init__(
        self,
        *,
        db_path: Path | str,
        config: AppConfig | None = None,
        config_dir: Path | str = "config",
        llama_client: LlamaServerClient | None = None,
        output_sinks: tuple[OutputSink, ...] = (),
        stream_sinks: tuple[StreamDeltaSink, ...] = (),
        slot_release_checker: SlotReleaseChecker | None = None,
        use_monotonic_latch: bool = True,
        embedder: EmbeddingProvider | None = None,
        memory_merger: MemoryMerger | None = None,
        research_toolset: WorkerToolset | None = None,
        coding_toolset: WorkerToolset | None = None,
        web_research_toolset: WorkerToolset | None = None,
        dev_tools_toolset: WorkerToolset | None = None,
        workers: WorkerRunner | None = None,
        consolidator: ConsolidationDaemon | None = None,
        enable_background_consolidation: bool | None = None,
    ) -> None:
        components = build_engine_components(
            db_path=db_path,
            config=config,
            config_dir=config_dir,
            llama_client=llama_client,
            output_sinks=output_sinks,
            stream_sinks=stream_sinks,
            slot_release_checker=slot_release_checker,
            embedder=embedder,
            memory_merger=memory_merger,
            research_toolset=research_toolset,
            coding_toolset=coding_toolset,
            web_research_toolset=web_research_toolset,
            dev_tools_toolset=dev_tools_toolset,
            workers=workers,
            consolidator=consolidator,
            enable_background_consolidation=enable_background_consolidation,
            on_ram_evict=self._evict_ram_ids,
            on_retention_ram_evict=self._evict_retention_ram_ids,
            on_retention_goals_changed=self._resync_retention_goals,
            current_client=lambda: self.client,
            current_queue=lambda: self.inference_queue,
        )
        # Public component attributes (pinned by tests/test_c0_facade_contract.py).
        self.config: AppConfig = components.config
        self.client: LlamaServerClient = components.client
        self.inference_queue: InferenceQueue = components.inference_queue
        self.store: SqliteCognitiveStore = components.store
        self.bus: EventBus = components.bus
        self.world_state: WorldStateManager = components.world_state
        self.agenda: AttentionAgendaManager = components.agenda
        self.identity: IdentityResolver = components.identity
        self.policy: SecurityPolicyEngine = components.policy
        self.goals: GoalManager = components.goals
        self.actions: ActionLedger = components.actions
        self.privacy: PrivacyManager = components.privacy
        self.output: OutputCoordinator = components.output
        self.personal_mcp: PersonalMcpServer = components.personal_mcp
        self.home_mcp: VirtualHomeMcpServer = components.home_mcp
        self.mcp: MCPRegistry = components.mcp
        self.micro_gate: MicroGate = components.micro_gate
        self.full_parser: FullParser = components.full_parser
        self.executive: ExecutiveFunction = components.executive
        self.embedder: EmbeddingProvider = components.embedder
        self.memory_merger: MemoryMerger = components.memory_merger
        self.research_toolset: WorkerToolset = components.research_toolset
        self.web_research_toolset: WorkerToolset = components.research_toolset
        self.coding_toolset: WorkerToolset = components.coding_toolset
        self.dev_tools_toolset: WorkerToolset = components.coding_toolset
        self.research_worker: ResearchWorker | None = components.research_worker
        self.coding_worker: CodingWorker | None = components.coding_worker
        self.workers: WorkerRunner = components.workers
        self.consolidator: ConsolidationDaemon = components.consolidator

        self._owns_client = components.owns_client
        self._owns_embedder = components.owns_embedder
        self._untrusted_retention_days: int = components.untrusted_retention_days
        self._enable_background_consolidation = components.enable_background_consolidation

        # Stream locks, abort registries, task tracking and the closing flag (C6).
        self._turns = TurnControl()
        self._last_event_by_stream: dict[str, list[str]] = {}
        self._goal_handoff_confidence: dict[UUID, float] = {}
        self._belief_conflicts_by_stream: dict[str, list[dict[str, Any]]] = {}

        # Shared executive services (C10): the Slot 1 deliberation and goal-context rendering.
        self._deliberation = ExecutiveDeliberation(
            config=self.config,
            executive=self.executive,
            inference_queue=self.inference_queue,
            output=self.output,
            turns=self._turns,
        )
        self._goal_context = GoalContextRenderer(goals=self.goals)
        # Foreground lanes (C9). Each gets explicit components and the engine operations it uses;
        # the watch lane comes first because perception hands private watch matches to it.
        self._watch_lane = PrivateWatchLane(
            config=self.config,
            world_state=self.world_state,
            store=self.store,
            policy=self.policy,
            goals=self.goals,
            privacy=self.privacy,
            output=self.output,
            allowed_scopes_for_stream=self._allowed_scopes_for_stream,
            deliberate=self._deliberation.deliberate,
            render_goal_context=self._goal_context.render_goal_context,
            update_goal_status=self._update_goal_status,
            grounded_reply_text=grounded_reply_text,
        )
        self._control = ControlLane(
            config=self.config,
            world_state=self.world_state,
            store=self.store,
            policy=self.policy,
            goals=self.goals,
            actions=self.actions,
            mcp=self.mcp,
            workers=self.workers,
            output=self.output,
            bus=self.bus,
            turns=self._turns,
            goal_handoff_confidence=self._goal_handoff_confidence,
            use_monotonic_latch=use_monotonic_latch,
            allowed_scopes_for_stream=self._allowed_scopes_for_stream,
            update_goal_status=self._update_goal_status,
        )
        self._perception = PerceptionTurn(
            config=self.config,
            consolidator=self.consolidator,
            world_state=self.world_state,
            identity=self.identity,
            store=self.store,
            goals=self.goals,
            actions=self.actions,
            bus=self.bus,
            privacy=self.privacy,
            agenda=self.agenda,
            inference_queue=self.inference_queue,
            micro_gate=self.micro_gate,
            full_parser=self.full_parser,
            watch_lane=self._watch_lane,
            last_event_by_stream=self._last_event_by_stream,
            untrusted_retention_days=self._untrusted_retention_days,
            allowed_scopes_for_stream=self._allowed_scopes_for_stream,
            handle_forget_request=self._handle_forget_request,
        )
        # The executive turn and stance dispatch (C10).
        self._executive_turn = ExecutiveTurn(
            config=self.config,
            world_state=self.world_state,
            store=self.store,
            policy=self.policy,
            goals=self.goals,
            privacy=self.privacy,
            agenda=self.agenda,
            memory_merger=self.memory_merger,
            output=self.output,
            turns=self._turns,
            deliberation=self._deliberation,
            goal_context=self._goal_context,
            allowed_scopes_for_stream=self._allowed_scopes_for_stream,
            apply_goal_ops=self._apply_goal_ops,
            apply_cancel_handles=self._apply_cancel_handles,
        )
        self._stances = StanceHandlers(
            world_state=self.world_state,
            store=self.store,
            policy=self.policy,
            goals=self.goals,
            privacy=self.privacy,
            mcp=self.mcp,
            workers=self.workers,
            output=self.output,
            turns=self._turns,
            goal_handoff_confidence=self._goal_handoff_confidence,
            deliberation=self._deliberation,
            goal_context=self._goal_context,
            update_goal_status=self._update_goal_status,
            release_stranded_worker_goal=self._release_stranded_worker_goal,
        )
        self.bus.subscribe_percepts(self._on_percept)
        self.bus.subscribe_internal(self._on_internal_event)
        self.bus.subscribe_control(self._control.on_control_signal)

    def _untrusted_worker_floor(self, now: datetime) -> InformationLabel:
        """Build dynamic untrusted research floor bound to configured untrusted retention days."""
        return untrusted_worker_floor(now, self._untrusted_retention_days)

    async def wait_idle(self) -> None:
        """Await completion of all pending turn tasks and active Slot 2 worker jobs."""
        await self._turns.wait_idle(self.workers)

    async def _update_goal_status(
        self,
        goal_id: UUID,
        status: Literal[
            "active",
            "awaiting_worker",
            "awaiting_confirmation",
            "completed",
            "cancelled",
            "superseded",
        ],
        *,
        bump_version: bool = False,
        expected_version: int | None = None,
        now: datetime | None = None,
    ) -> GoalRecord | None:
        """Transition goal status via CAS and prune handoff confidence on terminal transitions."""
        updated = await self.goals.update_status(
            goal_id,
            status,
            bump_version=bump_version,
            expected_version=expected_version,
            now=now,
        )
        if status in ("completed", "cancelled", "superseded"):
            self._goal_handoff_confidence.pop(goal_id, None)
        return updated

    async def _release_stranded_worker_goal(
        self, goal_id: UUID, *, expected_version: int, now: datetime
    ) -> None:
        """
        R-WK1 / D-I: an exit dropped this goal's worker work without ending the goal, so CAS it
        from `awaiting_worker` back to `active` (version bump, no active job). Skipped while
        closing: the next start releases every reloaded `awaiting_worker` goal instead.
        """
        if self._turns.closing:
            return
        released = await self.goals.release_stranded_worker_goal(
            goal_id, expected_version=expected_version, now=now
        )
        if released is not None:
            self._goal_handoff_confidence.pop(goal_id, None)
            # TODO(D-I): tell the owner privately that the work was dropped. Deferred in this
            # phase (docs/REMAINING_WORK.md §4).

    def _evict_belief_conflicts(self, target_ids: set[str]) -> None:
        if not target_ids or not self._belief_conflicts_by_stream:
            return
        for sid in list(self._belief_conflicts_by_stream):
            kept = [
                entry
                for entry in self._belief_conflicts_by_stream[sid]
                if not (set(entry.get("assertion_ids", ())) & target_ids)
            ]
            if kept:
                self._belief_conflicts_by_stream[sid] = kept
            else:
                self._belief_conflicts_by_stream.pop(sid, None)

    def _evict_ram_ids(self, purged_ids: set[str]) -> None:
        all_ids = set(purged_ids)
        evicted_goals = self.goals.evict_ids(all_ids)
        all_ids.update(evicted_goals)
        self.privacy.add_to_purge_fence(all_ids)
        self.workers.signal_fenced_jobs(all_ids)
        self.world_state.evict_ids(all_ids)
        self.agenda.evict_ids(all_ids)
        self.actions.evict_ids(all_ids)
        self.personal_mcp.evict_ids(all_ids)
        self.inference_queue.evict_resident_cache()
        for gid in list(self._goal_handoff_confidence):
            if str(gid) in all_ids:
                self._goal_handoff_confidence.pop(gid, None)
        for gid in self._turns.goal_ids_with_turns():
            if str(gid) in all_ids:
                self._turns.abort_goal_turns(gid)
        self._evict_belief_conflicts(all_ids)
        for sid, evs in self._last_event_by_stream.items():
            self._last_event_by_stream[sid] = [e for e in evs if e not in all_ids]

    def _evict_retention_ram_ids(self, wiped_ids: set[str]) -> None:
        """Evict strictly exact retention-wiped IDs from RAM without cascading into OWNER/HOUSEHOLD records."""
        if not wiped_ids:
            return
        self.privacy.add_to_purge_fence(wiped_ids)
        self.workers.signal_fenced_jobs(wiped_ids)
        self.world_state.evict_ids(wiped_ids)
        self.goals.evict_ids(wiped_ids, cascade=False)
        self.agenda.evict_ids(wiped_ids, cascade=False)
        # Detach retention-expired raw STM source_event_ids on surviving RAM WatchItems
        # (matching SQLite watch_items.source_event_id = NULL & source_anchor handoff — HIGH-3)
        for wid, watch in list(self.agenda._items.items()):
            updates: dict[str, Any] = {}
            if watch.source_event_id is not None and str(watch.source_event_id) in wiped_ids:
                updates["source_event_id"] = None
            if watch.label is not None and (set(watch.label.source_ids) & wiped_ids):
                clean_srcs = tuple(s for s in watch.label.source_ids if s not in wiped_ids)
                # P6-MED-1: Also replace raw STM's expired content_expires_at with watch.expires_at
                # (matching SQLite label_json update in sweep_expired_retention)
                updates["label"] = watch.label.model_copy(
                    update={"source_ids": clean_srcs, "content_expires_at": watch.expires_at}
                )
            if updates:
                self.agenda._items[wid] = watch.model_copy(update=updates)
        self.actions.evict_ids(wiped_ids, cascade=False)
        self.personal_mcp.evict_ids(wiped_ids, cascade=False)
        self.inference_queue.evict_resident_cache()
        for gid in list(self._goal_handoff_confidence):
            if str(gid) in wiped_ids:
                self._goal_handoff_confidence.pop(gid, None)
        for gid in self._turns.goal_ids_with_turns():
            if str(gid) in wiped_ids:
                self._turns.abort_goal_turns(gid)
        self._evict_belief_conflicts(wiped_ids)
        for sid, evs in self._last_event_by_stream.items():
            self._last_event_by_stream[sid] = [e for e in evs if e not in wiped_ids]

    async def _resync_retention_goals(self, goal_ids: set[str]) -> None:
        """
        H1-P3 (C3): the retention sweep redacted these goals or cancelled them as orphaned
        `awaiting_confirmation` goals, bumping their version. Reload them into RAM and abort
        any in-flight turn bound to one, since its prompt may hold the old summary.
        """
        for gid in await self.goals.resync_goals_from_store(goal_ids):
            self._turns.abort_goal_turns(gid)
            goal = self.goals.get_goal(gid)
            if goal is None or goal.status != "awaiting_worker":
                self._goal_handoff_confidence.pop(gid, None)

    async def start(self) -> None:
        """Open SQLite, seed RBAC, sweep expired records, restore state, and recover stuck actions/reminders."""
        self._turns.closing = False
        await self.store.open()
        await self.identity.bootstrap_from_config(self.config.security)
        await self.privacy.sweep_expired_retention()
        await self.world_state.load_from_store()
        await self.agenda.load_from_store()
        await self.goals.load_from_store()
        await self.goals.sweep_expired_confirmations(actions=self.actions, bus=self.bus)
        await self.personal_mcp.start_from_store()
        recovered = await self.actions.recover_stuck_executing()
        if recovered:
            await self.mcp.reconcile_startup_unknowns(recovered)
        if self._enable_background_consolidation:
            self.consolidator.start()

    async def close(self) -> None:
        self._turns.closing = True
        try:
            self._turns.abort_all_turns()
            await self.consolidator.stop()
            await self.workers.close()
            await self._turns.cancel_tasks()

            await self.personal_mcp.aclose()
            if self.store._conn is not None:
                await self.world_state.persist_all_situations()
        finally:
            try:
                if self._owns_embedder:
                    close_embedder = getattr(self.embedder, "close", None)
                    if callable(close_embedder):
                        close_embedder()
            finally:
                try:
                    await self.store.close()
                finally:
                    if self._owns_client:
                        await self.client.close()

    async def __aenter__(self) -> Self:
        await self.start()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    def register_output_sink(self, sink: OutputSink) -> None:
        self.output.register_sink(sink)
        self.personal_mcp.flush_due_timers()

    def register_text_sink(self, sink: OutputSink) -> None:
        """Register an eligible non-audio text sink usable for reminders under SpeechStop (P8)."""
        self.output.register_text_sink(sink)
        self.personal_mcp.flush_due_timers()

    def register_stream_sink(
        self, sink: StreamDeltaSink, *, on_end: StreamEndSink | None = None
    ) -> None:
        self.output.register_stream_sink(sink, on_end=on_end)

    def configure_stream(
        self,
        stream_id: str,
        *,
        audience_mode: Literal["private_dm", "complete_member_list", "partial_unknown"] | None = None,
        known_audience_ids: tuple[str, ...] | None = None,
        capture_policy: CapturePolicy | None = None,
    ) -> SituationalState:
        """
        Configure or update stream audience/capture policy.
        Whenever `audience_revision` bumps on an existing stream, immediately invalidates
        active in-flight streams and resident KV caches (M2, P2).
        """
        existed = stream_id in self.world_state._situations
        old_rev = self.world_state.get_audience_revision(stream_id) if existed else 0
        new_sit = self.world_state.configure_stream(
            stream_id,
            audience_mode=audience_mode,
            known_audience_ids=known_audience_ids,
            capture_policy=capture_policy,
        )
        if existed and new_sit.audience_revision != old_rev:
            self._turns.abort_stream_turns(stream_id)
            self.inference_queue.evict_resident_cache()
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None
            if loop is not None:
                task = loop.create_task(
                    self.output.invalidate_stream(stream_id, reason="stream_config_changed")
                )
                self._turns.track_task(task)
        return new_sit

    async def update_stream_config(
        self,
        stream_id: str,
        *,
        audience_mode: Literal["private_dm", "complete_member_list", "partial_unknown"] | None = None,
        known_audience_ids: tuple[str, ...] | None = None,
        capture_policy: CapturePolicy | None = None,
    ) -> SituationalState:
        """Async variant of `configure_stream` awaiting active-stream invalidation & persistence (P2)."""
        existed = stream_id in self.world_state._situations
        old_rev = self.world_state.get_audience_revision(stream_id) if existed else 0
        new_sit = self.world_state.configure_stream(
            stream_id,
            audience_mode=audience_mode,
            known_audience_ids=known_audience_ids,
            capture_policy=capture_policy,
        )
        if existed and new_sit.audience_revision != old_rev:
            self._turns.abort_stream_turns(stream_id)
            await self.output.invalidate_stream(stream_id, reason="stream_config_changed")
            self.inference_queue.evict_resident_cache()
        if self.store._conn is not None:
            await self.world_state.persist_situation(stream_id)
        return new_sit

    async def resume_stream_playback(self, stream_id: str) -> int:
        """
        Clear SpeechStop playback suppression on `stream_id` and deliver any deferred `due`
        reminders waiting for playback resumption (HIGH-6, P8).
        """
        self.output.clear_speech_stop(stream_id)
        delivered = 0
        candidates: dict[str, ReminderEntry] = {}

        for rid, entry in list(self.personal_mcp._due_reminders.items()):
            if entry.stream_id == stream_id:
                candidates[rid] = entry

        if self.store._conn is not None:
            for row in await self.store.list_due_reminders_for_recovery():
                if row.stream_id != stream_id or row.reminder_id in candidates:
                    continue
                if self.privacy.any_parent_fenced(
                    [p for p in (row.reminder_id, row.goal_id, row.source_event_id) if p]
                ):
                    continue
                due_dt = datetime.fromisoformat(row.due_at_utc) if row.due_at_utc else None
                entry = ReminderEntry(
                    reminder_id=row.reminder_id,
                    goal_id=row.goal_id,
                    source_event_id=row.source_event_id,
                    owner_person_id=row.owner_person_id,
                    stream_id=row.stream_id,
                    visibility_scope=row.visibility_scope,
                    text=row.text,
                    due_at_utc=due_dt,
                    due_at_label=row.due_at_label,
                    created_at=row.created_at,
                    delivery_id=row.delivery_id or str(uuid4()),
                    status=ReminderDeliveryState.DUE.value,
                )
                self.personal_mcp._due_reminders[entry.reminder_id] = entry
                candidates[entry.reminder_id] = entry

        for entry in candidates.values():
            fired = await self.personal_mcp._fire_reminder(
                entry, expected_statuses=(ReminderDeliveryState.DUE.value,)
            )
            if fired:
                delivered += 1
        return delivered

    async def forget_last_in_stream(self, stream_id: str, count: int = 1) -> PurgeReport:
        """Purge the most recent `count` non-efference events (SQLite + RAM) in `stream_id`."""
        if count <= 0:
            return await self.privacy.purge_events([])
        targets = await self.store.recent_non_efference_event_ids(stream_id, limit=count)
        if not targets:
            evs = self._last_event_by_stream.get(stream_id, [])
            targets = list(evs[-count:])

        ram_ids: set[str] = set()
        if not targets:
            window_turns = self.world_state.get_recent_turns(
                stream_id, limit=20, include_expired=True
            )
            human_indices = [
                idx for idx, t in enumerate(window_turns) if not t.is_efference_copy
            ]
            for idx in human_indices[-count:]:
                ram_ids.add(window_turns[idx].event_id)
                for later in window_turns[idx + 1 :]:
                    if not later.is_efference_copy:
                        break
                    ram_ids.add(later.event_id)
            if not ram_ids:
                ram_ids = {t.event_id for t in window_turns[-count:]}

        report = await self.privacy.purge_events(targets)
        if ram_ids:
            self._evict_ram_ids(ram_ids)
        await self.output.invalidate_stream(stream_id, reason="privacy_purge")
        self.inference_queue.evict_resident_cache()
        return report

    # ------------------------------------------------------------------
    # Concurrent Interrupt-Capable Ingress (`submit_percept`) & Main Loop
    # ------------------------------------------------------------------

    async def submit_percept(self, percept: Percept) -> asyncio.Task[OutgoingAction | None]:
        """
        Non-blocking concurrent percept ingress (ADD-4, P10):
        - Verified Stage 0 controls (`speech_stop`, `cancel_goal`, in-flight turn cancel,
          `confirmation_reply`) run IMMEDIATELY without waiting behind blocked LLM decode/MCP waits.
        - Full perception/Executive turns run on tracked per-stream cancellable tasks serialized
          so there are never competing Executive writers.
        """
        self.consolidator.notify_live_activity()
        sit = self.world_state.get_situation(percept.stream_id)
        ident = await self.identity.resolve(percept.source, audience_mode=sit.audience_mode)
        sender_admitted = is_sender_admitted_for_turn(sit, ident)

        if not sender_admitted:
            # Closed-channel outsider/unverified sender: silent quarantine with zero side effects (P1)
            async def _quarantined() -> OutgoingAction | None:
                return None

            task: asyncio.Task[OutgoingAction | None] = asyncio.create_task(_quarantined())
            self._turns.track_task(task)
            return task

        stage0 = self._control.evaluate_stage0(percept, sit, ident)
        pre, has_inflight = stage0.pre, stage0.has_inflight

        # Fast interrupt checks BEFORE spawning a queued full turn:
        is_fast_control = self._control.is_fast_control(percept, ident, stage0)
        if is_fast_control:
            # Execute immediately on the fast control path (zero blocking on slow Executive!)
            res = await self.handle_percept(percept)

            async def _done_control() -> OutgoingAction | None:
                return res

            ctrl_task: asyncio.Task[OutgoingAction | None] = asyncio.create_task(_done_control())
            self._turns.track_task(ctrl_task)
            return ctrl_task

        if (
            is_forget_candidate(percept.content)
            and pre.addressed_to_ai
            and ident.person_id is not None
            and ident.identity_confidence >= 0.80
            and has_inflight
        ):
            self._turns.abort_stream_turns(percept.stream_id)

        async def _queued_turn() -> OutgoingAction | None:
            async with self._turns.stream_lock(percept.stream_id):
                return await self.handle_percept(percept)

        turn_task: asyncio.Task[OutgoingAction | None] = asyncio.create_task(_queued_turn())
        self._turns.track_task(turn_task)
        return turn_task

    async def handle_percept(self, percept: Percept) -> OutgoingAction | None:
        """Process a single Percept through Verified Admission -> Stage 0 -> 1 -> 2 -> Executive -> Output."""
        # 1. Verified stream admission before any capture, Stage 0 shortcut or context access;
        #    the percept's capture policy, label and audience-filtered window (C9: perception).
        adm = await self._perception.admit(percept)
        if adm is None:
            return None
        # 2. Stage 0: verified control authority, latch and confirmation disambiguation.
        stage0 = self._control.evaluate_stage0(percept, adm.sit, adm.ident)
        # 3. Working-memory turn, STM row and Stage 0 trace (deferred for a forget candidate).
        captured = await self._perception.capture(adm, stage0.pre)
        # 4. Stage 0 shortcuts end the turn here.
        shortcut = await self._control.handle_stage0(adm, stage0)
        if shortcut is not CONTINUE_TURN:
            return shortcut

        # Register per-turn abort event for Stage 1/2/Executive cancellation (P10)
        turn_abort = asyncio.Event()
        self._turns.register_turn_abort(
            percept.stream_id, turn_abort, owner_person_id=adm.ident.person_id
        )
        try:
            return await self._handle_perception_and_executive(
                percept=percept,
                sit=adm.sit,
                ident=adm.ident,
                event_id=adm.event_id,
                vis_scope=adm.vis_scope,
                effective_capture=adm.effective_capture,
                is_ephemeral=adm.is_ephemeral,
                forget_candidate=adm.forget_candidate,
                persisted_to_stm=captured.persisted_to_stm,
                persist_stm_cb=captured.persist_stm,
                current_window_turn=captured.window_turn,
                percept_label=adm.percept_label,
                percept_fragment=adm.percept_fragment,
                recent_before_raw=adm.recent_before_raw,
                recent_admitted=adm.recent_admitted,
                history_for_context=adm.history_for_context,
                window_event_ids_for_context=adm.window_event_ids_for_context,
                window_fragments=adm.window_fragments,
                allowed_scopes=adm.allowed_scopes,
                pre=stage0.pre,
                turn_abort=turn_abort,
            )
        finally:
            self._turns.unregister_turn_abort(percept.stream_id, turn_abort)

    async def _handle_perception_and_executive(
        self,
        *,
        percept: Percept,
        sit: SituationalState,
        ident: ResolvedIdentity,
        event_id: str,
        vis_scope: str,
        effective_capture: CapturePolicy,
        is_ephemeral: bool,
        forget_candidate: bool,
        persisted_to_stm: bool,
        persist_stm_cb: Callable[[], Awaitable[None]],
        current_window_turn: WindowTurn,
        percept_label: InformationLabel,
        percept_fragment: ContextFragment,
        recent_before_raw: tuple[WindowTurn, ...],
        recent_admitted: tuple[WindowTurn, ...],
        history_for_context: tuple[str, ...],
        window_event_ids_for_context: list[str],
        window_fragments: tuple[ContextFragment, ...],
        allowed_scopes: tuple[str, ...],
        pre: Any,
        turn_abort: asyncio.Event,
    ) -> OutgoingAction | None:
        """
        The foreground turn after admission and Stage 0, as explicit phases (C7): perception,
        first executive pass, commitment resolution, optional second pass and dispatch. Each
        phase may end the turn; the phases share `TurnState` for what later ones
        replace (see `runtime/turn_types.py`).
        """
        ctx = TurnContext(
            percept=percept,
            sit=sit,
            ident=ident,
            event_id=event_id,
            vis_scope=vis_scope,
            effective_capture=effective_capture,
            is_ephemeral=is_ephemeral,
            forget_candidate=forget_candidate,
            persisted_to_stm=persisted_to_stm,
            persist_stm_cb=persist_stm_cb,
            current_window_turn=current_window_turn,
            percept_label=percept_label,
            percept_fragment=percept_fragment,
            recent_before_raw=recent_before_raw,
            recent_admitted=recent_admitted,
            history_for_context=history_for_context,
            window_event_ids_for_context=window_event_ids_for_context,
            window_fragments=window_fragments,
            allowed_scopes=allowed_scopes,
            pre=pre,
            turn_abort=turn_abort,
        )
        st = TurnState()
        perc = await self._perception.run(ctx)
        if not isinstance(perc, PerceptionResult):
            return perc
        ex = await self._executive_turn.first_pass(ctx, perc, st)
        if not isinstance(ex, ExecutiveContext):
            return ex
        result = await self._executive_turn.resolve_commitment(ctx, perc, ex, st)
        if result is not CONTINUE_TURN:
            return result
        result = await self._executive_turn.second_pass(ctx, perc, ex, st)
        if result is not CONTINUE_TURN:
            return result
        return await self._stances.dispatch(ctx, perc, ex, st)

    # ------------------------------------------------------------------
    # Compatibility delegates pinned by the C0 facade contract (C5 / C10)
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_efference_label(
        *,
        reply_text: str,
        percept_content: str,
        percept_label: InformationLabel,
        broad_bundle: ContextBundle,
        recalled_fragments: Sequence[ContextFragment],
        public_watch_fragments: Sequence[ContextFragment],
        admitted_window_turns: Sequence[WindowTurn],
        goal_fragments: Sequence[ContextFragment] = (),
        current_seq: int | None = None,
    ) -> InformationLabel:
        """Compatibility delegate for `efference_labels.compute_efference_label` (C5)."""
        return compute_efference_label(
            reply_text=reply_text,
            percept_content=percept_content,
            percept_label=percept_label,
            broad_bundle=broad_bundle,
            recalled_fragments=recalled_fragments,
            public_watch_fragments=public_watch_fragments,
            admitted_window_turns=admitted_window_turns,
            goal_fragments=goal_fragments,
            current_seq=current_seq,
        )

    def _resolve_commitment_label(
        self,
        *,
        out: object,
        commitment_bundle: ContextBundle,
        admitted_window_turns: tuple[WindowTurn, ...],
        speaker_person_id: str | None,
        goal_fragments: tuple[ContextFragment, ...] = (),
    ) -> InformationLabel:
        """Compatibility delegate for `ExecutiveTurn.resolve_commitment_label` (C10)."""
        return self._executive_turn.resolve_commitment_label(
            out=out,
            commitment_bundle=commitment_bundle,
            admitted_window_turns=admitted_window_turns,
            speaker_person_id=speaker_person_id,
            goal_fragments=goal_fragments,
        )

    # ------------------------------------------------------------------
    # Internal Helpers & Bus Callbacks
    # ------------------------------------------------------------------

    def _ensure_private_dm_situation(self, dm_stream: str, owner_person_id: str) -> SituationalState:
        """Ensure dm:<owner> defaults to private_dm without clobbering existing config."""
        return ensure_private_dm_situation(self.world_state, dm_stream, owner_person_id)

    @staticmethod
    def _owner_scoped_observation_label(
        base_label: InformationLabel, owner_person_id: str
    ) -> InformationLabel:
        """Compatibility delegate for `context_assembler.owner_scoped_observation_label` (C5)."""
        return owner_scoped_observation_label(base_label, owner_person_id)

    async def _handle_ambient_private_watches(
        self,
        *,
        percept: Percept,
        sit: SituationalState,
        ident: ResolvedIdentity,
        event_id: str,
        effective_capture: CapturePolicy,
        is_ephemeral: bool,
        percept_label: InformationLabel,
        private_by_owner: dict[str, list[WatchItem]],
        recent_admitted: tuple[WindowTurn, ...],
        recent_before_raw: tuple[WindowTurn, ...],
        allowed_scopes: tuple[str, ...],
        parsed: FullParseLLMOutput,
        turn_abort: asyncio.Event,
    ) -> OutgoingAction | None:
        """Compatibility delegate for `PrivateWatchLane.handle_ambient` (C9)."""
        return await self._watch_lane.handle_ambient(
            percept=percept,
            sit=sit,
            ident=ident,
            event_id=event_id,
            effective_capture=effective_capture,
            is_ephemeral=is_ephemeral,
            percept_label=percept_label,
            private_by_owner=private_by_owner,
            recent_admitted=recent_admitted,
            recent_before_raw=recent_before_raw,
            allowed_scopes=allowed_scopes,
            parsed=parsed,
            turn_abort=turn_abort,
        )

    async def _allowed_scopes_for_stream(
        self,
        sit: SituationalState,
        *,
        current_speaker_id: str | None = None,
        current_speaker_tier: PermissionTier | None = None,
        current_speaker_confidence: float = 1.0,
        recent_turns: tuple[WindowTurn, ...] = (),
    ) -> tuple[str, ...]:
        """
        Read the audience members' static tiers (the only storage access), then evaluate the
        scopes with the pure `policy.evaluate_stream_scopes` (C5).
        """
        member_tiers: dict[str, PermissionTier] = {}
        if (
            sit.audience_mode in ("private_dm", "complete_member_list")
            and len(sit.known_audience_ids) >= 1
        ):
            member_tiers = await self.store.get_person_tiers(sit.known_audience_ids)
        return evaluate_stream_scopes(
            sit,
            member_tiers=member_tiers,
            current_speaker_id=current_speaker_id,
            current_speaker_tier=current_speaker_tier,
            current_speaker_confidence=current_speaker_confidence,
            recent_turns=recent_turns,
        )

    async def _handle_forget_request(
        self,
        *,
        percept: Percept,
        sit: SituationalState,
        ident: ResolvedIdentity,
        parsed: FullParseLLMOutput,
        allowed_scopes: tuple[str, ...],
        vis_scope: str,
        forget_event_id: str,
        was_persisted_to_stm: bool,
    ) -> OutgoingAction | None:
        """
        Always-ephemeral, direct-authorship-authorized forget command handler (HIGH-2, CRITICAL-1, P4, P5):
        - NEVER persists forget command text or candidate secrets to SQLite on ANY branch.
        - ALWAYS evicts `forget_event_id` from RAM before returning (matched, unmatched, denied, low-conf).
        - Resolves roots across STM FTS5 + surviving LTM via `PrivacyManager.resolve_forget_targets`
          and authorizes roots strictly via `PrivacyManager.authorize_forget_roots`.
        """
        ephemeral_status_label = InformationLabel(
            visibility_constraints=(vis_scope,),
            capture_policy=CapturePolicy.NO_STORE,
            provenance="system_internal",
            context_tainted=False,
            retention_class="derived",
            content_expires_at=None,
            source_ids=(),
        )
        try:
            # Defensively purge the forget command itself if non-regex wording persisted it earlier
            if was_persisted_to_stm:
                await self.privacy.purge_events([forget_event_id], now=percept.timestamp)

            if ident.person_id is None or ident.identity_confidence < 0.80:
                return await self.output.emit(
                    trace_id=percept.trace_id,
                    goal_id=uuid4(),
                    target_stream_id=percept.stream_id,
                    text=(
                        "I can't verify your identity strongly enough to delete records, so nothing was removed."
                    ),
                    visibility_scope=vis_scope,
                    persist_efference=False,
                    label=ephemeral_status_label,
                    expected_audience_revision=sit.audience_revision,
                    now=percept.timestamp,
                )

            is_verified_owner = (
                ident.permission_tier == PermissionTier.OWNER and ident.identity_confidence >= 0.90
            )
            search_queries = [
                q.strip()
                for q in (*parsed.memory_queries, *parsed.mentioned_entities)
                if q and q.strip()
            ]

            # 1. Resolve authorized DB roots across live STM AND surviving LTM source_anchors!
            db_root_ids = await self.privacy.resolve_forget_targets(
                queries=search_queries,
                actor_person_id=ident.person_id,
                actor_permission=ident.permission_tier,
                actor_confidence=ident.identity_confidence,
                allowed_visibility_scopes=allowed_scopes,
                stream_id=percept.stream_id,
            )
            db_root_ids = [rid for rid in db_root_ids if rid != forget_event_id]

            # 2. Scan RAM window turns (for NO_STORE ephemeral turns) with direct authorship only
            ram_evict_ids: set[str] = set()
            unauthorized_hit_seen = False
            window_turns = self.world_state.get_recent_turns(
                percept.stream_id, limit=20, now=percept.timestamp, include_expired=True
            )

            def _is_direct_ram_author(turn: WindowTurn, idx: int) -> bool:
                if is_verified_owner:
                    return True
                if not turn.is_efference_copy:
                    return turn.speaker_person_id == ident.person_id
                # Efference copy in RAM: allow only if immediate preceding human turn was authored by speaker
                for prev in reversed(window_turns[:idx]):
                    if not prev.is_efference_copy:
                        return prev.speaker_person_id == ident.person_id
                return False

            if search_queries:
                def _query_matches_text(q: str, low_text: str) -> bool:
                    toks = [tok for tok in q.lower().split() if len(tok) > 1]
                    if toks:
                        return all(tok in low_text for tok in toks)
                    stripped = q.lower().strip()
                    if not stripped:
                        return False
                    return re.search(rf"(?<!\w){re.escape(stripped)}(?!\w)", low_text) is not None

                for idx, t in enumerate(window_turns):
                    if t.event_id == forget_event_id or t.event_id in db_root_ids:
                        continue
                    if any(_query_matches_text(q, t.content.lower()) for q in search_queries):
                        if _is_direct_ram_author(t, idx):
                            ram_evict_ids.add(t.event_id)
                        else:
                            unauthorized_hit_seen = True

                # Check if SQLite had unauthorized matches when nothing authorized matched
                if not db_root_ids and not ram_evict_ids and not unauthorized_hit_seen:
                    for q in search_queries:
                        hits = await self.store.search_stm_fts(
                            query=q,
                            allowed_visibility_scopes=allowed_scopes,
                            limit=10,
                            require_all_tokens=True,
                        )
                        if any(
                            h.stream_id == percept.stream_id and h.event_id != forget_event_id
                            for h in hits
                        ):
                            unauthorized_hit_seen = True
                            break
            else:
                # Bare "forget that" fallback for NO_STORE RAM-only streams
                if not db_root_ids:
                    ram_recent = [
                        (idx, t)
                        for idx, t in enumerate(window_turns[-12:])
                        if t.event_id != forget_event_id and not t.is_efference_copy
                    ]
                    if is_verified_owner and ram_recent:
                        ram_evict_ids.add(ram_recent[-1][1].event_id)
                    else:
                        own_ram = [
                            t for _, t in ram_recent if t.speaker_person_id == ident.person_id
                        ]
                        if own_ram:
                            ram_evict_ids.add(own_ram[-1].event_id)
                        elif ram_recent:
                            unauthorized_hit_seen = True

                if not db_root_ids and not ram_evict_ids and not unauthorized_hit_seen:
                    recent_db = await self.store.recent_stm_events(
                        stream_id=percept.stream_id,
                        allowed_visibility_scopes=allowed_scopes,
                        limit=12,
                    )
                    if any(
                        e.event_id != forget_event_id and not e.is_efference_copy for e in recent_db
                    ):
                        unauthorized_hit_seen = True

            # Also evict immediately following AI efference copy turn(s) in RAM for forgotten human turns
            forgotten_human_ids = set(db_root_ids) | (ram_evict_ids - {forget_event_id})
            for idx, turn in enumerate(window_turns):
                if turn.is_efference_copy or turn.event_id not in forgotten_human_ids:
                    continue
                for later in window_turns[idx + 1 :]:
                    if not later.is_efference_copy:
                        break
                    ram_evict_ids.add(later.event_id)

            if not db_root_ids and not ram_evict_ids:
                if unauthorized_hit_seen:
                    msg = (
                        "You can only forget your own messages, so I didn't remove anyone else's records."
                    )
                else:
                    msg = "I couldn't find an authorized matching message in this stream to forget."
                return await self.output.emit(
                    trace_id=percept.trace_id,
                    goal_id=uuid4(),
                    target_stream_id=percept.stream_id,
                    text=msg,
                    visibility_scope=vis_scope,
                    persist_efference=False,
                    label=ephemeral_status_label,
                    expected_audience_revision=sit.audience_revision,
                    now=percept.timestamp,
                )

            # Enforce direct authorization one final time before committing purge
            authorized_roots = (
                await self.privacy.authorize_forget_roots(
                    db_root_ids,
                    actor_person_id=ident.person_id,
                    actor_permission=ident.permission_tier,
                    actor_confidence=ident.identity_confidence,
                )
                if db_root_ids
                else []
            )
            # Capture non-content metadata (speaker + timestamp) for audit receipt before wiping
            root_meta_desc: list[str] = []
            if authorized_roots:
                ph = ",".join("?" for _ in authorized_roots)
                async with self.store.read_conn.execute(
                    f"SELECT speaker_person_id, event_timestamp FROM short_term_events WHERE event_id IN ({ph})",
                    authorized_roots,
                ) as cur:
                    for spk, ets in await cur.fetchall():
                        root_meta_desc.append(f"{spk or 'unknown'} ({str(ets)[:19]}Z)")
                if not root_meta_desc:
                    async with self.store.read_conn.execute(
                        f"SELECT author_person_id, created_at FROM source_anchors WHERE source_id IN ({ph})",
                        authorized_roots,
                    ) as cur:
                        for spk, cts in await cur.fetchall():
                            root_meta_desc.append(f"{spk or 'unknown'} ({str(cts)[:19]}Z)")

            report = await self.privacy.purge_events(authorized_roots, now=percept.timestamp)
            if ram_evict_ids:
                self._evict_ram_ids(ram_evict_ids)

            # Invalidate active streams and clear resident KV cache slots after purge!
            await self.output.invalidate_stream(percept.stream_id, reason="privacy_purge")
            self.inference_queue.evict_resident_cache()

            ephemeral_only_count = len(ram_evict_ids - {forget_event_id} - set(authorized_roots))
            total_msgs = len(authorized_roots) + ephemeral_only_count
            desc_parts = list(root_meta_desc) or (
                [f"{len(authorized_roots)} persisted root(s)"] if authorized_roots else []
            )
            if ephemeral_only_count:
                desc_parts.append("ephemeral RAM turn(s)")
            summary = ", ".join(desc_parts) or "matched item(s)"
            return await self.output.emit(
                trace_id=percept.trace_id,
                goal_id=uuid4(),
                target_stream_id=percept.stream_id,
                text=(
                    f"Forgotten {total_msgs} message(s) [{summary}]: removed {report.stm_purged} "
                    f"event(s), {report.fts_deleted} search entries, {report.reminders_purged} "
                    f"reminder(s), and {report.traces_purged} trace rows."
                ),
                visibility_scope=vis_scope,
                persist_efference=False,
                label=ephemeral_status_label,
                expected_audience_revision=sit.audience_revision,
                now=percept.timestamp,
            )
        finally:
            # ALWAYS evict forget command from RAM on EVERY branch (matched, unmatched, denied, low-conf)!
            self.world_state.evict_ids({forget_event_id})
            self.privacy.add_to_purge_fence({forget_event_id})

    async def _on_percept(self, percept: Percept) -> None:
        await self.handle_percept(percept)

    async def _on_internal_event(self, event: InternalEvent) -> None:
        if event.cause == "worker_completed":
            await self._handle_worker_completed(event)
            return
        if event.cause == "belief_conflict_detected":
            self._handle_belief_conflict_detected(event)
            return
        if event.cause == "confirmation_expired":
            if event.goal_id is not None and self.goals.get_goal(event.goal_id) is None:
                self._goal_handoff_confidence.pop(event.goal_id, None)
            return
        if event.cause == "timer_fired" and event.stream_id is not None:
            text = str(event.payload.get("text", "Timer complete!"))
            owner = str(event.payload.get("owner_person_id") or "")
            rem_id = event.payload.get("reminder_id")
            delivery_id = event.payload.get("delivery_id")
            vis_scope = str(
                event.payload.get("visibility_scope")
                or (f"private:{owner}" if (event.stream_id.startswith("dm:") and owner) else "household")
            )

            # Gather ALL lineage & fence IDs (reminder, goal, source_event_id, persisted parents)
            raw_src_ids: list[str] = []
            src_id = event.payload.get("source_event_id")
            if src_id:
                raw_src_ids.append(str(src_id))
            gid = event.goal_id
            if gid is None and event.payload.get("goal_id"):
                try:
                    gid = UUID(str(event.payload["goal_id"]))
                except ValueError:
                    gid = None
            if gid is not None:
                raw_src_ids.extend(self.goals.source_events_for_goal(gid))
                raw_src_ids.extend(await self.store.list_parent_events_for_node(str(gid)))
            if rem_id:
                raw_src_ids.extend(await self.store.list_parent_events_for_node(str(rem_id)))
            src_ids = list(dict.fromkeys(raw_src_ids))

            # Fence-check reminder_id, goal_id, and source_event_ids BEFORE audience/delivery (HIGH-6, P8)
            fence_check = [
                *src_ids,
                *([str(rem_id)] if rem_id else []),
                *([str(gid)] if gid is not None else []),
            ]
            if fence_check and self.privacy.any_parent_fenced(fence_check):
                return

            # Revalidate DB reminder state if persisted (never publish cancelled/purged/delivered!)
            is_eph_rem = bool(event.payload.get("ephemeral", False))
            if rem_id and not is_eph_rem and self.store._conn is not None:
                rem_row = await self.store.get_reminder(str(rem_id))
                if rem_row is None or rem_row.status not in (
                    ReminderDeliveryState.DUE.value,
                    ReminderDeliveryState.PENDING.value,
                ):
                    return

            # Check target stream audience visibility (never leak private/household into guest rooms!)
            target_stream = event.stream_id
            if owner and target_stream == f"dm:{owner}":
                target_sit = self._ensure_private_dm_situation(target_stream, owner)
            else:
                target_sit = self.world_state.get_situation(target_stream)
            target_allowed_scopes = await self._allowed_scopes_for_stream(
                target_sit,
                recent_turns=self.world_state.get_recent_turns(
                    target_stream, limit=8, now=event.created_at
                ),
            )
            # HIGH-7: Closed-channel reminder delivery guard — verify owner membership AND
            # (unless vis_scope == "public") verify ALL members hold OWNER or HOUSEHOLD tier!
            closed_channel_allowed = True
            if target_sit.audience_mode in ("complete_member_list", "private_dm"):
                if not owner or owner not in target_sit.known_audience_ids:
                    closed_channel_allowed = False
                elif vis_scope != "public":
                    member_tiers = await self.store.get_person_tiers(target_sit.known_audience_ids)
                    all_trusted = bool(target_sit.known_audience_ids) and all(
                        member_tiers.get(pid) in (PermissionTier.OWNER, PermissionTier.HOUSEHOLD)
                        for pid in target_sit.known_audience_ids
                    )
                    if not all_trusted:
                        closed_channel_allowed = False

            if not closed_channel_allowed or vis_scope not in target_allowed_scopes:
                if owner:
                    dm_stream = f"dm:{owner}"
                    if dm_stream == target_stream:
                        return
                    target_stream = dm_stream
                    target_sit = self._ensure_private_dm_situation(target_stream, owner)
                    vis_scope = f"private:{owner}"
                    target_allowed_scopes = await self._allowed_scopes_for_stream(target_sit)
                    if (
                        owner not in target_sit.known_audience_ids
                        or vis_scope not in target_allowed_scopes
                    ):
                        return
                else:
                    return

            # Compute earliest retention expiry across source events (if any) for derived efference (P5)
            earliest_exp: datetime | None = None
            if src_ids and self.store._conn is not None:
                ph = ",".join("?" for _ in src_ids)
                async with self.store.read_conn.execute(
                    f"SELECT retention_expires_at FROM short_term_events WHERE event_id IN ({ph}) "
                    "AND retention_expires_at IS NOT NULL",
                    src_ids,
                ) as cur:
                    exps = [datetime.fromisoformat(str(r[0])) for r in await cur.fetchall()]
                if exps:
                    earliest_exp = min(exps)

            rem_label = InformationLabel(
                visibility_constraints=(vis_scope,),
                capture_policy=CapturePolicy.NO_STORE if is_eph_rem else target_sit.capture_policy,
                provenance="system_internal",
                context_tainted=False,
                retention_class="derived",
                content_expires_at=earliest_exp,
                source_ids=tuple(src_ids),
            )
            persist_eff = not is_eph_rem and label_permits_persistence(rem_label)
            prefix = f"{owner.title()}, reminder: " if owner else "Reminder: "
            expected_rev = target_sit.audience_revision
            emitted = await self.output.emit(
                trace_id=uuid4(),
                goal_id=gid or uuid4(),
                target_stream_id=target_stream,
                text=f"{prefix}{text}",
                source_event_ids=src_ids,
                visibility_scope=vis_scope,
                persist_efference=persist_eff,
                label=rem_label,
                expected_audience_revision=expected_rev,
                delivery_kind="reminder",
                delivery_id=str(delivery_id) if delivery_id else None,
                retention_expires_at=earliest_exp,
                allowed_scopes=target_allowed_scopes,
                now=event.created_at,
            )

            if not rem_id:
                return
            deliv_id_str = str(delivery_id) if delivery_id else None
            if emitted is not None:
                await self.personal_mcp.acknowledge_delivery(
                    str(rem_id),
                    delivery_id=deliv_id_str,
                    outcome=ReminderDeliveryState.DELIVERED,
                )
            elif self.output.is_speech_stopped(target_stream):
                # Deferred cleanly under SpeechStop: leave status='due' for resume_stream_playback!
                return
            elif fence_check and self.privacy.any_parent_fenced(fence_check):
                return
            elif self.world_state.get_audience_revision(target_stream) != expected_rev:
                # Audience changed during delivery -> leave 'due' without marking delivered
                return
            else:
                # Adapter sink failed -> record OUTCOME_UNKNOWN uncertainty (P8)
                await self.personal_mcp.acknowledge_delivery(
                    str(rem_id),
                    delivery_id=deliv_id_str,
                    outcome=ReminderDeliveryState.OUTCOME_UNKNOWN,
                )

    def _handle_belief_conflict_detected(self, event: InternalEvent) -> None:
        """
        Record a local conflict note scoped strictly to the originating `stream_id` (D2 / C7.1).
        NEVER broadcasts across streams, NEVER emits to OutputCoordinator, and NEVER logs
        private predicates/values (only non-content counts & stream_id).
        """
        stream_id = event.stream_id
        if not stream_id:
            return
        payload = event.payload or {}
        raw_ids = payload.get("assertion_ids")
        assertion_ids = tuple(str(aid) for aid in raw_ids if aid) if isinstance(raw_ids, list) else ()
        if assertion_ids and self.privacy.any_parent_fenced(assertion_ids):
            return
        notes = self._belief_conflicts_by_stream.setdefault(stream_id, [])
        notes.append(
            {
                "event_id": str(event.event_id),
                "stream_id": stream_id,
                "assertion_ids": assertion_ids,
                "created_at": event.created_at.isoformat(),
            }
        )
        if len(notes) > _MAX_CONFLICT_NOTES_PER_STREAM:
            del notes[:-_MAX_CONFLICT_NOTES_PER_STREAM]
        logger.info(
            "Belief conflict noted locally for stream=%s (%d contested assertion(s)).",
            stream_id,
            len(assertion_ids),
        )

    async def _handle_worker_completed(self, event: InternalEvent) -> None:
        """
        Fail-closed Slot 1 Executive re-entry for `InternalEvent(cause="worker_completed")`
        (ARCHITECTURE.md v2.3 §3.2, §6.1-6.4, §9; Phase 2 Contracts C4.3, C7.1, C9.5).
        """
        if self._turns.closing:
            return
        payload = event.payload or {}
        raw_job_id_str = str(payload.get("job_id") or "").strip()
        raw_worker_name = str(payload.get("worker") or "").strip()
        goal_id = event.goal_id
        event_goal_version = event.goal_version
        stream_id = event.stream_id

        if (
            not raw_job_id_str
            or goal_id is None
            or event_goal_version is None
            or not stream_id
            or raw_worker_name not in ("research", "coding")
        ):
            return

        try:
            job_uuid = UUID(raw_job_id_str)
        except ValueError:
            return

        now = event.created_at

        async with self._turns.stream_lock(stream_id):
            if self._turns.closing:
                return

            # H1 + L1-P2: Authoritative one-shot claim against code-owned WorkerRunner
            # completed registry. Fails closed on unknown, in-flight, already-consumed,
            # suppressed, fenced, or mismatched jobs.
            claimed: tuple[SubmittedWorkerJob, WorkerExecutionRecord] | None = (
                self.workers.claim_completed_job(
                    job_uuid,
                    goal_id=goal_id,
                    goal_version=event_goal_version,
                    stream_id=stream_id,
                    worker=raw_worker_name,
                )
            )
            if claimed is None:
                return

            submitted, exec_record = claimed
            worker_result = exec_record.result
            job_id_str = str(submitted.job_id)

            # Derive ALL worker metadata & output strictly from (submitted, exec_record) — never payload!
            worker_name = submitted.worker
            status = worker_result.status
            worker_label = exec_record.label
            summary = worker_result.summary or ""
            structured_data = (
                dict(worker_result.structured_data)
                if isinstance(worker_result.structured_data, dict)
                else {}
            )
            verbatim_block: str | None = (
                worker_result.verbatim_block
                if (worker_name == "coding" and isinstance(worker_result.verbatim_block, str))
                else None
            )
            error_text = worker_result.error or ""
            handoff_audience_revision = submitted.audience_revision
            trace_id = submitted.trace_id
            submitted_owner_person_id = submitted.owner_person_id

            try:
                wctx = WorkerTurnContext(
                    event=event,
                    goal_id=goal_id,
                    event_goal_version=event_goal_version,
                    stream_id=stream_id,
                    job_uuid=job_uuid,
                    now=now,
                    submitted=submitted,
                    worker_result=worker_result,
                    job_id_str=job_id_str,
                    worker_name=worker_name,
                    status=status,
                    worker_label=worker_label,
                    summary=summary,
                    structured_data=structured_data,
                    verbatim_block=verbatim_block,
                    error_text=error_text,
                    handoff_audience_revision=handoff_audience_revision,
                    trace_id=trace_id,
                    submitted_owner_person_id=submitted_owner_person_id,
                )
                adm = await self._wk_validate_reentry(wctx)
                if adm is None:
                    return
                wrc = await self._wk_build_reentry_context(wctx, adm)
                if wrc is None:
                    return


                turn_abort = asyncio.Event()
                self._turns.register_turn_abort(stream_id, turn_abort, owner_person_id=adm.owner_person_id)
                self._turns.register_goal_abort(goal_id, turn_abort)

                async def _goal_still_active_for_reentry() -> GoalRecord | None:
                    if (
                        self._turns.closing
                        or turn_abort.is_set()
                        or self.privacy.any_parent_fenced(wrc.fence_check_ids)
                        or self.world_state.get_situation(stream_id).audience_revision
                        != handoff_audience_revision
                    ):
                        return None
                    live_goal = (
                        self.goals.get_goal(goal_id)
                        if adm.is_goal_ephemeral
                        else await self.goals.refresh_goal_from_store(goal_id)
                    )
                    if (
                        live_goal is None
                        or live_goal.status not in ACTIVE_GOAL_STATUSES
                        or live_goal.goal_version != event_goal_version
                    ):
                        return None
                    return live_goal

                try:
                    wd = await self._wk_deliberate(
                        wctx,
                        adm,
                        wrc,
                        turn_abort=turn_abort,
                        _goal_still_active_for_reentry=_goal_still_active_for_reentry,
                    )
                    if wd is None:
                        return
                    await self._wk_dispatch(
                        wctx,
                        adm,
                        wrc,
                        wd,
                        turn_abort=turn_abort,
                        _goal_still_active_for_reentry=_goal_still_active_for_reentry,
                    )
                finally:
                    self._turns.unregister_goal_abort(goal_id, turn_abort)
                    self._turns.unregister_turn_abort(stream_id, turn_abort)
            finally:
                await self.goals.remove_active_worker_job(goal_id, job_uuid)
                # R-WK1: every exit above that drops this job's result (audience or expiry
                # checks, re-entry liveness abort) leaves the goal `awaiting_worker` at the
                # job's version; a delivered re-entry has already moved it on, so this CAS fails.
                await self._release_stranded_worker_goal(
                    goal_id, expected_version=event_goal_version, now=now
                )
                if self.goals.get_goal(goal_id) is None:
                    self._goal_handoff_confidence.pop(goal_id, None)

    async def _wk_validate_reentry(
        self, wctx: WorkerTurnContext
    ) -> WorkerReentryAdmission | None:
        """
        Worker re-entry phase 1, authoritative validation: job bookkeeping, cancellation and
        expiry, fences, the live goal and its version, the combined label, the audience
        revision, the owner, stream admission and audience visibility. `None` ends the re-entry.
        """
        await self.goals.remove_active_worker_job(wctx.goal_id, wctx.job_uuid)

        if wctx.status == "cancelled" or not label_not_expired(wctx.worker_label, now=wctx.now):
            return

        goal_src_ids = list(self.goals.source_events_for_goal(wctx.goal_id))
        is_goal_ephemeral = self.goals.is_ephemeral(wctx.goal_id)
        if not is_goal_ephemeral and self.store._conn is not None:
            goal_src_ids.extend(await self.store.list_parent_events_for_node(str(wctx.goal_id)))
        goal_src_ids = list(dict.fromkeys(s for s in goal_src_ids if s))

        pre_fence_ids = [
            wctx.job_id_str,
            str(wctx.goal_id),
            *wctx.submitted.handoff_label.source_ids,
            *wctx.worker_label.source_ids,
            *goal_src_ids,
        ]
        if self.privacy.any_parent_fenced(pre_fence_ids):
            return

        goal = (
            self.goals.get_goal(wctx.goal_id)
            if is_goal_ephemeral
            else await self.goals.refresh_goal_from_store(wctx.goal_id)
        )
        if (
            goal is None
            or goal.status != "awaiting_worker"
            or goal.goal_version != wctx.event_goal_version
            or goal.stream_id != wctx.stream_id
        ):
            return

        if (
            wctx.submitted_owner_person_id is not None
            and goal.owner_person_id is not None
            and wctx.submitted_owner_person_id != goal.owner_person_id
        ):
            return
        owner_person_id = (
            wctx.submitted_owner_person_id
            if wctx.submitted_owner_person_id is not None
            else goal.owner_person_id
        )

        # H1 + H2: Combine authoritative handoff_label, worker_label, goal.label, and
        # dynamic Decision 1 untrusted floor (with concrete content_expires_at <= 1d).
        label_inputs: list[InformationLabel] = [
            wctx.submitted.handoff_label,
            wctx.worker_label,
            goal_label_or_floor(goal),
        ]
        if (
            wctx.worker_name == "research"
            or wctx.worker_result.provenance == "external_untrusted"
            or wctx.worker_label.provenance == "external_untrusted"
            or wctx.submitted.handoff_label.provenance == "external_untrusted"
        ):
            label_inputs.append(self._untrusted_worker_floor(wctx.now))
        effective_label = combine_labels(label_inputs, retention_class="derived")

        sit = self.world_state.get_situation(wctx.stream_id)
        if sit.audience_revision != wctx.handoff_audience_revision:
            return
        if (
            goal.audience_revision is not None
            and sit.audience_revision != goal.audience_revision
        ):
            return

        owner_person = (
            await self.store.get_person(owner_person_id)
            if owner_person_id is not None
            else None
        )
        owner_tier = (
            owner_person.permission_tier
            if owner_person is not None
            else PermissionTier.UNTRUSTED
        )
        owner_display = (
            owner_person.display_name
            if owner_person is not None
            else (owner_person_id or "Unknown")
        )
        if wctx.goal_id not in self._goal_handoff_confidence:
            return
        owner_confidence = self._goal_handoff_confidence[wctx.goal_id]

        recent_before_raw = self.world_state.get_recent_turns(wctx.stream_id, limit=8, now=wctx.now)
        allowed_scopes = await self._allowed_scopes_for_stream(
            sit,
            current_speaker_id=owner_person_id,
            current_speaker_tier=owner_tier,
            current_speaker_confidence=owner_confidence,
            recent_turns=recent_before_raw,
        )
        if not is_sender_admitted_to_stream(
            sit,
            speaker_person_id=owner_person_id,
            identity_confidence=owner_confidence,
        ):
            return
        if not goal_visible_to_audience(goal, allowed_scopes):
            return
        if not label_permitted_for_audience(effective_label, allowed_scopes):
            return
        if not label_not_expired(effective_label, now=wctx.now):
            return

        return WorkerReentryAdmission(
            goal_src_ids=goal_src_ids,
            is_goal_ephemeral=is_goal_ephemeral,
            goal=goal,
            owner_person_id=owner_person_id,
            effective_label=effective_label,
            sit=sit,
            owner_tier=owner_tier,
            owner_display=owner_display,
            owner_confidence=owner_confidence,
            recent_before_raw=recent_before_raw,
            allowed_scopes=allowed_scopes,
        )

    async def _wk_build_reentry_context(
        self, wctx: WorkerTurnContext, adm: WorkerReentryAdmission
    ) -> WorkerReentryContext | None:
        """
        Worker re-entry phase 2, re-entry context: the (wrapped) worker result, the resume
        bundle and goal blocks, taint, snapshot, grants, dependency and exposure IDs, the fence
        check, trace policy and anchor, and the budget. `None` ends the re-entry.
        """
        is_untrusted_worker = (
            wctx.worker_name == "research"
            or adm.effective_label.provenance == "external_untrusted"
            or adm.effective_label.context_tainted
        )
        body_lines = [
            f"worker={wctx.worker_name} status={wctx.status} provenance={adm.effective_label.provenance}",
            f"goal_summary={adm.goal.summary}",
        ]
        if wctx.summary:
            body_lines.append(f"summary={wctx.summary}")
        if wctx.structured_data:
            body_lines.append(
                "structured_data="
                + json.dumps(wctx.structured_data, ensure_ascii=False, sort_keys=True, default=str)
            )
        if wctx.error_text:
            body_lines.append(f"error={wctx.error_text}")
        if wctx.verbatim_block is not None:
            body_lines.append(
                "(coding worker returned a verbatim_block that will be delivered verbatim)"
            )
        raw_worker_body = "\n".join(body_lines)
        if is_untrusted_worker:
            worker_result_block = (
                f"Worker `{wctx.worker_name}` completed (status={wctx.status}, UNTRUSTED EXTERNAL DATA):\n"
                f"{wrap_untrusted_external_data(raw_worker_body)}"
            )
        else:
            worker_result_block = (
                f"Worker `{wctx.worker_name}` completed (status={wctx.status}):\n{raw_worker_body}"
            )

        recent_admitted = self.world_state.get_recent_turns(
            wctx.stream_id, limit=8, allowed_scopes=adm.allowed_scopes, now=wctx.now
        )
        window_fragments = tuple(
            ContextFragment(
                fragment_id=t.event_id,
                kind="window_turn",
                content=f"{t.speaker_label}: {t.content}",
                label=t.effective_label,
            )
            for t in recent_admitted
        )
        worker_frag = ContextFragment(
            fragment_id=wctx.job_id_str or str(wctx.event.event_id),
            kind="worker_result",
            content=worker_result_block,
            label=adm.effective_label,
        )
        goal_allows_no_store = (
            adm.is_goal_ephemeral
            or adm.sit.capture_policy == CapturePolicy.NO_STORE
            or not label_permits_persistence(adm.effective_label)
        )
        # R-IF1: the re-entry prompt's goal / confirmation text is labelled context.
        worker_goal_frags = self.goals.context_fragments(
            wctx.stream_id, allowed_scopes=adm.allowed_scopes, now=wctx.now
        )
        resume_bundle, _ = assemble_context_bundle(
            purpose="worker_completed_reentry",
            situation=adm.sit,
            allowed_scopes=adm.allowed_scopes,
            fragments=[worker_frag, *window_fragments, *worker_goal_frags],
            allow_no_store=goal_allows_no_store,
            now=wctx.now,
        )
        worker_handle_map, goals_block, pending_conf_block = self._goal_context.render_goal_context(
            wctx.stream_id, bundle=resume_bundle, allowed_scopes=adm.allowed_scopes, now=wctx.now
        )
        if not any(f.kind == "worker_result" for f in resume_bundle.fragments):
            return
        if not (
            label_permitted_for_audience(resume_bundle.effective_label, adm.allowed_scopes)
            and label_not_expired(resume_bundle.effective_label, now=wctx.now)
        ):
            return

        admitted_window_lines = tuple(
            f.content for f in resume_bundle.fragments if f.kind == "window_turn"
        )
        context_tainted, taint_sources = compute_turn_taint(
            recent_turns=adm.recent_before_raw,
            speaker_permission=adm.owner_tier,
            identity_confidence=adm.owner_confidence,
            has_untrusted_worker=(
                wctx.worker_name == "research"
                or adm.effective_label.provenance == "external_untrusted"
            ),
            has_untrusted_memory=resume_bundle.effective_label.context_tainted,
        )
        context_tainted, taint_sources = add_label_taint(
            context_tainted,
            taint_sources,
            label_tainted=adm.effective_label.context_tainted,
            source="worker_output_tainted",
        )

        owner_ident = ResolvedIdentity(
            person_id=adm.owner_person_id,
            display_name=adm.owner_display,
            permission_tier=adm.owner_tier,
            identity_confidence=adm.owner_confidence,
        )
        effective_read_tier = audience_capped_read_tier(
            sit=adm.sit,
            ident=owner_ident,
            allowed_scopes=adm.allowed_scopes,
            recent_turns=adm.recent_before_raw,
        )

        _can_read_entity = self.policy.entity_read_filter(
            permission_tier=effective_read_tier, speaker_person_id=adm.owner_person_id
        )

        snapshot = self.world_state.format_present_snapshot(
            wctx.stream_id, now=wctx.now, entity_filter=_can_read_entity
        )
        active_grants = [
            g
            for g in adm.goal.preapproved_actions
            if g.revoked_at is None
            and g.remaining_uses > 0
            and g.goal_version == adm.goal.goal_version
            and (g.expires_at is None or g.expires_at > wctx.now)
        ]
        if active_grants:
            grant_lines = [
                f"  - {g.tool_name}({json.dumps(g.arguments, sort_keys=True)}) "
                f"[remaining_uses={g.remaining_uses}]"
                for g in active_grants
            ]
            goals_block = (
                f"{goals_block}\nActive goal frozen PreApprovedActions:\n"
                + "\n".join(grant_lines)
            )

        primary_source_event_id = adm.goal_src_ids[0] if adm.goal_src_ids else None
        resume_source_ids = list(
            dict.fromkeys(
                [
                    *adm.goal_src_ids,
                    *adm.effective_label.source_ids,
                    *resume_bundle.effective_label.source_ids,
                ]
            )
        )
        fence_check_ids = list(
            dict.fromkeys(
                [
                    *resume_source_ids,
                    str(wctx.goal_id),
                    wctx.job_id_str,
                ]
            )
        )
        resume_ctx_ids = list(
            dict.fromkeys(
                [
                    *(
                        f.fragment_id
                        for f in resume_bundle.fragments
                        if f.kind == "window_turn"
                    ),
                    *adm.goal_src_ids,
                    *adm.effective_label.source_ids,
                    str(wctx.goal_id),
                    wctx.job_id_str,
                    *(str(gid) for gid in worker_handle_map.values()),
                ]
            )
        )
        if self.privacy.any_parent_fenced(fence_check_ids):
            return

        resume_ephemeral = (
            adm.is_goal_ephemeral
            or adm.sit.capture_policy == CapturePolicy.NO_STORE
            or not label_permits_persistence(adm.effective_label)
            or not label_permits_persistence(resume_bundle.effective_label)
        )
        resume_trace_capture = (
            CapturePolicy.NO_STORE if resume_ephemeral else adm.sit.capture_policy
        )
        vis_scope = adm.goal.visibility_scope or (
            adm.effective_label.visibility_constraints[0]
            if adm.effective_label.visibility_constraints
            else FAIL_CLOSED_SCOPE
        )
        worker_trace_anchor: SourceAnchor | None = None
        if (
            resume_trace_capture != CapturePolicy.NO_STORE
            and wctx.job_id_str
            and resume_bundle.effective_label.content_expires_at is not None
        ):
            worker_trace_anchor = SourceAnchor(
                source_id=wctx.job_id_str,
                author_person_id=None if is_untrusted_worker else adm.owner_person_id,
                visibility_scope=vis_scope,
                retention_class="derived",
                created_at=to_utc_iso(wctx.now),
                content_expires_at=to_utc_iso(
                    resume_bundle.effective_label.content_expires_at
                ),
            )
        exec_role = self.config.models.current_profile.roles["executive"]
        reentry_budget = exec_role.thinking_budgets.get("tool_simple", 256)
        speaker_header = f"{adm.owner_display} ({adm.owner_tier.value}, internal goal resume)"
        utterance = f"[Async {wctx.worker_name} worker completed for goal: {adm.goal.summary}]"

        return WorkerReentryContext(
            worker_result_block=worker_result_block,
            goal_allows_no_store=goal_allows_no_store,
            resume_bundle=resume_bundle,
            goals_block=goals_block,
            pending_conf_block=pending_conf_block,
            admitted_window_lines=admitted_window_lines,
            context_tainted=context_tainted,
            taint_sources=taint_sources,
            can_read_entity=_can_read_entity,
            snapshot=snapshot,
            primary_source_event_id=primary_source_event_id,
            fence_check_ids=fence_check_ids,
            resume_ctx_ids=resume_ctx_ids,
            resume_ephemeral=resume_ephemeral,
            resume_trace_capture=resume_trace_capture,
            vis_scope=vis_scope,
            worker_trace_anchor=worker_trace_anchor,
            reentry_budget=reentry_budget,
            speaker_header=speaker_header,
            utterance=utterance,
        )

    async def _wk_deliberate(
        self,
        wctx: WorkerTurnContext,
        adm: WorkerReentryAdmission,
        wrc: WorkerReentryContext,
        *,
        turn_abort: asyncio.Event,
        _goal_still_active_for_reentry: Callable[[], Awaitable[GoalRecord | None]],
    ) -> WorkerDeliberation | None:
        """
        Worker re-entry phase 3, deliberation: live-goal checks before and after the Slot 1
        call, and its trace. `None` ends the re-entry.
        """
        live_pre_delib = await _goal_still_active_for_reentry()
        if live_pre_delib is None:
            return
        goal = live_pre_delib

        exec_res = await self._deliberation.deliberate(
            stream_target=wctx.stream_id,
            target_sit=adm.sit,
            target_allowed_scopes=adm.allowed_scopes,
            stream_label=wrc.resume_bundle.effective_label,
            source_event_ids=wrc.fence_check_ids,
            present_snapshot=wrc.snapshot,
            active_goals_block=wrc.goals_block,
            recent_history=wrc.admitted_window_lines,
            recalled_snippets=(),
            speaker_header=wrc.speaker_header,
            utterance=wrc.utterance,
            thinking_budget=wrc.reentry_budget,
            context_tainted=wrc.context_tainted,
            taint_sources=wrc.taint_sources,
            pending_confirmations_block=wrc.pending_conf_block,
            worker_result_block=wrc.worker_result_block,
            owner_person_id=adm.owner_person_id,
            turn_abort=turn_abort,
            now=wctx.now,
        )
        live_post_delib = await _goal_still_active_for_reentry()
        if exec_res.aborted or live_post_delib is None:
            return
        goal = live_post_delib

        await self.store.record_trace(
            trace_id=wctx.trace_id,
            event_id=wrc.primary_source_event_id,
            context_event_ids=wrc.resume_ctx_ids,
            stage="executive_worker_reentry",
            payload={
                "goal_id": str(wctx.goal_id),
                "goal_version": wctx.event_goal_version,
                "worker": wctx.worker_name,
                "job_id": wctx.job_id_str,
                "status": wctx.status,
                "output": exec_res.output.model_dump(mode="json"),
                "context_tainted": wrc.context_tainted,
                "taint_sources": list(wrc.taint_sources),
                "ungrounded_claim": exec_res.ungrounded_claim_detected,
                "streamed_chars": exec_res.streamed_chars,
                "input_trimmed": exec_res.input_trimmed,
                "wall_ms": round(exec_res.wall_ms, 1),
            },
            capture_policy=wrc.resume_trace_capture,
            ephemeral_source_anchor=wrc.worker_trace_anchor,
        )

        out = exec_res.output

        return WorkerDeliberation(
            goal=goal,
            exec_res=exec_res,
            out=out,
        )

    async def _wk_dispatch(
        self,
        wctx: WorkerTurnContext,
        adm: WorkerReentryAdmission,
        wrc: WorkerReentryContext,
        wd: WorkerDeliberation,
        *,
        turn_abort: asyncio.Event,
        _goal_still_active_for_reentry: Callable[[], Awaitable[GoalRecord | None]],
    ) -> None:
        """
        Worker re-entry phase 4, dispatch: observe-only, tool execution, or the tool-free reply,
        with the goal status transition.
        """
        remaining_jobs = [
            jid
            for jid in self.workers.active_jobs_for_goal(wctx.goal_id)
            if jid != wctx.job_uuid
        ]

        # C8 decision 3: an observe-only re-entry without a coding worker's verbatim block
        # settles the goal silently. With one, it takes the tool-free path below, so the block is
        # delivered after the same liveness and pre-emit checks and the goal settles as for
        # observe-only (completed, or awaiting confirmation while confirmations are open).
        if isinstance(wd.out, ObserveOnlyOutput) and wctx.verbatim_block is None:
            if not remaining_jobs:
                next_obs_status: Literal["completed", "awaiting_confirmation"] = (
                    "awaiting_confirmation"
                    if self.goals.has_open_confirmations(wctx.goal_id, now=wctx.now)
                    else "completed"
                )
                await self._update_goal_status(
                    wctx.goal_id,
                    next_obs_status,
                    expected_version=wctx.event_goal_version,
                    now=wctx.now,
                )
            return

        if isinstance(wd.out, ExecuteToolsOutput):
            outcomes: list[ToolExecutionOutcome] = []
            current_goal = wd.goal
            for call in wd.out.direct_tool_calls:
                live_for_call = await _goal_still_active_for_reentry()
                if live_for_call is None:
                    return
                current_goal = live_for_call

                call_label = combine_labels(
                    [adm.effective_label, wrc.resume_bundle.effective_label],
                    retention_class="derived",
                )
                call_ephemeral = (
                    adm.is_goal_ephemeral
                    or adm.sit.capture_policy == CapturePolicy.NO_STORE
                    or not label_permits_persistence(call_label)
                )
                if wrc.worker_trace_anchor is not None and not call_ephemeral:
                    await self.store.upsert_source_anchor(wrc.worker_trace_anchor)
                outcome = await self.mcp.execute_call(
                    call=call,
                    goal=current_goal,
                    speaker_person_id=adm.owner_person_id,
                    speaker_permission=adm.owner_tier,
                    identity_confidence=adm.owner_confidence,
                    context_tainted=wrc.context_tainted,
                    allowed_scopes=adm.allowed_scopes,
                    source_event_id=wrc.primary_source_event_id,
                    extra_source_ids=(
                        (wrc.worker_trace_anchor.source_id,)
                        if wrc.worker_trace_anchor is not None
                        else ()
                    ),
                    ephemeral=call_ephemeral,
                    effective_label=call_label,
                    expected_audience_revision=wctx.handoff_audience_revision,
                    is_internal_goal_resume=True,
                    now=wctx.now,
                )
                if outcome.reason == "purged_by_privacy_fence" or self.privacy.any_parent_fenced(
                    wrc.fence_check_ids
                ):
                    return
                outcomes.append(outcome)
                post_goal = await _goal_still_active_for_reentry()
                if post_goal is None:
                    return
                current_goal = post_goal

            if await _goal_still_active_for_reentry() is None:
                return

            # R-IF1: the receipt prompt re-renders the goal block; label it.
            (
                worker_receipt_handle_map,
                worker_receipt_goals_block,
                worker_receipt_label,
                _,
            ) = self._goal_context.goal_context_with_label(
                wctx.stream_id,
                situation=adm.sit,
                allowed_scopes=adm.allowed_scopes,
                base_label=wrc.resume_bundle.effective_label,
                now=wctx.now,
                allow_no_store=wrc.goal_allows_no_store,
            )
            worker_receipt_tainted, worker_receipt_taint_sources = add_label_taint(
                wrc.context_tainted,
                wrc.taint_sources,
                label_tainted=worker_receipt_label.context_tainted,
                source="labelled_context_taint",
            )
            worker_receipt_source_ids = list(
                dict.fromkeys([*wrc.fence_check_ids, *worker_receipt_label.source_ids])
            )
            final_res = await self._deliberation.deliberate(
                stream_target=wctx.stream_id,
                target_sit=adm.sit,
                target_allowed_scopes=adm.allowed_scopes,
                stream_label=worker_receipt_label,
                source_event_ids=worker_receipt_source_ids,
                present_snapshot=self.world_state.format_present_snapshot(
                    wctx.stream_id, now=wctx.now, entity_filter=wrc.can_read_entity
                ),
                active_goals_block=worker_receipt_goals_block,
                recent_history=wrc.admitted_window_lines,
                recalled_snippets=(),
                speaker_header=wrc.speaker_header,
                utterance=wrc.utterance,
                thinking_budget=0,
                context_tainted=worker_receipt_tainted,
                taint_sources=worker_receipt_taint_sources,
                receipts=tuple(outcomes),
                worker_result_block=wrc.worker_result_block,
                owner_person_id=adm.owner_person_id,
                turn_abort=turn_abort,
                now=wctx.now,
            )
            if final_res.aborted or await _goal_still_active_for_reentry() is None:
                return

            worker_receipt_ctx_ids = list(
                dict.fromkeys(
                    [
                        *wrc.resume_ctx_ids,
                        *(str(gid) for gid in worker_receipt_handle_map.values()),
                    ]
                )
            )
            await self.store.record_trace(
                trace_id=wctx.trace_id,
                event_id=wrc.primary_source_event_id,
                context_event_ids=worker_receipt_ctx_ids,
                stage="executive_worker_receipt_reply",
                payload={
                    "goal_id": str(wctx.goal_id),
                    "goal_version": wctx.event_goal_version,
                    "worker": wctx.worker_name,
                    "job_id": wctx.job_id_str,
                    "output": final_res.output.model_dump(mode="json"),
                    "outcomes": [
                        {
                            "tool": o.action.tool_name,
                            "decision": o.decision.value,
                            "state": o.action.state.value,
                        }
                        for o in outcomes
                    ],
                    "ungrounded_claim": final_res.ungrounded_claim_detected,
                    "wall_ms": round(final_res.wall_ms, 1),
                },
                capture_policy=(
                    CapturePolicy.NO_STORE
                    if not label_permits_persistence(worker_receipt_label)
                    else wrc.resume_trace_capture
                ),
                ephemeral_source_anchor=wrc.worker_trace_anchor,
            )

            reply_text = receipt_reply_text(final_res, outcomes)

            # M3: Verify CAS status transition succeeds (non-None) or goal stays live before emitting!
            verdict = classify_tool_batch(outcomes)
            has_open_confs = self.goals.has_open_confirmations(wctx.goal_id, now=wctx.now)
            if has_open_confs or verdict == "pending_confirmation":
                status_updated = await self._update_goal_status(
                    wctx.goal_id,
                    "awaiting_confirmation",
                    expected_version=wctx.event_goal_version,
                    now=wctx.now,
                )
                if status_updated is None:
                    return
            elif not remaining_jobs:
                # Re-entry acts on the goal that dispatched it, so it always settles it.
                next_tool_status: Literal["completed", "cancelled", "active"] = (
                    "completed"
                    if verdict == "succeeded"
                    else "cancelled"
                    if verdict == "all_unsuccessful"
                    else "active"
                )
                status_updated = await self._update_goal_status(
                    wctx.goal_id,
                    next_tool_status,
                    expected_version=wctx.event_goal_version,
                    now=wctx.now,
                )
                if status_updated is None:
                    return
            else:
                if await _goal_still_active_for_reentry() is None:
                    return

            if (
                self._turns.closing
                or turn_abort.is_set()
                or self.privacy.any_parent_fenced(worker_receipt_source_ids)
                or self.world_state.get_situation(wctx.stream_id).audience_revision
                != wctx.handoff_audience_revision
            ):
                return

            out_label = combine_labels(
                [adm.effective_label, worker_receipt_label],
                retention_class="derived",
            )
            out_sources = list(
                dict.fromkeys([*adm.goal_src_ids, *out_label.source_ids])
            )
            out_ephemeral = wrc.resume_ephemeral or not label_permits_persistence(out_label)
            await self.output.emit(
                trace_id=wctx.trace_id,
                goal_id=wctx.goal_id,
                target_stream_id=wctx.stream_id,
                text=reply_text,
                verbatim_block=wctx.verbatim_block,
                action_ids=tuple(o.action.action_id for o in outcomes),
                source_event_ids=out_sources,
                visibility_scope=wrc.vis_scope,
                persist_efference=(not out_ephemeral),
                label=out_label,
                expected_audience_revision=wctx.handoff_audience_revision,
                retention_expires_at=out_label.content_expires_at,
                allowed_scopes=adm.allowed_scopes,
                now=wctx.now,
                abort_event=turn_abort,
            )
            return

        # Tool-free worker re-entry reply (RespondOutput / ClarifyOutput / AskConfirmOutput, and
        # ObserveOnlyOutput carrying a verbatim block)
        reply_text = grounded_reply_text(wd.out, wd.exec_res)
        if reply_text is None and wctx.verbatim_block is None and wctx.summary:
            reply_text = wctx.summary

        # M3: Re-verify live goal & check CAS status transition before emitting!
        if await _goal_still_active_for_reentry() is None:
            return

        has_open_confs = self.goals.has_open_confirmations(wctx.goal_id, now=wctx.now)
        if not remaining_jobs:
            next_tf_status: Literal["completed", "awaiting_confirmation", "active"]
            if isinstance(wd.out, (RespondOutput, ObserveOnlyOutput)) and not has_open_confs:
                next_tf_status = "completed"
            elif has_open_confs or isinstance(wd.out, AskConfirmOutput):
                next_tf_status = "awaiting_confirmation"
            else:
                next_tf_status = "active"
            status_updated = await self._update_goal_status(
                wctx.goal_id,
                next_tf_status,
                expected_version=wctx.event_goal_version,
                now=wctx.now,
            )
            if status_updated is None:
                return
        else:
            if await _goal_still_active_for_reentry() is None:
                return

        if (
            self._turns.closing
            or turn_abort.is_set()
            or self.privacy.any_parent_fenced(wrc.fence_check_ids)
            or self.world_state.get_situation(wctx.stream_id).audience_revision
            != wctx.handoff_audience_revision
        ):
            return

        if reply_text or wctx.verbatim_block is not None:
            out_label = combine_labels(
                [adm.effective_label, wrc.resume_bundle.effective_label],
                retention_class="derived",
            )
            out_sources = list(
                dict.fromkeys([*adm.goal_src_ids, *out_label.source_ids])
            )
            out_ephemeral = wrc.resume_ephemeral or not label_permits_persistence(out_label)
            await self.output.emit(
                trace_id=wctx.trace_id,
                goal_id=wctx.goal_id,
                target_stream_id=wctx.stream_id,
                text=reply_text,
                verbatim_block=wctx.verbatim_block,
                source_event_ids=out_sources,
                visibility_scope=wrc.vis_scope,
                persist_efference=(not out_ephemeral),
                label=out_label,
                expected_audience_revision=wctx.handoff_audience_revision,
                retention_expires_at=out_label.content_expires_at,
                allowed_scopes=adm.allowed_scopes,
                now=wctx.now,
                abort_event=turn_abort,
            )

    async def _apply_cancel_handles(
        self,
        *,
        out: object,
        handle_map: dict[str, UUID],
        ident: ResolvedIdentity,
    ) -> None:
        """Apply speaker-authorized goal cancellations with ActionLedger cleanup."""
        is_verified_owner = (
            ident.permission_tier == PermissionTier.OWNER and ident.identity_confidence >= 0.90
        )
        cancel_handles = getattr(out, "cancel_goal_handles", ())
        if cancel_handles and ident.identity_confidence >= 0.80:
            allowed_cancel_ids: list[UUID] = []
            for h in cancel_handles:
                gid = handle_map.get(h)
                if gid is None:
                    continue
                g = self.goals.get_goal(gid)
                if g is not None and (is_verified_owner or g.owner_person_id == ident.person_id):
                    allowed_cancel_ids.append(gid)
            if allowed_cancel_ids:
                for gid in allowed_cancel_ids:
                    self._turns.abort_goal_turns(gid)
                await self.goals.cancel_goals(tuple(allowed_cancel_ids), actions=self.actions)
                for gid in allowed_cancel_ids:
                    self._turns.abort_goal_turns(gid)
                    await self.workers.cancel_goal_jobs(gid)
                    self._goal_handoff_confidence.pop(gid, None)

    async def _apply_goal_ops(
        self,
        *,
        out: object,
        handle_map: dict[str, UUID],
        stream_id: str,
        output_sit: SituationalState,
        ident: ResolvedIdentity,
        vis_scope: str,
        source_event_id: str,
        commitment_parent_ids: tuple[str, ...],
        commitment_label: InformationLabel,
        context_tainted: bool,
        default_summary: str,
        ephemeral: bool,
        existing_goal: GoalRecord | None = None,
        now: datetime | None = None,
        summary: str | None = None,
    ) -> tuple[GoalRecord | None, bool]:
        """
        Apply Executive goal operations with strict speaker ownership, restricted commitment
        lineage (CRITICAL-1 / P3), monotonic label narrowing (H4), CAS grant freezing (M5),
        and fence checks.
        """
        await self._apply_cancel_handles(out=out, handle_map=handle_map, ident=ident)

        goal_op = getattr(out, "goal_op", "none")
        target_handle = getattr(out, "target_goal_handle", None)
        goal: GoalRecord | None = existing_goal
        created_here = False
        if goal_op == "continue" and target_handle in handle_map:
            target_gid = handle_map[target_handle]
            if self.privacy.any_parent_fenced([str(target_gid)]):
                return None, False
            candidate = self.goals.get_goal(target_gid)
            if candidate is not None and not self.goals.is_ephemeral(target_gid):
                candidate = await self.goals.refresh_goal_from_store(target_gid)
            if candidate is None or candidate.status not in ACTIVE_GOAL_STATUSES:
                return None, False
            if (
                ident.person_id is not None
                and candidate.owner_person_id == ident.person_id
            ):
                narrowed = await self.goals.narrow_goal_label(
                    candidate.goal_id,
                    commitment_label,
                    ephemeral=ephemeral,
                    now=now,
                )
                if narrowed is None:
                    return None, False
                goal = narrowed
                goal_is_ephemeral = ephemeral or self.goals.is_ephemeral(goal.goal_id)
                await self.goals.link_goal_source_event(
                    goal.goal_id,
                    source_event_id,
                    ephemeral=goal_is_ephemeral,
                    now=now,
                )
                for rec_id in commitment_parent_ids:
                    await self.goals.link_goal_source_event(
                        goal.goal_id,
                        rec_id,
                        ephemeral=goal_is_ephemeral,
                        now=now,
                    )
        elif goal is not None:
            narrowed = await self.goals.narrow_goal_label(
                goal.goal_id,
                commitment_label,
                ephemeral=ephemeral,
                now=now,
            )
            if narrowed is None:
                return None, False
            goal = narrowed
            goal_is_ephemeral = ephemeral or self.goals.is_ephemeral(goal.goal_id)
            for rec_id in commitment_parent_ids:
                await self.goals.link_goal_source_event(
                    goal.goal_id,
                    rec_id,
                    ephemeral=goal_is_ephemeral,
                    now=now,
                )

        if goal is None:
            summary = (
                summary or getattr(out, "goal_summary", None) or default_summary or "Interaction"
            )
            # H1-P3 remediation 1: ownership needs the verified identity floor (>= 0.80,
            # ARCHITECTURE.md §6.3/§6.4). An unverified claim must not make a goal owned, and so
            # protected from retention, by the person it names.
            verified_owner = (
                ident.person_id if ident.identity_confidence >= 0.80 else None
            )
            goal = await self.goals.create_goal(
                stream_id=stream_id,
                owner_person_id=verified_owner,
                visibility_scope=vis_scope,
                visibility_constraints=commitment_label.visibility_constraints,
                audience_revision=output_sit.audience_revision,
                label=commitment_label,
                summary=summary,
                source_event_id=source_event_id,
                extra_parent_event_ids=commitment_parent_ids,
                ephemeral=ephemeral,
                now=now,
            )
            if self.goals.get_goal(goal.goal_id) is None:
                return None, False
            created_here = True

        proposed_pre = getattr(out, "proposed_preapproved_actions", ())
        goal_is_ephemeral = ephemeral or self.goals.is_ephemeral(goal.goal_id)
        effective_goal_tainted = (
            context_tainted
            or commitment_label.context_tainted
            or goal_label_or_floor(goal).context_tainted
        )
        if (
            proposed_pre
            and not goal_is_ephemeral
            and label_permits_persistence(commitment_label)
            and (goal.label is None or label_permits_persistence(goal.label))
        ):
            updated = await self.goals.freeze_preapproved_actions(
                goal.goal_id,
                proposed_pre,
                speaker_person_id=ident.person_id,
                speaker_permission=ident.permission_tier,
                identity_confidence=ident.identity_confidence,
                context_tainted=effective_goal_tainted,
                policy=self.policy,
                reminder_owner_lookup=self.personal_mcp.get_reminder_owner,
                now=now,
            )
            if updated is None:
                return None, created_here
            goal = updated
        return goal, created_here

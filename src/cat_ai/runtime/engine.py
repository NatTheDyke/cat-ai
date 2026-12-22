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
import logging
from collections.abc import Awaitable, Callable, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, Self
from uuid import UUID, uuid4

from cat_ai.bus.event_bus import EventBus
from cat_ai.config import AppConfig
from cat_ai.executive.actions import ActionLedger
from cat_ai.executive.goals import (
    GoalManager,
)
from cat_ai.executive.planner import (
    ExecutiveFunction,
)
from cat_ai.mcp.builtin_servers.personal import PersonalMcpServer, ReminderEntry
from cat_ai.mcp.builtin_servers.virtual_home import VirtualHomeMcpServer
from cat_ai.mcp.registry import MCPRegistry
from cat_ai.memory.consolidator import ConsolidationDaemon
from cat_ai.memory.merger import (
    MemoryMerger,
)
from cat_ai.memory.privacy import PrivacyManager, PurgeReport
from cat_ai.memory.sqlite_store import SqliteCognitiveStore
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
from cat_ai.runtime.forget_flow import ForgetFlow
from cat_ai.runtime.goal_context import GoalContextRenderer
from cat_ai.runtime.goal_ops import GoalOps
from cat_ai.runtime.inference_queue import (
    InferenceQueue,
    SlotReleaseChecker,
)
from cat_ai.runtime.llama_client import LlamaServerClient
from cat_ai.runtime.perception_turn import PerceptionTurn, is_forget_candidate
from cat_ai.runtime.private_watch_lane import PrivateWatchLane, ensure_private_dm_situation
from cat_ai.runtime.resource_allocator import InterruptionCause, PriorityResourceAllocator
from cat_ai.runtime.stance_handlers import StanceHandlers, grounded_reply_text
from cat_ai.runtime.turn_control import TurnControl
from cat_ai.runtime.turn_types import (
    CONTINUE_TURN,
    ExecutiveContext,
    PerceptionResult,
    TurnContext,
    TurnState,
)
from cat_ai.runtime.wiring import build_engine_components
from cat_ai.runtime.worker_reentry import WorkerReentry
from cat_ai.schemas.common import (
    CapturePolicy,
    ContextBundle,
    ContextFragment,
    IdentityBasis,
    InformationLabel,
    PermissionTier,
    ReminderDeliveryState,
)
from cat_ai.schemas.executive import (
    OutgoingAction,
)
from cat_ai.schemas.perception import FullParseLLMOutput, InternalEvent, Percept
from cat_ai.schemas.state import SituationalState, WatchItem
from cat_ai.security.commitment_labels import commitment_storage_label
from cat_ai.security.context_assembler import (
    combine_labels,
    label_not_expired,
    label_permits_persistence,
    owner_scoped_observation_label,
)
from cat_ai.security.efference_labels import compute_efference_label
from cat_ai.security.policy import (
    SecurityPolicyEngine,
    evaluate_stream_scopes,
    is_sender_admitted_for_turn,
)
from cat_ai.state.attention_agenda import AttentionAgendaManager
from cat_ai.state.world_state import WindowTurn, WorldStateManager
from cat_ai.workers import (
    CodingWorker,
    ResearchWorker,
    WorkerRunner,
    WorkerToolset,
)
from cat_ai.workers.base import SubmittedWorkerJob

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
        self._resource_allocator: PriorityResourceAllocator = components.resource_allocator
        self._untrusted_retention_days: int = components.untrusted_retention_days
        self._enable_background_consolidation = components.enable_background_consolidation

        # Stream locks, abort registries, task tracking and the closing flag (C6).
        self._turns = TurnControl()
        self._last_event_by_stream: dict[str, list[str]] = {}
        self._goal_handoff_confidence: dict[UUID, float] = {}
        self._goal_handoff_identity_basis: dict[UUID, IdentityBasis] = {}
        self._belief_conflicts_by_stream: dict[str, list[dict[str, Any]]] = {}

        # Shared executive services (C10): the Slot 1 deliberation and goal-context rendering.
        self._deliberation = ExecutiveDeliberation(
            config=self.config,
            executive=self.executive,
            inference_queue=self.inference_queue,
            output=self.output,
            turns=self._turns,
            privacy=self.privacy,
            world_state=self.world_state,
        )
        self._goal_context = GoalContextRenderer(goals=self.goals)
        # The goal-operation bridge and the forget flow (C11).
        self._goal_ops = GoalOps(
            goals=self.goals,
            policy=self.policy,
            privacy=self.privacy,
            actions=self.actions,
            workers=self.workers,
            personal_mcp=self.personal_mcp,
            turns=self._turns,
            goal_handoff_confidence=self._goal_handoff_confidence,
            goal_handoff_identity_basis=self._goal_handoff_identity_basis,
        )
        self._forget = ForgetFlow(
            world_state=self.world_state,
            store=self.store,
            privacy=self.privacy,
            output=self.output,
            inference_queue=self.inference_queue,
            last_event_by_stream=self._last_event_by_stream,
            evict_ram_ids=self._evict_ram_ids,
        )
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
            update_goal_status=self._goal_ops.update_goal_status,
            grounded_reply_text=grounded_reply_text,
            mark_watch_fired=self.agenda.mark_fired,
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
            goal_handoff_identity_basis=self._goal_handoff_identity_basis,
            use_monotonic_latch=use_monotonic_latch,
            allowed_scopes_for_stream=self._allowed_scopes_for_stream,
            update_goal_status=self._goal_ops.update_goal_status,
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
            handle_forget_request=self._forget.handle_forget_request,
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
            apply_goal_ops=self._goal_ops.apply_goal_ops,
            apply_cancel_handles=self._goal_ops.apply_cancel_handles,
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
            goal_handoff_identity_basis=self._goal_handoff_identity_basis,
            deliberation=self._deliberation,
            goal_context=self._goal_context,
            update_goal_status=self._goal_ops.update_goal_status,
            release_stranded_worker_goal=self._goal_ops.release_stranded_worker_goal,
        )
        # Worker re-entry (C11).
        self._worker_reentry = WorkerReentry(
            config=self.config,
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
            goal_handoff_identity_basis=self._goal_handoff_identity_basis,
            untrusted_retention_days=self._untrusted_retention_days,
            deliberation=self._deliberation,
            goal_context=self._goal_context,
            allowed_scopes_for_stream=self._allowed_scopes_for_stream,
            update_goal_status=self._goal_ops.update_goal_status,
            release_stranded_worker_goal=self._goal_ops.release_stranded_worker_goal,
        )
        self.bus.subscribe_percepts(self._on_percept)
        self.bus.subscribe_internal(self._on_internal_event)
        self.workers.set_drop_listener(self._on_worker_job_dropped)
        self.bus.subscribe_control(self._control.on_control_signal)

    def _on_worker_job_dropped(self, job: SubmittedWorkerJob) -> None:
        """P4-2: release the goal of a job the runner dropped, on a tracked task (the runner
        reports from inside a job task or a purge, which must not wait on the stream lock)."""
        if self._turns.closing:
            return
        self._turns.track_task(asyncio.create_task(self._worker_reentry.handle_dropped(job)))

    async def wait_idle(self) -> None:
        """Await completion of all pending turn tasks and active Slot 2 worker jobs."""
        await self._turns.wait_idle(self.workers)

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
        if not all_ids:
            return
        evicted_goals = self.goals.evict_ids(all_ids)
        all_ids.update(evicted_goals)
        self.privacy.add_to_purge_fence(all_ids)
        self.output.invalidate_fenced_playbacks(all_ids)
        self.workers.signal_fenced_jobs(all_ids)
        self.world_state.evict_ids(all_ids)
        self.agenda.evict_ids(all_ids)
        self.actions.evict_ids(all_ids)
        self.personal_mcp.evict_ids(all_ids)
        self.inference_queue.invalidate_scopes(
            scope_tags={*(f"src:{sid}" for sid in all_ids)},
            cause=InterruptionCause.PRIVACY_INVALIDATION,
            signal_active=True,
            cancel_queued=True,
        )
        self.inference_queue.evict_resident_cache()
        for gid in list(self._goal_handoff_confidence):
            if str(gid) in all_ids:
                self._goal_handoff_confidence.pop(gid, None)
                self._goal_handoff_identity_basis.pop(gid, None)
        for gid in list(self._goal_handoff_identity_basis):
            if str(gid) in all_ids:
                self._goal_handoff_identity_basis.pop(gid, None)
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
        self.output.invalidate_fenced_playbacks(wiped_ids)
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
        self.inference_queue.invalidate_scopes(
            scope_tags={*(f"src:{sid}" for sid in wiped_ids)},
            cause=InterruptionCause.PRIVACY_INVALIDATION,
            signal_active=True,
            cancel_queued=True,
        )
        self.inference_queue.evict_resident_cache()
        for gid in list(self._goal_handoff_confidence):
            if str(gid) in wiped_ids:
                self._goal_handoff_confidence.pop(gid, None)
                self._goal_handoff_identity_basis.pop(gid, None)
        for gid in list(self._goal_handoff_identity_basis):
            if str(gid) in wiped_ids:
                self._goal_handoff_identity_basis.pop(gid, None)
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
                self._goal_handoff_identity_basis.pop(gid, None)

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
            await self.inference_queue.aclose()
            await self._resource_allocator.aclose()

            await self.personal_mcp.aclose()
            if self.store.is_open:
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
        audience_mode: Literal["private_dm", "complete_member_list", "partial_unknown"]
        | None = None,
        known_audience_ids: tuple[str, ...] | None = None,
        capture_policy: CapturePolicy | None = None,
        physical_audience_unverified: bool | None = None,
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
            physical_audience_unverified=physical_audience_unverified,
        )
        if existed and new_sit.audience_revision != old_rev:
            self._turns.abort_stream_turns(stream_id)
            self.inference_queue.invalidate_scopes(
                scope_tags={f"stream:{stream_id}"},
                cause=InterruptionCause.AUTH_REVOCATION,
                signal_active=True,
                cancel_queued=True,
            )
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
        audience_mode: Literal["private_dm", "complete_member_list", "partial_unknown"]
        | None = None,
        known_audience_ids: tuple[str, ...] | None = None,
        capture_policy: CapturePolicy | None = None,
        physical_audience_unverified: bool | None = None,
    ) -> SituationalState:
        """Async variant of `configure_stream` awaiting active-stream invalidation & persistence (P2)."""
        existed = stream_id in self.world_state._situations
        old_rev = self.world_state.get_audience_revision(stream_id) if existed else 0
        new_sit = self.world_state.configure_stream(
            stream_id,
            audience_mode=audience_mode,
            known_audience_ids=known_audience_ids,
            capture_policy=capture_policy,
            physical_audience_unverified=physical_audience_unverified,
        )
        if existed and new_sit.audience_revision != old_rev:
            self._turns.abort_stream_turns(stream_id)
            await self.output.invalidate_stream(stream_id, reason="stream_config_changed")
            self.inference_queue.invalidate_scopes(
                scope_tags={f"stream:{stream_id}"},
                cause=InterruptionCause.AUTH_REVOCATION,
                signal_active=True,
                cancel_queued=True,
            )
            self.inference_queue.evict_resident_cache()
        if self.store.is_open:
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

        if self.store.is_open:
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
                    # Sweep: a recovered reminder keeps the label it was created under (P4-1).
                    # P4E-2: less a trusted request's raw-retention expiry.
                    label=commitment_storage_label(row.label),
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
        return await self._forget.forget_last_in_stream(stream_id, count)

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
        try:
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
        except Exception:
            # P4-3 / R-EXC1: settle the goal this turn created, then let the error propagate.
            try:
                await self._stances.settle_goal_after_failed_turn(ctx, st)
            except Exception:
                logger.exception("Settling the goal after a failed turn also failed")
            raise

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

    def _ensure_private_dm_situation(
        self, dm_stream: str, owner_person_id: str
    ) -> SituationalState:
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
        current_speaker_identity_basis: IdentityBasis = "authenticated",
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
            current_speaker_identity_basis=current_speaker_identity_basis,
            recent_turns=recent_turns,
        )

    async def _on_percept(self, percept: Percept) -> None:
        await self.handle_percept(percept)

    async def _on_internal_event(self, event: InternalEvent) -> None:
        if event.cause == "worker_completed":
            await self._worker_reentry.handle_completed(event)
            return
        if event.cause == "belief_conflict_detected":
            self._handle_belief_conflict_detected(event)
            return
        if event.cause == "confirmation_expired":
            if event.goal_id is not None and self.goals.get_goal(event.goal_id) is None:
                self._goal_handoff_confidence.pop(event.goal_id, None)
                self._goal_handoff_identity_basis.pop(event.goal_id, None)
            return
        if event.cause == "timer_fired" and event.stream_id is not None:
            text = str(event.payload.get("text", "Timer complete!"))
            owner = str(event.payload.get("owner_person_id") or "")
            rem_id = event.payload.get("reminder_id")
            delivery_id = event.payload.get("delivery_id")
            vis_scope = str(
                event.payload.get("visibility_scope")
                or (
                    f"private:{owner}"
                    if (event.stream_id.startswith("dm:") and owner)
                    else "household"
                )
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
            # P4-1: the label the reminder was created under (None for a legacy, pre-v6 row).
            stored_rem_label = self.personal_mcp.get_reminder_label(str(rem_id)) if rem_id else None
            if stored_rem_label is not None:
                raw_src_ids.extend(stored_rem_label.source_ids)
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
            if rem_id and not is_eph_rem and self.store.is_open:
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
            # P4D-1: delivery in the target stream must satisfy every scope the reminder's
            # stored label carries, not only its recorded scope (visibility conjunction, §6.1).
            required_scopes = tuple(
                dict.fromkeys(
                    [
                        vis_scope,
                        *(stored_rem_label.visibility_constraints if stored_rem_label else ()),
                    ]
                )
            )
            # HIGH-7: Closed-channel reminder delivery guard — verify owner membership AND
            # (unless every scope is "public") verify ALL members hold OWNER or HOUSEHOLD tier!
            closed_channel_allowed = True
            if target_sit.audience_mode in ("complete_member_list", "private_dm"):
                if not owner or owner not in target_sit.known_audience_ids:
                    closed_channel_allowed = False
                elif any(s != "public" for s in required_scopes):
                    member_tiers = await self.store.get_person_tiers(target_sit.known_audience_ids)
                    all_trusted = bool(target_sit.known_audience_ids) and all(
                        member_tiers.get(pid) in (PermissionTier.OWNER, PermissionTier.HOUSEHOLD)
                        for pid in target_sit.known_audience_ids
                    )
                    if not all_trusted:
                        closed_channel_allowed = False

            rerouted = False
            if not closed_channel_allowed or any(
                s not in target_allowed_scopes for s in required_scopes
            ):
                if owner:
                    dm_stream = f"dm:{owner}"
                    if dm_stream == target_stream:
                        return
                    # P4D-1: only the owner reads it there, so the label may not hold a scope
                    # the owner cannot be presumed to see (another person's private scope or
                    # the fail-closed scope).
                    if any(
                        s.startswith("private:") and s != f"private:{owner}"
                        for s in required_scopes
                    ):
                        return
                    rerouted = True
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
            # P4E-2: for a reminder with a recorded label, a source already past its retention
            # no longer binds, whether or not the sweep (run at engine start) has tombstoned it
            # yet (P4F-3): the stored label carries any expiry that does bind (tainted content
            # keeps it). A legacy reminder (no recorded label) still expires with its sources.
            earliest_exp: datetime | None = None
            if src_ids and self.store.is_open:
                ph = ",".join("?" for _ in src_ids)
                live_only = " AND tombstoned_at IS NULL" if stored_rem_label is not None else ""
                async with self.store.read_conn.execute(
                    f"SELECT retention_expires_at FROM short_term_events WHERE event_id IN ({ph}) "
                    f"AND retention_expires_at IS NOT NULL{live_only}",
                    src_ids,
                ) as cur:
                    exps = [datetime.fromisoformat(str(r[0])) for r in await cur.fetchall()]
                if stored_rem_label is not None:
                    exps = [e for e in exps if e > event.created_at]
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
            # P4-1: the delivered text keeps the taint, provenance, expiry, capture floor and
            # lineage it was created under. P4D-1: delivered where it was created, it keeps
            # every scope of its label; rerouted to the owner's DM, its visibility becomes the
            # owner's private scope. A legacy reminder has no recorded label: it is delivered as
            # tainted, expiring with its goal's label or its sources.
            if stored_rem_label is not None:
                delivered_vis = (vis_scope,) if rerouted else required_scopes
                rem_label = combine_labels(
                    [rem_label, stored_rem_label], retention_class="derived"
                ).model_copy(update={"visibility_constraints": delivered_vis})
            elif rem_id:
                rem_goal = self.goals.get_goal(gid) if gid is not None else None
                legacy_expiries = [
                    e
                    for e in (
                        earliest_exp,
                        rem_goal.label.content_expires_at
                        if rem_goal is not None and rem_goal.label is not None
                        else None,
                    )
                    if e is not None
                ]
                rem_label = rem_label.model_copy(
                    update={
                        "context_tainted": True,
                        "provenance": "inferred",
                        "content_expires_at": min(legacy_expiries) if legacy_expiries else None,
                    }
                )
            earliest_exp = rem_label.content_expires_at
            if rem_id and not label_not_expired(rem_label, now=event.created_at):
                # P4E-2 (I-10): its label has expired, so it cannot be delivered and no sink is
                # tried. That is a known outcome (failed), not an unknown one.
                await self.personal_mcp.acknowledge_delivery(
                    str(rem_id),
                    delivery_id=str(delivery_id) if delivery_id else None,
                    outcome=ReminderDeliveryState.FAILED,
                )
                return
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
        assertion_ids = (
            tuple(str(aid) for aid in raw_ids if aid) if isinstance(raw_ids, list) else ()
        )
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

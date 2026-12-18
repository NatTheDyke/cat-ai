"""
Phase 1 CognitiveEngine: full stateful ambient cognitive loop (ARCHITECTURE.md v2.2 §2-9).

Hardened across all Phase 1 independent review findings:
- CRITICAL-1: identity_confidence enforced across Stage 0 confirm/cancel, MCP confirm, and forget
- CRITICAL-2: allowed_visibility_scopes propagated to personal.list_reminders (zero DM leaks)
- CRITICAL-3: CapturePolicy.NO_STORE keeps goals/actions/reminders/efference strictly in RAM
- HIGH-1..HIGH-6: low-conf window taint & provenance, cross-user goal/watch guards, live stream
  Purge Fence & SpeechStop handling, recalled-secret efference lineage & AND-mode forget,
  overdue restart reminder flush, semantic Stage 2 private WatchItem routing & trusted rosters
- M1..M9: SQLite write serialization, EscalateThinkOutput handling, Pass-2 goal ops & receipt
  traces, confirmation expiry sweeps, unknown_bystander NO_STORE & retention sweep on startup
"""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable
from datetime import timedelta
from pathlib import Path
from typing import Literal, Self
from uuid import UUID, uuid4

from cat_ai.bus.event_bus import CancelGoalSignal, EventBus, SpeechStopSignal
from cat_ai.config import AppConfig, load_config
from cat_ai.executive.actions import ActionLedger
from cat_ai.executive.goals import GoalManager
from cat_ai.executive.planner import ExecutiveCallResult, ExecutiveFunction
from cat_ai.mcp.builtin_servers.personal import PersonalMcpServer
from cat_ai.mcp.builtin_servers.virtual_home import VirtualHomeMcpServer
from cat_ai.mcp.registry import MCPRegistry, ToolExecutionOutcome
from cat_ai.memory.privacy import PrivacyManager, PurgeReport
from cat_ai.memory.sqlite_store import SqliteCognitiveStore, StoredEvent
from cat_ai.output.coordinator import (
    OutputCoordinator,
    OutputSink,
    StreamDeltaSink,
    StreamEndSink,
)
from cat_ai.perception.full_parser import FullParser, select_thinking_budget
from cat_ai.perception.identity import IdentityResolver, ResolvedIdentity
from cat_ai.perception.micro_gate import (
    MicroGate,
    build_stage1_messages,
    detect_matched_watch_items,
)
from cat_ai.perception.pre_gate import evaluate_pre_gate
from cat_ai.runtime.llama_client import LlamaServerClient
from cat_ai.schemas.common import ActionState, CapturePolicy, PermissionTier
from cat_ai.schemas.executive import (
    AckAndWorkOutput,
    AskConfirmOutput,
    ClarifyOutput,
    EscalateThinkOutput,
    ExecuteToolsOutput,
    GoalRecord,
    ObserveOnlyOutput,
    OutgoingAction,
    RequestMoreMemoryOutput,
    RespondOutput,
)
from cat_ai.schemas.perception import FullParseLLMOutput, IntentType, InternalEvent, Percept
from cat_ai.schemas.state import SituationalState, WatchItem
from cat_ai.security.policy import (
    SecurityPolicyEngine,
    allowed_visibility_scopes,
    compute_turn_taint,
)
from cat_ai.state.attention_agenda import AttentionAgendaManager
from cat_ai.state.world_state import WindowTurn, WorldStateManager


class CognitiveEngine:
    """End-to-end Phase 1 cognitive runtime with restart persistence and full observability."""

    def __init__(
        self,
        *,
        db_path: Path | str,
        config: AppConfig | None = None,
        config_dir: Path | str = "config",
        llama_client: LlamaServerClient | None = None,
        output_sinks: tuple[OutputSink, ...] = (),
        stream_sinks: tuple[StreamDeltaSink, ...] = (),
    ) -> None:
        self.config = config or load_config(config_dir)
        profile = self.config.models.current_profile
        base_url = profile.roles["executive"].base_url
        self._owns_client = llama_client is None
        self.client = llama_client or LlamaServerClient(base_url=base_url)

        self.store = SqliteCognitiveStore(db_path)
        self.bus = EventBus()
        self.world_state = WorldStateManager(self.store)
        self.agenda = AttentionAgendaManager(
            self.store, max_items=self.config.salience.stage1_micro_gate.max_watch_items
        )
        self.identity = IdentityResolver(self.store)
        self.policy = SecurityPolicyEngine(self.config.security)
        self.goals = GoalManager(self.store)
        self.actions = ActionLedger(self.store)
        self.privacy = PrivacyManager(
            self.store,
            on_ram_evict=self._evict_ram_ids,
            on_retention_ram_evict=self._evict_retention_ram_ids,
        )
        self.output = OutputCoordinator(
            store=self.store,
            world_state=self.world_state,
            privacy=self.privacy,
        )
        for s in output_sinks:
            self.output.register_sink(s)
        for ss in stream_sinks:
            self.output.register_stream_sink(ss)

        # Pass can_deliver so overdue restart reminders wait until a sink attaches (HIGH-5)
        self.personal_mcp = PersonalMcpServer(
            self.bus,
            store=self.store,
            can_deliver=lambda: self.output.has_output_sinks,
        )
        self.home_mcp = VirtualHomeMcpServer()
        self.mcp = MCPRegistry(
            store=self.store,
            policy=self.policy,
            goals=self.goals,
            actions=self.actions,
            world_state=self.world_state,
            personal_server=self.personal_mcp,
            home_server=self.home_mcp,
        )

        self.micro_gate = MicroGate(
            client=self.client,
            role_config=profile.roles["perception_micro"],
            salience_config=self.config.salience,
        )
        self.full_parser = FullParser(
            client=self.client,
            role_config=profile.roles["perception_full"],
        )
        self.executive = ExecutiveFunction(
            client=self.client,
            role_config=profile.roles["executive"],
            mcp_registry=self.mcp,
            server_config=profile.server,
        )

        self._last_event_by_stream: dict[str, list[str]] = {}
        self.bus.subscribe_percepts(self._on_percept)
        self.bus.subscribe_internal(self._on_internal_event)
        self.bus.subscribe_control(self._on_control_signal)

    def _evict_ram_ids(self, purged_ids: set[str]) -> None:
        all_ids = set(purged_ids)
        evicted_goals = self.goals.evict_ids(all_ids)
        all_ids.update(evicted_goals)
        self.privacy.add_to_purge_fence(all_ids)
        self.world_state.evict_ids(all_ids)
        self.agenda.evict_ids(all_ids)
        self.actions.evict_ids(all_ids)
        self.personal_mcp.evict_ids(all_ids)
        for sid, evs in self._last_event_by_stream.items():
            self._last_event_by_stream[sid] = [e for e in evs if e not in all_ids]

    def _evict_retention_ram_ids(self, wiped_ids: set[str]) -> None:
        """Evict strictly exact retention-wiped IDs from RAM without cascading into OWNER/HOUSEHOLD records (H4)."""
        if not wiped_ids:
            return
        self.privacy.add_to_purge_fence(wiped_ids)
        self.world_state.evict_ids(wiped_ids)
        self.goals.evict_ids(wiped_ids, cascade=False)
        self.agenda.evict_ids(wiped_ids, cascade=False)
        self.actions.evict_ids(wiped_ids, cascade=False)
        self.personal_mcp.evict_ids(wiped_ids, cascade=False)
        for sid, evs in self._last_event_by_stream.items():
            self._last_event_by_stream[sid] = [e for e in evs if e not in wiped_ids]

    async def start(self) -> None:
        """Open SQLite, seed RBAC, sweep expired records, restore state, and recover stuck actions."""
        await self.store.open()
        await self.identity.bootstrap_from_config(self.config.security)
        await self.privacy.sweep_expired_retention()
        await self.world_state.load_from_store()
        await self.agenda.load_from_store()
        await self.goals.load_from_store()
        await self.goals.sweep_expired_confirmations(actions=self.actions, bus=self.bus)
        await self.personal_mcp.load_from_store()
        recovered = await self.actions.recover_stuck_executing()
        if recovered:
            await self.mcp.reconcile_startup_unknowns(recovered)

    async def close(self) -> None:
        await self.personal_mcp.aclose()
        if self.store._conn is not None:
            await self.world_state.persist_all_situations()
        await self.store.close()
        if self._owns_client:
            await self.client.close()

    async def __aenter__(self) -> Self:
        await self.start()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    def register_output_sink(self, sink: OutputSink) -> None:
        self.output.register_sink(sink)
        # Immediately schedule any overdue reminders deferred during start() (HIGH-5)
        self.personal_mcp.flush_due_timers()

    def register_stream_sink(
        self, sink: StreamDeltaSink, *, on_end: StreamEndSink | None = None
    ) -> None:
        self.output.register_stream_sink(sink, on_end=on_end)

    def configure_stream(
        self,
        stream_id: str,
        *,
        audience_mode: Literal["private_dm", "complete_member_list", "partial_unknown"] = (
            "partial_unknown"
        ),
        known_audience_ids: tuple[str, ...] = (),
        capture_policy: CapturePolicy | None = None,
    ) -> SituationalState:
        return self.world_state.configure_stream(
            stream_id,
            audience_mode=audience_mode,
            known_audience_ids=known_audience_ids,
            capture_policy=capture_policy,
        )

    async def forget_last_in_stream(self, stream_id: str, count: int = 1) -> PurgeReport:
        """Purge the most recent `count` non-efference events (SQLite + RAM) in `stream_id` (M5)."""
        if count <= 0:
            return await self.privacy.purge_events([])
        targets = await self.store.recent_non_efference_event_ids(stream_id, limit=count)
        if not targets:
            evs = self._last_event_by_stream.get(stream_id, [])
            targets = list(evs[-count:])

        # Fallback for RAM-only NO_STORE streams: evict last `count` human turns + following AI efference
        ram_ids: set[str] = set()
        if not targets:
            window_turns = self.world_state.get_recent_turns(stream_id, limit=20)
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
        return report

    # ------------------------------------------------------------------
    # Main Percept Handling Loop
    # ------------------------------------------------------------------

    async def handle_percept(self, percept: Percept) -> OutgoingAction | None:
        """Process a single Percept through Stage 0 -> 1 -> 2 -> Executive -> Output."""
        sit = self.world_state.get_situation(percept.stream_id)
        await self.world_state.persist_situation(percept.stream_id)
        ident = await self.identity.resolve(percept.source, audience_mode=sit.audience_mode)
        vis_scope = self._visibility_scope_for(sit, ident)
        event_id = str(percept.percept_id)

        # Sweep expired confirmations cleanly before Stage 0 / Executive (Review M5)
        await self.goals.sweep_expired_confirmations(
            now=percept.timestamp, actions=self.actions, bus=self.bus
        )

        # Pass 3 C1: detect unverified / non-member speakers on private_dm & complete_member_list
        is_unverified_private_dm = sit.audience_mode == "private_dm" and (
            ident.person_id is None
            or ident.permission_tier == PermissionTier.UNTRUSTED
            or ident.identity_confidence < 0.80
            or ident.person_id not in sit.known_audience_ids
        )
        is_unverified_channel_member = sit.audience_mode == "complete_member_list" and (
            ident.person_id is None
            or ident.permission_tier == PermissionTier.UNTRUSTED
            or ident.identity_confidence < 0.80
            or ident.person_id not in sit.known_audience_ids
        )

        # Effective CapturePolicy: honor stream NO_STORE, unknown_bystander policy, and unverified DM quarantine
        effective_capture = sit.capture_policy
        if is_unverified_private_dm or (
            ident.permission_tier == PermissionTier.UNTRUSTED
            and sit.audience_mode == "partial_unknown"
            and self.config.security.default_capture_policy.get("unknown_bystander")
            == CapturePolicy.NO_STORE
        ):
            effective_capture = CapturePolicy.NO_STORE
        is_ephemeral = effective_capture == CapturePolicy.NO_STORE

        recent_before = self.world_state.get_recent_turns(percept.stream_id, limit=8)
        history_before = tuple(f"{t.speaker_label}: {t.content}" for t in recent_before)
        window_event_ids = [t.event_id for t in recent_before]

        # Quarantine DM / closed-channel history when incoming speaker is not a verified member (C1)
        quarantine_history = is_unverified_private_dm or is_unverified_channel_member
        history_for_context = () if quarantine_history else history_before
        window_event_ids_for_context = [] if quarantine_history else window_event_ids

        ret_days = self.config.security.retention_days.get(ident.permission_tier)
        ret_exp = (
            percept.timestamp + timedelta(days=ret_days) if ret_days is not None else None
        )
        # Review HIGH-1: low-confidence (< 0.80) matches MUST be stamped external_untrusted!
        provenance = (
            "user_stated"
            if (
                ident.permission_tier in (PermissionTier.OWNER, PermissionTier.HOUSEHOLD)
                and ident.identity_confidence >= 0.80
            )
            else "external_untrusted"
        )

        # Record into RAM ring buffer (skip on unverified private_dm so attacker never pollutes DM!)
        # and SQLite STM (unless NO_STORE)
        if not is_unverified_private_dm:
            self.world_state.record_turn(
                WindowTurn(
                    event_id=event_id,
                    stream_id=percept.stream_id,
                    speaker_person_id=ident.person_id,
                    speaker_label=ident.display_name,
                    speaker_permission=ident.permission_tier,
                    identity_confidence=ident.identity_confidence,
                    content=percept.content,
                    is_efference_copy=False,
                    timestamp=percept.timestamp,
                )
            )
        if not is_ephemeral:
            await self.store.append_short_term_event(
                event_id=event_id,
                trace_id=str(percept.trace_id),
                stream_id=percept.stream_id,
                visibility_scope=vis_scope,
                speaker_person_id=ident.person_id,
                raw_content=percept.content,
                provenance=provenance,
                event_timestamp=percept.timestamp,
                retention_expires_at=ret_exp,
                capture_policy=effective_capture,
            )
            self._last_event_by_stream.setdefault(percept.stream_id, []).append(event_id)

        # Stage 0: Sub-millisecond addressed-to-AI Pre-Gate WITH identity_confidence floors (CRITICAL-1)
        active_goals = (
            () if is_unverified_private_dm else self.goals.active_goals_for_stream(percept.stream_id)
        )
        pending_confs = (
            ()
            if is_unverified_private_dm
            else self.goals.pending_confirmations_for_stream(
                percept.stream_id, now=percept.timestamp
            )
        )
        pre = evaluate_pre_gate(
            percept=percept,
            speaker_person_id=ident.person_id,
            speaker_is_owner=(ident.permission_tier == PermissionTier.OWNER),
            situation=sit,
            active_goals_in_stream=active_goals,
            pending_confirmations_in_stream=pending_confs,
            output_active_in_stream=self.world_state.is_output_active(percept.stream_id),
            config=self.config.salience,
            now=percept.timestamp,
            identity_confidence=ident.identity_confidence,
            confirm_confidence_for_tool=self.policy.confidence_floor_for_tool,
        )
        await self.store.record_trace(
            trace_id=percept.trace_id,
            event_id=event_id,
            stage="stage0_pre_gate",
            payload={
                "route": pre.route,
                "reason": pre.reason,
                "addressed": pre.addressed_to_ai,
                "identity_confidence": ident.identity_confidence,
            },
            capture_policy=effective_capture,
        )

        if pre.route == "speech_stop":
            await self.bus.publish_control(
                SpeechStopSignal(
                    stream_id=percept.stream_id,
                    speaker_person_id=ident.person_id,
                    reason=pre.reason,
                )
            )
            return None

        allowed_scopes = await self._allowed_scopes_for_stream(
            sit,
            current_speaker_id=ident.person_id,
            current_speaker_tier=ident.permission_tier,
            current_speaker_confidence=ident.identity_confidence,
            recent_turns=recent_before,
        )

        if pre.route == "cancel_goal" and pre.target_goal_ids:
            return await self._handle_cancel_shortcut(
                percept=percept,
                ident=ident,
                goal_ids=pre.target_goal_ids,
                vis_scope=vis_scope,
                source_event_id=event_id,
                persist_efference=(not is_ephemeral),
            )

        if pre.route == "confirmation_reply" and pre.matched_confirmation_id is not None:
            return await self._handle_confirmation_shortcut(
                percept=percept,
                ident=ident,
                confirmation_id=pre.matched_confirmation_id,
                vis_scope=vis_scope,
                allowed_scopes=allowed_scopes,
                source_event_id=event_id,
                persist_efference=(not is_ephemeral),
            )

        # Stage 1: 1-Token Logprob Micro-Gate on Slot 0 (strictly audience & scope-eligible WatchItems — C1/H1)
        active_agenda = self.agenda.eligible_agenda(
            situation=sit,
            allowed_scopes=allowed_scopes,
            now=percept.timestamp,
        )
        private_agenda_src_ids = list(
            dict.fromkeys(
                str(w.source_event_id)
                for w in active_agenda.items
                if w.source_event_id is not None and w.visibility_scope.startswith("private:")
            )
        )
        matched_watches: list[WatchItem] = []
        stage1_msgs: list[dict[str, str]]
        gate_decision: Literal["S", "N", "E"] = "E"
        low_confidence_fallback = False

        if pre.route == "stage1_micro_gate":
            gate_out = await self.micro_gate.evaluate(
                percept=percept,
                speaker_label=ident.display_name,
                situation=sit,
                recent_history=history_for_context,
                agenda=active_agenda,
                in_active_latch=pre.addressed_to_ai,
            )
            if self.privacy.any_parent_fenced([event_id]):
                return None
            stage1_msgs = gate_out.stage1_messages
            matched_watches = list(gate_out.matched_watch_items)
            gate_decision = gate_out.result.decision
            low_confidence_fallback = gate_out.result.low_confidence_fallback
            await self.store.record_trace(
                trace_id=percept.trace_id,
                event_id=event_id,
                context_event_ids=list(
                    dict.fromkeys([*window_event_ids_for_context, *private_agenda_src_ids])
                ),
                stage="stage1_micro_gate",
                payload=gate_out.result.model_dump(mode="json"),
                capture_policy=effective_capture,
            )
            if gate_decision == "S":
                return None
        else:
            matched_watches = list(detect_matched_watch_items(percept, active_agenda))
            stage1_msgs = build_stage1_messages(
                agenda=active_agenda,
                recent_history=history_for_context,
                latest_line=f"{ident.display_name}: {percept.content}",
                floor_holder=sit.floor_holder_person_id,
                in_active_latch=True,
            )

        # Stage 2: Suffix-extended Full Parse on Slot 0 (runs on BOTH N and E — Review S3!)
        parsed = await self.full_parser.parse(stage1_messages=stage1_msgs)
        if self.privacy.any_parent_fenced([event_id]):
            return None

        # Merge semantic WatchItem matches reported by Stage 2 BEFORE persisting parsed_json/traces
        # so private-watch-influenced parse payloads never leak into shared room STM (CRITICAL-1, HIGH-2)
        seen_watch_ids = {w.watch_id for w in matched_watches}
        for idx in parsed.matched_watch_indices:
            if 0 <= idx < len(active_agenda.items):
                item = active_agenda.items[idx]
                if item.watch_id not in seen_watch_ids:
                    matched_watches.append(item)
                    seen_watch_ids.add(item.watch_id)

        # Filter out any watch item whose watch_id or source_event_id was purged mid-flight (HIGH-1)
        matched_watches = [
            w
            for w in matched_watches
            if not self.privacy.any_parent_fenced(
                [
                    str(w.watch_id),
                    *([str(w.source_event_id)] if w.source_event_id is not None else []),
                ]
            )
        ]

        private_watches = [
            w
            for w in matched_watches
            if w.delivery_policy == "private_dm_only" and sit.audience_mode != "private_dm"
        ]
        public_watches = [w for w in matched_watches if w not in private_watches]
        matched_watch_src_ids = list(
            dict.fromkeys(
                str(w.source_event_id) for w in matched_watches if w.source_event_id is not None
            )
        )
        stage2_ctx_ids = list(
            dict.fromkeys(
                [*window_event_ids_for_context, *private_agenda_src_ids, *matched_watch_src_ids]
            )
        )

        await self.store.record_trace(
            trace_id=percept.trace_id,
            event_id=event_id,
            context_event_ids=stage2_ctx_ids,
            stage="stage2_full_parse",
            payload=parsed.model_dump(mode="json"),
            capture_policy=effective_capture,
        )
        if not is_ephemeral and not private_watches:
            await self.store.update_short_term_event_parsed(
                event_id, parsed.model_dump(mode="json")
            )

        # Review N5 + M3 + S3: On N decision, stay silent unless low-mass AND Stage 2 confirms
        # direct self-addressed request OR a WatchItem matched!
        if gate_decision == "N":
            allow_engage = pre.addressed_to_ai or bool(active_agenda.items)
            should_escalate = (
                low_confidence_fallback
                and allow_engage
                and (
                    (
                        parsed.target_kind == "self"
                        and parsed.intent
                        in (
                            IntentType.DIRECT_REQUEST,
                            IntentType.QUESTION,
                            IntentType.FORGET_REQUEST,
                            IntentType.CONFIRMATION_REPLY,
                        )
                    )
                    or bool(matched_watches)
                )
            )
            if not should_escalate:
                return None

        # Deterministic, Confidence-Checked, Semantic Forget-Request Handling (N2, CRITICAL-1, HIGH-2)
        if parsed.intent == IntentType.FORGET_REQUEST:
            forget_scopes = tuple(dict.fromkeys([*allowed_scopes, vis_scope]))
            return await self._handle_forget_request(
                percept=percept,
                ident=ident,
                parsed=parsed,
                allowed_scopes=forget_scopes,
                vis_scope=vis_scope,
                forget_event_id=event_id,
                is_ephemeral=is_ephemeral,
            )

        # Mark matched WatchItems fired (never persisting fired_at to SQLite on NO_STORE turns — HIGH-5)
        for watch in matched_watches:
            await self.agenda.mark_fired(
                watch.watch_id, now=percept.timestamp, persist=(not is_ephemeral)
            )

        # Group matched private_dm_only watches by distinct owner_person_id (CRITICAL-1)
        private_by_owner: dict[str, list[WatchItem]] = {}
        for watch in private_watches:
            private_by_owner.setdefault(watch.owner_person_id, []).append(watch)

        is_direct_ai_turn = (pre.route == "direct_full_parse") or (
            pre.addressed_to_ai and parsed.target_kind == "self"
        )

        # Audience-filtered raw STM FTS5 recall (NEVER leaks private:<person_id> or household to guests)
        recalled_lines: list[str] = []
        recalled_event_ids: list[str] = []
        has_untrusted_mem = False
        seen_recall_ids: set[str] = {event_id}
        for q in parsed.memory_queries:
            hits = await self.store.search_stm_fts(
                query=q, allowed_visibility_scopes=allowed_scopes, limit=4
            )
            lines, ids, untrusted = self._format_recalled_hits(hits, skip_ids=seen_recall_ids)
            recalled_lines.extend(lines)
            recalled_event_ids.extend(ids)
            has_untrusted_mem = has_untrusted_mem or untrusted

        # H4: track recalled events, matched watch sources, AND 8-turn prompt window parents
        derived_parent_ids = tuple(
            dict.fromkeys(
                [*recalled_event_ids, *matched_watch_src_ids, *window_event_ids_for_context]
            )
        )
        all_source_ids = list(dict.fromkeys([event_id, *derived_parent_ids]))
        exec_ctx_ids = list(
            dict.fromkeys(
                [*window_event_ids_for_context, *recalled_event_ids, *matched_watch_src_ids]
            )
        )
        if self.privacy.any_parent_fenced(all_source_ids):
            return None

        # Complete 4-source taint computation (incl. <0.80 window speakers & unverified DM/channel — C1)
        recent_for_taint = () if is_unverified_private_dm else recent_before
        context_tainted, taint_sources = compute_turn_taint(
            recent_turns=recent_for_taint,
            speaker_permission=ident.permission_tier,
            identity_confidence=ident.identity_confidence,
            has_untrusted_memory=has_untrusted_mem,
        )
        if is_unverified_private_dm or is_unverified_channel_member:
            unverified_tag = (
                "unverified_dm_speaker"
                if is_unverified_private_dm
                else "unverified_channel_speaker"
            )
            context_tainted = True
            if unverified_tag not in taint_sources:
                taint_sources = (*taint_sources, unverified_tag)

        # Prepare Executive call on Slot 1 with pre-generation thinking budget & Read-ACL snapshot (C2)
        exec_role = self.config.models.current_profile.roles["executive"]
        budget = select_thinking_budget(parsed, exec_role)
        effective_read_tier = self._effective_read_tier(
            sit=sit,
            ident=ident,
            allowed_scopes=allowed_scopes,
            recent_turns=recent_for_taint,
        )

        def _can_read_entity(entity_id: str) -> bool:
            return self.policy.can_read_resource(
                entity_id,
                permission_tier=effective_read_tier,
                speaker_person_id=ident.person_id,
            )

        snapshot = self.world_state.format_present_snapshot(
            percept.stream_id,
            now=percept.timestamp,
            entity_filter=_can_read_entity,
        )

        # CRITICAL-1 Case B: Unaddressed ambient turn matching ONLY private_dm_only watch item(s)
        # Route isolated Executive nudge(s) per owner to dm:<owner> without touching shared room goals!
        if private_by_owner and not is_direct_ai_turn and not public_watches:
            return await self._handle_ambient_private_watches(
                percept=percept,
                ident=ident,
                event_id=event_id,
                effective_capture=effective_capture,
                is_ephemeral=is_ephemeral,
                private_by_owner=private_by_owner,
                snapshot=snapshot,
                history_before=history_for_context,
                window_event_ids=window_event_ids_for_context,
                recalled_lines=recalled_lines,
                recalled_event_ids=recalled_event_ids,
                budget=budget,
                context_tainted=context_tainted,
                taint_sources=taint_sources,
            )

        # CRITICAL-1 Case A: Direct addressed turn (or public watch) + matched private_dm_only watch(es):
        # Deliver out-of-band private DM nudge(s) per owner, and keep the main reply in percept.stream_id!
        if private_by_owner:
            await self._emit_out_of_band_private_watches(
                percept=percept,
                event_id=event_id,
                is_ephemeral=is_ephemeral,
                private_by_owner=private_by_owner,
            )

        # H1: Never leak private-watch-influenced Stage 2 topic_summary into shared-room GoalRecord
        private_agenda_present = any(
            w.delivery_policy == "private_dm_only" and sit.audience_mode != "private_dm"
            for w in active_agenda.items
        )
        safe_default_summary = (
            (percept.content.strip()[:120] or "User request")
            if (private_watches or private_agenda_present)
            else parsed.topic_summary
        )

        # H2: Filter ACTIVE GOALS & PENDING CONFIRMATIONS strictly by allowed_scopes
        handle_map, goals_block = self.goals.assign_handles(
            percept.stream_id, allowed_scopes=allowed_scopes
        )
        pending_conf_block = self.goals.format_pending_confirmations(
            percept.stream_id, now=percept.timestamp, allowed_scopes=allowed_scopes
        )
        stream_target = percept.stream_id

        exec_res = await self._deliberate_with_optional_stream(
            stream_target=stream_target,
            source_event_ids=all_source_ids,
            present_snapshot=snapshot,
            active_goals_block=goals_block,
            recent_history=history_for_context,
            recalled_snippets=tuple(recalled_lines[:8]),
            speaker_header=f"{ident.display_name} ({ident.permission_tier.value})",
            utterance=percept.content,
            thinking_budget=budget,
            context_tainted=context_tainted,
            taint_sources=taint_sources,
            pending_confirmations_block=pending_conf_block,
        )
        if exec_res.aborted or self.privacy.any_parent_fenced(all_source_ids):
            return None

        await self.store.record_trace(
            trace_id=percept.trace_id,
            event_id=event_id,
            context_event_ids=exec_ctx_ids,
            stage="executive_plan",
            payload={
                "output": exec_res.output.model_dump(mode="json"),
                "context_tainted": context_tainted,
                "taint_sources": list(taint_sources),
                "ungrounded_claim": exec_res.ungrounded_claim_detected,
                "streamed_chars": exec_res.streamed_chars,
                "input_trimmed": exec_res.input_trimmed,
                "wall_ms": round(exec_res.wall_ms, 1),
            },
            capture_policy=effective_capture,
        )

        out = exec_res.output

        # M3: Never create a new GoalRecord on ObserveOnlyOutput (still honor authorized cancellations)
        if isinstance(out, ObserveOnlyOutput):
            await self._apply_cancel_handles(out=out, handle_map=handle_map, ident=ident)
            await self._register_watch_proposals(
                out=out,
                active_goal_id=None,
                percept=percept,
                ident=ident,
                vis_scope=vis_scope,
                context_tainted=context_tainted,
                ephemeral=is_ephemeral,
            )
            return None

        # Resolve goal_op (with ownership checks — HIGH-2) + freeze untainted PreApprovedActions
        active_goal, goal_created_here = await self._apply_goal_ops(
            out=out,
            handle_map=handle_map,
            stream_id=percept.stream_id,
            ident=ident,
            vis_scope=vis_scope,
            source_event_id=event_id,
            recalled_event_ids=derived_parent_ids,
            context_tainted=context_tainted,
            default_summary=safe_default_summary,
            ephemeral=is_ephemeral,
        )
        if active_goal is None or self.privacy.any_parent_fenced(
            [*all_source_ids, str(active_goal.goal_id)]
        ):
            return None

        # Register WatchItems ONLY on untainted, verified HOUSEHOLD/OWNER, non-NO_STORE turns (HIGH-2)
        await self._register_watch_proposals(
            out=out,
            active_goal_id=active_goal.goal_id,
            percept=percept,
            ident=ident,
            vis_scope=vis_scope,
            context_tainted=context_tainted,
            ephemeral=is_ephemeral,
        )

        # Bounded 1-step deeper thinking escalation (Review M4 & Pass 2 M6)
        if isinstance(out, EscalateThinkOutput):
            deep_budget = exec_role.thinking_budgets.get("complex", 768)
            exec_res = await self._deliberate_with_optional_stream(
                stream_target=stream_target,
                source_event_ids=all_source_ids,
                present_snapshot=snapshot,
                active_goals_block=goals_block,
                recent_history=history_for_context,
                recalled_snippets=tuple(recalled_lines[:8]),
                speaker_header=f"{ident.display_name} ({ident.permission_tier.value})",
                utterance=percept.content,
                thinking_budget=deep_budget,
                context_tainted=context_tainted,
                taint_sources=taint_sources,
                pending_confirmations_block=pending_conf_block,
                extra_note=f"Deeper pass requested ({out.escalation_reason}). Finalize now.",
            )
            if exec_res.aborted or self.privacy.any_parent_fenced(
                [*all_source_ids, str(active_goal.goal_id)]
            ):
                return None
            out = exec_res.output
            await self.store.record_trace(
                trace_id=percept.trace_id,
                event_id=event_id,
                context_event_ids=exec_ctx_ids,
                stage="executive_escalated_think",
                payload={
                    "output": out.model_dump(mode="json"),
                    "ungrounded_claim": exec_res.ungrounded_claim_detected,
                    "streamed_chars": exec_res.streamed_chars,
                    "wall_ms": round(exec_res.wall_ms, 1),
                },
                capture_policy=effective_capture,
            )
            if isinstance(out, ObserveOnlyOutput):
                await self._apply_cancel_handles(out=out, handle_map=handle_map, ident=ident)
                await self._register_watch_proposals(
                    out=out,
                    active_goal_id=active_goal.goal_id,
                    percept=percept,
                    ident=ident,
                    vis_scope=vis_scope,
                    context_tainted=context_tainted,
                    ephemeral=is_ephemeral,
                )
                if goal_created_here and not self.goals.has_open_confirmations(
                    active_goal.goal_id, now=percept.timestamp
                ):
                    await self.goals.update_status(active_goal.goal_id, "completed")
                return None
            updated_goal, _ = await self._apply_goal_ops(
                out=out,
                handle_map=handle_map,
                stream_id=percept.stream_id,
                ident=ident,
                vis_scope=vis_scope,
                source_event_id=event_id,
                recalled_event_ids=derived_parent_ids,
                context_tainted=context_tainted,
                default_summary=safe_default_summary,
                ephemeral=is_ephemeral,
                existing_goal=active_goal,
            )
            if updated_goal is None or self.privacy.any_parent_fenced(
                [*all_source_ids, str(updated_goal.goal_id)]
            ):
                return None
            active_goal = updated_goal
            await self._register_watch_proposals(
                out=out,
                active_goal_id=active_goal.goal_id,
                percept=percept,
                ident=ident,
                vis_scope=vis_scope,
                context_tainted=context_tainted,
                ephemeral=is_ephemeral,
            )

        # Bounded 1-step extra memory lookup WITH untrusted wrapping & taint recomputation (N1, M4)
        if isinstance(out, RequestMoreMemoryOutput):
            more_hits = await self.store.search_stm_fts(
                query=out.extra_memory_query,
                allowed_visibility_scopes=allowed_scopes,
                limit=6,
            )
            more_lines, more_ids, more_untrusted = self._format_recalled_hits(
                more_hits, skip_ids=seen_recall_ids
            )
            recalled_lines.extend(more_lines)
            recalled_event_ids.extend(more_ids)
            derived_parent_ids = tuple(
                dict.fromkeys(
                    [*recalled_event_ids, *matched_watch_src_ids, *window_event_ids_for_context]
                )
            )
            all_source_ids = list(dict.fromkeys([event_id, *derived_parent_ids]))
            exec_ctx_ids = list(
                dict.fromkeys(
                    [*window_event_ids_for_context, *recalled_event_ids, *matched_watch_src_ids]
                )
            )
            if self.privacy.any_parent_fenced([*all_source_ids, str(active_goal.goal_id)]):
                return None
            has_untrusted_mem = has_untrusted_mem or more_untrusted

            context_tainted, taint_sources = compute_turn_taint(
                recent_turns=recent_for_taint,
                speaker_permission=ident.permission_tier,
                identity_confidence=ident.identity_confidence,
                has_untrusted_memory=has_untrusted_mem,
            )
            if is_unverified_private_dm or is_unverified_channel_member:
                unverified_tag = (
                    "unverified_dm_speaker"
                    if is_unverified_private_dm
                    else "unverified_channel_speaker"
                )
                context_tainted = True
                if unverified_tag not in taint_sources:
                    taint_sources = (*taint_sources, unverified_tag)

            exec_res = await self._deliberate_with_optional_stream(
                stream_target=stream_target,
                source_event_ids=all_source_ids,
                present_snapshot=snapshot,
                active_goals_block=goals_block,
                recent_history=history_for_context,
                recalled_snippets=tuple(recalled_lines[:10]),
                speaker_header=f"{ident.display_name} ({ident.permission_tier.value})",
                utterance=percept.content,
                thinking_budget=select_thinking_budget(parsed, exec_role, is_reentry=True),
                context_tainted=context_tainted,
                taint_sources=taint_sources,
                pending_confirmations_block=pending_conf_block,
            )
            if exec_res.aborted or self.privacy.any_parent_fenced(
                [*all_source_ids, str(active_goal.goal_id)]
            ):
                return None
            out = exec_res.output
            await self.store.record_trace(
                trace_id=percept.trace_id,
                event_id=event_id,
                context_event_ids=exec_ctx_ids,
                stage="executive_reentry_memory",
                payload={
                    "output": out.model_dump(mode="json"),
                    "context_tainted": context_tainted,
                    "taint_sources": list(taint_sources),
                    "ungrounded_claim": exec_res.ungrounded_claim_detected,
                    "streamed_chars": exec_res.streamed_chars,
                    "wall_ms": round(exec_res.wall_ms, 1),
                },
                capture_policy=effective_capture,
            )
            if isinstance(out, ObserveOnlyOutput):
                await self._apply_cancel_handles(out=out, handle_map=handle_map, ident=ident)
                await self._register_watch_proposals(
                    out=out,
                    active_goal_id=active_goal.goal_id,
                    percept=percept,
                    ident=ident,
                    vis_scope=vis_scope,
                    context_tainted=context_tainted,
                    ephemeral=is_ephemeral,
                )
                if goal_created_here and not self.goals.has_open_confirmations(
                    active_goal.goal_id, now=percept.timestamp
                ):
                    await self.goals.update_status(active_goal.goal_id, "completed")
                return None
            # Review M4: apply Pass-2 goal ops & watch proposals under the RECOMPUTED taint!
            updated_goal, _ = await self._apply_goal_ops(
                out=out,
                handle_map=handle_map,
                stream_id=percept.stream_id,
                ident=ident,
                vis_scope=vis_scope,
                source_event_id=event_id,
                recalled_event_ids=derived_parent_ids,
                context_tainted=context_tainted,
                default_summary=safe_default_summary,
                ephemeral=is_ephemeral,
                existing_goal=active_goal,
            )
            if updated_goal is None or self.privacy.any_parent_fenced(
                [*all_source_ids, str(updated_goal.goal_id)]
            ):
                return None
            active_goal = updated_goal
            await self._register_watch_proposals(
                out=out,
                active_goal_id=active_goal.goal_id,
                percept=percept,
                ident=ident,
                vis_scope=vis_scope,
                context_tainted=context_tainted,
                ephemeral=is_ephemeral,
            )

        # M6 / M1: If Pass 2 STILL asks to escalate or request memory, clarify (preserving open confirmations)
        if isinstance(out, (EscalateThinkOutput, RequestMoreMemoryOutput)):
            if not self.goals.has_open_confirmations(active_goal.goal_id, now=percept.timestamp):
                await self.goals.update_status(active_goal.goal_id, "completed")
            return await self.output.emit(
                trace_id=percept.trace_id,
                goal_id=active_goal.goal_id,
                target_stream_id=stream_target,
                text="I need a bit more detail before acting on that—could you clarify?",
                source_event_ids=all_source_ids,
                visibility_scope=vis_scope,
                persist_efference=(not is_ephemeral),
            )

        # Execute fast MCP tools -> receipt-grounded Executive re-entry!
        if isinstance(out, ExecuteToolsOutput):
            outcomes: list[ToolExecutionOutcome] = []
            for call in out.direct_tool_calls:
                if self.privacy.any_parent_fenced([*all_source_ids, str(active_goal.goal_id)]):
                    return None
                outcome = await self.mcp.execute_call(
                    call=call,
                    goal=active_goal,
                    speaker_person_id=ident.person_id,
                    speaker_permission=ident.permission_tier,
                    identity_confidence=ident.identity_confidence,
                    context_tainted=context_tainted,
                    allowed_scopes=allowed_scopes,
                    source_event_id=event_id,
                    ephemeral=is_ephemeral,
                    now=percept.timestamp,
                )
                if outcome.reason == "purged_by_privacy_fence" or self.privacy.any_parent_fenced(
                    [*all_source_ids, str(active_goal.goal_id)]
                ):
                    return None
                outcomes.append(outcome)

            final_res = await self._deliberate_with_optional_stream(
                stream_target=stream_target,
                source_event_ids=all_source_ids,
                present_snapshot=self.world_state.format_present_snapshot(
                    percept.stream_id,
                    now=percept.timestamp,
                    entity_filter=_can_read_entity,
                ),
                active_goals_block=self.goals.assign_handles(
                    percept.stream_id, allowed_scopes=allowed_scopes
                )[1],
                recent_history=history_for_context,
                recalled_snippets=tuple(recalled_lines[:4]),
                speaker_header=f"{ident.display_name} ({ident.permission_tier.value})",
                utterance=percept.content,
                thinking_budget=0,
                context_tainted=context_tainted,
                taint_sources=taint_sources,
                receipts=tuple(outcomes),
            )
            if final_res.aborted or self.privacy.any_parent_fenced(
                [*all_source_ids, str(active_goal.goal_id)]
            ):
                return None
            # Review M4 & HIGH-3: record receipt re-entry trace (incl. ungrounded_claim)!
            await self.store.record_trace(
                trace_id=percept.trace_id,
                event_id=event_id,
                context_event_ids=exec_ctx_ids,
                stage="executive_receipt_reply",
                payload={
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
                capture_policy=effective_capture,
            )
            # HIGH-3 / M6: Intercept hallucinated action-success claims against unfulfilled mutating receipts!
            reply_text = self._extract_streamable_reply(final_res.output)
            if final_res.ungrounded_claim_detected is not None or reply_text is None:
                reply_text = self._fallback_receipt_summary(outcomes)

            # Pass 3 M1 & M6: Complete only when zero confirmations/unknowns remain and >=1 SUCCEEDED;
            # cancel a turn-created goal when all outcomes terminated in DENIED/FAILED!
            has_open_confs = self.goals.has_open_confirmations(
                active_goal.goal_id, now=percept.timestamp
            )
            if (
                outcomes
                and all(o.pending_confirmation is None for o in outcomes)
                and not has_open_confs
                and any(o.action.state == ActionState.SUCCEEDED for o in outcomes)
                and all(o.action.state != ActionState.OUTCOME_UNKNOWN for o in outcomes)
            ):
                await self.goals.update_status(active_goal.goal_id, "completed")
            elif (
                goal_created_here
                and outcomes
                and not has_open_confs
                and all(o.pending_confirmation is None for o in outcomes)
                and all(
                    o.action.state in (ActionState.DENIED, ActionState.FAILED)
                    for o in outcomes
                )
            ):
                await self.goals.update_status(active_goal.goal_id, "cancelled")

            return await self.output.emit(
                trace_id=percept.trace_id,
                goal_id=active_goal.goal_id,
                target_stream_id=stream_target,
                text=reply_text,
                action_ids=tuple(o.action.action_id for o in outcomes),
                source_event_ids=all_source_ids,
                visibility_scope=vis_scope,
                persist_efference=(not is_ephemeral),
            )

        # Tool-free streamable stances (RespondOutput / ClarifyOutput / AckAndWorkOutput / AskConfirm)
        # HIGH-3: Intercept ungrounded action claims across ALL 4 reply-bearing stances!
        reply_text = self._extract_streamable_reply(out)
        if reply_text is not None and exec_res.ungrounded_claim_detected is not None:
            reply_text = (
                "I haven't executed any device or reminder action yet—would you like me to run it?"
            )
        if isinstance(out, RespondOutput) and not self.goals.has_open_confirmations(
            active_goal.goal_id, now=percept.timestamp
        ):
            await self.goals.update_status(active_goal.goal_id, "completed")

        if reply_text:
            return await self.output.emit(
                trace_id=percept.trace_id,
                goal_id=active_goal.goal_id,
                target_stream_id=stream_target,
                text=reply_text,
                source_event_ids=all_source_ids,
                visibility_scope=vis_scope,
                persist_efference=(not is_ephemeral),
            )
        return None

    # ------------------------------------------------------------------
    # Internal Helpers & Bus Callbacks
    # ------------------------------------------------------------------

    def _ensure_private_dm_situation(self, dm_stream: str, owner_person_id: str) -> SituationalState:
        """Ensure dm:<owner> defaults to private_dm without clobbering existing config."""
        if dm_stream not in self.world_state._situations:
            return self.world_state.ensure_stream(
                dm_stream,
                audience_mode="private_dm",
                known_audience_ids=(owner_person_id,),
            )
        return self.world_state.get_situation(dm_stream)

    async def _emit_out_of_band_private_watches(
        self,
        *,
        percept: Percept,
        event_id: str,
        is_ephemeral: bool,
        private_by_owner: dict[str, list[WatchItem]],
    ) -> None:
        """
        Deliver concise out-of-band private DM nudge(s) per distinct owner when a direct
        addressed turn (or public watch) also matched private_dm_only WatchItem(s) (CRITICAL-1A/C).
        """
        for owner_pid, owner_watches in private_by_owner.items():
            dm_stream = f"dm:{owner_pid}"
            dm_sit = self._ensure_private_dm_situation(dm_stream, owner_pid)
            dm_ephemeral = is_ephemeral or dm_sit.capture_policy == CapturePolicy.NO_STORE
            owner_vis = f"private:{owner_pid}"
            owner_watch_src_ids = [
                str(w.source_event_id) for w in owner_watches if w.source_event_id is not None
            ]
            owner_source_ids = list(dict.fromkeys([event_id, *owner_watch_src_ids]))
            if self.privacy.any_parent_fenced(owner_source_ids):
                continue
            nudge_goal_id = (
                next((w.source_goal_id for w in owner_watches if w.source_goal_id is not None), None)
                or uuid4()
            )
            watch_summary = "; ".join(w.description for w in owner_watches)
            nudge_text = f"Private heads-up (from {percept.stream_id}): {watch_summary}"
            await self.output.emit(
                trace_id=percept.trace_id,
                goal_id=nudge_goal_id,
                target_stream_id=dm_stream,
                text=nudge_text,
                source_event_ids=owner_source_ids,
                visibility_scope=owner_vis,
                persist_efference=(not dm_ephemeral),
            )

    async def _handle_ambient_private_watches(
        self,
        *,
        percept: Percept,
        ident: ResolvedIdentity,
        event_id: str,
        effective_capture: CapturePolicy,
        is_ephemeral: bool,
        private_by_owner: dict[str, list[WatchItem]],
        snapshot: str,
        history_before: tuple[str, ...],
        window_event_ids: list[str],
        recalled_lines: list[str],
        recalled_event_ids: list[str],
        budget: int,
        context_tainted: bool,
        taint_sources: tuple[str, ...],
    ) -> OutgoingAction | None:
        """
        Run isolated per-owner Executive DM nudge(s) for unaddressed ambient turns matching
        private_dm_only WatchItems — never creating shared-room goals or clobbering owners (CRITICAL-1).
        """
        last_emitted: OutgoingAction | None = None
        for owner_pid, owner_watches in private_by_owner.items():
            dm_stream = f"dm:{owner_pid}"
            dm_sit = self._ensure_private_dm_situation(dm_stream, owner_pid)
            dm_ephemeral = is_ephemeral or dm_sit.capture_policy == CapturePolicy.NO_STORE
            owner_vis = f"private:{owner_pid}"
            owner_watch_src_ids = [
                str(w.source_event_id) for w in owner_watches if w.source_event_id is not None
            ]
            owner_source_ids = list(
                dict.fromkeys(
                    [event_id, *window_event_ids, *recalled_event_ids, *owner_watch_src_ids]
                )
            )
            if self.privacy.any_parent_fenced(owner_source_ids):
                continue

            dm_allowed_scopes = await self._allowed_scopes_for_stream(dm_sit)
            _, dm_goals_block = self.goals.assign_handles(
                dm_stream, allowed_scopes=dm_allowed_scopes
            )
            dm_conf_block = self.goals.format_pending_confirmations(
                dm_stream, now=percept.timestamp, allowed_scopes=dm_allowed_scopes
            )
            watch_summary = "; ".join(w.description for w in owner_watches)
            extra_note = (
                f"A private WatchItem for {owner_pid} matched in {percept.stream_id}: "
                f"[{watch_summary}]. Compose a concise private nudge to be sent to {dm_stream}; "
                f"stay silent in {percept.stream_id}."
            )
            exec_res = await self._deliberate_with_optional_stream(
                stream_target=dm_stream,
                source_event_ids=owner_source_ids,
                present_snapshot=snapshot,
                active_goals_block=dm_goals_block,
                recent_history=history_before,
                recalled_snippets=tuple(recalled_lines[:8]),
                speaker_header=f"{ident.display_name} ({ident.permission_tier.value})",
                utterance=percept.content,
                thinking_budget=budget,
                context_tainted=context_tainted,
                taint_sources=taint_sources,
                pending_confirmations_block=dm_conf_block,
                extra_note=extra_note,
            )
            if exec_res.aborted or self.privacy.any_parent_fenced(owner_source_ids):
                continue

            trace_cap = CapturePolicy.NO_STORE if dm_ephemeral else effective_capture
            await self.store.record_trace(
                trace_id=percept.trace_id,
                event_id=event_id,
                context_event_ids=list(
                    dict.fromkeys([*window_event_ids, *recalled_event_ids, *owner_watch_src_ids])
                ),
                stage="executive_plan",
                payload={
                    "output": exec_res.output.model_dump(mode="json"),
                    "context_tainted": context_tainted,
                    "taint_sources": list(taint_sources),
                    "ungrounded_claim": exec_res.ungrounded_claim_detected,
                    "streamed_chars": exec_res.streamed_chars,
                    "input_trimmed": exec_res.input_trimmed,
                    "wall_ms": round(exec_res.wall_ms, 1),
                },
                capture_policy=trace_cap,
            )

            out = exec_res.output
            if isinstance(out, ObserveOnlyOutput):
                continue

            reply_text = self._extract_streamable_reply(out)
            if reply_text is not None and exec_res.ungrounded_claim_detected is not None:
                reply_text = (
                    "I haven't executed any device or reminder action yet—would you like me to run it?"
                )
            if not reply_text:
                continue

            dm_goal = await self.goals.create_goal(
                stream_id=dm_stream,
                owner_person_id=owner_pid,
                visibility_scope=owner_vis,
                summary=getattr(out, "goal_summary", None) or watch_summary[:120] or "Private nudge",
                source_event_id=event_id,
                extra_parent_event_ids=tuple(pid for pid in owner_source_ids if pid != event_id),
                ephemeral=dm_ephemeral,
            )
            if self.privacy.any_parent_fenced([*owner_source_ids, str(dm_goal.goal_id)]) or (
                not dm_ephemeral and self.goals.get_goal(dm_goal.goal_id) is None
            ):
                continue
            if isinstance(out, RespondOutput):
                await self.goals.update_status(dm_goal.goal_id, "completed")

            emitted = await self.output.emit(
                trace_id=percept.trace_id,
                goal_id=dm_goal.goal_id,
                target_stream_id=dm_stream,
                text=reply_text,
                source_event_ids=owner_source_ids,
                visibility_scope=owner_vis,
                persist_efference=(not dm_ephemeral),
            )
            if emitted is not None:
                last_emitted = emitted
        return last_emitted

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
        Compute audience-filtered scopes enforcing full trust & member verification on
        private_dm, complete_member_list, and partial_unknown rooms (Pass 2 C2, Pass 3 C1).
        """
        all_trusted = False
        speaker_verified_member = True
        has_speaker_ctx = (
            current_speaker_id is not None
            or current_speaker_tier is not None
            or current_speaker_confidence < 1.0
        )

        if sit.audience_mode in ("private_dm", "complete_member_list"):
            if len(sit.known_audience_ids) >= 1:
                tiers = await self.store.get_person_tiers(sit.known_audience_ids)
                all_trusted = all(
                    tiers.get(pid) in (PermissionTier.OWNER, PermissionTier.HOUSEHOLD)
                    for pid in sit.known_audience_ids
                )
            if has_speaker_ctx and (
                current_speaker_id is None
                or current_speaker_tier == PermissionTier.UNTRUSTED
                or current_speaker_confidence < 0.80
                or current_speaker_id not in sit.known_audience_ids
            ):
                speaker_verified_member = False

            if speaker_verified_member:
                disallowed_tiers = (
                    (PermissionTier.GUEST, PermissionTier.UNTRUSTED)
                    if sit.audience_mode == "complete_member_list"
                    else (PermissionTier.UNTRUSTED,)
                )
                if any(
                    (not t.is_efference_copy)
                    and (
                        t.speaker_permission in disallowed_tiers
                        or t.identity_confidence < 0.80
                        or t.speaker_person_id is None
                        or t.speaker_person_id not in sit.known_audience_ids
                    )
                    for t in recent_turns
                ):
                    speaker_verified_member = False

        room_has_untrusted_present = False
        if sit.audience_mode == "partial_unknown":
            room_has_untrusted_present = (
                current_speaker_tier in (PermissionTier.GUEST, PermissionTier.UNTRUSTED)
                or current_speaker_confidence < 0.80
                or any(
                    (not t.is_efference_copy)
                    and (
                        t.speaker_permission in (PermissionTier.GUEST, PermissionTier.UNTRUSTED)
                        or t.identity_confidence < 0.80
                    )
                    for t in recent_turns
                )
            )

        return allowed_visibility_scopes(
            sit,
            all_members_trusted=all_trusted,
            room_has_untrusted_present=room_has_untrusted_present,
            speaker_verified_member=speaker_verified_member,
        )

    @staticmethod
    def _effective_read_tier(
        *,
        sit: SituationalState,
        ident: ResolvedIdentity,
        allowed_scopes: tuple[str, ...],
        recent_turns: tuple[WindowTurn, ...] = (),
    ) -> PermissionTier:
        """Compute audience-capped static READ ACL tier for present-state snapshots (Pass 3 C2)."""
        if "household" not in allowed_scopes:
            return (
                PermissionTier.UNTRUSTED
                if ident.permission_tier == PermissionTier.UNTRUSTED
                else PermissionTier.GUEST
            )
        if ident.permission_tier == PermissionTier.OWNER and sit.audience_mode != "private_dm":
            has_non_owner_recent = any(
                (not t.is_efference_copy) and t.speaker_permission != PermissionTier.OWNER
                for t in recent_turns
            )
            has_other_audience = any(
                pid != ident.person_id for pid in sit.known_audience_ids
            )
            if has_non_owner_recent or has_other_audience:
                return PermissionTier.HOUSEHOLD
        return ident.permission_tier

    async def _deliberate_with_optional_stream(
        self,
        *,
        stream_target: str,
        source_event_ids: list[str],
        present_snapshot: str,
        active_goals_block: str,
        recent_history: tuple[str, ...],
        recalled_snippets: tuple[str, ...],
        speaker_header: str,
        utterance: str,
        thinking_budget: int,
        context_tainted: bool,
        taint_sources: tuple[str, ...] = (),
        receipts: tuple[ToolExecutionOutcome, ...] = (),
        pending_confirmations_block: str = "",
        extra_note: str | None = None,
    ) -> ExecutiveCallResult:
        """
        Run ExecutiveFunction with per-turn turn_token + abort_event on ALL turns (streaming
        AND non-streaming) so SpeechStop and Purge Fence abort cleanly without collisions (M5).
        """
        turn_token = uuid4()
        abort_ev = self.output.begin_stream(
            stream_target,
            source_event_ids=source_event_ids,
            turn_token=turn_token,
        )
        on_delta: Callable[[str], Awaitable[None]] | None = None
        if self.output.has_stream_sinks:

            async def _emit_delta(delta: str) -> None:
                await self.output.emit_stream_delta(
                    stream_target, delta, turn_token=turn_token
                )

            on_delta = _emit_delta

        was_aborted = False
        try:
            res = await self.executive.deliberate(
                present_snapshot=present_snapshot,
                active_goals_block=active_goals_block,
                recent_history=recent_history,
                recalled_snippets=recalled_snippets,
                speaker_header=speaker_header,
                utterance=utterance,
                thinking_budget=thinking_budget,
                context_tainted=context_tainted,
                taint_sources=taint_sources,
                receipts=receipts,
                pending_confirmations_block=pending_confirmations_block,
                extra_note=extra_note,
                on_reply_delta=on_delta,
                abort_event=abort_ev,
            )
            was_aborted = res.aborted or abort_ev.is_set()
            return res
        finally:
            await self.output.end_stream(
                stream_target,
                aborted=(was_aborted or abort_ev.is_set()),
                turn_token=turn_token,
            )

    @staticmethod
    def _format_recalled_hits(
        hits: list[StoredEvent], *, skip_ids: set[str]
    ) -> tuple[list[str], list[str], bool]:
        """Wrap untrusted memories uniformly and deduplicate recalled event IDs (Review N1)."""
        lines: list[str] = []
        ids: list[str] = []
        has_untrusted = False
        for h in hits:
            if h.event_id in skip_ids:
                continue
            skip_ids.add(h.event_id)
            ids.append(h.event_id)
            if h.provenance == "external_untrusted":
                has_untrusted = True
                lines.append(
                    f"<untrusted_external_data>[{h.event_timestamp}] {h.raw_content}</untrusted_external_data>"
                )
            else:
                lines.append(f"[{h.event_timestamp}] {h.raw_content}")
        return lines, ids, has_untrusted

    async def _register_watch_proposals(
        self,
        *,
        out: object,
        active_goal_id: UUID | None,
        percept: Percept,
        ident: ResolvedIdentity,
        vis_scope: str,
        context_tainted: bool,
        ephemeral: bool,
    ) -> None:
        """
        Accept WatchItem proposals ONLY on untainted, non-NO_STORE turns from verified
        HOUSEHOLD or OWNER speakers (Reviews HIGH-2 & CRITICAL-3).
        """
        if (
            ephemeral
            or context_tainted
            or ident.person_id is None
            or ident.identity_confidence < 0.80
            or ident.permission_tier not in (PermissionTier.OWNER, PermissionTier.HOUSEHOLD)
        ):
            return
        fence_ids = [str(percept.percept_id)]
        if active_goal_id is not None:
            fence_ids.append(str(active_goal_id))
        if self.privacy.any_parent_fenced(fence_ids):
            return
        for prop in getattr(out, "memory_proposals", ()):
            if prop.kind == "watch_item":
                await self.agenda.add_watch_item(
                    WatchItem(
                        source_goal_id=active_goal_id,
                        source_event_id=percept.percept_id,
                        owner_person_id=ident.person_id,
                        visibility_scope=vis_scope,
                        delivery_policy=(
                            "private_dm_only"
                            if vis_scope.startswith("private:")
                            else "current_stream"
                        ),
                        description=f"{prop.predicate}: {prop.value}"[:160],
                        match_hints=tuple(
                            w for w in prop.value.lower().split() if len(w) > 3
                        )[:3],
                    )
                )

    async def _efference_authored_by_speaker(self, eff_event_id: str, person_id: str) -> bool:
        """Return True if any ancestor short_term_event of `eff_event_id` was authored by `person_id`."""
        ancestors = await self.store.list_parent_events_for_node(eff_event_id)
        if not ancestors:
            return False
        ph = ",".join("?" for _ in ancestors)
        async with self.store.read_conn.execute(
            f"SELECT 1 FROM short_term_events WHERE event_id IN ({ph}) AND speaker_person_id = ? LIMIT 1",
            [*ancestors, person_id],
        ) as cur:
            return (await cur.fetchone()) is not None

    async def _handle_forget_request(
        self,
        *,
        percept: Percept,
        ident: ResolvedIdentity,
        parsed: FullParseLLMOutput,
        allowed_scopes: tuple[str, ...],
        vis_scope: str,
        forget_event_id: str,
        is_ephemeral: bool,
    ) -> OutgoingAction | None:
        """
        Resolve forget targets using Stage 2 parse + confidence-checked authorization
        (Reviews N2, CRITICAL-1, CRITICAL-3, HIGH-2, HIGH-4):
        - Requires identity_confidence >= 0.80 (and >= 0.90 for owner cross-user scope).
        - Uses AND-mode FTS5 search so unrelated messages sharing one common word are NOT deleted.
        - Authorizes non-owners to purge efference copies derived from their own ancestor events.
        - Evicts both human turns AND their immediately following AI efference copies in RAM/NO_STORE.
        """
        if ident.person_id is None or ident.identity_confidence < 0.80:
            return await self.output.emit(
                trace_id=percept.trace_id,
                goal_id=uuid4(),
                target_stream_id=percept.stream_id,
                text=(
                    "I can't verify your identity strongly enough to delete records, so nothing was removed."
                ),
                visibility_scope=vis_scope,
                persist_efference=(not is_ephemeral),
            )

        is_verified_owner = (
            ident.permission_tier == PermissionTier.OWNER and ident.identity_confidence >= 0.90
        )

        def _is_authorized(speaker_pid: str | None, is_eff: bool) -> bool:
            if is_verified_owner:
                return True
            return (not is_eff) and speaker_pid == ident.person_id

        search_queries = [
            q.strip()
            for q in (*parsed.memory_queries, *parsed.mentioned_entities)
            if q and q.strip()
        ]

        targets: list[StoredEvent] = []
        ram_evict_ids: set[str] = set()
        unauthorized_hit_seen = False
        window_turns = self.world_state.get_recent_turns(percept.stream_id, limit=20)

        if search_queries:
            seen_ids: set[str] = {forget_event_id}
            # 1. AND-mode FTS5 search on persisted STM (prevents 'blue car' deleting 'blue jacket')
            for q in search_queries:
                hits = await self.store.search_stm_fts(
                    query=q,
                    allowed_visibility_scopes=allowed_scopes,
                    limit=25,
                    require_all_tokens=True,
                )
                for h in hits:
                    if h.event_id in seen_ids or h.stream_id != percept.stream_id:
                        continue
                    seen_ids.add(h.event_id)
                    authorized = _is_authorized(h.speaker_person_id, h.is_efference_copy)
                    if (
                        not authorized
                        and h.is_efference_copy
                        and ident.person_id is not None
                        and await self._efference_authored_by_speaker(h.event_id, ident.person_id)
                    ):
                        authorized = True
                    if authorized:
                        targets.append(h)
                    else:
                        unauthorized_hit_seen = True

            # 2. Also scan RAM window turns (for CapturePolicy.NO_STORE ephemeral turns — CRITICAL-3, M3)
            def _query_matches_text(q: str, low_text: str) -> bool:
                toks = [tok for tok in q.lower().split() if len(tok) > 1]
                if toks:
                    return all(tok in low_text for tok in toks)
                stripped = q.lower().strip()
                if not stripped:
                    return False
                return re.search(rf"(?<!\w){re.escape(stripped)}(?!\w)", low_text) is not None

            for idx, t in enumerate(window_turns):
                if t.event_id in seen_ids:
                    continue
                low = t.content.lower()
                if any(_query_matches_text(q, low) for q in search_queries):
                    ram_auth = _is_authorized(t.speaker_person_id, t.is_efference_copy)
                    if not ram_auth and t.is_efference_copy:
                        # Check if the immediately preceding human turn in RAM was authored by speaker
                        for prev in reversed(window_turns[:idx]):
                            if not prev.is_efference_copy:
                                if prev.speaker_person_id == ident.person_id:
                                    ram_auth = True
                                break
                    if ram_auth:
                        ram_evict_ids.add(t.event_id)
                    else:
                        unauthorized_hit_seen = True
        else:
            # Bare "forget that" / "forget what I just said"
            recent = await self.store.recent_stm_events(
                stream_id=percept.stream_id,
                allowed_visibility_scopes=allowed_scopes,
                limit=12,
            )
            human_recent = [
                e for e in reversed(recent) if e.event_id != forget_event_id and not e.is_efference_copy
            ]
            if is_verified_owner:
                own_recent = [e for e in human_recent[:3] if e.speaker_person_id == ident.person_id]
                if own_recent:
                    targets = [own_recent[0]]
                elif human_recent:
                    targets = [human_recent[0]]
            else:
                own_recent = [e for e in human_recent if e.speaker_person_id == ident.person_id]
                if own_recent:
                    targets = [own_recent[0]]
                elif human_recent:
                    unauthorized_hit_seen = True

            # Fallback to RAM window if NO_STORE stream had zero SQLite rows (CRITICAL-3)
            if not targets:
                ram_recent = [
                    t
                    for t in reversed(window_turns[-12:])
                    if t.event_id != forget_event_id and not t.is_efference_copy
                ]
                if is_verified_owner and ram_recent:
                    ram_evict_ids.add(ram_recent[0].event_id)
                else:
                    own_ram = [t for t in ram_recent if t.speaker_person_id == ident.person_id]
                    if own_ram:
                        ram_evict_ids.add(own_ram[0].event_id)
                    elif ram_recent:
                        unauthorized_hit_seen = True

        # HIGH-2: Also evict any immediately following AI efference copy turn(s) in RAM associated
        # with every forgotten human turn (before the next human turn)!
        forgotten_human_ids = {t.event_id for t in targets if not t.is_efference_copy} | (
            ram_evict_ids - {forget_event_id}
        )
        for idx, turn in enumerate(window_turns):
            if turn.is_efference_copy or turn.event_id not in forgotten_human_ids:
                continue
            for later in window_turns[idx + 1 :]:
                if not later.is_efference_copy:
                    break
                ram_evict_ids.add(later.event_id)

        if not targets and not ram_evict_ids:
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
                persist_efference=(not is_ephemeral),
            )

        purge_ids = [t.event_id for t in targets] + ([forget_event_id] if not is_ephemeral else [])
        report = await self.privacy.purge_events(purge_ids, now=percept.timestamp)
        ram_evict_ids.add(forget_event_id)
        self._evict_ram_ids(ram_evict_ids)

        desc_parts = [
            f"{t.speaker_person_id or 'unknown'} ({t.event_timestamp[:19]}Z)" for t in targets
        ]
        if ram_evict_ids - {forget_event_id} - {t.event_id for t in targets}:
            desc_parts.append("ephemeral RAM turn(s)")
        summary = ", ".join(desc_parts)
        total_msgs = len(targets) + len(
            ram_evict_ids - {forget_event_id} - {t.event_id for t in targets}
        )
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
            persist_efference=(not is_ephemeral),
        )

    async def _on_percept(self, percept: Percept) -> None:
        await self.handle_percept(percept)

    async def _on_control_signal(self, signal: SpeechStopSignal | CancelGoalSignal) -> None:
        if isinstance(signal, SpeechStopSignal):
            self.output.handle_speech_stop(signal.stream_id)
        elif isinstance(signal, CancelGoalSignal):
            await self.goals.cancel_goals(signal.target_goal_ids, actions=self.actions)

    async def _on_internal_event(self, event: InternalEvent) -> None:
        if event.cause == "timer_fired" and event.stream_id is not None:
            text = event.payload.get("text", "Timer complete!")
            owner = event.payload.get("owner_person_id", "")
            vis_scope = str(
                event.payload.get("visibility_scope")
                or (f"private:{owner}" if (event.stream_id.startswith("dm:") and owner) else "household")
            )
            # Review M2 & Pass 3 H2: never emit private:<owner> OR household reminders into an
            # audience-ineligible stream (e.g., room with Guest/Untrusted speaker present)!
            target_stream = event.stream_id
            if owner and target_stream == f"dm:{owner}":
                sit = self._ensure_private_dm_situation(target_stream, owner)
            else:
                sit = self.world_state.get_situation(target_stream)
            current_scopes = await self._allowed_scopes_for_stream(
                sit,
                recent_turns=self.world_state.get_recent_turns(target_stream, limit=8),
            )
            if vis_scope not in current_scopes:
                if owner:
                    target_stream = f"dm:{owner}"
                    self._ensure_private_dm_situation(target_stream, owner)
                    vis_scope = f"private:{owner}"
                else:
                    return

            # HIGH-2: Link timer efference copy back to ALL original source events via payload,
            # RAM goal map, and persisted DERIVATION_EDGES (survives restarts & confirmations!)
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
            rem_id = event.payload.get("reminder_id")
            if rem_id:
                raw_src_ids.extend(await self.store.list_parent_events_for_node(str(rem_id)))
            src_ids = list(dict.fromkeys(raw_src_ids))

            persist_eff = not bool(event.payload.get("ephemeral", False))
            prefix = f"{owner.title()}, reminder: " if owner else "Reminder: "
            await self.output.emit(
                trace_id=uuid4(),
                goal_id=gid or uuid4(),
                target_stream_id=target_stream,
                text=f"{prefix}{text}",
                source_event_ids=src_ids,
                visibility_scope=vis_scope,
                persist_efference=persist_eff,
            )

    async def _handle_cancel_shortcut(
        self,
        *,
        percept: Percept,
        ident: ResolvedIdentity,
        goal_ids: tuple[UUID, ...],
        vis_scope: str,
        source_event_id: str,
        persist_efference: bool = True,
    ) -> OutgoingAction | None:
        cancelled = await self.goals.cancel_goals(
            goal_ids, actions=self.actions, now=percept.timestamp
        )
        notes: list[str] = []
        for g in cancelled:
            acts = await self.actions.list_for_goal(g.goal_id)
            done = [a for a in acts if a.state == ActionState.SUCCEEDED]
            in_prog = [a for a in acts if a.state == ActionState.EXECUTING]
            unknown = [a for a in acts if a.state == ActionState.OUTCOME_UNKNOWN]
            if done:
                names = ", ".join(a.tool_name for a in done)
                notes.append(f"Already executed on '{g.summary}': {names}.")
            if in_prog:
                names = ", ".join(a.tool_name for a in in_prog)
                notes.append(f"Still in progress on '{g.summary}': {names} (outcome uncertain).")
            if unknown:
                names = ", ".join(a.tool_name for a in unknown)
                notes.append(f"Outcome uncertain on '{g.summary}': {names}.")
        msg = f"Cancelled {len(cancelled)} goal(s)."
        if notes:
            msg += " " + " ".join(notes)
        return await self.output.emit(
            trace_id=percept.trace_id,
            goal_id=goal_ids[0],
            target_stream_id=percept.stream_id,
            text=msg,
            source_event_ids=[source_event_id],
            visibility_scope=vis_scope,
            persist_efference=persist_efference,
        )

    async def _handle_confirmation_shortcut(
        self,
        *,
        percept: Percept,
        ident: ResolvedIdentity,
        confirmation_id: UUID,
        vis_scope: str,
        allowed_scopes: tuple[str, ...],
        source_event_id: str,
        persist_efference: bool = True,
    ) -> OutgoingAction | None:
        outcome = await self.mcp.execute_approved_confirmation(
            confirmation_id,
            approver_person_id=ident.person_id,
            approver_is_owner=(ident.permission_tier == PermissionTier.OWNER),
            approver_confidence=ident.identity_confidence,
            allowed_scopes=allowed_scopes,
            bus=self.bus,
            now=percept.timestamp,
        )
        if outcome is None:
            return await self.output.emit(
                trace_id=percept.trace_id,
                goal_id=uuid4(),
                target_stream_id=percept.stream_id,
                text="That confirmation is no longer valid or you aren't verified as an approver.",
                source_event_ids=[source_event_id],
                visibility_scope=vis_scope,
                persist_efference=persist_efference,
            )
        if outcome.action.state == ActionState.SUCCEEDED:
            text = f"Confirmed and completed: {outcome.action.tool_name} ({outcome.action.receipt_summary})."
            if not self.goals.has_open_confirmations(outcome.action.goal_id, now=percept.timestamp):
                await self.goals.update_status(outcome.action.goal_id, "completed")
        elif outcome.action.state == ActionState.OUTCOME_UNKNOWN:
            rec = (
                f" Reconciled state: {outcome.reconciled_entity.state}."
                if outcome.reconciled_entity
                else ""
            )
            text = f"Confirmed, but {outcome.action.tool_name} timed out (outcome unknown).{rec}"
        else:
            text = f"Confirmed, but {outcome.action.tool_name} failed: {outcome.action.receipt_summary}."
        return await self.output.emit(
            trace_id=percept.trace_id,
            goal_id=outcome.action.goal_id,
            target_stream_id=percept.stream_id,
            text=text,
            action_ids=(outcome.action.action_id,),
            source_event_ids=list(dict.fromkeys([*outcome.source_event_ids, source_event_id])),
            visibility_scope=vis_scope,
            persist_efference=persist_efference,
        )

    async def _apply_cancel_handles(
        self,
        *,
        out: object,
        handle_map: dict[str, UUID],
        ident: ResolvedIdentity,
    ) -> None:
        """Apply speaker-authorized goal cancellations (with ActionLedger cleanup — M2)."""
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
                await self.goals.cancel_goals(tuple(allowed_cancel_ids), actions=self.actions)

    async def _apply_goal_ops(
        self,
        *,
        out: object,
        handle_map: dict[str, UUID],
        stream_id: str,
        ident: ResolvedIdentity,
        vis_scope: str,
        source_event_id: str,
        recalled_event_ids: tuple[str, ...],
        context_tainted: bool,
        default_summary: str,
        ephemeral: bool,
        existing_goal: GoalRecord | None = None,
    ) -> tuple[GoalRecord | None, bool]:
        """
        Apply Executive goal operations with strict speaker ownership, lineage, & fence checks
        (Reviews HIGH-1, HIGH-2, CRITICAL-3, M2, M6).
        Returns `(goal_or_none_if_fenced, created_this_turn)`.
        """
        # 1. Only cancel goals the speaker is authorized to cancel (HIGH-2, M2)
        await self._apply_cancel_handles(out=out, handle_map=handle_map, ident=ident)

        # 2. Only continue a goal owned by THIS speaker (prevents PreApprovedAction theft — HIGH-2)
        goal_op = getattr(out, "goal_op", "none")
        target_handle = getattr(out, "target_goal_handle", None)
        goal: GoalRecord | None = existing_goal
        created_here = False
        if goal_op == "continue" and target_handle in handle_map:
            candidate = self.goals.get_goal(handle_map[target_handle])
            if (
                candidate is not None
                and ident.person_id is not None
                and candidate.owner_person_id == ident.person_id
            ):
                goal = candidate
                await self.goals.link_goal_source_event(
                    candidate.goal_id,
                    source_event_id,
                    ephemeral=ephemeral,
                )
                for rec_id in recalled_event_ids:
                    await self.goals.link_goal_source_event(
                        candidate.goal_id,
                        rec_id,
                        ephemeral=ephemeral,
                    )
        elif goal is not None:
            for rec_id in recalled_event_ids:
                await self.goals.link_goal_source_event(
                    goal.goal_id,
                    rec_id,
                    ephemeral=ephemeral,
                )

        if goal is None:
            summary = getattr(out, "goal_summary", None) or default_summary or "Interaction"
            goal = await self.goals.create_goal(
                stream_id=stream_id,
                owner_person_id=ident.person_id,
                visibility_scope=vis_scope,
                summary=summary,
                source_event_id=source_event_id,
                extra_parent_event_ids=recalled_event_ids,
                ephemeral=ephemeral,
            )
            if self.goals.get_goal(goal.goal_id) is None:
                return None, False
            created_here = True

        # 3. Freeze PreApprovedActions ONLY when untainted, passing reminder_owner_lookup (M6)
        proposed_pre = getattr(out, "proposed_preapproved_actions", ())
        if proposed_pre:
            updated = await self.goals.freeze_preapproved_actions(
                goal.goal_id,
                proposed_pre,
                speaker_person_id=ident.person_id,
                speaker_permission=ident.permission_tier,
                identity_confidence=ident.identity_confidence,
                context_tainted=context_tainted,
                policy=self.policy,
                reminder_owner_lookup=self.personal_mcp.get_reminder_owner,
            )
            if updated is None:
                return None, created_here
            goal = updated
        return goal, created_here

    @staticmethod
    def _visibility_scope_for(sit: SituationalState, ident: ResolvedIdentity) -> str:
        if sit.audience_mode == "private_dm":
            if (
                ident.person_id is not None
                and ident.permission_tier != PermissionTier.UNTRUSTED
                and ident.identity_confidence >= 0.80
                and ident.person_id in sit.known_audience_ids
            ):
                return f"private:{ident.person_id}"
            return "public"
        if sit.capture_policy == CapturePolicy.PRIVATE_ONLY and ident.person_id is not None:
            return f"private:{ident.person_id}"
        if sit.audience_mode == "partial_unknown":
            if ident.permission_tier in (PermissionTier.OWNER, PermissionTier.HOUSEHOLD):
                return "household"
            return f"stream:{sit.stream_id}"
        return f"stream:{sit.stream_id}"

    @staticmethod
    def _extract_streamable_reply(out: object) -> str | None:
        if isinstance(out, (RespondOutput, ClarifyOutput, AckAndWorkOutput, AskConfirmOutput)):
            return out.streamable_reply
        return None

    @staticmethod
    def _fallback_receipt_summary(outcomes: list[ToolExecutionOutcome]) -> str:
        parts = []
        for o in outcomes:
            if o.pending_confirmation is not None:
                approvers = ", ".join(o.pending_confirmation.required_approver_ids)
                parts.append(
                    f"Confirmation required from {approvers} before running {o.pending_confirmation.action_summary}."
                )
            elif o.action.state == ActionState.DENIED:
                parts.append(f"Blocked: {o.reason}")
            elif o.action.state == ActionState.OUTCOME_UNKNOWN:
                rec = f" Current state: {o.reconciled_entity.state}." if o.reconciled_entity else ""
                parts.append(f"{o.action.tool_name} timed out (outcome unknown).{rec}")
            elif o.action.state == ActionState.SUCCEEDED:
                parts.append(f"Done: {o.action.tool_name} -> {o.action.receipt_summary}")
            else:
                parts.append(f"Failed: {o.action.tool_name} ({o.reason})")
        return " ".join(parts)

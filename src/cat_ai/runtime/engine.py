"""
Phase 1 CognitiveEngine: full stateful ambient cognitive loop (ARCHITECTURE.md v2.2 §2-9).

Wires together:
- SqliteCognitiveStore + PrivacyManager (single DB, atomic purge, crash/restart recovery)
- EventBus (external Percepts + typed InternalEvents + SpeechStop/CancelGoal signals)
- WorldStateManager + AttentionAgendaManager
- IdentityResolver + Stage 0/1/2 Perception (Stage 2 runs on both N and E; low-mass routes to N)
- SecurityPolicyEngine (code-derived target_resource + ACLs + 4-source taint recomputed on re-entry)
- GoalManager + write-ahead ActionLedger (startup crash recovery) + MCPRegistry (persisted reminders)
- ExecutiveFunction (input-budgeted + live SafeReplyStreamer) + deterministic OutputCoordinator
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from datetime import timedelta
from pathlib import Path
from typing import Literal, Self
from uuid import UUID, uuid4

from cat_ai.bus.event_bus import CancelGoalSignal, EventBus, SpeechStopSignal
from cat_ai.config import AppConfig, load_config
from cat_ai.executive.actions import ActionLedger
from cat_ai.executive.goals import GoalManager
from cat_ai.executive.planner import ExecutiveFunction
from cat_ai.mcp.builtin_servers.personal import PersonalMcpServer
from cat_ai.mcp.builtin_servers.virtual_home import VirtualHomeMcpServer
from cat_ai.mcp.registry import MCPRegistry, ToolExecutionOutcome
from cat_ai.memory.privacy import PrivacyManager, PurgeReport
from cat_ai.memory.sqlite_store import SqliteCognitiveStore, StoredEvent
from cat_ai.output.coordinator import OutputCoordinator, OutputSink, StreamDeltaSink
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
    ExecuteToolsOutput,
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
        self.privacy = PrivacyManager(self.store, on_ram_evict=self._evict_ram_ids)

        self.personal_mcp = PersonalMcpServer(self.bus, store=self.store)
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
        self.output = OutputCoordinator(
            store=self.store,
            world_state=self.world_state,
            privacy=self.privacy,
        )

        self._last_event_by_stream: dict[str, list[str]] = {}
        self.bus.subscribe_percepts(self._on_percept)
        self.bus.subscribe_internal(self._on_internal_event)
        self.bus.subscribe_control(self._on_control_signal)

    def _evict_ram_ids(self, purged_ids: set[str]) -> None:
        self.world_state.evict_ids(purged_ids)
        self.agenda.evict_ids(purged_ids)
        self.goals.evict_ids(purged_ids)
        self.personal_mcp.evict_ids(purged_ids)
        for sid, evs in self._last_event_by_stream.items():
            self._last_event_by_stream[sid] = [e for e in evs if e not in purged_ids]

    async def start(self) -> None:
        """Open SQLite, seed static RBAC, restore persisted state, and recover stuck actions."""
        await self.store.open()
        await self.identity.bootstrap_from_config(self.config.security)
        await self.world_state.load_from_store()
        await self.agenda.load_from_store()
        await self.goals.load_from_store()
        await self.personal_mcp.load_from_store()
        # Review N4: move any actions stranded in EXECUTING from a prior crash to OUTCOME_UNKNOWN
        recovered = await self.actions.recover_stuck_executing()
        if recovered:
            await self.mcp.reconcile_startup_unknowns(recovered)

    async def close(self) -> None:
        self.personal_mcp.close()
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

    def register_stream_sink(self, sink: StreamDeltaSink) -> None:
        self.output.register_stream_sink(sink)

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
        """Purge the most recent `count` raw events (and all derived records) in `stream_id`."""
        evs = self._last_event_by_stream.get(stream_id, [])
        targets = evs[-count:] if count > 0 else []
        return await self.privacy.purge_events(targets)

    # ------------------------------------------------------------------
    # Main Percept Handling Loop
    # ------------------------------------------------------------------

    async def handle_percept(self, percept: Percept) -> OutgoingAction | None:
        """Process a single Percept through Stage 0 -> 1 -> 2 -> Executive -> Output."""
        sit = self.world_state.get_situation(percept.stream_id)
        ident = await self.identity.resolve(percept.source, audience_mode=sit.audience_mode)
        vis_scope = self._visibility_scope_for(sit, ident)
        event_id = str(percept.percept_id)

        recent_before = self.world_state.get_recent_turns(percept.stream_id, limit=8)
        history_before = tuple(f"{t.speaker_label}: {t.content}" for t in recent_before)
        window_event_ids = [t.event_id for t in recent_before]

        ret_days = self.config.security.retention_days.get(ident.permission_tier)
        ret_exp = (
            percept.timestamp + timedelta(days=ret_days) if ret_days is not None else None
        )
        provenance = (
            "user_stated"
            if ident.permission_tier in (PermissionTier.OWNER, PermissionTier.HOUSEHOLD)
            else "external_untrusted"
        )

        # Record into RAM ring buffer and SQLite STM (unless NO_STORE)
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
        if sit.capture_policy != CapturePolicy.NO_STORE:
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
                capture_policy=sit.capture_policy,
            )
            self._last_event_by_stream.setdefault(percept.stream_id, []).append(event_id)

        # Stage 0: Sub-millisecond addressed-to-AI Pre-Gate
        active_goals = self.goals.active_goals_for_stream(percept.stream_id)
        pending_confs = self.goals.pending_confirmations_for_stream(
            percept.stream_id, now=percept.timestamp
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
        )
        await self.store.record_trace(
            trace_id=percept.trace_id,
            event_id=event_id,
            stage="stage0_pre_gate",
            payload={"route": pre.route, "reason": pre.reason, "addressed": pre.addressed_to_ai},
            capture_policy=sit.capture_policy,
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

        if pre.route == "cancel_goal" and pre.target_goal_ids:
            return await self._handle_cancel_shortcut(
                percept=percept,
                ident=ident,
                goal_ids=pre.target_goal_ids,
                vis_scope=vis_scope,
                source_event_id=event_id,
            )

        if pre.route == "confirmation_reply" and pre.matched_confirmation_id is not None:
            return await self._handle_confirmation_shortcut(
                percept=percept,
                ident=ident,
                confirmation_id=pre.matched_confirmation_id,
                vis_scope=vis_scope,
                source_event_id=event_id,
            )

        # Stage 1: 1-Token Logprob Micro-Gate on Slot 0 (skipped if hard direct address)
        active_agenda = self.agenda.active_agenda(now=percept.timestamp)
        matched_watches: tuple[WatchItem, ...] = ()
        stage1_msgs: list[dict[str, str]]
        gate_decision: Literal["S", "N", "E"] = "E"
        low_confidence_fallback = False

        if pre.route == "stage1_micro_gate":
            gate_out = await self.micro_gate.evaluate(
                percept=percept,
                speaker_label=ident.display_name,
                situation=sit,
                recent_history=history_before,
                agenda=active_agenda,
                in_active_latch=pre.addressed_to_ai,
            )
            stage1_msgs = gate_out.stage1_messages
            matched_watches = gate_out.matched_watch_items
            gate_decision = gate_out.result.decision
            low_confidence_fallback = gate_out.result.low_confidence_fallback
            await self.store.record_trace(
                trace_id=percept.trace_id,
                event_id=event_id,
                context_event_ids=window_event_ids,
                stage="stage1_micro_gate",
                payload=gate_out.result.model_dump(mode="json"),
                capture_policy=sit.capture_policy,
            )
            if gate_decision == "S":
                return None
        else:
            matched_watches = detect_matched_watch_items(percept, active_agenda)
            stage1_msgs = build_stage1_messages(
                agenda=active_agenda,
                recent_history=history_before,
                latest_line=f"{ident.display_name}: {percept.content}",
                floor_holder=sit.floor_holder_person_id,
                in_active_latch=True,
            )

        # Stage 2: Suffix-extended Full Parse on Slot 0 (runs on BOTH N and E — Review S3!)
        parsed = await self.full_parser.parse(stage1_messages=stage1_msgs)
        await self.store.record_trace(
            trace_id=percept.trace_id,
            event_id=event_id,
            context_event_ids=window_event_ids,
            stage="stage2_full_parse",
            payload=parsed.model_dump(mode="json"),
            capture_policy=sit.capture_policy,
        )
        if sit.capture_policy != CapturePolicy.NO_STORE:
            await self.store.update_short_term_event_parsed(
                event_id, parsed.model_dump(mode="json")
            )

        # Review N5 + S3: On N decision, stay silent after recording Stage 2 parse unless
        # Stage 1 was unsure (low_confidence_fallback) AND Stage 2 confirms direct address/request.
        if gate_decision == "N":
            allow_engage = pre.addressed_to_ai or bool(active_agenda.items)
            should_escalate = (
                low_confidence_fallback
                and allow_engage
                and (
                    parsed.target_kind == "self"
                    or parsed.intent
                    in (
                        IntentType.DIRECT_REQUEST,
                        IntentType.FORGET_REQUEST,
                        IntentType.CONFIRMATION_REPLY,
                    )
                )
            )
            if not should_escalate:
                return None

        # Mark any matched WatchItems fired so cooldown engages immediately
        target_stream_override: str | None = None
        target_vis_override: str | None = None
        for watch in matched_watches:
            await self.agenda.mark_fired(watch.watch_id, now=percept.timestamp)
            if (
                watch.delivery_policy == "private_dm_only"
                and not pre.addressed_to_ai
                and sit.audience_mode != "private_dm"
            ):
                target_stream_override = f"dm:{watch.owner_person_id}"
                target_vis_override = f"private:{watch.owner_person_id}"

        allowed_scopes = allowed_visibility_scopes(sit)

        # Deterministic, Permission-Checked, Semantic Forget-Request Handling (Review N2)
        if parsed.intent == IntentType.FORGET_REQUEST:
            return await self._handle_forget_request(
                percept=percept,
                ident=ident,
                parsed=parsed,
                allowed_scopes=allowed_scopes,
                vis_scope=vis_scope,
                forget_event_id=event_id,
            )

        # Audience-filtered raw STM FTS5 recall (NEVER leaks private:<person_id> to shared rooms)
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

        # Complete 4-source taint computation
        context_tainted, taint_sources = compute_turn_taint(
            recent_turns=recent_before,
            speaker_permission=ident.permission_tier,
            identity_confidence=ident.identity_confidence,
            has_untrusted_memory=has_untrusted_mem,
        )

        # Prepare Executive call on Slot 1 with pre-generation thinking budget
        exec_role = self.config.models.current_profile.roles["executive"]
        budget = select_thinking_budget(parsed, exec_role)
        handle_map, goals_block = self.goals.assign_handles(percept.stream_id)
        snapshot = self.world_state.format_present_snapshot(
            percept.stream_id, now=percept.timestamp
        )

        extra_note: str | None = None
        if target_stream_override is not None:
            extra_note = (
                f"A private WatchItem matched in a shared room. Compose a concise private nudge "
                f"to be sent to {target_stream_override}; stay silent in {percept.stream_id}."
            )

        stream_target = target_stream_override or percept.stream_id
        exec_res = await self._deliberate_with_optional_stream(
            stream_target=stream_target,
            present_snapshot=snapshot,
            active_goals_block=goals_block,
            recent_history=history_before,
            recalled_snippets=tuple(recalled_lines[:8]),
            speaker_header=f"{ident.display_name} ({ident.permission_tier.value})",
            utterance=percept.content,
            thinking_budget=budget,
            context_tainted=context_tainted,
            taint_sources=taint_sources,
            extra_note=extra_note,
        )
        await self.store.record_trace(
            trace_id=percept.trace_id,
            event_id=event_id,
            context_event_ids=[*window_event_ids, *recalled_event_ids],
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
            capture_policy=sit.capture_policy,
        )

        out = exec_res.output

        # Resolve goal_op + freeze untainted PreApprovedActions
        active_goal = await self._apply_goal_ops(
            out=out,
            handle_map=handle_map,
            stream_id=percept.stream_id,
            ident=ident,
            vis_scope=vis_scope,
            source_event_id=event_id,
            context_tainted=context_tainted,
            default_summary=parsed.topic_summary,
        )

        # Register any proposed WatchItems
        await self._register_watch_proposals(
            out=out,
            active_goal_id=active_goal.goal_id,
            percept=percept,
            ident=ident,
            vis_scope=vis_scope,
        )

        if isinstance(out, ObserveOnlyOutput):
            return None

        # Bounded 1-step extra memory lookup WITH untrusted wrapping & taint recomputation (Review N1!)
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
            has_untrusted_mem = has_untrusted_mem or more_untrusted

            # CRITICAL (Review N1): Recompute taint BEFORE re-entering Executive AND before any tools!
            context_tainted, taint_sources = compute_turn_taint(
                recent_turns=recent_before,
                speaker_permission=ident.permission_tier,
                identity_confidence=ident.identity_confidence,
                has_untrusted_memory=has_untrusted_mem,
            )

            exec_res = await self._deliberate_with_optional_stream(
                stream_target=stream_target,
                present_snapshot=snapshot,
                active_goals_block=goals_block,
                recent_history=history_before,
                recalled_snippets=tuple(recalled_lines[:10]),
                speaker_header=f"{ident.display_name} ({ident.permission_tier.value})",
                utterance=percept.content,
                thinking_budget=select_thinking_budget(parsed, exec_role, is_reentry=True),
                context_tainted=context_tainted,
                taint_sources=taint_sources,
                extra_note=extra_note,
            )
            out = exec_res.output
            await self.store.record_trace(
                trace_id=percept.trace_id,
                event_id=event_id,
                context_event_ids=[*window_event_ids, *recalled_event_ids],
                stage="executive_reentry_memory",
                payload={
                    "output": out.model_dump(mode="json"),
                    "context_tainted": context_tainted,
                    "taint_sources": list(taint_sources),
                    "streamed_chars": exec_res.streamed_chars,
                    "wall_ms": round(exec_res.wall_ms, 1),
                },
                capture_policy=sit.capture_policy,
            )
            await self._register_watch_proposals(
                out=out,
                active_goal_id=active_goal.goal_id,
                percept=percept,
                ident=ident,
                vis_scope=vis_scope,
            )
            if isinstance(out, ObserveOnlyOutput):
                return None

        # Execute fast MCP tools -> receipt-grounded Executive re-entry!
        if isinstance(out, ExecuteToolsOutput):
            outcomes: list[ToolExecutionOutcome] = []
            for call in out.direct_tool_calls:
                outcome = await self.mcp.execute_call(
                    call=call,
                    goal=active_goal,
                    speaker_person_id=ident.person_id,
                    speaker_permission=ident.permission_tier,
                    identity_confidence=ident.identity_confidence,
                    context_tainted=context_tainted,
                    source_event_id=event_id,
                    now=percept.timestamp,
                )
                outcomes.append(outcome)

            # Re-enter Executive strictly with validated ActionRecord receipts
            final_res = await self._deliberate_with_optional_stream(
                stream_target=stream_target,
                present_snapshot=self.world_state.format_present_snapshot(percept.stream_id),
                active_goals_block=self.goals.assign_handles(percept.stream_id)[1],
                recent_history=history_before,
                recalled_snippets=tuple(recalled_lines[:4]),
                speaker_header=f"{ident.display_name} ({ident.permission_tier.value})",
                utterance=percept.content,
                thinking_budget=0,  # Fast receipt-grounded verbalization
                context_tainted=context_tainted,
                taint_sources=taint_sources,
                receipts=tuple(outcomes),
            )
            reply_text = self._extract_streamable_reply(final_res.output)
            if reply_text is None:
                reply_text = self._fallback_receipt_summary(outcomes)

            if all(o.pending_confirmation is None for o in outcomes):
                await self.goals.update_status(active_goal.goal_id, "completed")

            return await self.output.emit(
                trace_id=percept.trace_id,
                goal_id=active_goal.goal_id,
                target_stream_id=stream_target,
                text=reply_text,
                action_ids=tuple(o.action.action_id for o in outcomes),
                source_event_ids=[event_id],
                visibility_scope=target_vis_override or vis_scope,
            )

        # Tool-free streamable stances (RespondOutput / ClarifyOutput / AckAndWorkOutput / AskConfirm)
        reply_text = self._extract_streamable_reply(out)
        if isinstance(out, RespondOutput) and exec_res.ungrounded_claim_detected is not None:
            reply_text = (
                "I haven't executed any device or reminder action yet—would you like me to run it?"
            )
        if isinstance(out, RespondOutput):
            await self.goals.update_status(active_goal.goal_id, "completed")

        if reply_text:
            return await self.output.emit(
                trace_id=percept.trace_id,
                goal_id=active_goal.goal_id,
                target_stream_id=stream_target,
                text=reply_text,
                source_event_ids=[event_id],
                visibility_scope=target_vis_override or vis_scope,
            )
        return None

    # ------------------------------------------------------------------
    # Internal Helpers & Bus Callbacks
    # ------------------------------------------------------------------

    async def _deliberate_with_optional_stream(
        self,
        *,
        stream_target: str,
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
        extra_note: str | None = None,
    ):
        """Run ExecutiveFunction with live SafeReplyStreamer whenever stream sinks are attached."""
        if not self.output.has_stream_sinks:
            return await self.executive.deliberate(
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
                extra_note=extra_note,
            )

        abort_ev = self.output.begin_stream(stream_target)
        on_delta: Callable[[str], Awaitable[None]] = (
            lambda delta: self.output.emit_stream_delta(stream_target, delta)
        )
        try:
            return await self.executive.deliberate(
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
                extra_note=extra_note,
                on_reply_delta=on_delta,
                abort_event=abort_ev,
            )
        finally:
            self.output.end_stream(stream_target)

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
        active_goal_id: UUID,
        percept: Percept,
        ident: ResolvedIdentity,
        vis_scope: str,
    ) -> None:
        for prop in getattr(out, "memory_proposals", ()):
            if prop.kind == "watch_item" and ident.person_id is not None:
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

    async def _handle_forget_request(
        self,
        *,
        percept: Percept,
        ident: ResolvedIdentity,
        parsed: FullParseLLMOutput,
        allowed_scopes: tuple[str, ...],
        vis_scope: str,
        forget_event_id: str,
    ) -> OutgoingAction | None:
        """
        Resolve forget targets using Stage 2 parse + authorization checks (Review N2):
        - Owners may forget matching messages in the stream (preferring explicit semantic hits).
        - Non-owners (household/guest) may ONLY forget their own messages.
        - Never lies 'Forgotten' when nothing authorized matched; describes what was removed
          without echoing sensitive text back into STM.
        """
        if ident.person_id is None:
            return await self.output.emit(
                trace_id=percept.trace_id,
                goal_id=uuid4(),
                target_stream_id=percept.stream_id,
                text="I can't verify who is asking, so I didn't delete any records.",
                visibility_scope=vis_scope,
            )

        is_owner = ident.permission_tier == PermissionTier.OWNER

        def _is_authorized(ev: StoredEvent) -> bool:
            return is_owner or ev.speaker_person_id == ident.person_id

        search_queries = [
            q.strip()
            for q in (*parsed.memory_queries, *parsed.mentioned_entities)
            if q and q.strip()
        ]

        targets: list[StoredEvent] = []
        unauthorized_hit_seen = False

        if search_queries:
            seen_ids: set[str] = {forget_event_id}
            for q in search_queries:
                hits = await self.store.search_stm_fts(
                    query=q, allowed_visibility_scopes=allowed_scopes, limit=12
                )
                for h in hits:
                    if (
                        h.event_id in seen_ids
                        or h.stream_id != percept.stream_id
                        or h.is_efference_copy
                    ):
                        continue
                    seen_ids.add(h.event_id)
                    if _is_authorized(h):
                        targets.append(h)
                    else:
                        unauthorized_hit_seen = True
            targets = targets[:3]
        else:
            # Bare "forget that" / "forget what I just said": resolve by speaker authorization!
            recent = await self.store.recent_stm_events(
                stream_id=percept.stream_id,
                allowed_visibility_scopes=allowed_scopes,
                limit=12,
            )
            human_recent = [
                e for e in reversed(recent) if e.event_id != forget_event_id and not e.is_efference_copy
            ]
            if is_owner:
                # Prefer owner's own recent turn within last 3 human turns, else most recent turn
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

        if not targets:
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
            )

        purge_ids = [t.event_id for t in targets] + [forget_event_id]
        report = await self.privacy.purge_events(purge_ids, now=percept.timestamp)

        # Describe what was removed using speaker + timestamp (NEVER quoting the forgotten secret!)
        desc_parts = [
            f"{t.speaker_person_id or 'unknown'} ({t.event_timestamp[:19]}Z)" for t in targets
        ]
        summary = ", ".join(desc_parts)
        return await self.output.emit(
            trace_id=percept.trace_id,
            goal_id=uuid4(),
            target_stream_id=percept.stream_id,
            text=(
                f"Forgotten {len(targets)} message(s) [{summary}]: removed {report.stm_purged} "
                f"event(s), {report.fts_deleted} search entries, {report.reminders_purged} "
                f"reminder(s), and {report.traces_purged} trace rows."
            ),
            visibility_scope=vis_scope,
        )

    async def _on_percept(self, percept: Percept) -> None:
        await self.handle_percept(percept)

    async def _on_control_signal(self, signal: SpeechStopSignal | CancelGoalSignal) -> None:
        if isinstance(signal, SpeechStopSignal):
            self.output.handle_speech_stop(signal.stream_id)
        elif isinstance(signal, CancelGoalSignal):
            await self.goals.cancel_goals(signal.target_goal_ids)

    async def _on_internal_event(self, event: InternalEvent) -> None:
        if event.cause == "timer_fired" and event.stream_id is not None:
            text = event.payload.get("text", "Timer complete!")
            owner = event.payload.get("owner_person_id", "")
            # Review N3: preserve the creating goal's visibility_scope (never hard-code household!)
            vis_scope = event.payload.get("visibility_scope") or (
                f"private:{owner}" if (event.stream_id.startswith("dm:") and owner) else "household"
            )
            src_id = event.payload.get("source_event_id")
            src_ids = [str(src_id)] if src_id else []
            prefix = f"{owner.title()}, reminder: " if owner else "Reminder: "
            await self.output.emit(
                trace_id=uuid4(),
                goal_id=event.goal_id or uuid4(),
                target_stream_id=event.stream_id,
                text=f"{prefix}{text}",
                source_event_ids=src_ids,
                visibility_scope=str(vis_scope),
            )

    async def _handle_cancel_shortcut(
        self,
        *,
        percept: Percept,
        ident: ResolvedIdentity,
        goal_ids: tuple[UUID, ...],
        vis_scope: str,
        source_event_id: str,
    ) -> OutgoingAction | None:
        cancelled = await self.goals.cancel_goals(goal_ids, now=percept.timestamp)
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
        )

    async def _handle_confirmation_shortcut(
        self,
        *,
        percept: Percept,
        ident: ResolvedIdentity,
        confirmation_id: UUID,
        vis_scope: str,
        source_event_id: str,
    ) -> OutgoingAction | None:
        outcome = await self.mcp.execute_approved_confirmation(
            confirmation_id,
            approver_person_id=ident.person_id,
            approver_is_owner=(ident.permission_tier == PermissionTier.OWNER),
            now=percept.timestamp,
        )
        if outcome is None:
            return await self.output.emit(
                trace_id=percept.trace_id,
                goal_id=uuid4(),
                target_stream_id=percept.stream_id,
                text="That confirmation is no longer valid or you aren't listed as an approver.",
                source_event_ids=[source_event_id],
                visibility_scope=vis_scope,
            )
        if outcome.action.state == ActionState.SUCCEEDED:
            text = f"Confirmed and completed: {outcome.action.tool_name} ({outcome.action.receipt_summary})."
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
            source_event_ids=[source_event_id],
            visibility_scope=vis_scope,
        )

    async def _apply_goal_ops(
        self,
        *,
        out: object,
        handle_map: dict[str, UUID],
        stream_id: str,
        ident: ResolvedIdentity,
        vis_scope: str,
        source_event_id: str,
        context_tainted: bool,
        default_summary: str,
    ) -> object:
        cancel_handles = getattr(out, "cancel_goal_handles", ())
        if cancel_handles:
            ids = tuple(handle_map[h] for h in cancel_handles if h in handle_map)
            if ids:
                await self.goals.cancel_goals(ids)

        goal_op = getattr(out, "goal_op", "none")
        target_handle = getattr(out, "target_goal_handle", None)
        goal = None
        if goal_op == "continue" and target_handle in handle_map:
            goal = self.goals.get_goal(handle_map[target_handle])

        if goal is None:
            summary = getattr(out, "goal_summary", None) or default_summary or "Interaction"
            goal = await self.goals.create_goal(
                stream_id=stream_id,
                owner_person_id=ident.person_id,
                visibility_scope=vis_scope,
                summary=summary,
                source_event_id=source_event_id,
            )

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
            )
            if updated is not None:
                goal = updated
        return goal

    @staticmethod
    def _visibility_scope_for(sit: SituationalState, ident: ResolvedIdentity) -> str:
        if sit.audience_mode == "private_dm" and ident.person_id is not None:
            return f"private:{ident.person_id}"
        if sit.capture_policy == CapturePolicy.PRIVATE_ONLY and ident.person_id is not None:
            return f"private:{ident.person_id}"
        return "household" if sit.audience_mode == "partial_unknown" else f"stream:{sit.stream_id}"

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

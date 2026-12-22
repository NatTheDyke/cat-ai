"""
Control lane (Phase 2 refactor C9; plan §3.2).

Verified Stage 0 control: the pre-gate evaluation with each control kind's authorization, the
fast-path classification of `submit_percept`, and the shortcuts that end a turn before
perception: speech stop, goal cancel, cancelling an in-flight turn, and confirmation approval
or disambiguation. Also the control-signal bus callback.

Every shortcut runs only for an admitted sender whose control authority
`can_issue_stream_control` verified; the lane never bypasses admission. Goal transitions go
through `GoalManager` (CAS), and confirmation execution through
`MCPRegistry.execute_approved_confirmation` (one-shot claim). Cancel and confirmation run under
the arbiter lock, as before.
"""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from uuid import UUID, uuid4

from cat_ai.bus.event_bus import (
    CancelGoalSignal,
    EventBus,
    LocalPlaybackInterruptSignal,
    SpeechStopSignal,
)
from cat_ai.config import AppConfig
from cat_ai.executive.actions import ActionLedger
from cat_ai.executive.goals import (
    GoalManager,
    confirmation_proposal_label,
    unclassified_goal_label,
)
from cat_ai.mcp.registry import MCPRegistry
from cat_ai.memory.sqlite_store import SqliteCognitiveStore
from cat_ai.output.coordinator import OutputCoordinator
from cat_ai.perception.identity import ResolvedIdentity
from cat_ai.perception.pre_gate import PreGateOutcome, cancel_phrase_kind, evaluate_pre_gate
from cat_ai.runtime.private_watch_lane import ensure_private_dm_situation
from cat_ai.runtime.turn_control import TurnControl
from cat_ai.runtime.turn_types import CONTINUE_TURN, AdmittedPercept, ContinueTurn
from cat_ai.schemas.common import (
    ActionState,
    CapturePolicy,
    IdentityBasis,
    InformationLabel,
    PermissionTier,
    utc_now,
)
from cat_ai.schemas.executive import GoalRecord, OutgoingAction
from cat_ai.schemas.perception import Percept
from cat_ai.schemas.state import SituationalState
from cat_ai.security.context_assembler import (
    combine_labels,
    goal_visible_to_audience,
    label_permits_persistence,
)
from cat_ai.security.policy import SecurityPolicyEngine, can_issue_stream_control
from cat_ai.state.world_state import WorldStateManager
from cat_ai.workers import WorkerRunner

# P4C-2: what a cancel acknowledgement shows for a goal with no recorded label.
UNCLASSIFIED_GOAL_SUMMARY = "a goal from before labels were recorded"


@dataclass(frozen=True)
class Stage0Evaluation:
    """The pre-gate outcome for an admitted sender, with what the fast paths also need."""

    pre: PreGateOutcome
    cancel_auth: bool
    has_inflight: bool


class ControlLane:
    """Verified Stage 0 shortcuts, cancellation and confirmation orchestration."""

    def __init__(
        self,
        *,
        config: AppConfig,
        world_state: WorldStateManager,
        store: SqliteCognitiveStore,
        policy: SecurityPolicyEngine,
        goals: GoalManager,
        actions: ActionLedger,
        mcp: MCPRegistry,
        workers: WorkerRunner,
        output: OutputCoordinator,
        bus: EventBus,
        turns: TurnControl,
        goal_handoff_confidence: dict[UUID, float],
        use_monotonic_latch: bool,
        allowed_scopes_for_stream: Callable[..., Awaitable[tuple[str, ...]]],
        update_goal_status: Callable[..., Awaitable[Any]],
        goal_handoff_identity_basis: dict[UUID, IdentityBasis] | None = None,
    ) -> None:
        self.config = config
        self.world_state = world_state
        self.store = store
        self.policy = policy
        self.goals = goals
        self.actions = actions
        self.mcp = mcp
        self.workers = workers
        self.output = output
        self.bus = bus
        self._turns = turns
        # Shared with the engine's worker handoff: a cancelled goal's entry is dropped here.
        self._goal_handoff_confidence = goal_handoff_confidence
        self._goal_handoff_identity_basis: dict[UUID, IdentityBasis] = (
            goal_handoff_identity_basis if goal_handoff_identity_basis is not None else {}
        )
        self._use_monotonic_latch = use_monotonic_latch
        self._allowed_scopes_for_stream = allowed_scopes_for_stream
        self._update_goal_status = update_goal_status

    def _compute_latch_mono_args(
        self, stream_id: str, percept_ts: datetime
    ) -> tuple[float | None, float | None]:
        """Return (last_ai_utterance_mono, now_mono) in live mode, or (None, None) in replay mode (M10)."""
        mono_ts = self.world_state.get_last_ai_utterance_mono(stream_id)
        if (
            self._use_monotonic_latch
            and mono_ts is not None
            and abs((utc_now() - percept_ts).total_seconds()) < 10.0
        ):
            return mono_ts, time.monotonic()
        return None, None

    def evaluate_stage0(
        self, percept: Percept, sit: SituationalState, ident: ResolvedIdentity
    ) -> Stage0Evaluation:
        """The pre-gate for an admitted sender, with each control kind's verified authority."""
        # Stage 0: Verified Control Authority + Monotonic/Replay Latch + Confirmation Disambiguation
        speech_stop_auth = can_issue_stream_control(
            sit,
            speaker_person_id=ident.person_id,
            speaker_permission=ident.permission_tier,
            identity_confidence=ident.identity_confidence,
            control_kind="speech_stop",
            identity_basis=ident.identity_basis,
        )
        cancel_auth = can_issue_stream_control(
            sit,
            speaker_person_id=ident.person_id,
            speaker_permission=ident.permission_tier,
            identity_confidence=ident.identity_confidence,
            control_kind="goal_cancel",
            identity_basis=ident.identity_basis,
        )
        confirm_auth = can_issue_stream_control(
            sit,
            speaker_person_id=ident.person_id,
            speaker_permission=ident.permission_tier,
            identity_confidence=ident.identity_confidence,
            control_kind="confirm",
            identity_basis=ident.identity_basis,
        )
        active_goals = self.goals.active_goals_for_stream(percept.stream_id)
        pending_confs = self.goals.pending_confirmations_for_stream(
            percept.stream_id, now=percept.timestamp
        )
        last_mono, now_mono = self._compute_latch_mono_args(percept.stream_id, percept.timestamp)
        has_inflight = self._turns.has_inflight_turns(percept.stream_id)

        pre = evaluate_pre_gate(
            percept=percept,
            speaker_person_id=ident.person_id,
            speaker_is_owner=(ident.permission_tier == PermissionTier.OWNER),
            situation=sit,
            active_goals_in_stream=active_goals,
            pending_confirmations_in_stream=pending_confs,
            output_active_in_stream=(
                self.world_state.is_output_active(percept.stream_id) or has_inflight
            ),
            config=self.config.salience,
            now=percept.timestamp,
            identity_confidence=ident.identity_confidence,
            confirm_confidence_for_tool=self.policy.confidence_floor_for_tool,
            sender_admitted=True,
            speech_stop_authorized=speech_stop_auth,
            cancel_authorized=cancel_auth,
            confirm_authorized=confirm_auth,
            last_ai_utterance_mono=last_mono,
            now_mono=now_mono,
            pending_confirmations_count=len(pending_confs),
        )
        return Stage0Evaluation(pre=pre, cancel_auth=cancel_auth, has_inflight=has_inflight)

    def is_fast_control(
        self, percept: Percept, ident: ResolvedIdentity, stage0: Stage0Evaluation
    ) -> bool:
        """Whether `submit_percept` runs this percept at once rather than queued (ADD-4, P10)."""
        pre, cancel_auth, has_inflight = stage0.pre, stage0.cancel_auth, stage0.has_inflight
        cancel_kind = (
            cancel_phrase_kind(percept.content, self.config.salience, modality=percept.modality)
            if pre.addressed_to_ai
            else None
        )
        is_inflight_cancel = (
            cancel_auth
            and ident.identity_basis == "authenticated"
            and has_inflight
            and cancel_kind is not None
            and ident.identity_confidence >= 0.80
        )
        is_fast_control = (
            pre.route in ("speech_stop", "cancel_goal", "confirmation_reply")
            or pre.reason == "ambiguous_pending_confirmations"
            or is_inflight_cancel
        )
        return is_fast_control

    async def handle_stage0(
        self, adm: AdmittedPercept, stage0: Stage0Evaluation
    ) -> OutgoingAction | None | ContinueTurn:
        """
        Run the Stage 0 shortcut the pre-gate selected, ending the turn; `CONTINUE_TURN` when
        none applies and the turn goes on to perception.
        """
        percept, sit, ident, event_id = adm.percept, adm.sit, adm.ident, adm.event_id
        vis_scope, allowed_scopes = adm.vis_scope, adm.allowed_scopes
        percept_label, is_ephemeral = adm.percept_label, adm.is_ephemeral
        pre, cancel_auth, has_inflight = stage0.pre, stage0.cancel_auth, stage0.has_inflight
        # Fast Stage 0: SpeechStop (halts playback & in-flight decode; preserves goals & due reminders!)
        if pre.route == "speech_stop":
            self._turns.abort_stream_turns(percept.stream_id)
            await self.bus.publish_control(
                SpeechStopSignal(
                    stream_id=percept.stream_id,
                    speaker_person_id=ident.person_id,
                    reason=pre.reason,
                )
            )
            return None

        # Fast Stage 0: Goal Cancel (also aborts in-flight Executive decode on the same stream — P10!)
        if pre.route == "cancel_goal" and pre.target_goal_ids:
            async with self._turns.arbiter_lock:
                is_owner_cancel = (
                    ident.identity_basis == "authenticated"
                    and ident.permission_tier == PermissionTier.OWNER
                    and ident.identity_confidence >= 0.90
                )
                self._turns.abort_stream_turns(
                    percept.stream_id,
                    only_owner_person_id=None if is_owner_cancel else ident.person_id,
                )
                return await self._handle_cancel_shortcut(
                    percept=percept,
                    sit=sit,
                    ident=ident,
                    goal_ids=pre.target_goal_ids,
                    vis_scope=vis_scope,
                    allowed_scopes=allowed_scopes,
                    source_event_id=event_id,
                    percept_label=percept_label,
                    persist_efference=(not is_ephemeral),
                )

        # Fast Stage 0: Cancel addressed while an in-flight turn is still decoding before Goal creation (P10)
        cancel_kind = (
            cancel_phrase_kind(percept.content, self.config.salience, modality=percept.modality)
            if pre.addressed_to_ai
            else None
        )
        if (
            cancel_auth
            and ident.identity_basis == "authenticated"
            and has_inflight
            and cancel_kind is not None
            and ident.identity_confidence >= 0.80
        ):
            async with self._turns.arbiter_lock:
                is_owner_cancel = (
                    ident.identity_basis == "authenticated"
                    and ident.permission_tier == PermissionTier.OWNER
                    and ident.identity_confidence >= 0.90
                )
                aborted_cnt = self._turns.abort_stream_turns(
                    percept.stream_id,
                    only_owner_person_id=(
                        None if (is_owner_cancel and cancel_kind == "plural") else ident.person_id
                    ),
                )
                if aborted_cnt == 0 and is_owner_cancel:
                    aborted_cnt = self._turns.abort_stream_turns(percept.stream_id)
                cancelled = await self.goals.cancel_goals_for_speaker(
                    percept.stream_id,
                    ident.person_id,
                    cancel_all=(cancel_kind == "plural"),
                    speaker_is_owner=is_owner_cancel,
                    actions=self.actions,
                    now=percept.timestamp,
                )
                for cg in cancelled:
                    self._turns.abort_goal_turns(cg.goal_id)
                    await self.workers.cancel_goal_jobs(cg.goal_id)
                    self._goal_handoff_confidence.pop(cg.goal_id, None)
                    self._goal_handoff_identity_basis.pop(cg.goal_id, None)
                if aborted_cnt > 0 or cancelled:
                    msg = (
                        f"Cancelled {len(cancelled)} goal(s) and stopped the in-progress request."
                        if cancelled
                        else "Cancelled the in-progress request."
                    )
                    return await self.output.emit(
                        trace_id=percept.trace_id,
                        goal_id=cancelled[0].goal_id if cancelled else uuid4(),
                        target_stream_id=percept.stream_id,
                        text=msg,
                        source_event_ids=[event_id],
                        visibility_scope=vis_scope,
                        persist_efference=(not is_ephemeral),
                        label=percept_label,
                        expected_audience_revision=sit.audience_revision,
                        allowed_scopes=allowed_scopes,
                        now=percept.timestamp,
                    )

        # Fast Stage 0: Ambiguous Simultaneous Confirmations (P7 / HIGH-7 / P6-CRIT-1 — NEVER leak hidden summaries!)
        if pre.reason == "ambiguous_pending_confirmations":
            _conf, status = self.goals.find_unique_pending_confirmation(
                percept.stream_id,
                approver_person_id=ident.person_id,
                allowed_scopes=allowed_scopes,
                now=percept.timestamp,
            )
            if status != "unique":
                return await self._emit_ambiguous_confirmation_prompt(
                    percept=percept,
                    sit=sit,
                    ident=ident,
                    vis_scope=vis_scope,
                    allowed_scopes=allowed_scopes,
                    source_event_id=event_id,
                    percept_label=percept_label,
                )

        # Fast Stage 0: Unique / Explicitly Disambiguated Confirmation Approval (P7 / HIGH-7 / P6-CRIT-1)
        if pre.route == "confirmation_reply" and pre.matched_confirmation_id is not None:
            target_conf_id = pre.matched_confirmation_id
            if pre.reason != "exact_confirmation_disambiguated_by_reply":
                unique_conf, conf_status = self.goals.find_unique_pending_confirmation(
                    percept.stream_id,
                    approver_person_id=ident.person_id,
                    allowed_scopes=allowed_scopes,
                    now=percept.timestamp,
                )
                if conf_status == "ambiguous":
                    return await self._emit_ambiguous_confirmation_prompt(
                        percept=percept,
                        sit=sit,
                        ident=ident,
                        vis_scope=vis_scope,
                        allowed_scopes=allowed_scopes,
                        source_event_id=event_id,
                        percept_label=percept_label,
                    )
                if conf_status == "unique" and unique_conf is not None:
                    target_conf_id = unique_conf.confirmation_id
                elif conf_status == "none":
                    return await self.output.emit(
                        trace_id=percept.trace_id,
                        goal_id=uuid4(),
                        target_stream_id=percept.stream_id,
                        text="That confirmation is no longer valid in this stream audience.",
                        source_event_ids=[event_id],
                        visibility_scope=vis_scope,
                        persist_efference=False,
                        label=percept_label,
                        expected_audience_revision=sit.audience_revision,
                        allowed_scopes=allowed_scopes,
                        now=percept.timestamp,
                    )
            async with self._turns.arbiter_lock:
                return await self._handle_confirmation_shortcut(
                    percept=percept,
                    sit=sit,
                    ident=ident,
                    confirmation_id=target_conf_id,
                    vis_scope=vis_scope,
                    allowed_scopes=allowed_scopes,
                    source_event_id=event_id,
                    percept_label=percept_label,
                    persist_efference=(not is_ephemeral),
                )
        return CONTINUE_TURN

    async def on_control_signal(
        self, signal: SpeechStopSignal | CancelGoalSignal | LocalPlaybackInterruptSignal
    ) -> None:
        if isinstance(signal, LocalPlaybackInterruptSignal):
            # A-H2 / A-C3: Local physical playback interrupt ONLY invalidates the acoustic
            # playback epoch on that route—never cancels unrelated turns, goals, or reminders!
            self.output.handle_local_playback_interrupt(
                signal.stream_id,
                route_id=signal.route_id,
                target_epoch=signal.playback_epoch,
                reason=signal.reason,
            )
            return
        if isinstance(signal, SpeechStopSignal):
            self._turns.abort_stream_turns(signal.stream_id)
            self.output.handle_speech_stop(signal.stream_id)
        elif isinstance(signal, CancelGoalSignal):
            for gid in signal.target_goal_ids:
                self._turns.abort_goal_turns(gid)
            async with self._turns.arbiter_lock:
                await self.goals.cancel_goals(signal.target_goal_ids, actions=self.actions)
                for gid in signal.target_goal_ids:
                    self._turns.abort_goal_turns(gid)
                    await self.workers.cancel_goal_jobs(gid)
                    self._goal_handoff_confidence.pop(gid, None)
                    self._goal_handoff_identity_basis.pop(gid, None)

    async def _emit_ambiguous_confirmation_prompt(
        self,
        *,
        percept: Percept,
        sit: SituationalState,
        ident: ResolvedIdentity,
        vis_scope: str,
        allowed_scopes: tuple[str, ...],
        source_event_id: str,
        percept_label: InformationLabel,
    ) -> OutgoingAction | None:
        """
        Emit an ephemeral disambiguation prompt listing ONLY pending confirmations where
        `ident.person_id` is a required approver AND the parent goal's visibility constraints
        are permitted for `allowed_scopes` (HIGH-7). Never persists efference!
        """
        stream_confs = self.goals.pending_confirmations_for_stream(
            percept.stream_id, now=percept.timestamp
        )
        visible_confs: list[tuple[Any, GoalRecord]] = []
        prompt_source_ids: list[str] = [source_event_id]
        for c in stream_confs:
            if ident.person_id is None or ident.person_id not in c.required_approver_ids:
                continue
            parent_goal = self.goals.get_goal(c.goal_id) or await self.store.get_goal(c.goal_id)
            if parent_goal is None or not goal_visible_to_audience(parent_goal, allowed_scopes):
                continue
            visible_confs.append((c, parent_goal))
            conf_src = self.goals.source_event_for_confirmation(c.confirmation_id)
            if conf_src:
                prompt_source_ids.append(conf_src)
            prompt_source_ids.extend(self.goals.source_events_for_goal(c.goal_id))

        dedup_sources = list(dict.fromkeys(s for s in prompt_source_ids if s))
        # P4C-1: the prompt lists the proposals' own text, so it carries their labels too.
        listed_labels: list[InformationLabel] = [percept_label]
        for c, conf_goal in visible_confs:
            listed_labels.append(conf_goal.label or unclassified_goal_label(conf_goal))
            listed_labels.append(confirmation_proposal_label(c, conf_goal))
        listed_label = combine_labels(listed_labels, retention_class="derived")
        if visible_confs:
            listed = "; ".join(c.action_summary for c, _ in visible_confs)
            prompt_text = (
                "Multiple confirmations are pending in this stream—please specify which "
                f"action you are approving ({listed})."
            )
            prompt_goal_id = visible_confs[0][0].goal_id
        else:
            prompt_text = (
                "You have multiple pending confirmations; please specify which one you mean."
            )
            prompt_goal_id = uuid4()

        prompt_label = listed_label.model_copy(
            update={
                "capture_policy": CapturePolicy.NO_STORE,
                "retention_class": "derived",
                "source_ids": tuple(dict.fromkeys([*listed_label.source_ids, *dedup_sources])),
            }
        )
        return await self.output.emit(
            trace_id=percept.trace_id,
            goal_id=prompt_goal_id,
            target_stream_id=percept.stream_id,
            text=prompt_text,
            source_event_ids=dedup_sources,
            visibility_scope=vis_scope,
            persist_efference=False,
            label=prompt_label,
            expected_audience_revision=sit.audience_revision,
            allowed_scopes=allowed_scopes,
            now=percept.timestamp,
        )

    async def _handle_cancel_shortcut(
        self,
        *,
        percept: Percept,
        sit: SituationalState,
        ident: ResolvedIdentity,
        goal_ids: tuple[UUID, ...],
        vis_scope: str,
        allowed_scopes: tuple[str, ...],
        source_event_id: str,
        percept_label: InformationLabel,
        persist_efference: bool = True,
    ) -> OutgoingAction | None:
        # Snapshot goals & lineage BEFORE cancellation so permitted summaries preserve P4 erasure
        # while non-permitted goals (e.g. private:alice after guest join) NEVER declassify (CRITICAL-3)!
        pre_cancel_goals: dict[UUID, GoalRecord] = {}
        pre_cancel_sources: dict[UUID, list[str]] = {}
        for gid in goal_ids:
            existing_g = self.goals.get_goal(gid) or await self.store.get_goal(gid)
            if existing_g is not None:
                pre_cancel_goals[gid] = existing_g
            g_sources: list[str] = []
            g_sources.extend(self.goals.source_events_for_goal(gid))
            g_sources.extend(await self.store.list_parent_events_for_node(str(gid)))
            g_sources.append(str(gid))
            pre_cancel_sources[gid] = g_sources

        for gid in goal_ids:
            self._turns.abort_goal_turns(gid)
        cancelled = await self.goals.cancel_goals(
            goal_ids, actions=self.actions, now=percept.timestamp
        )
        for gid in goal_ids:
            self._turns.abort_goal_turns(gid)
            await self.workers.cancel_goal_jobs(gid)
            self._goal_handoff_confidence.pop(gid, None)
            self._goal_handoff_identity_basis.pop(gid, None)

        # If speaker spoke in a PRIVATE_ONLY room where vis_scope is private:<speaker>, route ack to DM
        target_stream = percept.stream_id
        target_sit = sit
        target_allowed_scopes = allowed_scopes
        if (
            vis_scope.startswith("private:")
            and vis_scope not in allowed_scopes
            and ident.person_id is not None
            and vis_scope == f"private:{ident.person_id}"
        ):
            target_stream = f"dm:{ident.person_id}"
            target_sit = ensure_private_dm_situation(
                self.world_state, target_stream, ident.person_id
            )
            target_allowed_scopes = await self._allowed_scopes_for_stream(
                target_sit,
                current_speaker_id=ident.person_id,
                current_speaker_tier=ident.permission_tier,
                current_speaker_confidence=ident.identity_confidence,
                current_speaker_identity_basis=ident.identity_basis,
            )

        cancel_source_ids: list[str] = [source_event_id]
        cancel_labels: list[InformationLabel] = [percept_label]
        notes: list[str] = []
        for g in cancelled:
            ref_g = pre_cancel_goals.get(g.goal_id, g)
            if not goal_visible_to_audience(ref_g, target_allowed_scopes):
                # CRITICAL-3: Withhold private/restricted goal summary & action details from shared stream!
                continue
            goal_sources = pre_cancel_sources.get(g.goal_id, ())
            if ref_g.label is not None:
                cancel_labels.append(ref_g.label)
                summary = g.summary
            else:
                # P4C-2: an unclassified (legacy) goal counts as tainted, never clean, and its
                # summary stays withheld here as it is from prompts (C3, D-B).
                cancel_labels.append(unclassified_goal_label(ref_g, source_ids=tuple(goal_sources)))
                summary = UNCLASSIFIED_GOAL_SUMMARY
            cancel_source_ids.extend(goal_sources)
            acts = await self.actions.list_for_goal(g.goal_id)
            done = [a for a in acts if a.state == ActionState.SUCCEEDED]
            in_prog = [a for a in acts if a.state == ActionState.EXECUTING]
            unknown = [a for a in acts if a.state == ActionState.OUTCOME_UNKNOWN]
            if done:
                names = ", ".join(a.tool_name for a in done)
                notes.append(f"Already executed on '{summary}': {names}.")
            if in_prog:
                names = ", ".join(a.tool_name for a in in_prog)
                notes.append(f"Still in progress on '{summary}': {names} (outcome uncertain).")
            if unknown:
                names = ", ".join(a.tool_name for a in unknown)
                notes.append(f"Outcome uncertain on '{summary}': {names}.")
        msg = f"Cancelled {len(cancelled)} goal(s)."
        if notes:
            msg += " " + " ".join(notes)

        dedup_sources = list(dict.fromkeys(s for s in cancel_source_ids if s))
        combined_cancel_label = combine_labels(cancel_labels, retention_class="derived")
        combined_cancel_label = combined_cancel_label.model_copy(
            update={
                "source_ids": tuple(
                    dict.fromkeys([*combined_cancel_label.source_ids, *dedup_sources])
                )
            }
        )
        return await self.output.emit(
            trace_id=percept.trace_id,
            goal_id=goal_ids[0],
            target_stream_id=target_stream,
            text=msg,
            source_event_ids=dedup_sources,
            visibility_scope=vis_scope,
            persist_efference=(
                persist_efference and label_permits_persistence(combined_cancel_label)
            ),
            label=combined_cancel_label,
            expected_audience_revision=target_sit.audience_revision,
            retention_expires_at=combined_cancel_label.content_expires_at,
            allowed_scopes=target_allowed_scopes,
            now=percept.timestamp,
        )

    async def _handle_confirmation_shortcut(
        self,
        *,
        percept: Percept,
        sit: SituationalState,
        ident: ResolvedIdentity,
        confirmation_id: UUID,
        vis_scope: str,
        allowed_scopes: tuple[str, ...],
        source_event_id: str,
        percept_label: InformationLabel,
        persist_efference: bool = True,
    ) -> OutgoingAction | None:
        # P6-CRIT-1: Verify parent goal visibility against current stream audience BEFORE
        # approving/executing, AND combine parent goal label into the confirmation receipt!
        pending_conf = self.goals.get_confirmation(confirmation_id)
        parent_goal: GoalRecord | None = None
        if pending_conf is not None:
            parent_goal = (
                self.goals.get_goal(pending_conf.goal_id)
                if self.goals.is_ephemeral(pending_conf.goal_id)
                else await self.goals.refresh_goal_from_store(pending_conf.goal_id)
            )
            if parent_goal is None or not goal_visible_to_audience(parent_goal, allowed_scopes):
                return await self.output.emit(
                    trace_id=percept.trace_id,
                    goal_id=uuid4(),
                    target_stream_id=percept.stream_id,
                    text=(
                        "That confirmation cannot be approved in the current stream audience; "
                        "please confirm in an authorized private context."
                    ),
                    source_event_ids=[source_event_id],
                    visibility_scope=vis_scope,
                    persist_efference=False,
                    label=percept_label,
                    expected_audience_revision=sit.audience_revision,
                    allowed_scopes=allowed_scopes,
                    now=percept.timestamp,
                )

        outcome = await self.mcp.execute_approved_confirmation(
            confirmation_id,
            approver_person_id=ident.person_id,
            approver_is_owner=(ident.permission_tier == PermissionTier.OWNER),
            approver_confidence=ident.identity_confidence,
            approver_permission=ident.permission_tier,
            approver_identity_basis=ident.identity_basis,
            allowed_scopes=allowed_scopes,
            expected_audience_revision=sit.audience_revision,
            effective_label=percept_label,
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
                persist_efference=False,
                label=percept_label,
                expected_audience_revision=sit.audience_revision,
                allowed_scopes=allowed_scopes,
                now=percept.timestamp,
            )
        if outcome.action.state == ActionState.SUCCEEDED:
            text = f"Confirmed and completed: {outcome.action.tool_name} ({outcome.action.receipt_summary})."
            if not self.goals.has_open_confirmations(outcome.action.goal_id, now=percept.timestamp):
                await self._update_goal_status(outcome.action.goal_id, "completed")
        elif outcome.action.state == ActionState.OUTCOME_UNKNOWN:
            rec = (
                f" Reconciled state: {outcome.reconciled_entity.state}."
                if outcome.reconciled_entity
                else ""
            )
            text = f"Confirmed, but {outcome.action.tool_name} timed out (outcome unknown).{rec}"
        else:
            text = f"Confirmed, but {outcome.action.tool_name} failed: {outcome.action.receipt_summary}."

        conf_sources = list(dict.fromkeys([*outcome.source_event_ids, source_event_id]))
        label_inputs: list[InformationLabel] = [percept_label]
        if parent_goal is not None:
            if parent_goal.label is not None:
                label_inputs.append(parent_goal.label)
            else:
                # C3: an unclassifiable (legacy) parent goal counts as tainted, never clean.
                label_inputs.append(
                    unclassified_goal_label(parent_goal, source_ids=tuple(outcome.source_event_ids))
                )
            if pending_conf is not None:
                # P4B-1: the reply reports the proposal's output, so it carries its label.
                label_inputs.append(confirmation_proposal_label(pending_conf, parent_goal))
        conf_label = combine_labels(label_inputs, retention_class="derived").model_copy(
            update={"source_ids": tuple(conf_sources)}
        )
        return await self.output.emit(
            trace_id=percept.trace_id,
            goal_id=outcome.action.goal_id,
            target_stream_id=percept.stream_id,
            text=text,
            action_ids=(outcome.action.action_id,),
            source_event_ids=conf_sources,
            visibility_scope=vis_scope,
            persist_efference=(persist_efference and label_permits_persistence(conf_label)),
            label=conf_label,
            expected_audience_revision=sit.audience_revision,
            retention_expires_at=conf_label.content_expires_at,
            allowed_scopes=allowed_scopes,
            now=percept.timestamp,
        )

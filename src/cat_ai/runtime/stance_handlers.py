"""
Stance dispatch for the foreground turn (Phase 2 refactor C10; plan §3.2).

`dispatch` routes a resolved stance to one narrow handler:

- `execute_tools_and_reply`: the direct tool batch, with liveness, fence and goal checks before
  every call, then the receipt-grounded Executive re-entry and its reply (A3, P6, P7, P11);
- `hand_off_to_workers`: the asynchronous Slot 2 hand-off, with a CAS to `awaiting_worker`,
  the acknowledgement, and re-verification before any job is submitted (C7.1 / P2-1, M3);
- `reply_without_tools`: the tool-free streamable reply.

The handlers create no goal and grant nothing: the executive turn resolved the stance, the
commitment label and the goal before dispatch. Tool calls go through `MCPRegistry`, goal
transitions through `GoalManager` (CAS), and every reply through the output coordinator with
the turn's abort handle. The reply-text helpers below are shared with worker re-entry (C8).
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from typing import Any
from uuid import UUID

from cat_ai.executive.goals import ACTIVE_GOAL_STATUSES, GoalManager
from cat_ai.executive.planner import ExecutiveCallResult, build_receipt_grounded_fallback
from cat_ai.executive.tool_outcomes import classify_tool_batch, fold_result_labels
from cat_ai.mcp.registry import MCPRegistry, ToolExecutionOutcome
from cat_ai.memory.privacy import PrivacyManager
from cat_ai.memory.sqlite_store import SqliteCognitiveStore
from cat_ai.output.coordinator import OutputCoordinator
from cat_ai.runtime.deliberation import ExecutiveDeliberation
from cat_ai.runtime.goal_context import GoalContextRenderer
from cat_ai.runtime.inference_queue import PRIORITY_EXECUTIVE_CONTINUATION
from cat_ai.runtime.turn_control import TurnControl
from cat_ai.runtime.turn_types import (
    ExecutiveContext,
    PerceptionResult,
    TurnContext,
    TurnState,
)
from cat_ai.schemas.common import (
    CapturePolicy,
    ContextBundle,
    ContextFragment,
    IdentityBasis,
    InformationLabel,
    ToolRiskTier,
)
from cat_ai.schemas.executive import (
    AckAndWorkOutput,
    AskConfirmOutput,
    ClarifyOutput,
    ExecuteToolsOutput,
    OutgoingAction,
    RespondOutput,
)
from cat_ai.schemas.perception import Percept
from cat_ai.security.context_assembler import (
    combine_labels,
    label_not_expired,
    label_permits_persistence,
    label_permitted_for_audience,
)
from cat_ai.security.efference_labels import compute_efference
from cat_ai.security.policy import SecurityPolicyEngine, add_label_taint
from cat_ai.state.world_state import InheritedRestriction, WindowTurn, WorldStateManager
from cat_ai.workers import WorkerRunner


def extract_streamable_reply(out: object) -> str | None:
    if isinstance(out, (RespondOutput, ClarifyOutput, AckAndWorkOutput, AskConfirmOutput)):
        return out.streamable_reply
    return None


def grounded_reply_text(out: object, res: ExecutiveCallResult) -> str | None:
    """
    A tool-free stance's reply text, or None when it has none. A reply with an
    ungrounded action claim is replaced by the no-action fallback (M3 / P11).
    """
    reply_text = extract_streamable_reply(out)
    if reply_text is not None and res.ungrounded_claim_detected is not None:
        reply_text = build_receipt_grounded_fallback(())
    return reply_text


def receipt_reply_text(res: ExecutiveCallResult, outcomes: Sequence[ToolExecutionOutcome]) -> str:
    """
    The reply after a tool batch. A missing reply, or one with an ungrounded action
    claim, is replaced by the fallback built from the batch's receipts (M3 / P11).
    """
    reply_text = extract_streamable_reply(res.output)
    if res.ungrounded_claim_detected is not None or reply_text is None:
        reply_text = build_receipt_grounded_fallback(outcomes)
    return reply_text


class StanceHandlers:
    """Narrow dispatch of the foreground turn's resolved stance."""

    def __init__(
        self,
        *,
        world_state: WorldStateManager,
        store: SqliteCognitiveStore,
        policy: SecurityPolicyEngine,
        goals: GoalManager,
        privacy: PrivacyManager,
        mcp: MCPRegistry,
        workers: WorkerRunner,
        output: OutputCoordinator,
        turns: TurnControl,
        goal_handoff_confidence: dict[UUID, float],
        deliberation: ExecutiveDeliberation,
        goal_context: GoalContextRenderer,
        update_goal_status: Callable[..., Awaitable[Any]],
        release_stranded_worker_goal: Callable[..., Awaitable[Any]],
        goal_handoff_identity_basis: dict[UUID, IdentityBasis] | None = None,
    ) -> None:
        self.world_state = world_state
        self.store = store
        self.policy = policy
        self.goals = goals
        self.privacy = privacy
        self.mcp = mcp
        self.workers = workers
        self.output = output
        self._turns = turns
        # Shared with the engine's worker handoff and goal transitions.
        self._goal_handoff_confidence = goal_handoff_confidence
        self._goal_handoff_identity_basis: dict[UUID, IdentityBasis] = (
            goal_handoff_identity_basis if goal_handoff_identity_basis is not None else {}
        )
        self._deliberation = deliberation
        self._goal_context = goal_context
        self._update_goal_status = update_goal_status
        self._release_stranded_worker_goal = release_stranded_worker_goal

    async def dispatch(
        self,
        ctx: TurnContext,
        perc: PerceptionResult,
        ex: ExecutiveContext,
        st: TurnState,
    ) -> OutgoingAction | None:
        """
        Foreground phase 5, dispatch: tool execution with the receipt-grounded re-entry, the
        asynchronous worker hand-off, or the tool-free streamable reply.
        """
        if st.active_goal is None or ctx.turn_abort.is_set():
            return None

        if isinstance(st.out, ExecuteToolsOutput):
            return await self.execute_tools_and_reply(ctx, ex, st)
        if isinstance(st.out, AckAndWorkOutput):
            return await self.hand_off_to_workers(ctx, ex, st)
        return await self.reply_without_tools(ctx, ex, st)

    async def execute_tools_and_reply(
        self, ctx: TurnContext, ex: ExecutiveContext, st: TurnState
    ) -> OutgoingAction | None:
        """`ExecuteToolsOutput` with a bound goal (`dispatch` checked both)."""
        assert isinstance(st.out, ExecuteToolsOutput) and st.active_goal is not None
        outcomes: list[ToolExecutionOutcome] = []
        st.tool_outcomes = outcomes
        current_goal = st.active_goal
        for call in st.out.direct_tool_calls:
            if ctx.turn_abort.is_set() or self.privacy.any_parent_fenced(
                [*st.broad_source_ids, str(current_goal.goal_id)]
            ):
                return None
            # Re-check live goal status/version before every call in the batch (P6!)
            if not st.commitment_ephemeral:
                refreshed_goal = await self.goals.refresh_goal_from_store(current_goal.goal_id)
                if (
                    refreshed_goal is None
                    or refreshed_goal.status not in ACTIVE_GOAL_STATUSES
                    or refreshed_goal.goal_version != current_goal.goal_version
                ):
                    break
                current_goal = refreshed_goal

            call_risk = self.policy.risk_tier_for(call.tool_name)
            call_is_write = call_risk != ToolRiskTier.READ_ONLY
            call_label = st.commitment_label if call_is_write else st.broad_bundle.effective_label
            call_ephemeral = (
                st.commitment_ephemeral
                if call_is_write
                else (ctx.is_ephemeral or not label_permits_persistence(call_label))
            )
            outcome = await self.mcp.execute_call(
                call=call,
                goal=current_goal,
                speaker_person_id=ctx.ident.person_id,
                speaker_permission=ctx.ident.permission_tier,
                identity_confidence=ctx.ident.identity_confidence,
                identity_basis=ctx.ident.identity_basis,
                context_tainted=st.context_tainted,
                allowed_scopes=ex.output_allowed_scopes,
                source_event_id=ctx.event_id,
                ephemeral=call_ephemeral,
                effective_label=call_label,
                expected_audience_revision=ex.output_sit.audience_revision,
                now=ctx.percept.timestamp,
            )
            if outcome.reason == "purged_by_privacy_fence" or self.privacy.any_parent_fenced(
                [*st.broad_source_ids, str(current_goal.goal_id)]
            ):
                return None
            outcomes.append(outcome)
            if not st.commitment_ephemeral:
                post_goal = await self.goals.refresh_goal_from_store(current_goal.goal_id)
                if post_goal is None or post_goal.status not in ACTIVE_GOAL_STATUSES:
                    break
                current_goal = post_goal

        # C8 decision 5a: once the batch has run, a stop or cancel that ends the turn before
        # the reply still settles the goal from the outcomes (a CAS from an active status, so
        # an explicit cancel is kept). A purge fence ends the turn without touching the goal.
        batch_fenced = self.privacy.any_parent_fenced(
            [*st.broad_source_ids, str(st.active_goal.goal_id)]
        )
        if ctx.turn_abort.is_set() or batch_fenced:
            if not batch_fenced:
                await self.settle_goal_after_tools(ctx, st, outcomes)
            return None

        # Use isolated receipt context if commitment was isolated away from NO_STORE broad window
        receipt_history = () if st.commitment_isolated else ex.admitted_window_lines
        receipt_recalled = (
            tuple(f.content for f in st.commitment_bundle.fragments if f.kind == "recalled_memory")[
                :4
            ]
            if st.commitment_isolated
            else tuple(st.admitted_recalled_lines[:4])
        )
        # R-IF1: the receipt prompt re-renders the goal block, so its label covers it.
        receipt_handle_map, receipt_goals_block, receipt_label, receipt_goal_frags = (
            self._goal_context.goal_context_with_label(
                ex.stream_target,
                situation=ex.output_sit,
                allowed_scopes=ex.output_allowed_scopes,
                base_label=(
                    st.commitment_label
                    if st.commitment_isolated
                    else st.broad_bundle.effective_label
                ),
                now=ctx.percept.timestamp,
            )
        )
        # P4-1 (I-01): the receipt renders the tool results, so its label covers the stored
        # content they returned (a listed reminder's text), not only the call's context.
        result_labels = tuple(o.result_label for o in outcomes if o.result_label is not None)
        result_source_ids = [sid for lbl in result_labels for sid in lbl.source_ids]
        receipt_label = fold_result_labels(receipt_label, outcomes)
        receipt_source_ids = list(dict.fromkeys([ctx.event_id, *receipt_label.source_ids]))
        receipt_ephemeral = ctx.is_ephemeral or not label_permits_persistence(receipt_label)
        receipt_tainted, receipt_taint_sources = add_label_taint(
            st.context_tainted,
            st.taint_sources,
            label_tainted=receipt_label.context_tainted,
            source="labelled_context_taint",
        )
        final_res = await self._deliberation.deliberate(
            stream_target=ex.stream_target,
            target_sit=ex.output_sit,
            target_allowed_scopes=ex.output_allowed_scopes,
            stream_label=receipt_label,
            source_event_ids=receipt_source_ids,
            present_snapshot=self.world_state.format_present_snapshot(
                ctx.percept.stream_id,
                now=ctx.percept.timestamp,
                entity_filter=ex.can_read_entity,
            ),
            active_goals_block=receipt_goals_block,
            recent_history=receipt_history,
            recalled_snippets=receipt_recalled,
            speaker_header=f"{ctx.ident.display_name} ({ctx.ident.permission_tier.value})",
            utterance=ctx.percept.content,
            thinking_budget=0,
            context_tainted=receipt_tainted,
            taint_sources=receipt_taint_sources,
            receipts=tuple(outcomes),
            owner_person_id=ctx.ident.person_id,
            turn_abort=ctx.turn_abort,
            now=ctx.percept.timestamp,
            priority=PRIORITY_EXECUTIVE_CONTINUATION,
        )
        receipt_fenced = self.privacy.any_parent_fenced(
            [*receipt_source_ids, str(st.active_goal.goal_id)]
        )
        if final_res.aborted or ctx.turn_abort.is_set() or receipt_fenced:
            if not receipt_fenced:
                await self.settle_goal_after_tools(ctx, st, outcomes)
            return None

        receipt_trace_ctx_ids = list(
            dict.fromkeys(
                [
                    *(receipt_source_ids if st.commitment_isolated else st.exec_ctx_ids),
                    *(str(gid) for gid in receipt_handle_map.values()),
                    *result_source_ids,
                ]
            )
        )
        await self.store.record_trace(
            trace_id=ctx.percept.trace_id,
            event_id=ctx.event_id,
            context_event_ids=receipt_trace_ctx_ids,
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
            capture_policy=CapturePolicy.NO_STORE if receipt_ephemeral else ctx.effective_capture,
        )

        # M3 / P11: Replace any hallucinated or missing action-receipt claim deterministically
        reply_text = receipt_reply_text(final_res, outcomes)

        await self.settle_goal_after_tools(ctx, st, outcomes)

        # L1-P3: cancellation, purge or an audience change may land during the receipt trace
        # write. The outcome-based transition above is a CAS from an active status, so it
        # cannot resurrect a cancelled or purged goal; the reply must not go out at all.
        if ctx.turn_abort.is_set() or self.privacy.any_parent_fenced(
            [*receipt_trace_ctx_ids, str(st.active_goal.goal_id)]
        ):
            return None

        eff_receipt_label, eff_receipt_restrictions = (
            (receipt_label, ())
            if st.commitment_isolated
            else self._efference_for_reply(
                reply_text=reply_text,
                percept=ctx.percept,
                percept_label=ctx.percept_label,
                stream_target=ex.stream_target,
                broad_bundle=st.broad_bundle,
                recalled_fragments=st.recalled_fragments,
                public_watch_fragments=ex.public_watch_fragments,
                admitted_window_turns=ex.admitted_window_turns,
                goal_fragments=receipt_goal_frags,
                result_labels=result_labels,
            )
        )
        eff_receipt_sources = list(dict.fromkeys([ctx.event_id, *eff_receipt_label.source_ids]))
        eff_receipt_ephemeral = ctx.is_ephemeral or not label_permits_persistence(eff_receipt_label)
        return await self.output.emit(
            trace_id=ctx.percept.trace_id,
            goal_id=st.active_goal.goal_id,
            target_stream_id=ex.stream_target,
            text=reply_text,
            action_ids=tuple(o.action.action_id for o in outcomes),
            source_event_ids=eff_receipt_sources,
            visibility_scope=ctx.vis_scope,
            persist_efference=(not eff_receipt_ephemeral),
            label=eff_receipt_label,
            expected_audience_revision=ex.output_sit.audience_revision,
            retention_expires_at=eff_receipt_label.content_expires_at,
            allowed_scopes=ex.output_allowed_scopes,
            now=ctx.percept.timestamp,
            abort_event=ctx.turn_abort,
            efference_restrictions=eff_receipt_restrictions,
        )

    async def hand_off_to_workers(
        self, ctx: TurnContext, ex: ExecutiveContext, st: TurnState
    ) -> OutgoingAction | None:
        """`AckAndWorkOutput` with a bound goal (`dispatch` checked both)."""
        assert isinstance(st.out, AckAndWorkOutput) and st.active_goal is not None
        handoff_label = (
            st.commitment_label
            if st.commitment_isolated
            else combine_labels(
                [st.broad_bundle.effective_label, st.commitment_label],
                retention_class="derived",
            )
        )
        handoff_sources = list(
            dict.fromkeys([ctx.event_id, *handoff_label.source_ids, str(st.active_goal.goal_id)])
        )
        cur_output_sit = self.world_state.get_situation(ex.stream_target)
        if (
            self._turns.closing
            or ctx.turn_abort.is_set()
            or cur_output_sit.audience_revision != ex.output_sit.audience_revision
            or self.privacy.any_parent_fenced(handoff_sources)
            or not label_permitted_for_audience(handoff_label, ex.output_allowed_scopes)
            or not label_not_expired(handoff_label, now=ctx.percept.timestamp)
        ):
            return None

        # Transition goal via CAS to status="awaiting_worker" preserving exact goal_version!
        awaiting_goal = await self._update_goal_status(
            st.active_goal.goal_id,
            "awaiting_worker",
            bump_version=False,
            expected_version=st.active_goal.goal_version,
            now=ctx.percept.timestamp,
        )
        if awaiting_goal is None:
            return None
        st.active_goal = awaiting_goal
        self._goal_handoff_confidence[st.active_goal.goal_id] = ctx.ident.identity_confidence
        self._goal_handoff_identity_basis[st.active_goal.goal_id] = ctx.ident.identity_basis

        ack_action: OutgoingAction | None = None
        reply_text = grounded_reply_text(st.out, st.exec_res)
        if reply_text:
            eff_label, eff_restrictions = self._efference_for_reply(
                reply_text=reply_text,
                percept=ctx.percept,
                percept_label=ctx.percept_label,
                stream_target=ex.stream_target,
                broad_bundle=st.broad_bundle,
                recalled_fragments=st.recalled_fragments,
                public_watch_fragments=ex.public_watch_fragments,
                admitted_window_turns=ex.admitted_window_turns,
                goal_fragments=ex.admitted_goal_frags,
            )
            eff_sources = list(dict.fromkeys([ctx.event_id, *eff_label.source_ids]))
            eff_ephemeral = ctx.is_ephemeral or not label_permits_persistence(eff_label)
            ack_action = await self.output.emit(
                trace_id=ctx.percept.trace_id,
                goal_id=st.active_goal.goal_id,
                target_stream_id=ex.stream_target,
                text=reply_text,
                source_event_ids=eff_sources,
                visibility_scope=ctx.vis_scope,
                persist_efference=(not eff_ephemeral),
                label=eff_label,
                expected_audience_revision=ex.output_sit.audience_revision,
                retention_expires_at=eff_label.content_expires_at,
                allowed_scopes=ex.output_allowed_scopes,
                now=ctx.percept.timestamp,
                abort_event=ctx.turn_abort,
                efference_restrictions=eff_restrictions,
            )

        # M3: Re-verify live goal status/version & abort_ev right before spawning Slot 2 workers!
        post_ack_sit = self.world_state.get_situation(ex.stream_target)
        post_goal = await self.goals.refresh_goal_from_store(st.active_goal.goal_id)
        if (
            self._turns.closing
            or ctx.turn_abort.is_set()
            or post_ack_sit.audience_revision != ex.output_sit.audience_revision
            or self.privacy.any_parent_fenced(handoff_sources)
            or post_goal is None
            or post_goal.status != "awaiting_worker"
            or post_goal.goal_version != st.active_goal.goal_version
        ):
            if (
                post_goal is None
                or post_goal.status != "awaiting_worker"
                or post_goal.goal_version != st.active_goal.goal_version
            ):
                self._goal_handoff_confidence.pop(st.active_goal.goal_id, None)
                self._goal_handoff_identity_basis.pop(st.active_goal.goal_id, None)
            else:
                # R-WK1 / P4-2: no job was submitted, so the goal would be stranded. This holds
                # when a hand-off source was forgotten too: the CAS refuses a goal whose own
                # sources are fenced, so only a goal that survived the purge is released.
                await self._release_stranded_worker_goal(
                    st.active_goal.goal_id,
                    expected_version=st.active_goal.goal_version,
                    now=ctx.percept.timestamp,
                )
            return ack_action

        submitted_job_ids: list[UUID] = []
        for job_spec in st.out.worker_jobs:
            handle = self.workers.submit_job(
                job_spec,
                goal_id=st.active_goal.goal_id,
                goal_version=st.active_goal.goal_version,
                stream_id=ex.stream_target,
                audience_revision=ex.output_sit.audience_revision,
                handoff_label=handoff_label,
                owner_person_id=ctx.ident.person_id,
                trace_id=ctx.percept.trace_id,
            )
            submitted_job_ids.append(handle.job_id)

        if submitted_job_ids:
            attached = await self.goals.add_active_worker_jobs(
                st.active_goal.goal_id,
                submitted_job_ids,
                expected_version=st.active_goal.goal_version,
            )
            if attached is None:
                await self.workers.cancel_goal_jobs(st.active_goal.goal_id)
        return ack_action

    async def reply_without_tools(
        self, ctx: TurnContext, ex: ExecutiveContext, st: TurnState
    ) -> OutgoingAction | None:
        """A tool-free stance with a bound goal (`dispatch` checked it)."""
        assert st.active_goal is not None
        # Tool-free streamable stances (RespondOutput / ClarifyOutput / AskConfirmOutput)
        reply_text = grounded_reply_text(st.out, st.exec_res)

        eff_label: InformationLabel | None = None
        eff_restrictions: tuple[InheritedRestriction, ...] = ()
        eff_sources: list[str] = []
        eff_ephemeral = ctx.is_ephemeral
        if reply_text:
            eff_label, eff_restrictions = self._efference_for_reply(
                reply_text=reply_text,
                percept=ctx.percept,
                percept_label=ctx.percept_label,
                stream_target=ex.stream_target,
                broad_bundle=st.broad_bundle,
                recalled_fragments=st.recalled_fragments,
                public_watch_fragments=ex.public_watch_fragments,
                admitted_window_turns=ex.admitted_window_turns,
                goal_fragments=ex.admitted_goal_frags,
            )
            eff_sources = list(dict.fromkeys([ctx.event_id, *eff_label.source_ids]))
            eff_ephemeral = ctx.is_ephemeral or not label_permits_persistence(eff_label)

        # Re-check abort, audience revision, fence, and reply label admission BEFORE marking
        # a tool-free `respond` goal completed (matching `hand_off_to_workers`).
        fence_ids = [*st.broad_source_ids, *eff_sources, str(st.active_goal.goal_id)]
        cur_output_sit = self.world_state.get_situation(ex.stream_target)
        if (
            self._turns.closing
            or ctx.turn_abort.is_set()
            or cur_output_sit.audience_revision != ex.output_sit.audience_revision
            or self.privacy.any_parent_fenced(fence_ids)
            or (
                eff_label is not None
                and (
                    not label_permitted_for_audience(eff_label, ex.output_allowed_scopes)
                    or not label_not_expired(eff_label, now=ctx.percept.timestamp)
                )
            )
        ):
            return None

        if isinstance(st.out, RespondOutput) and not self.goals.has_open_confirmations(
            st.active_goal.goal_id, now=ctx.percept.timestamp
        ):
            completed_goal = await self._update_goal_status(
                st.active_goal.goal_id,
                "completed",
                expected_version=st.active_goal.goal_version,
                now=ctx.percept.timestamp,
            )
            if completed_goal is None:
                return None

        if ctx.turn_abort.is_set() or self.privacy.any_parent_fenced(fence_ids):
            return None

        if reply_text and eff_label is not None:
            return await self.output.emit(
                trace_id=ctx.percept.trace_id,
                goal_id=st.active_goal.goal_id,
                target_stream_id=ex.stream_target,
                text=reply_text,
                source_event_ids=eff_sources,
                visibility_scope=ctx.vis_scope,
                persist_efference=(not eff_ephemeral),
                label=eff_label,
                expected_audience_revision=ex.output_sit.audience_revision,
                retention_expires_at=eff_label.content_expires_at,
                allowed_scopes=ex.output_allowed_scopes,
                now=ctx.percept.timestamp,
                abort_event=ctx.turn_abort,
                efference_restrictions=eff_restrictions,
            )
        return None

    async def settle_goal_after_failed_turn(self, ctx: TurnContext, st: TurnState) -> None:
        """
        P4-3 / R-EXC1: a foreground phase raised after this turn bound a goal. A goal continued
        from an earlier turn is left as it was. A goal created this turn is settled as the
        aborted-receipt path settles it: by its tool outcomes if a tool ran, otherwise
        cancelled. If it is `awaiting_worker` it is released (R-WK1) unless a job was attached.
        A goal awaiting confirmation is left to the confirmation flow. Every transition is a
        CAS, so a goal already cancelled, purged or moved on stays as it is.
        """
        goal = getattr(st, "active_goal", None)
        if goal is None or not getattr(st, "goal_created_here", False):
            return
        live = self.goals.get_goal(goal.goal_id)
        if live is None:
            return
        if live.status == "awaiting_worker":
            await self._release_stranded_worker_goal(
                goal.goal_id, expected_version=live.goal_version, now=ctx.percept.timestamp
            )
            return
        if live.status != "active":
            return
        outcomes: list[ToolExecutionOutcome] = getattr(st, "tool_outcomes", [])
        if outcomes:
            await self.settle_goal_after_tools(ctx, st, outcomes)
        elif not self.goals.has_open_confirmations(goal.goal_id, now=ctx.percept.timestamp):
            await self._update_goal_status(goal.goal_id, "cancelled")

    async def settle_goal_after_tools(
        self, ctx: TurnContext, st: TurnState, outcomes: list[ToolExecutionOutcome]
    ) -> None:
        """
        Outcome-based goal transition after a foreground tool batch: completed when some call
        succeeded and none is of unknown outcome, cancelled when every call was denied, failed
        or cancelled and the goal was created this turn; never while a confirmation is open.
        Each is a CAS from an active status, so a cancelled or purged goal stays as it is.
        """
        if st.active_goal is None:
            return
        if self.goals.has_open_confirmations(st.active_goal.goal_id, now=ctx.percept.timestamp):
            return
        verdict = classify_tool_batch(outcomes)
        if verdict == "succeeded":
            await self._update_goal_status(st.active_goal.goal_id, "completed")
        elif verdict == "all_unsuccessful" and st.goal_created_here:
            await self._update_goal_status(st.active_goal.goal_id, "cancelled")

    def _efference_for_reply(
        self,
        *,
        reply_text: str,
        percept: Percept,
        percept_label: InformationLabel,
        stream_target: str,
        broad_bundle: ContextBundle,
        recalled_fragments: Sequence[ContextFragment],
        public_watch_fragments: Sequence[ContextFragment],
        admitted_window_turns: Sequence[WindowTurn],
        goal_fragments: Sequence[ContextFragment],
        result_labels: Sequence[InformationLabel] = (),
    ) -> tuple[InformationLabel, tuple[InheritedRestriction, ...]]:
        """
        `compute_efference` for a foreground reply, measured against the percept stream's
        current turn. Restriction turn numbers are per stream, so a reply redirected to another
        stream (private DM redirect) records none and counts as introduced at its own turn.
        """
        label, restrictions = compute_efference(
            reply_text=reply_text,
            percept_content=percept.content,
            percept_label=percept_label,
            broad_bundle=broad_bundle,
            recalled_fragments=recalled_fragments,
            public_watch_fragments=public_watch_fragments,
            admitted_window_turns=admitted_window_turns,
            goal_fragments=goal_fragments,
            current_seq=self.world_state.latest_turn_seq(percept.stream_id),
            result_labels=result_labels,
        )
        return label, (restrictions if stream_target == percept.stream_id else ())

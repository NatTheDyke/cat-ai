"""
The foreground executive turn (Phase 2 refactor C10; plan §3.2).

Phases 2–4 of the foreground turn (C7):

- `first_pass`: memory recall, the broad context bundle and its taint, the audience-capped
  read tier, the goal block, and the first Executive deliberation (Pass 1);
- `resolve_commitment`: stance resolution for the first pass;
- `second_pass`: the bounded one-step thinking or recall escalation, through the shared
  `second_pass_deliberation` tail (C8).

`resolve_stance` (C8) resolves each pass's output. It isolates a durable commitment in a
restricted context when the broad one may not carry it (A2 / P2 / P3), applies goal operations
and speaker-authorized cancellations, binds the goal's abort, and registers watch proposals.
Tool execution and replies belong to the stance handlers; goal operations stay with the engine's
goal bridge (C11), passed in at construction.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from datetime import datetime
from typing import Any
from uuid import UUID, uuid4

from cat_ai.config import AppConfig
from cat_ai.executive.goals import (
    ACTIVE_GOAL_STATUSES,
    GoalManager,
    strictest_goal_visibility_scope,
)
from cat_ai.executive.planner import ExecutiveCallResult
from cat_ai.memory.merger import MemoryMerger, MemoryQueryContext, merge_memory_packets
from cat_ai.memory.privacy import PrivacyManager
from cat_ai.memory.sqlite_store import SqliteCognitiveStore
from cat_ai.output.coordinator import OutputCoordinator
from cat_ai.perception.full_parser import select_thinking_budget
from cat_ai.perception.identity import ResolvedIdentity
from cat_ai.runtime.deliberation import ExecutiveDeliberation
from cat_ai.runtime.goal_context import GoalContextRenderer, goal_context_fragments_of
from cat_ai.runtime.inference_queue import (
    PRIORITY_EXECUTIVE,
    PRIORITY_EXECUTIVE_CONTINUATION,
)
from cat_ai.runtime.private_watch_lane import ensure_private_dm_situation
from cat_ai.runtime.resource_allocator import AllocationPreference
from cat_ai.runtime.turn_control import TurnControl
from cat_ai.runtime.turn_types import (
    CONTINUE_TURN,
    ContinueTurn,
    ExecutiveContext,
    PerceptionResult,
    TurnContext,
    TurnState,
)
from cat_ai.schemas.common import (
    CapturePolicy,
    ContextBundle,
    ContextFragment,
    InformationLabel,
    PermissionTier,
    ToolRiskTier,
)
from cat_ai.schemas.executive import (
    EscalateThinkOutput,
    ExecuteToolsOutput,
    GoalRecord,
    ObserveOnlyOutput,
    OutgoingAction,
    RequestMoreMemoryOutput,
)
from cat_ai.schemas.perception import Percept
from cat_ai.schemas.state import SituationalState, WatchItem
from cat_ai.security.commitment_labels import goal_summary_is_eligible, resolve_commitment_label
from cat_ai.security.context_assembler import (
    assemble_context_bundle,
    build_restricted_commitment_bundle,
    combine_labels,
    label_from_watch_item,
    label_not_expired,
    label_permits_persistence,
    label_permitted_for_audience,
)
from cat_ai.security.policy import (
    SecurityPolicyEngine,
    add_label_taint,
    audience_capped_read_tier,
    compute_turn_taint,
)
from cat_ai.state.attention_agenda import AttentionAgendaManager
from cat_ai.state.world_state import WindowTurn, WorldStateManager


class ExecutiveTurn:
    """First pass, commitment resolution and the bounded second pass of the foreground turn."""

    def __init__(
        self,
        *,
        config: AppConfig,
        world_state: WorldStateManager,
        store: SqliteCognitiveStore,
        policy: SecurityPolicyEngine,
        goals: GoalManager,
        privacy: PrivacyManager,
        agenda: AttentionAgendaManager,
        memory_merger: MemoryMerger,
        output: OutputCoordinator,
        turns: TurnControl,
        deliberation: ExecutiveDeliberation,
        goal_context: GoalContextRenderer,
        allowed_scopes_for_stream: Callable[..., Awaitable[tuple[str, ...]]],
        apply_goal_ops: Callable[..., Awaitable[tuple[GoalRecord | None, bool]]],
        apply_cancel_handles: Callable[..., Awaitable[None]],
    ) -> None:
        self.config = config
        self.world_state = world_state
        self.store = store
        self.policy = policy
        self.goals = goals
        self.privacy = privacy
        self.agenda = agenda
        self.memory_merger = memory_merger
        self.output = output
        self._turns = turns
        self._deliberation = deliberation
        self._goal_context = goal_context
        self._allowed_scopes_for_stream = allowed_scopes_for_stream
        # The goal bridge stays with the engine until C11.
        self._apply_goal_ops = apply_goal_ops
        self._apply_cancel_handles = apply_cancel_handles

    async def first_pass(
        self, ctx: TurnContext, perc: PerceptionResult, st: TurnState
    ) -> ExecutiveContext | OutgoingAction | None:
        """
        Foreground phase 2, first executive pass: output target and scopes, recall, the broad
        and restricted bundles, taint, snapshot and budget, then the first deliberation and its
        trace. Returns the turn's result when the turn ends here.
        """
        # Determine final output stream target & audience scopes:
        # If capture_policy==PRIVATE_ONLY on a shared room produced private:<speaker>, route output
        # to dm:<speaker> rather than leaking private:<speaker> into the shared room (ADD-2, P2).
        stream_target = ctx.percept.stream_id
        output_sit = ctx.sit
        output_allowed_scopes = ctx.allowed_scopes
        if (
            ctx.vis_scope.startswith("private:")
            and ctx.vis_scope not in ctx.allowed_scopes
            and ctx.ident.person_id is not None
            and ctx.vis_scope == f"private:{ctx.ident.person_id}"
        ):
            stream_target = f"dm:{ctx.ident.person_id}"
            output_sit = ensure_private_dm_situation(self.world_state, stream_target, ctx.ident.person_id)
            output_allowed_scopes = await self._allowed_scopes_for_stream(
                output_sit,
                current_speaker_id=ctx.ident.person_id,
                current_speaker_tier=ctx.ident.permission_tier,
                current_speaker_confidence=ctx.ident.identity_confidence,
                current_speaker_identity_basis=ctx.ident.identity_basis,
            )

        # Adaptive audience-filtered MemoryMerger recall across STM FTS5, 3-time Beliefs & LTM Episodes (C5/C7)
        # In `dynamic_pooled` mode, scale recall depth elastically from advisory `plan_input_budget` (`H1`).
        exec_role = self.config.models.current_profile.roles["executive"]
        budget = select_thinking_budget(perc.public_parsed, exec_role)
        recall_max_fragments = 8
        recall_max_chars = 3200
        if self._deliberation.inference_queue.scheduler_mode == "dynamic_pooled":
            budget_plan = self._deliberation.inference_queue.plan_input_budget(
                priority=PRIORITY_EXECUTIVE,
                role=exec_role,
                thinking_tokens=budget,
            )
            extra_tokens = max(budget_plan.recommended_input_tokens - 6500, 0)
            if extra_tokens > 0:
                recall_max_fragments = min(8 + (extra_tokens // 800), 24)
                recall_max_chars = min(3200 + int(extra_tokens * 2.0), 24000)

        recall_world_time = self._optional_aware_dt(
            ctx.percept.structured_payload.get("world_time_utc")
        )
        recall_belief_time = self._optional_aware_dt(
            ctx.percept.structured_payload.get("belief_time_utc")
        )
        base_recall_ctx = MemoryQueryContext(
            queries=tuple(perc.public_parsed.memory_queries),
            allowed_scopes=output_allowed_scopes,
            stream_id=stream_target,
            world_time_utc=recall_world_time,
            belief_time_utc=recall_belief_time,
            now=ctx.percept.timestamp,
            intent=perc.public_parsed.intent,
            max_fragments=recall_max_fragments,
            max_chars=recall_max_chars,
            skip_ids=frozenset({ctx.event_id}),
        )
        st.recall_packet = await self.memory_merger.recall(base_recall_ctx)
        st.recalled_fragments = list(st.recall_packet.fragments)
        recalled_event_ids: list[str] = list(st.recall_packet.recalled_ids)
        st.has_untrusted_mem = bool(st.recall_packet.has_untrusted or st.recall_packet.context_tainted)

        public_watch_fragments = tuple(
            ContextFragment(
                fragment_id=str(w.watch_id),
                kind="watch_item",
                content=w.description,
                label=label_from_watch_item(w),
            )
            for w in perc.public_watches
        )

        # R-IF1: the goal and pending-confirmation text the Executive sees is labelled context.
        goal_context_frags = self.goals.context_fragments(
            stream_target, allowed_scopes=output_allowed_scopes, now=ctx.percept.timestamp
        )

        # Assemble BOTH:
        # 1. `broad_bundle` (conversational context: current request + admitted window + explicit
        #    recalls + public watches + active goals / pending confirmations)
        # 2. `commitment_bundle` (restricted commitment context: ONLY current request + explicit refs, ZERO window!)
        st.broad_bundle, _dropped_broad = assemble_context_bundle(
            purpose="executive_broad",
            situation=output_sit,
            allowed_scopes=output_allowed_scopes,
            fragments=[
                ctx.percept_fragment,
                *ctx.window_fragments,
                *st.recalled_fragments,
                *public_watch_fragments,
                *goal_context_frags,
            ],
            allow_no_store=True,
            now=ctx.percept.timestamp,
        )
        handle_map, goals_block, pending_conf_block = self._goal_context.render_goal_context(
            stream_target,
            bundle=st.broad_bundle,
            allowed_scopes=output_allowed_scopes,
            now=ctx.percept.timestamp,
        )
        admitted_goal_frags = goal_context_fragments_of(st.broad_bundle)
        st.commitment_bundle = build_restricted_commitment_bundle(
            situation=output_sit,
            allowed_scopes=output_allowed_scopes,
            current_request=ctx.percept_fragment,
            explicit_refs=[*st.recalled_fragments, *public_watch_fragments],
            now=ctx.percept.timestamp,
        )

        # Keep admitted prompt lines strictly aligned with fragments that survived label/expiry filtering!
        admitted_window_lines = tuple(
            f.content for f in st.broad_bundle.fragments if f.kind == "window_turn"
        )
        st.admitted_recalled_lines = [
            f.content for f in st.broad_bundle.fragments if f.kind == "recalled_memory"
        ]
        admitted_window_turns = tuple(
            t
            for t in ctx.recent_admitted
            if any(f.fragment_id == t.event_id for f in st.broad_bundle.fragments)
        )

        st.broad_is_ephemeral = ctx.is_ephemeral or not label_permits_persistence(
            st.broad_bundle.effective_label
        )
        st.broad_trace_capture = (
            CapturePolicy.NO_STORE if st.broad_is_ephemeral else ctx.effective_capture
        )

        # Content Dependency IDs (DERIVATION_EDGES)
        st.broad_source_ids = list(
            dict.fromkeys([ctx.event_id, *st.broad_bundle.effective_label.source_ids])
        )
        if self.privacy.any_parent_fenced(st.broad_source_ids):
            return None

        # Complete 4-source taint computation (incl. label taint propagation across recall/window)
        st.context_tainted, st.taint_sources = compute_turn_taint(
            recent_turns=ctx.recent_before_raw,
            speaker_permission=ctx.ident.permission_tier,
            identity_confidence=ctx.ident.identity_confidence,
            has_untrusted_memory=(
                st.has_untrusted_mem or st.broad_bundle.effective_label.context_tainted
            ),
            identity_basis=ctx.ident.identity_basis,
        )
        st.context_tainted, st.taint_sources = add_label_taint(
            st.context_tainted,
            st.taint_sources,
            label_tainted=st.broad_bundle.effective_label.context_tainted,
            source="labelled_context_taint",
        )

        effective_read_tier = audience_capped_read_tier(
            sit=output_sit,
            ident=ctx.ident,
            allowed_scopes=output_allowed_scopes,
            recent_turns=ctx.recent_before_raw,
        )

        _can_read_entity = self.policy.entity_read_filter(
            permission_tier=effective_read_tier, speaker_person_id=ctx.ident.person_id
        )

        snapshot = self.world_state.format_present_snapshot(
            ctx.percept.stream_id,
            now=ctx.percept.timestamp,
            entity_filter=_can_read_entity,
        )

        st.safe_default_summary = (
            (ctx.percept.content.strip()[:120] or "User request")
            if (
                perc.private_watches
                or perc.private_agenda_present
                or perc.agenda_rendered  # P4I-1: Stage 2 saw the watches' text
                or st.broad_is_ephemeral
                or bool(ctx.window_event_ids_for_context)
            )
            else perc.public_parsed.topic_summary
        )

        # Exposure IDs (TRACE_CONTEXT_EVENTS) vs. Content Dependency IDs (DERIVATION_EDGES)
        st.exec_ctx_ids = list(
            dict.fromkeys(
                [
                    *ctx.window_event_ids_for_context,
                    *recalled_event_ids,
                    *perc.public_watch_src_ids,
                    *st.broad_bundle.effective_label.source_ids,
                    *(str(w.watch_id) for w in perc.public_watches),
                    *(str(gid) for gid in handle_map.values()),
                ]
            )
        )
        dispatched_recalled = tuple(st.admitted_recalled_lines[:recall_max_fragments])
        st.exec_res = await self._deliberation.deliberate(
            stream_target=stream_target,
            target_sit=output_sit,
            target_allowed_scopes=output_allowed_scopes,
            stream_label=st.broad_bundle.effective_label,
            source_event_ids=st.broad_source_ids,
            present_snapshot=snapshot,
            active_goals_block=goals_block,
            recent_history=admitted_window_lines,
            recalled_snippets=dispatched_recalled,
            speaker_header=f"{ctx.ident.display_name} ({ctx.ident.permission_tier.value})",
            utterance=ctx.percept.content,
            thinking_budget=budget,
            context_tainted=st.context_tainted,
            taint_sources=st.taint_sources,
            pending_confirmations_block=pending_conf_block,
            owner_person_id=ctx.ident.person_id,
            turn_abort=ctx.turn_abort,
            now=ctx.percept.timestamp,
            priority=PRIORITY_EXECUTIVE,
        )
        if st.exec_res.aborted or ctx.turn_abort.is_set() or self.privacy.any_parent_fenced(st.broad_source_ids):
            return None

        # Coherent post-trim ContextBundle & trace_context_events attribution (`H1`, `P2-H1`):
        # if post-grant trimming dropped tail recalled snippets or oldest window turns BEFORE
        # HTTP dispatch, align `broad_bundle`, `broad_source_ids`, and `exec_ctx_ids` with the
        # exact fragments exposed to the model while preserving full conservative labeling.
        kept_rec = st.exec_res.retained_recalled_count
        kept_hist = st.exec_res.retained_history_count
        if st.exec_res.input_trimmed and (
            (kept_rec is not None and kept_rec < len(dispatched_recalled))
            or (kept_hist is not None and kept_hist < len(admitted_window_lines[-8:]))
        ):
            all_rec_frags = [f for f in st.broad_bundle.fragments if f.kind == "recalled_memory"]
            all_win_frags = [f for f in st.broad_bundle.fragments if f.kind == "window_turn"]
            retained_rec_frags = all_rec_frags[:kept_rec] if kept_rec is not None else all_rec_frags
            retained_win_frags = (
                all_win_frags[-kept_hist:]
                if (kept_hist is not None and kept_hist > 0)
                else ([] if kept_hist == 0 else all_win_frags)
            )
            st.broad_bundle, _ = assemble_context_bundle(
                purpose="executive_broad",
                situation=output_sit,
                allowed_scopes=output_allowed_scopes,
                fragments=[
                    ctx.percept_fragment,
                    *retained_win_frags,
                    *retained_rec_frags,
                    *public_watch_fragments,
                    *admitted_goal_frags,
                ],
                allow_no_store=True,
                now=ctx.percept.timestamp,
            )
            admitted_window_lines = tuple(f.content for f in retained_win_frags)
            st.admitted_recalled_lines = [f.content for f in retained_rec_frags]
            retained_win_ids = {f.fragment_id for f in retained_win_frags}
            admitted_window_turns = tuple(
                t for t in admitted_window_turns if t.event_id in retained_win_ids
            )
            st.broad_is_ephemeral = ctx.is_ephemeral or not label_permits_persistence(
                st.broad_bundle.effective_label
            )
            st.broad_trace_capture = (
                CapturePolicy.NO_STORE if st.broad_is_ephemeral else ctx.effective_capture
            )
            st.broad_source_ids = list(
                dict.fromkeys([ctx.event_id, *st.broad_bundle.effective_label.source_ids])
            )
            retained_rec_ids = [f.fragment_id for f in retained_rec_frags]
            st.exec_ctx_ids = list(
                dict.fromkeys(
                    [
                        *(f.fragment_id for f in retained_win_frags),
                        *retained_rec_ids,
                        *perc.public_watch_src_ids,
                        *st.broad_bundle.effective_label.source_ids,
                        *(str(w.watch_id) for w in perc.public_watches),
                        *(str(gid) for gid in handle_map.values()),
                    ]
                )
            )

        await self.store.record_trace(
            trace_id=ctx.percept.trace_id,
            event_id=ctx.event_id,
            context_event_ids=st.exec_ctx_ids,
            stage="executive_plan",
            payload={
                "output": st.exec_res.output.model_dump(mode="json"),
                "context_tainted": st.context_tainted,
                "taint_sources": list(st.taint_sources),
                "ungrounded_claim": st.exec_res.ungrounded_claim_detected,
                "streamed_chars": st.exec_res.streamed_chars,
                "input_trimmed": st.exec_res.input_trimmed,
                "wall_ms": round(st.exec_res.wall_ms, 1),
            },
            capture_policy=st.broad_trace_capture,
        )

        st.out = st.exec_res.output

        return ExecutiveContext(
            stream_target=stream_target,
            output_sit=output_sit,
            output_allowed_scopes=output_allowed_scopes,
            base_recall_ctx=base_recall_ctx,
            public_watch_fragments=public_watch_fragments,
            handle_map=handle_map,
            goals_block=goals_block,
            pending_conf_block=pending_conf_block,
            admitted_goal_frags=admitted_goal_frags,
            admitted_window_lines=admitted_window_lines,
            admitted_window_turns=admitted_window_turns,
            exec_role=exec_role,
            budget=budget,
            can_read_entity=_can_read_entity,
            snapshot=snapshot,
        )

    async def resolve_commitment(
        self,
        ctx: TurnContext,
        perc: PerceptionResult,
        ex: ExecutiveContext,
        st: TurnState,
    ) -> ContinueTurn | OutgoingAction | None:
        """
        Foreground phase 3, commitment resolution: observe-only, the restricted commitment pass
        and goal association for a first-pass output (deferred across an escalation).
        """
        st.request_summary = ctx.percept.content.strip()[:120] or "User request"

        # Defer goal creation across Pass-1 EscalateThinkOutput / RequestMoreMemoryOutput so
        # broad Pass-1 goals are NEVER pre-created or leaked before Pass-2 narrowing (H4).
        st.active_goal = None
        st.goal_created_here = False
        st.commitment_label = st.commitment_bundle.effective_label
        st.commitment_isolated = False
        st.commitment_ephemeral = (
            ctx.is_ephemeral
            or not label_permits_persistence(st.commitment_label)
            or st.broad_is_ephemeral
        )
        return await self.resolve_stance(
            ctx, ex, st, budget=ex.budget, fence_ids=st.broad_source_ids
        )

    async def resolve_stance(
        self,
        ctx: TurnContext,
        ex: ExecutiveContext,
        st: TurnState,
        *,
        budget: int,
        fence_ids: list[str],
    ) -> ContinueTurn | None:
        """
        C8 block A, shared by the first pass and both second passes: resolve the current
        output's stance. Observe-only ends the turn without a goal (authorized cancellations
        and watch proposals only). An escalation keeps goal creation deferred to the second
        pass (H4). Anything else resolves its restricted commitment context first (A2, P2, P3;
        R-ISO1 dispatches the restricted pass's own stance), then goal operations and watch
        proposals. `budget` is the active pass's thinking budget, reused by the restricted pass;
        `fence_ids` are the active pass's dependency IDs. `None` ends the turn.

        No goal exists on entry from any caller: goals are created only for a non-escalating
        output, and only an escalating output reaches a second pass. So observe-only never
        attaches to, completes or otherwise changes a goal, and goal operations always start
        from no goal (C8 decision 6; inventory §8.3).
        """
        # Never create a new GoalRecord on ObserveOnlyOutput (still honor authorized cancellations)
        if isinstance(st.out, ObserveOnlyOutput):
            await self._apply_cancel_handles(out=st.out, handle_map=ex.handle_map, ident=ctx.ident)
            watch_label = self.resolve_commitment_label(
                out=st.out,
                commitment_bundle=st.commitment_bundle,
                admitted_window_turns=ex.admitted_window_turns,
                speaker_person_id=ctx.ident.person_id,
                goal_fragments=ex.admitted_goal_frags,
            )
            await self._register_watch_proposals(
                out=st.out,
                active_goal_id=None,
                percept=ctx.percept,
                ident=ctx.ident,
                vis_scope=ctx.vis_scope,
                context_tainted=st.context_tainted,
                commitment_label=watch_label,
                ephemeral=(ctx.is_ephemeral or not label_permits_persistence(watch_label)),
            )
            return None

        if isinstance(st.out, (EscalateThinkOutput, RequestMoreMemoryOutput)):
            await self._apply_cancel_handles(out=st.out, handle_map=ex.handle_map, ident=ctx.ident)
            st.safe_default_summary = getattr(st.out, "goal_summary", None) or st.safe_default_summary
        else:
            st.out, st.exec_res, st.commitment_label, st.commitment_isolated = (
                await self._isolate_durable_commitment_if_needed(
                    out=st.out,
                    exec_res=st.exec_res,
                    broad_bundle=st.broad_bundle,
                    commitment_bundle=st.commitment_bundle,
                    admitted_window_turns=ex.admitted_window_turns,
                    goal_fragments=ex.admitted_goal_frags,
                    stream_target=ex.stream_target,
                    output_sit=ex.output_sit,
                    output_allowed_scopes=ex.output_allowed_scopes,
                    snapshot=ex.snapshot,
                    goals_block=ex.goals_block,
                    pending_conf_block=ex.pending_conf_block,
                    ident=ctx.ident,
                    percept=ctx.percept,
                    budget=budget,
                    context_tainted=st.context_tainted,
                    taint_sources=st.taint_sources,
                    turn_abort=ctx.turn_abort,
                )
            )
            if (
                st.exec_res.aborted
                or ctx.turn_abort.is_set()
                or self.privacy.any_parent_fenced(fence_ids)
            ):
                return None
            # R-ISO1: dispatch the restricted pass's stance exactly like a fresh output of
            # this pass: observe-only ends the turn without a goal, and an escalation keeps
            # goal creation deferred to the second pass (H4).
            if st.commitment_isolated and isinstance(st.out, ObserveOnlyOutput):
                await self._observe_after_restricted_pass(ctx, ex, st, st.out, st.commitment_label)
                return None
            if st.commitment_isolated and isinstance(
                st.out, (EscalateThinkOutput, RequestMoreMemoryOutput)
            ):
                await self._apply_cancel_handles(out=st.out, handle_map=ex.handle_map, ident=ctx.ident)
                st.safe_default_summary = getattr(st.out, "goal_summary", None) or st.safe_default_summary
            else:
                st.commitment_ephemeral = (
                    ctx.is_ephemeral
                    or not label_permits_persistence(st.commitment_label)
                    or (st.broad_is_ephemeral and not st.commitment_isolated)
                )
                commitment_extra_parents = tuple(
                    sid for sid in st.commitment_label.source_ids if sid and sid != ctx.event_id
                )
                updated_goal, created = await self._apply_goal_ops(
                    out=st.out,
                    handle_map=ex.handle_map,
                    stream_id=ex.stream_target,
                    output_sit=ex.output_sit,
                    ident=ctx.ident,
                    vis_scope=ctx.vis_scope,
                    source_event_id=ctx.event_id,
                    commitment_parent_ids=commitment_extra_parents,
                    commitment_label=st.commitment_label,
                    context_tainted=(
                        st.context_tainted or st.commitment_bundle.effective_label.context_tainted
                    ),
                    default_summary=st.safe_default_summary,
                    ephemeral=st.commitment_ephemeral,
                    now=ctx.percept.timestamp,
                    summary=self._eligible_goal_summary(ctx, ex, st, st.out, st.commitment_isolated),
                )
                if updated_goal is None or self.privacy.any_parent_fenced(
                    [*st.broad_source_ids, str(updated_goal.goal_id)]
                ):
                    return None
                st.active_goal = updated_goal
                st.goal_created_here = created
                self._bind_goal_abort(ctx, st.active_goal)
                if ctx.turn_abort.is_set():
                    return None
                await self._register_watch_proposals(
                    out=st.out,
                    active_goal_id=st.active_goal.goal_id,
                    percept=ctx.percept,
                    ident=ctx.ident,
                    vis_scope=ctx.vis_scope,
                    context_tainted=st.context_tainted,
                    commitment_label=st.commitment_label,
                    ephemeral=st.commitment_ephemeral,
                )
        return CONTINUE_TURN

    async def second_pass(
        self,
        ctx: TurnContext,
        perc: PerceptionResult,
        ex: ExecutiveContext,
        st: TurnState,
    ) -> ContinueTurn | OutgoingAction | None:
        """
        Foreground phase 4, the optional second pass: one bounded thinking escalation or memory
        escalation (rebuilding the deliberation context), each with its own commitment
        resolution and goal association, and the clarify cap.
        """
        # Bounded 1-step deeper thinking escalation
        if isinstance(st.out, EscalateThinkOutput):
            # C8 decision 1: check the audience revision explicitly, as the recall pass does,
            # rather than relying only on a reconfiguration aborting the turn.
            if (
                self.world_state.get_situation(ex.stream_target).audience_revision
                != ex.output_sit.audience_revision
            ):
                return None
            deep_budget = ex.exec_role.thinking_budgets.get("complex", 768)
            if (
                await self.second_pass_deliberation(
                    ctx,
                    ex,
                    st,
                    budget=deep_budget,
                    snippet_cap=8,
                    extra_note=f"Deeper pass requested ({st.out.escalation_reason}). Finalize now.",
                    trace_stage="executive_escalated_think",
                )
                is None
            ):
                return None

        # Bounded 1-step MemoryMerger recall escalation WITH label propagation, audience/expiry
        # revalidation, TRACE_CONTEXT_EVENTS linkage, & taint recomputation (P2 / P2-4 / C7.1 / H4)
        if isinstance(st.out, RequestMoreMemoryOutput) and not st.recall_packet.escalation_used:
            if (
                self.world_state.get_situation(ex.stream_target).audience_revision
                != ex.output_sit.audience_revision
            ):
                return None
            delta_packet = await self.memory_merger.escalate_recall(
                st.out.extra_memory_query,
                base_ctx=ex.base_recall_ctx,
                previous_packet=st.recall_packet,
                max_additional_fragments=6,
            )
            if (
                self.world_state.get_situation(ex.stream_target).audience_revision
                != ex.output_sit.audience_revision
            ):
                return None
            st.recall_packet = merge_memory_packets(st.recall_packet, delta_packet)
            st.recalled_fragments = list(st.recall_packet.fragments)
            recalled_event_ids = list(st.recall_packet.recalled_ids)

            # Reassemble BOTH bundles so newly recalled labels, taint, & expiries propagate!
            st.broad_bundle, _ = assemble_context_bundle(
                purpose="executive_reentry_memory",
                situation=ex.output_sit,
                allowed_scopes=ex.output_allowed_scopes,
                fragments=[
                    ctx.percept_fragment,
                    *ctx.window_fragments,
                    *st.recalled_fragments,
                    *ex.public_watch_fragments,
                    *ex.admitted_goal_frags,
                ],
                allow_no_store=True,
                now=ctx.percept.timestamp,
            )
            st.commitment_bundle = build_restricted_commitment_bundle(
                situation=ex.output_sit,
                allowed_scopes=ex.output_allowed_scopes,
                current_request=ctx.percept_fragment,
                explicit_refs=[*st.recalled_fragments, *ex.public_watch_fragments],
                now=ctx.percept.timestamp,
            )
            if not (
                label_permitted_for_audience(st.broad_bundle.effective_label, ex.output_allowed_scopes)
                and label_not_expired(st.broad_bundle.effective_label, now=ctx.percept.timestamp)
            ):
                return None
            st.admitted_recalled_lines = [
                f.content for f in st.broad_bundle.fragments if f.kind == "recalled_memory"
            ]
            st.broad_is_ephemeral = ctx.is_ephemeral or not label_permits_persistence(
                st.broad_bundle.effective_label
            )
            st.broad_trace_capture = (
                CapturePolicy.NO_STORE if st.broad_is_ephemeral else ctx.effective_capture
            )
            st.broad_source_ids = list(
                dict.fromkeys([ctx.event_id, *st.broad_bundle.effective_label.source_ids])
            )
            st.exec_ctx_ids = list(
                dict.fromkeys(
                    [
                        *ctx.window_event_ids_for_context,
                        *recalled_event_ids,
                        *perc.public_watch_src_ids,
                        *st.broad_bundle.effective_label.source_ids,
                        *(str(w.watch_id) for w in perc.public_watches),
                        *(str(gid) for gid in ex.handle_map.values()),
                    ]
                )
            )
            if self.privacy.any_parent_fenced(st.broad_source_ids):
                return None

            st.has_untrusted_mem = (
                st.has_untrusted_mem
                or st.recall_packet.has_untrusted
                or st.recall_packet.context_tainted
                or st.broad_bundle.effective_label.context_tainted
            )
            st.context_tainted, st.taint_sources = compute_turn_taint(
                recent_turns=ctx.recent_before_raw,
                speaker_permission=ctx.ident.permission_tier,
                identity_confidence=ctx.ident.identity_confidence,
                has_untrusted_memory=st.has_untrusted_mem,
                identity_basis=ctx.ident.identity_basis,
            )
            st.context_tainted, st.taint_sources = add_label_taint(
                st.context_tainted,
                st.taint_sources,
                label_tainted=st.broad_bundle.effective_label.context_tainted,
                source="labelled_context_taint",
            )

            reentry_budget = select_thinking_budget(perc.public_parsed, ex.exec_role, is_reentry=True)
            reentry_snippet_cap = max(14, len(st.admitted_recalled_lines))
            if (
                await self.second_pass_deliberation(
                    ctx,
                    ex,
                    st,
                    budget=reentry_budget,
                    snippet_cap=reentry_snippet_cap,
                    extra_note=None,
                    trace_stage="executive_reentry_memory",
                    allocation_preference="prefer_full",
                )
                is None
            ):
                return None

        # If Pass 2 STILL asks to escalate or request memory, clarify cleanly (hard-capped at <= 1!)
        if isinstance(st.out, (EscalateThinkOutput, RequestMoreMemoryOutput)):
            # No goal exists here (only an escalating output reaches the fallback).
            fallback_goal_id = uuid4()
            if ctx.turn_abort.is_set() or self.privacy.any_parent_fenced(st.broad_source_ids):
                return None
            return await self.output.emit(
                trace_id=ctx.percept.trace_id,
                goal_id=fallback_goal_id,
                target_stream_id=ex.stream_target,
                text="I need a bit more detail before acting on that—could you clarify?",
                source_event_ids=st.broad_source_ids,
                visibility_scope=ctx.vis_scope,
                persist_efference=(not st.broad_is_ephemeral),
                label=st.broad_bundle.effective_label,
                expected_audience_revision=ex.output_sit.audience_revision,
                retention_expires_at=st.broad_bundle.effective_label.content_expires_at,
                allowed_scopes=ex.output_allowed_scopes,
                now=ctx.percept.timestamp,
                abort_event=ctx.turn_abort,
            )

        return CONTINUE_TURN

    async def second_pass_deliberation(
        self,
        ctx: TurnContext,
        ex: ExecutiveContext,
        st: TurnState,
        *,
        budget: int,
        snippet_cap: int,
        extra_note: str | None,
        trace_stage: str,
        allocation_preference: AllocationPreference = "prefer_elastic",
    ) -> ContinueTurn | None:
        """
        C8 block B, shared by the thinking and recall escalations once each has prepared its
        context: the second deliberation, its abort and fence check, its trace, then stance
        resolution (`_fg_resolve_stance`) with the same budget and fence set. The thinking pass
        reuses the first pass's bundles with the `complex` budget and a "deeper pass" note; the
        recall pass has rebuilt the bundles, taint and exposure IDs and uses the re-entry
        budget. `None` ends the turn.
        """
        fence_ids = list(st.broad_source_ids)
        st.exec_res = await self._deliberation.deliberate(
            stream_target=ex.stream_target,
            target_sit=ex.output_sit,
            target_allowed_scopes=ex.output_allowed_scopes,
            stream_label=st.broad_bundle.effective_label,
            source_event_ids=st.broad_source_ids,
            present_snapshot=ex.snapshot,
            active_goals_block=ex.goals_block,
            recent_history=ex.admitted_window_lines,
            recalled_snippets=tuple(st.admitted_recalled_lines[:snippet_cap]),
            speaker_header=f"{ctx.ident.display_name} ({ctx.ident.permission_tier.value})",
            utterance=ctx.percept.content,
            thinking_budget=budget,
            context_tainted=st.context_tainted,
            taint_sources=st.taint_sources,
            pending_confirmations_block=ex.pending_conf_block,
            extra_note=extra_note,
            owner_person_id=ctx.ident.person_id,
            turn_abort=ctx.turn_abort,
            now=ctx.percept.timestamp,
            priority=PRIORITY_EXECUTIVE_CONTINUATION,
            allocation_preference=allocation_preference,
        )
        if (
            st.exec_res.aborted
            or ctx.turn_abort.is_set()
            or self.privacy.any_parent_fenced(fence_ids)
        ):
            return None
        st.out = st.exec_res.output
        await self.store.record_trace(
            trace_id=ctx.percept.trace_id,
            event_id=ctx.event_id,
            context_event_ids=st.exec_ctx_ids,
            stage=trace_stage,
            payload={
                "output": st.out.model_dump(mode="json"),
                "context_tainted": st.context_tainted,
                "taint_sources": list(st.taint_sources),
                "ungrounded_claim": st.exec_res.ungrounded_claim_detected,
                "streamed_chars": st.exec_res.streamed_chars,
                "wall_ms": round(st.exec_res.wall_ms, 1),
            },
            capture_policy=st.broad_trace_capture,
        )
        return await self.resolve_stance(ctx, ex, st, budget=budget, fence_ids=fence_ids)

    def _bind_goal_abort(self, ctx: TurnContext, goal_obj: GoalRecord) -> None:
        self._turns.register_goal_abort(goal_obj.goal_id, ctx.turn_abort)
        live = self.goals.get_goal(goal_obj.goal_id)
        if (
            live is None
            or live.status not in ACTIVE_GOAL_STATUSES
            or live.goal_version != goal_obj.goal_version
        ):
            ctx.turn_abort.set()

    def _eligible_goal_summary(self, ctx: TurnContext, ex: ExecutiveContext, st: TurnState, final_out: object, isolated: bool) -> str:
        """
        C2 commitment provenance: the summary a new goal is stored with. A summary the
        restricted commitment pass produced is formed in the authorized context and kept.
        Any other candidate (the deliberation's own summary, or one carried across
        escalation) must pass `goal_summary_is_eligible`; otherwise the goal is summarized
        by the current request, which is always in the restricted context.
        """
        own = getattr(final_out, "goal_summary", None)
        if own and isolated:
            return str(own)
        candidate = str(own or st.safe_default_summary)
        if goal_summary_is_eligible(
            candidate,
            commitment_bundle=st.commitment_bundle,
            admitted_window_turns=ex.admitted_window_turns,
            goal_fragments=ex.admitted_goal_frags,
            speaker_person_id=ctx.ident.person_id,
        ):
            return candidate
        return st.request_summary

    async def _observe_after_restricted_pass(
        self,
        ctx: TurnContext,
        ex: ExecutiveContext,
        st: TurnState,
        obs: ObserveOnlyOutput,
        restricted_label: InformationLabel,
    ) -> None:
        """
        R-ISO1: a restricted commitment pass that decides `observe_only` is honored exactly as
        a fresh `observe_only` (no GoalRecord; authorized cancellations and watch proposals
        only), labelled with the restricted context it was generated from. No goal exists here:
        goal creation is deferred across escalation (C8 decision 6 removed the unreachable
        goal-completion branch).
        """
        await self._apply_cancel_handles(out=obs, handle_map=ex.handle_map, ident=ctx.ident)
        await self._register_watch_proposals(
            out=obs,
            active_goal_id=None,
            percept=ctx.percept,
            ident=ctx.ident,
            vis_scope=ctx.vis_scope,
            context_tainted=st.context_tainted,
            commitment_label=restricted_label,
            ephemeral=(ctx.is_ephemeral or not label_permits_persistence(restricted_label)),
        )

    def _has_durable_commitment(self, out: object) -> bool:
        if isinstance(out, ExecuteToolsOutput) and any(
            self.policy.risk_tier_for(c.tool_name) != ToolRiskTier.READ_ONLY
            for c in out.direct_tool_calls
        ):
            return True
        if getattr(out, "proposed_preapproved_actions", ()):
            return True
        return any(prop.kind == "watch_item" for prop in getattr(out, "memory_proposals", ()))

    def resolve_commitment_label(
        self,
        *,
        out: object,
        commitment_bundle: ContextBundle,
        admitted_window_turns: tuple[WindowTurn, ...],
        speaker_person_id: str | None,
        goal_fragments: tuple[ContextFragment, ...] = (),
    ) -> InformationLabel:
        """Compatibility delegate for `commitment_labels.resolve_commitment_label` (C5)."""
        return resolve_commitment_label(
            out=out,
            commitment_bundle=commitment_bundle,
            admitted_window_turns=admitted_window_turns,
            speaker_person_id=speaker_person_id,
            goal_fragments=goal_fragments,
            has_durable_commitment=self._has_durable_commitment(out),
        )

    async def _isolate_durable_commitment_if_needed(
        self,
        *,
        out: Any,
        exec_res: ExecutiveCallResult,
        broad_bundle: ContextBundle,
        commitment_bundle: ContextBundle,
        admitted_window_turns: tuple[WindowTurn, ...],
        goal_fragments: tuple[ContextFragment, ...],
        stream_target: str,
        output_sit: SituationalState,
        output_allowed_scopes: tuple[str, ...],
        snapshot: str,
        goals_block: str,
        pending_conf_block: str,
        ident: ResolvedIdentity,
        percept: Percept,
        budget: int,
        context_tainted: bool,
        taint_sources: tuple[str, ...],
        turn_abort: asyncio.Event,
    ) -> tuple[Any, ExecutiveCallResult, InformationLabel, bool]:
        """
        Enforce Restricted Commitment Context (A2 / ADD-3 / P2 / P3):
        - When `broad_bundle` is `NO_STORE` (e.g. an unknown bystander sat in the rolling window)
          while `commitment_bundle` IS persistable AND the broad pass proposed a durable commitment,
          re-run Executive strictly on `commitment_bundle` (ZERO window turns, ZERO NO_STORE text!)
          so the commitment is genuinely generated without broad-context laundering.
        - Otherwise run deterministic anti-rewrap validation (`_resolve_commitment_label`).

        R-IF1: the restricted prompt renders the same goal and pending-confirmation blocks as
        the broad pass, so the restricted label combines `goal_fragments` (the admitted
        fragments those blocks were rendered from) with the commitment bundle.
        """
        has_durable = self._has_durable_commitment(out)
        broad_no_store = not label_permits_persistence(broad_bundle.effective_label)
        restricted_label = (
            combine_labels(
                [commitment_bundle.effective_label, *(f.label for f in goal_fragments)],
                retention_class="derived",
            )
            if goal_fragments
            else commitment_bundle.effective_label
        )
        commit_persistable = label_permits_persistence(restricted_label)

        if has_durable and broad_no_store and commit_persistable and admitted_window_turns:
            clean_recalled = tuple(
                f.content
                for f in commitment_bundle.fragments
                if f.kind == "recalled_memory"
            )
            clean_src_ids = list(
                dict.fromkeys([str(percept.percept_id), *restricted_label.source_ids])
            )
            clean_res = await self._deliberation.deliberate(
                stream_target=stream_target,
                target_sit=output_sit,
                target_allowed_scopes=output_allowed_scopes,
                stream_label=restricted_label,
                source_event_ids=clean_src_ids,
                present_snapshot=snapshot,
                active_goals_block=goals_block,
                recent_history=(),  # ZERO broad window / NO_STORE turns!
                recalled_snippets=clean_recalled[:8],
                speaker_header=f"{ident.display_name} ({ident.permission_tier.value})",
                utterance=percept.content,
                thinking_budget=budget,
                context_tainted=context_tainted,
                taint_sources=taint_sources,
                pending_confirmations_block=pending_conf_block,
                extra_note=(
                    "Restricted commitment pass: plan strictly from the current user request "
                    "and explicitly recalled permitted facts only; if critical details are missing, "
                    "ask the user to restate them."
                ),
                owner_person_id=ident.person_id,
                turn_abort=turn_abort,
                now=percept.timestamp,
                priority=PRIORITY_EXECUTIVE_CONTINUATION,
            )
            return clean_res.output, clean_res, restricted_label, True

        resolved_label = self.resolve_commitment_label(
            out=out,
            commitment_bundle=commitment_bundle,
            admitted_window_turns=admitted_window_turns,
            speaker_person_id=ident.person_id,
            goal_fragments=goal_fragments,
        )
        return out, exec_res, resolved_label, False

    async def _register_watch_proposals(
        self,
        *,
        out: object,
        active_goal_id: UUID | None,
        percept: Percept,
        ident: ResolvedIdentity,
        vis_scope: str,
        context_tainted: bool,
        commitment_label: InformationLabel,
        ephemeral: bool,
    ) -> None:
        """Accept WatchItem proposals ONLY on untainted, persistable, verified HOUSEHOLD/OWNER turns."""
        if (
            ephemeral
            or not label_permits_persistence(commitment_label)
            or context_tainted
            or commitment_label.context_tainted
            or ident.person_id is None
            or ident.identity_confidence < 0.80
            or ident.permission_tier not in (PermissionTier.OWNER, PermissionTier.HOUSEHOLD)
        ):
            return
        fence_ids = [str(percept.percept_id), *commitment_label.source_ids]
        if active_goal_id is not None:
            fence_ids.append(str(active_goal_id))
        if self.privacy.any_parent_fenced(fence_ids):
            return
        # Sweep: the watch's recorded scope (which routes it) is never broader than its label;
        # a watch proposed from a private recall is private to its owner (cf. P4D-1).
        vis_scope = strictest_goal_visibility_scope(
            vis_scope, (vis_scope, *commitment_label.visibility_constraints)
        )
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
                        label=commitment_label,
                    ),
                    now=percept.timestamp,
                )

    @staticmethod
    def _optional_aware_dt(raw: object) -> datetime | None:
        if raw is None:
            return None
        if isinstance(raw, datetime):
            return raw if raw.tzinfo is not None else None
        if isinstance(raw, str) and raw.strip():
            try:
                parsed = datetime.fromisoformat(raw.strip())
            except ValueError:
                return None
            return parsed if parsed.tzinfo is not None else None
        return None

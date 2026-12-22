"""
Private watch lane (Phase 2 refactor C9; plan §3.2).

When a turn matches a `private_dm_only` or `private:<owner>` WatchItem in a shared stream, the
owner is told in `dm:<owner>`, and nothing private reaches the shared room:

- `handle_ambient`: an unaddressed ambient turn that matched only private watches. For each
  owner it builds a fresh owner-authorized context bundle (the room observation, re-scoped to
  the owner, plus the owner's matched watches and DM goal context), deliberates in the DM, and
  delivers the nudge there, staying silent in the room (A1, P12).
- `emit_out_of_band`: a direct turn (or one with public watch matches) that also matched
  private watches. A deterministic nudge goes to each owner's DM, and the main reply stays in
  the room (A1 / M1).

No raw private prompt, reasoning or KV suffix crosses into the ambient turn: perception evicts
Slot 0's private-lane cache before calling either path. The engine operations the lane uses are
passed in at construction.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any
from uuid import UUID, uuid4

from cat_ai.config import AppConfig
from cat_ai.executive.goals import GoalManager
from cat_ai.executive.planner import ExecutiveCallResult
from cat_ai.memory.privacy import PrivacyManager
from cat_ai.memory.sqlite_store import SqliteCognitiveStore
from cat_ai.output.coordinator import OutputCoordinator
from cat_ai.perception.full_parser import select_thinking_budget
from cat_ai.perception.identity import ResolvedIdentity
from cat_ai.runtime.inference_queue import PRIORITY_EXECUTIVE_ASYNC
from cat_ai.schemas.common import (
    CapturePolicy,
    ContextFragment,
    InformationLabel,
    PermissionTier,
)
from cat_ai.schemas.executive import ObserveOnlyOutput, OutgoingAction, RespondOutput
from cat_ai.schemas.perception import FullParseLLMOutput, Percept
from cat_ai.schemas.state import SituationalState, WatchItem
from cat_ai.security.context_assembler import (
    FAIL_CLOSED_SCOPE,
    assemble_context_bundle,
    combine_labels,
    label_from_watch_item,
    label_not_expired,
    label_permits_persistence,
    label_permitted_for_audience,
    owner_scoped_observation_label,
)
from cat_ai.security.policy import SecurityPolicyEngine, compute_turn_taint
from cat_ai.state.world_state import WindowTurn, WorldStateManager


def ensure_private_dm_situation(
    world_state: WorldStateManager, dm_stream: str, owner_person_id: str
) -> SituationalState:
    """`dm:<owner>` defaults to private_dm; an existing stream's configuration is kept."""
    return world_state.ensure_stream(
        dm_stream,
        audience_mode="private_dm",
        known_audience_ids=(owner_person_id,),
    )


class PrivateWatchLane:
    """Isolated owner-authorized watch delivery to `dm:<owner>`."""

    def __init__(
        self,
        *,
        config: AppConfig,
        world_state: WorldStateManager,
        store: SqliteCognitiveStore,
        policy: SecurityPolicyEngine,
        goals: GoalManager,
        privacy: PrivacyManager,
        output: OutputCoordinator,
        allowed_scopes_for_stream: Callable[[SituationalState], Awaitable[tuple[str, ...]]],
        deliberate: Callable[..., Awaitable[ExecutiveCallResult]],
        render_goal_context: Callable[..., tuple[dict[str, UUID], str, str]],
        update_goal_status: Callable[..., Awaitable[Any]],
        grounded_reply_text: Callable[[object, ExecutiveCallResult], str | None],
        mark_watch_fired: Callable[..., Awaitable[Any]] | None = None,
    ) -> None:
        self.config = config
        self.world_state = world_state
        self.store = store
        self.policy = policy
        self.goals = goals
        self.privacy = privacy
        self.output = output
        self._allowed_scopes_for_stream = allowed_scopes_for_stream
        self._deliberate_with_optional_stream = deliberate
        self._render_goal_context = render_goal_context
        self._update_goal_status = update_goal_status
        self._grounded_reply_text = grounded_reply_text
        self._mark_watch_fired = mark_watch_fired

    async def emit_out_of_band(
        self,
        *,
        percept: Percept,
        event_id: str,
        is_ephemeral: bool,
        percept_label: InformationLabel,
        private_by_owner: dict[str, list[WatchItem]],
        turn_abort: asyncio.Event | None = None,
    ) -> None:
        """
        Deliver concise out-of-band private DM nudge(s) per distinct owner when a direct
        addressed turn (or public watch) also matched private_dm_only WatchItem(s) (A1 / M1).
        """
        for owner_pid, owner_watches in private_by_owner.items():
            if turn_abort is not None and turn_abort.is_set():
                break
            dm_stream = f"dm:{owner_pid}"
            dm_sit = ensure_private_dm_situation(self.world_state, dm_stream, owner_pid)
            dm_allowed_scopes = await self._allowed_scopes_for_stream(dm_sit)
            owner_vis = f"private:{owner_pid}"
            obs_label = owner_scoped_observation_label(percept_label, owner_pid)
            if not label_permitted_for_audience(obs_label, dm_allowed_scopes):
                continue
            # P4H-1: a watch whose label the DM may not show (e.g. it also carries the scope of
            # the channel it came from, or has expired) is left out, so the rest are still nudged.
            admitted_watches: list[tuple[WatchItem, InformationLabel]] = []
            for w in owner_watches:
                w_label = label_from_watch_item(w)
                if label_permitted_for_audience(w_label, dm_allowed_scopes) and label_not_expired(
                    w_label, now=percept.timestamp
                ):
                    admitted_watches.append((w, w_label))
            if not admitted_watches:
                continue
            owner_watches = [w for w, _ in admitted_watches]
            watch_labels = [lbl for _, lbl in admitted_watches]
            nudge_label = combine_labels([obs_label, *watch_labels], retention_class="derived")
            dm_ephemeral = (
                is_ephemeral
                or dm_sit.capture_policy == CapturePolicy.NO_STORE
                or not label_permits_persistence(nudge_label)
            )
            owner_watch_src_ids = [
                str(w.source_event_id) for w in owner_watches if w.source_event_id is not None
            ]
            owner_source_ids = list(
                dict.fromkeys([event_id, *owner_watch_src_ids, *nudge_label.source_ids])
            )
            if self.privacy.any_parent_fenced(owner_source_ids):
                continue
            nudge_goal_id = (
                next(
                    (w.source_goal_id for w in owner_watches if w.source_goal_id is not None), None
                )
                or uuid4()
            )
            watch_summary = "; ".join(w.description for w in owner_watches)
            nudge_text = f"Private heads-up (from {percept.stream_id}): {watch_summary}"
            emitted = await self.output.emit(
                trace_id=percept.trace_id,
                goal_id=nudge_goal_id,
                target_stream_id=dm_stream,
                text=nudge_text,
                source_event_ids=owner_source_ids,
                visibility_scope=owner_vis,
                persist_efference=(not dm_ephemeral),
                label=nudge_label,
                expected_audience_revision=dm_sit.audience_revision,
                delivery_kind="nudge",
                retention_expires_at=nudge_label.content_expires_at,
                allowed_scopes=dm_allowed_scopes,
                now=percept.timestamp,
                abort_event=turn_abort,
            )
            if emitted is not None and self._mark_watch_fired is not None:
                for watch in owner_watches:
                    await self._mark_watch_fired(
                        watch.watch_id,
                        now=percept.timestamp,
                        persist=(not dm_ephemeral),
                    )

    async def handle_ambient(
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
        """
        Build a fresh owner-authorized ContextBundle per matched owner and deliver isolated
        private DM nudges to `dm:<owner>` while staying completely silent in the shared room (A1, P12).
        """
        exec_role = self.config.models.current_profile.roles["executive"]
        budget = select_thinking_budget(parsed, exec_role)
        last_emitted: OutgoingAction | None = None

        for owner_pid, owner_watches in private_by_owner.items():
            if turn_abort.is_set():
                break
            dm_stream = f"dm:{owner_pid}"
            dm_sit = ensure_private_dm_situation(self.world_state, dm_stream, owner_pid)
            dm_allowed_scopes = await self._allowed_scopes_for_stream(dm_sit)
            owner_vis = f"private:{owner_pid}"

            owner_person = await self.store.get_person(owner_pid)
            owner_tier = (
                owner_person.permission_tier
                if owner_person is not None
                else PermissionTier.HOUSEHOLD
            )

            def _can_read_for_owner(
                entity_id: str, _tier: PermissionTier = owner_tier, _pid: str = owner_pid
            ) -> bool:
                return self.policy.can_read_resource(
                    entity_id,
                    permission_tier=_tier,
                    speaker_person_id=_pid,
                )

            snapshot = self.world_state.format_present_snapshot(
                percept.stream_id,
                now=percept.timestamp,
                entity_filter=_can_read_for_owner,
            )

            # Build fresh owner-authorized ContextBundle from room observation + matched watches ONLY (CRITICAL-2)
            obs_label = owner_scoped_observation_label(percept_label, owner_pid)
            if not label_permitted_for_audience(obs_label, dm_allowed_scopes):
                continue
            obs_frag = ContextFragment(
                fragment_id=event_id,
                kind="current_request",
                content=f"{ident.display_name}: {percept.content}",
                label=obs_label,
            )
            owner_window_frags: list[ContextFragment] = []
            for t in recent_admitted:
                if any(
                    not sc
                    or sc == FAIL_CLOSED_SCOPE
                    or (sc.startswith("private:") and sc != owner_vis)
                    for sc in t.effective_label.visibility_constraints
                ):
                    continue
                scoped_turn_label = owner_scoped_observation_label(t.effective_label, owner_pid)
                if not label_permitted_for_audience(scoped_turn_label, dm_allowed_scopes):
                    continue
                owner_window_frags.append(
                    ContextFragment(
                        fragment_id=t.event_id,
                        kind="window_turn",
                        content=f"{t.speaker_label}: {t.content}",
                        label=scoped_turn_label,
                    )
                )
            owner_watch_frags = [
                ContextFragment(
                    fragment_id=str(w.watch_id),
                    kind="watch_item",
                    content=w.description,
                    label=label_from_watch_item(w),
                )
                for w in owner_watches
            ]
            # R-IF1: the DM prompt's goal / confirmation text is labelled context.
            dm_goal_frags = self.goals.context_fragments(
                dm_stream, allowed_scopes=dm_allowed_scopes, now=percept.timestamp
            )
            dm_bundle, _ = assemble_context_bundle(
                purpose="private_watch_nudge",
                situation=dm_sit,
                allowed_scopes=dm_allowed_scopes,
                fragments=[obs_frag, *owner_window_frags, *owner_watch_frags, *dm_goal_frags],
                allow_no_store=True,
                now=percept.timestamp,
            )
            dm_handle_map, dm_goals_block, dm_conf_block = self._render_goal_context(
                dm_stream,
                bundle=dm_bundle,
                allowed_scopes=dm_allowed_scopes,
                now=percept.timestamp,
            )

            # P4H-1: only the watches the DM bundle admitted may reach the prompt (the matched
            # note), the goal summary or the goal's lineage. A dropped watch's text has no label
            # in this bundle, so it would be stored and rendered without it.
            admitted_watch_ids = {
                f.fragment_id for f in dm_bundle.fragments if f.kind == "watch_item"
            }
            owner_watches = [w for w in owner_watches if str(w.watch_id) in admitted_watch_ids]
            if not owner_watches:
                continue

            dm_ephemeral = (
                is_ephemeral
                or dm_sit.capture_policy == CapturePolicy.NO_STORE
                or not label_permits_persistence(dm_bundle.effective_label)
            )
            owner_watch_src_ids = [
                str(w.source_event_id) for w in owner_watches if w.source_event_id is not None
            ]
            owner_source_ids = list(
                dict.fromkeys(
                    [event_id, *owner_watch_src_ids, *dm_bundle.effective_label.source_ids]
                )
            )
            if self.privacy.any_parent_fenced(owner_source_ids):
                continue

            context_tainted, taint_sources = compute_turn_taint(
                recent_turns=recent_before_raw,
                speaker_permission=ident.permission_tier,
                identity_confidence=ident.identity_confidence,
                has_untrusted_memory=dm_bundle.effective_label.context_tainted,
            )

            dm_trace_ctx_ids = list(
                dict.fromkeys(
                    [
                        *owner_source_ids,
                        *(str(gid) for gid in dm_handle_map.values()),
                    ]
                )
            )
            watch_summary = "; ".join(w.description for w in owner_watches)
            extra_note = (
                f"A private WatchItem for {owner_pid} matched in {percept.stream_id}: "
                f"[{watch_summary}]. Compose a concise private nudge to be sent to {dm_stream}; "
                f"stay silent in {percept.stream_id}."
            )
            dm_history = tuple(f.content for f in dm_bundle.fragments if f.kind == "window_turn")
            exec_res = await self._deliberate_with_optional_stream(
                stream_target=dm_stream,
                target_sit=dm_sit,
                target_allowed_scopes=dm_allowed_scopes,
                stream_label=dm_bundle.effective_label,
                source_event_ids=owner_source_ids,
                present_snapshot=snapshot,
                active_goals_block=dm_goals_block,
                recent_history=dm_history,
                recalled_snippets=(),
                speaker_header=f"{ident.display_name} ({ident.permission_tier.value})",
                utterance=percept.content,
                thinking_budget=budget,
                context_tainted=context_tainted,
                taint_sources=taint_sources,
                pending_confirmations_block=dm_conf_block,
                extra_note=extra_note,
                owner_person_id=owner_pid,
                turn_abort=turn_abort,
                now=percept.timestamp,
                priority=PRIORITY_EXECUTIVE_ASYNC,
            )
            if (
                exec_res.aborted
                or turn_abort.is_set()
                or self.privacy.any_parent_fenced(owner_source_ids)
            ):
                continue

            trace_cap = CapturePolicy.NO_STORE if dm_ephemeral else effective_capture
            await self.store.record_trace(
                trace_id=percept.trace_id,
                event_id=event_id,
                context_event_ids=dm_trace_ctx_ids,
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

            reply_text = self._grounded_reply_text(out, exec_res)
            if not reply_text:
                continue

            # Bind the nudge goal to the triggering percept, the matched watches' sources and
            # (P4G-2) every source of the label it is stored under: its summary is model text
            # written from that whole bundle (room turns included), so the purge and the
            # retention sweep must reach it through any of them.
            dm_goal_parents = tuple(
                dict.fromkeys((*owner_watch_src_ids, *dm_bundle.effective_label.source_ids))
            )
            dm_goal = await self.goals.create_goal(
                stream_id=dm_stream,
                owner_person_id=owner_pid,
                visibility_scope=owner_vis,
                visibility_constraints=dm_bundle.effective_label.visibility_constraints,
                audience_revision=dm_sit.audience_revision,
                label=dm_bundle.effective_label,
                summary=getattr(out, "goal_summary", None)
                or watch_summary[:120]
                or "Private nudge",
                source_event_id=event_id,
                extra_parent_event_ids=dm_goal_parents,
                ephemeral=dm_ephemeral,
            )
            if self.privacy.any_parent_fenced([*owner_source_ids, str(dm_goal.goal_id)]) or (
                not dm_ephemeral and self.goals.get_goal(dm_goal.goal_id) is None
            ):
                continue
            if isinstance(out, RespondOutput):
                await self._update_goal_status(dm_goal.goal_id, "completed")

            emitted = await self.output.emit(
                trace_id=percept.trace_id,
                goal_id=dm_goal.goal_id,
                target_stream_id=dm_stream,
                text=reply_text,
                source_event_ids=owner_source_ids,
                visibility_scope=owner_vis,
                persist_efference=(not dm_ephemeral),
                label=dm_bundle.effective_label,
                expected_audience_revision=dm_sit.audience_revision,
                delivery_kind="nudge",
                retention_expires_at=dm_bundle.effective_label.content_expires_at,
                allowed_scopes=dm_allowed_scopes,
                now=percept.timestamp,
                abort_event=turn_abort,
            )
            if emitted is not None:
                last_emitted = emitted
                if self._mark_watch_fired is not None:
                    for watch in owner_watches:
                        await self._mark_watch_fired(
                            watch.watch_id,
                            now=percept.timestamp,
                            persist=(not dm_ephemeral),
                        )
        return last_emitted

"""
Worker re-entry (Phase 2 refactor C11; plan §3.2).

`handle_completed` runs the fail-closed Slot 1 re-entry for
`InternalEvent(cause="worker_completed")`. It takes the one-shot claim against the code-owned
`WorkerRunner` registry and derives everything from the claimed job, never from the payload.
Then it runs four phases (C7):

- `validate_reentry`: job bookkeeping, cancellation and expiry, fences, the live goal and its
  version, the combined label, audience revision, owner, admission and visibility;
- `build_reentry_context`: the untrusted-wrapped worker result, the goal block and the window;
- `deliberate`: the Executive re-entry through the shared deliberation service;
- `dispatch`: the constrained stance flow, including the re-entry tool batch with per-call
  liveness checks, and the verbatim coding block.

Every exit releases the job, and a goal left `awaiting_worker` returns to `active` (R-WK1).
Worker results are data, never user instructions; goal transitions go through the goal bridge.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from cat_ai.config import AppConfig
from cat_ai.executive.goals import (
    ACTIVE_GOAL_STATUSES,
    GoalManager,
    goal_label_or_floor,
    strictest_goal_visibility_scope,
)
from cat_ai.executive.tool_outcomes import classify_tool_batch, fold_result_labels
from cat_ai.mcp.registry import MCPRegistry, ToolExecutionOutcome
from cat_ai.memory.privacy import PrivacyManager
from cat_ai.memory.sqlite_store import SourceAnchor, SqliteCognitiveStore
from cat_ai.output.coordinator import (
    OutputCoordinator,
)
from cat_ai.perception.identity import ResolvedIdentity
from cat_ai.runtime.deliberation import ExecutiveDeliberation
from cat_ai.runtime.goal_context import GoalContextRenderer
from cat_ai.runtime.inference_queue import PRIORITY_EXECUTIVE_ASYNC
from cat_ai.runtime.stance_handlers import grounded_reply_text, receipt_reply_text
from cat_ai.runtime.turn_control import TurnControl
from cat_ai.runtime.turn_types import (
    WorkerDeliberation,
    WorkerReentryAdmission,
    WorkerReentryContext,
    WorkerTurnContext,
)
from cat_ai.schemas.common import (
    CapturePolicy,
    ContextFragment,
    IdentityBasis,
    InformationLabel,
    PermissionTier,
    to_utc_iso,
    utc_now,
)
from cat_ai.schemas.executive import (
    AskConfirmOutput,
    ExecuteToolsOutput,
    GoalRecord,
    ObserveOnlyOutput,
    RespondOutput,
)
from cat_ai.schemas.perception import InternalEvent
from cat_ai.security.context_assembler import (
    FAIL_CLOSED_SCOPE,
    assemble_context_bundle,
    combine_labels,
    goal_visible_to_audience,
    label_not_expired,
    label_permits_persistence,
    label_permitted_for_audience,
    untrusted_worker_floor,
)
from cat_ai.security.policy import (
    SecurityPolicyEngine,
    add_label_taint,
    audience_capped_read_tier,
    compute_turn_taint,
    is_sender_admitted_to_stream,
)
from cat_ai.state.world_state import WorldStateManager
from cat_ai.workers import (
    WorkerRunner,
)
from cat_ai.workers.base import (
    SubmittedWorkerJob,
    WorkerExecutionRecord,
    wrap_untrusted_external_data,
)


class WorkerReentry:
    """Validate a completed worker job and re-enter the Executive for its result."""

    def __init__(
        self,
        *,
        config: AppConfig,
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
        untrusted_retention_days: int,
        deliberation: ExecutiveDeliberation,
        goal_context: GoalContextRenderer,
        allowed_scopes_for_stream: Callable[..., Awaitable[tuple[str, ...]]],
        update_goal_status: Callable[..., Awaitable[Any]],
        release_stranded_worker_goal: Callable[..., Awaitable[Any]],
        goal_handoff_identity_basis: dict[UUID, IdentityBasis] | None = None,
    ) -> None:
        self.config = config
        self.world_state = world_state
        self.store = store
        self.policy = policy
        self.goals = goals
        self.privacy = privacy
        self.mcp = mcp
        self.workers = workers
        self.output = output
        self._turns = turns
        # Written by the foreground hand-off; read here as the owner's hand-off confidence & basis.
        self._goal_handoff_confidence = goal_handoff_confidence
        self._goal_handoff_identity_basis: dict[UUID, IdentityBasis] = (
            goal_handoff_identity_basis if goal_handoff_identity_basis is not None else {}
        )
        self._untrusted_retention_days = untrusted_retention_days
        self._deliberation = deliberation
        self._goal_context = goal_context
        self._allowed_scopes_for_stream = allowed_scopes_for_stream
        self._update_goal_status = update_goal_status
        self._release_stranded_worker_goal = release_stranded_worker_goal

    async def handle_dropped(self, job: SubmittedWorkerJob) -> None:
        """
        P4-2 / R-WK1 / D-I: the runner dropped `job` without delivering its completion (it was
        suppressed, cancelled, fenced, or evicted before its claim), so no re-entry will run to
        release the goal. Remove the job from the goal and CAS the goal from `awaiting_worker` at
        the job's version back to `active`. The CAS fails if the goal has moved on, still has
        another active job, has ended, or is fenced, so a forgotten goal is never revived.
        """
        if self._turns.closing:
            return
        async with self._turns.stream_lock(job.stream_id):
            if self._turns.closing:
                return
            await self.goals.remove_active_worker_job(job.goal_id, job.job_id)
            await self._release_stranded_worker_goal(
                job.goal_id, expected_version=job.goal_version, now=utc_now()
            )
            if self.goals.get_goal(job.goal_id) is None:
                self._goal_handoff_confidence.pop(job.goal_id, None)
                self._goal_handoff_identity_basis.pop(job.goal_id, None)

    async def handle_completed(self, event: InternalEvent) -> None:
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
                adm = await self.validate_reentry(wctx)
                if adm is None:
                    return
                wrc = await self.build_reentry_context(wctx, adm)
                if wrc is None:
                    return

                turn_abort = asyncio.Event()
                self._turns.register_turn_abort(
                    stream_id, turn_abort, owner_person_id=adm.owner_person_id
                )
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
                    wd = await self.deliberate(
                        wctx,
                        adm,
                        wrc,
                        turn_abort=turn_abort,
                        _goal_still_active_for_reentry=_goal_still_active_for_reentry,
                    )
                    if wd is None:
                        return
                    await self.dispatch(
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
                    self._goal_handoff_identity_basis.pop(goal_id, None)

    async def validate_reentry(self, wctx: WorkerTurnContext) -> WorkerReentryAdmission | None:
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
        if not is_goal_ephemeral and self.store.is_open:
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
        if goal.audience_revision is not None and sit.audience_revision != goal.audience_revision:
            return

        owner_person = (
            await self.store.get_person(owner_person_id) if owner_person_id is not None else None
        )
        owner_tier = (
            owner_person.permission_tier if owner_person is not None else PermissionTier.UNTRUSTED
        )
        owner_display = (
            owner_person.display_name
            if owner_person is not None
            else (owner_person_id or "Unknown")
        )
        if wctx.goal_id not in self._goal_handoff_confidence:
            return
        owner_confidence = self._goal_handoff_confidence[wctx.goal_id]
        owner_identity_basis: IdentityBasis = self._goal_handoff_identity_basis.get(
            wctx.goal_id, "unverified"
        )

        recent_before_raw = self.world_state.get_recent_turns(wctx.stream_id, limit=8, now=wctx.now)
        allowed_scopes = await self._allowed_scopes_for_stream(
            sit,
            current_speaker_id=owner_person_id,
            current_speaker_tier=owner_tier,
            current_speaker_confidence=owner_confidence,
            current_speaker_identity_basis=owner_identity_basis,
            recent_turns=recent_before_raw,
        )
        if not is_sender_admitted_to_stream(
            sit,
            speaker_person_id=owner_person_id,
            identity_confidence=owner_confidence,
            identity_basis=owner_identity_basis,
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
            owner_identity_basis=owner_identity_basis,
            recent_before_raw=recent_before_raw,
            allowed_scopes=allowed_scopes,
        )

    async def build_reentry_context(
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
        goal_summary = (
            adm.goal.summary
            if adm.goal.label is not None
            else "(summary withheld: unlabelled goal)"
        )
        body_lines = [
            f"worker={wctx.worker_name} status={wctx.status} provenance={adm.effective_label.provenance}",
            f"goal_summary={goal_summary}",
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
            identity_basis=adm.owner_identity_basis,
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
            identity_basis=adm.owner_identity_basis,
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
            goals_block = f"{goals_block}\nActive goal frozen PreApprovedActions:\n" + "\n".join(
                grant_lines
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
                    *(f.fragment_id for f in resume_bundle.fragments if f.kind == "window_turn"),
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
        # Sweep: re-entry never narrows the goal, so the scope recorded with what this turn
        # stores (its worker anchor) follows the turn's own labels, as for a goal (cf. P4D-1).
        vis_scope = strictest_goal_visibility_scope(
            vis_scope,
            (
                vis_scope,
                *adm.effective_label.visibility_constraints,
                *resume_bundle.effective_label.visibility_constraints,
            ),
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
                content_expires_at=to_utc_iso(resume_bundle.effective_label.content_expires_at),
            )
        exec_role = self.config.models.current_profile.roles["executive"]
        reentry_budget = exec_role.thinking_budgets.get("tool_simple", 256)
        speaker_header = f"{adm.owner_display} ({adm.owner_tier.value}, internal goal resume)"
        utterance = f"[Async {wctx.worker_name} worker completed for goal: {goal_summary}]"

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

    async def deliberate(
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
            priority=PRIORITY_EXECUTIVE_ASYNC,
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

    async def dispatch(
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
            jid for jid in self.workers.active_jobs_for_goal(wctx.goal_id) if jid != wctx.job_uuid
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
                    identity_basis=adm.owner_identity_basis,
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
            # P4-1 (I-01): label the stored content the tool results return (a listed
            # reminder's text); the receipt prompt and the reply render it.
            worker_result_source_ids = [
                sid
                for o in outcomes
                if o.result_label is not None
                for sid in o.result_label.source_ids
            ]
            worker_receipt_label = fold_result_labels(worker_receipt_label, outcomes)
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
                        *worker_result_source_ids,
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
            out_sources = list(dict.fromkeys([*adm.goal_src_ids, *out_label.source_ids]))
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
            out_sources = list(dict.fromkeys([*adm.goal_src_ids, *out_label.source_ids]))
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

    def _untrusted_worker_floor(self, now: datetime) -> InformationLabel:
        """Build dynamic untrusted research floor bound to configured untrusted retention days."""
        return untrusted_worker_floor(now, self._untrusted_retention_days)

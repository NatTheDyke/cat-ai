"""
The goal-operation bridge (Phase 2 refactor C11; plan §3.2).

`GoalOps` applies what the Executive proposes for goals: the speaker-authorized cancellations
(`apply_cancel_handles`) and the create / continue / complete operations with restricted
commitment lineage, monotonic label narrowing, CAS grant freezing and fence checks
(`apply_goal_ops`). It also holds the two transitions the turn and worker paths share:
`update_goal_status` and the R-WK1 `release_stranded_worker_goal`.

Goal status authority stays with `GoalManager`: every transition here is its CAS. What this
bridge adds is the runtime bookkeeping around it: aborting the goal's turns, cancelling its
worker jobs, and pruning the hand-off confidence the worker re-entry reads.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal
from uuid import UUID

from cat_ai.executive.actions import ActionLedger
from cat_ai.executive.goals import (
    ACTIVE_GOAL_STATUSES,
    GoalManager,
    goal_label_or_floor,
)
from cat_ai.mcp.builtin_servers.personal import PersonalMcpServer
from cat_ai.memory.privacy import PrivacyManager
from cat_ai.perception.identity import ResolvedIdentity
from cat_ai.runtime.turn_control import TurnControl
from cat_ai.schemas.common import (
    IdentityBasis,
    InformationLabel,
    PermissionTier,
)
from cat_ai.schemas.executive import (
    GoalRecord,
)
from cat_ai.schemas.state import SituationalState
from cat_ai.security.context_assembler import (
    label_permits_persistence,
)
from cat_ai.security.policy import (
    SecurityPolicyEngine,
)
from cat_ai.workers import (
    WorkerRunner,
)


class GoalOps:
    """Bridge model-proposed goal operations to `GoalManager`."""

    def __init__(
        self,
        *,
        goals: GoalManager,
        policy: SecurityPolicyEngine,
        privacy: PrivacyManager,
        actions: ActionLedger,
        workers: WorkerRunner,
        personal_mcp: PersonalMcpServer,
        turns: TurnControl,
        goal_handoff_confidence: dict[UUID, float],
        goal_handoff_identity_basis: dict[UUID, IdentityBasis] | None = None,
    ) -> None:
        self.goals = goals
        self.policy = policy
        self.privacy = privacy
        self.actions = actions
        self.workers = workers
        self.personal_mcp = personal_mcp
        self._turns = turns
        # Shared with the engine, the control lane, the stance handlers and worker re-entry.
        self._goal_handoff_confidence = goal_handoff_confidence
        self._goal_handoff_identity_basis: dict[UUID, IdentityBasis] = (
            goal_handoff_identity_basis if goal_handoff_identity_basis is not None else {}
        )

    async def update_goal_status(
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
            self._goal_handoff_identity_basis.pop(goal_id, None)
        return updated

    async def release_stranded_worker_goal(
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
            self._goal_handoff_identity_basis.pop(goal_id, None)

    async def apply_cancel_handles(
        self,
        *,
        out: object,
        handle_map: dict[str, UUID],
        ident: ResolvedIdentity,
    ) -> None:
        """Apply speaker-authorized goal cancellations with ActionLedger cleanup."""
        if ident.identity_basis != "authenticated":
            return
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
                    self._goal_handoff_identity_basis.pop(gid, None)

    async def apply_goal_ops(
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
        await self.apply_cancel_handles(out=out, handle_map=handle_map, ident=ident)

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
                ident.identity_basis == "authenticated"
                and ident.person_id is not None
                and ident.identity_confidence >= 0.80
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
            # H1-P3 remediation 1 / A-C1: ownership needs authenticated verified identity (>= 0.80,
            # ARCHITECTURE.md §6.3/§6.4). An unverified or voice-only attribution claim must not
            # make a goal owned, and so protected from retention, by the person it names.
            verified_owner = (
                ident.person_id
                if (ident.identity_basis == "authenticated" and ident.identity_confidence >= 0.80)
                else None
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
                identity_basis=ident.identity_basis,
                context_tainted=effective_goal_tainted,
                policy=self.policy,
                reminder_owner_lookup=self.personal_mcp.get_reminder_owner,
                now=now,
            )
            if updated is None:
                return None, created_here
            goal = updated
        return goal, created_here

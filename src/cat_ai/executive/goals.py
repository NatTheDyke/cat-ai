"""
Versioned GoalManager & Persisted PendingConfirmation Registry (ARCHITECTURE.md v2.2 §5.3 & §6).

- Survives restarts cleanly via SQLite GOALS & PENDING_CONFIRMATIONS tables
- Maps short LLM handles ('g1', 'g2') <-> real UUIDs so LLMs never emit system IDs
- Freezes PreApprovedActions ONLY from untainted authorized turns
- Enforces goal_version checks on late callbacks & confirmations
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Literal
from uuid import UUID

from cat_ai.memory.sqlite_store import SqliteCognitiveStore
from cat_ai.schemas.common import PermissionTier, utc_now
from cat_ai.schemas.executive import (
    ActionRecord,
    DirectToolCallSpec,
    GoalRecord,
    PendingConfirmation,
    PreApprovedAction,
)
from cat_ai.security.policy import SecurityPolicyEngine, derive_target_resource


class GoalManager:
    """Manages independent concurrent goals and action-bound confirmations."""

    def __init__(self, store: SqliteCognitiveStore) -> None:
        self._store = store
        self._goals: dict[UUID, GoalRecord] = {}
        self._confirmations: dict[UUID, PendingConfirmation] = {}

    async def load_from_store(self) -> None:
        """Restore active goals and pending confirmations after a crash or restart."""
        self._goals.clear()
        self._confirmations.clear()
        for g in await self._store.list_active_goals():
            self._goals[g.goal_id] = g
        for c in await self._store.list_pending_confirmations():
            self._confirmations[c.confirmation_id] = c

    async def create_goal(
        self,
        *,
        stream_id: str,
        owner_person_id: str | None,
        visibility_scope: str,
        summary: str,
        source_event_id: str | None = None,
        preapproved_actions: tuple[PreApprovedAction, ...] = (),
        now: datetime | None = None,
    ) -> GoalRecord:
        ts = now or utc_now()
        goal = GoalRecord(
            stream_id=stream_id,
            owner_person_id=owner_person_id,
            visibility_scope=visibility_scope,
            summary=summary,
            preapproved_actions=preapproved_actions,
            status="active",
            created_at=ts,
            updated_at=ts,
        )
        self._goals[goal.goal_id] = goal
        await self._store.upsert_goal(goal)
        if source_event_id is not None:
            await self._store.add_derivation_edge(
                parent_id=source_event_id,
                parent_kind="short_term_event",
                child_id=str(goal.goal_id),
                child_kind="goal",
                now=ts,
            )
        return goal

    async def freeze_preapproved_actions(
        self,
        goal_id: UUID,
        proposed: tuple[DirectToolCallSpec, ...],
        *,
        speaker_person_id: str | None,
        speaker_permission: PermissionTier,
        identity_confidence: float,
        context_tainted: bool,
        policy: SecurityPolicyEngine,
        now: datetime | None = None,
    ) -> GoalRecord | None:
        """
        Validate and freeze exact PreApprovedActions onto GoalRecord.
        Refuses ALL new grants when context_tainted == True or speaker lacks permission.
        """
        goal = self._goals.get(goal_id)
        if goal is None or not proposed or context_tainted or speaker_person_id is None:
            return goal

        ts = now or utc_now()
        accepted: list[PreApprovedAction] = list(goal.preapproved_actions)
        for spec in proposed:
            derived_res = derive_target_resource(
                spec.tool_name, spec.arguments, caller_person_id=speaker_person_id
            )
            if policy.can_preapprove(
                call=spec,
                speaker_person_id=speaker_person_id,
                speaker_permission=speaker_permission,
                identity_confidence=identity_confidence,
                context_tainted=context_tainted,
            ):
                accepted.append(
                    PreApprovedAction(
                        toolset=spec.toolset,
                        tool_name=spec.tool_name,
                        target_resource=derived_res,
                        arguments=dict(spec.arguments),
                        authorized_by_person_id=speaker_person_id,
                        authorized_at=ts,
                    )
                )
        updated = goal.model_copy(
            update={"preapproved_actions": tuple(accepted), "updated_at": ts}
        )
        self._goals[goal_id] = updated
        await self._store.upsert_goal(updated)
        return updated

    async def update_status(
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
        now: datetime | None = None,
    ) -> GoalRecord | None:
        goal = self._goals.get(goal_id)
        if goal is None:
            return None
        ts = now or utc_now()
        updated = goal.model_copy(
            update={
                "status": status,
                "goal_version": goal.goal_version + (1 if bump_version else 0),
                "updated_at": ts,
            }
        )
        if status in ("completed", "cancelled", "superseded"):
            self._goals.pop(goal_id, None)
        else:
            self._goals[goal_id] = updated
        await self._store.upsert_goal(updated)
        return updated

    async def cancel_goals(
        self, goal_ids: tuple[UUID, ...], *, now: datetime | None = None
    ) -> list[GoalRecord]:
        """Bump goal_version, mark cancelled, and purge open confirmations for these goals."""
        cancelled: list[GoalRecord] = []
        ts = now or utc_now()
        for gid in goal_ids:
            updated = await self.update_status(gid, "cancelled", bump_version=True, now=ts)
            if updated is not None:
                cancelled.append(updated)
            stale_confs = [
                cid for cid, c in self._confirmations.items() if c.goal_id == gid
            ]
            for cid in stale_confs:
                self._confirmations.pop(cid, None)
                await self._store.delete_pending_confirmation(cid)
        return cancelled

    def verify_version(self, goal_id: UUID, expected_version: int) -> bool:
        goal = self._goals.get(goal_id)
        return goal is not None and goal.goal_version == expected_version

    def get_goal(self, goal_id: UUID) -> GoalRecord | None:
        return self._goals.get(goal_id)

    def active_goals_for_stream(self, stream_id: str) -> tuple[GoalRecord, ...]:
        goals = [g for g in self._goals.values() if g.stream_id == stream_id]
        goals.sort(key=lambda g: g.updated_at, reverse=True)
        return tuple(goals)

    def active_goal_ids(self) -> tuple[UUID, ...]:
        return tuple(self._goals.keys())

    def assign_handles(self, stream_id: str) -> tuple[dict[str, UUID], str]:
        """Map active stream goals to short handles ('g1', 'g2', ...) for Executive prompts."""
        goals = self.active_goals_for_stream(stream_id)
        mapping: dict[str, UUID] = {}
        lines: list[str] = []
        for idx, g in enumerate(goals, start=1):
            handle = f"g{idx}"
            mapping[handle] = g.goal_id
            lines.append(
                f"  {handle}: [{g.status}] owner={g.owner_person_id or 'unknown'} "
                f"v{g.goal_version} — {g.summary}"
            )
        block = "\n".join(lines) if lines else "  (none)"
        return mapping, block

    # ------------------------------------------------------------------
    # PendingConfirmations (Action-bound + Version-checked + TTL)
    # ------------------------------------------------------------------

    async def register_confirmation(
        self,
        *,
        action: ActionRecord,
        stream_id: str,
        action_summary: str,
        required_approver_ids: tuple[str, ...],
        reason: str,
        ttl_sec: int,
        source_event_id: str | None = None,
        now: datetime | None = None,
    ) -> PendingConfirmation:
        ts = now or utc_now()
        conf = PendingConfirmation(
            action_id=action.action_id,
            goal_id=action.goal_id,
            goal_version=action.goal_version,
            stream_id=stream_id,
            toolset=action.toolset,
            tool_name=action.tool_name,
            target_resource=action.target_resource,
            arguments=dict(action.arguments),
            action_summary=action_summary,
            required_approver_ids=required_approver_ids,
            reason=reason,
            created_at=ts,
            expires_at=ts + timedelta(seconds=ttl_sec),
        )
        self._confirmations[conf.confirmation_id] = conf
        await self._store.upsert_pending_confirmation(conf)
        await self.update_status(action.goal_id, "awaiting_confirmation", now=ts)
        if source_event_id is not None:
            await self._store.add_derivation_edge(
                parent_id=source_event_id,
                parent_kind="short_term_event",
                child_id=str(conf.confirmation_id),
                child_kind="pending_confirmation",
                now=ts,
            )
        return conf

    def pending_confirmations_for_stream(
        self, stream_id: str, *, now: datetime | None = None
    ) -> tuple[PendingConfirmation, ...]:
        ts = now or utc_now()
        return tuple(
            c
            for c in self._confirmations.values()
            if c.stream_id == stream_id and c.expires_at >= ts
        )

    def pending_confirmation_ids(self) -> tuple[UUID, ...]:
        return tuple(self._confirmations.keys())

    async def approve_confirmation(
        self,
        confirmation_id: UUID,
        *,
        approver_person_id: str | None,
        now: datetime | None = None,
    ) -> tuple[PendingConfirmation | None, str]:
        """Validate approver, TTL, and goal_version before consuming a PendingConfirmation."""
        ts = now or utc_now()
        conf = self._confirmations.get(confirmation_id)
        if conf is None:
            return None, "confirmation_not_found"
        if conf.expires_at < ts:
            self._confirmations.pop(confirmation_id, None)
            await self._store.delete_pending_confirmation(confirmation_id)
            return None, "confirmation_expired"
        if approver_person_id is None or approver_person_id not in conf.required_approver_ids:
            return None, "unauthorized_approver"
        if not self.verify_version(conf.goal_id, conf.goal_version):
            self._confirmations.pop(confirmation_id, None)
            await self._store.delete_pending_confirmation(confirmation_id)
            return None, "stale_goal_version"

        self._confirmations.pop(confirmation_id, None)
        await self._store.delete_pending_confirmation(confirmation_id)
        await self.update_status(conf.goal_id, "active", now=ts)
        return conf, "approved"

    def evict_ids(self, purged_ids: set[str]) -> None:
        for gid in [g for g in self._goals if str(g) in purged_ids]:
            self._goals.pop(gid, None)
        for cid in [
            c_id
            for c_id, c in self._confirmations.items()
            if str(c_id) in purged_ids or str(c.goal_id) in purged_ids
        ]:
            self._confirmations.pop(cid, None)

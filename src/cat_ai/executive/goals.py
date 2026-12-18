"""
Versioned GoalManager & Persisted PendingConfirmation Registry (ARCHITECTURE.md v2.2 §5.3 & §6).

- Survives restarts cleanly via SQLite GOALS & PENDING_CONFIRMATIONS tables
- Respects CapturePolicy.NO_STORE via RAM-only ephemeral goals & confirmations (CRITICAL-3)
- Enforces identity_confidence floors on confirmation approvals (CRITICAL-1)
- Sweeps expired confirmations cleanly, cancelling stranded actions & emitting InternalEvents (M5)
- Freezes PreApprovedActions with code-derived target_resource & canonicalized args (HIGH-2, M6)
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Literal
from uuid import UUID

from cat_ai.bus.event_bus import EventBus
from cat_ai.executive.actions import ActionLedger
from cat_ai.memory.sqlite_store import SqliteCognitiveStore
from cat_ai.schemas.common import ActionState, PermissionTier, utc_now
from cat_ai.schemas.executive import (
    ActionRecord,
    DirectToolCallSpec,
    GoalRecord,
    PendingConfirmation,
    PreApprovedAction,
)
from cat_ai.schemas.perception import InternalEvent
from cat_ai.security.policy import (
    SecurityPolicyEngine,
    canonicalize_tool_arguments,
    derive_target_resource,
)


class GoalManager:
    """Manages independent concurrent goals and action-bound confirmations."""

    def __init__(self, store: SqliteCognitiveStore) -> None:
        self._store = store
        self._goals: dict[UUID, GoalRecord] = {}
        self._confirmations: dict[UUID, PendingConfirmation] = {}
        self._ephemeral_goal_ids: set[UUID] = set()
        self._ephemeral_conf_ids: set[UUID] = set()
        self._goal_source_events: dict[UUID, list[str]] = {}
        self._conf_source_events: dict[UUID, str] = {}

    def is_ephemeral(self, goal_id: UUID) -> bool:
        return goal_id in self._ephemeral_goal_ids

    def is_confirmation_ephemeral(self, confirmation_id: UUID) -> bool:
        if confirmation_id in self._ephemeral_conf_ids:
            return True
        conf = self._confirmations.get(confirmation_id)
        return conf is not None and conf.goal_id in self._ephemeral_goal_ids

    def source_event_for_confirmation(self, confirmation_id: UUID) -> str | None:
        """Return original source_event_id for a PendingConfirmation (falling back to its goal)."""
        src = self._conf_source_events.get(confirmation_id)
        if src is not None:
            return src
        conf = self._confirmations.get(confirmation_id)
        if conf is not None:
            goal_srcs = self._goal_source_events.get(conf.goal_id)
            if goal_srcs:
                return goal_srcs[0]
        return None

    def source_events_for_goal(self, goal_id: UUID) -> tuple[str, ...]:
        """Return all tracked source_event_ids linked to `goal_id`."""
        goal_srcs = self._goal_source_events.get(goal_id)
        return tuple(goal_srcs) if goal_srcs else ()

    async def link_goal_source_event(
        self,
        goal_id: UUID,
        source_event_id: str,
        *,
        ephemeral: bool = False,
        now: datetime | None = None,
    ) -> None:
        """Record an additional source_event_id for an existing goal (e.g., on goal_op='continue')."""
        if not source_event_id:
            return
        tracked = self._goal_source_events.setdefault(goal_id, [])
        if source_event_id not in tracked:
            tracked.append(source_event_id)
        if ephemeral or goal_id in self._ephemeral_goal_ids:
            return
        await self._store.add_derivation_edge(
            parent_id=source_event_id,
            parent_kind="short_term_event",
            child_id=str(goal_id),
            child_kind="goal",
            now=now or utc_now(),
        )

    async def load_from_store(self) -> None:
        """Restore active goals and pending confirmations after a crash or restart."""
        self._goals.clear()
        self._confirmations.clear()
        self._ephemeral_goal_ids.clear()
        self._ephemeral_conf_ids.clear()
        self._goal_source_events.clear()
        self._conf_source_events.clear()
        for g in await self._store.list_active_goals():
            self._goals[g.goal_id] = g
            async with self._store.read_conn.execute(
                """
                SELECT parent_id FROM derivation_edges
                WHERE child_id = ? AND child_kind = 'goal' AND parent_kind = 'short_term_event'
                ORDER BY created_at ASC
                """,
                (str(g.goal_id),),
            ) as cur:
                pids = list(dict.fromkeys(str(r[0]) for r in await cur.fetchall()))
            if pids:
                self._goal_source_events[g.goal_id] = pids
        for c in await self._store.list_pending_confirmations():
            self._confirmations[c.confirmation_id] = c
            async with self._store.read_conn.execute(
                """
                SELECT parent_id FROM derivation_edges
                WHERE child_id = ?
                  AND child_kind = 'pending_confirmation'
                  AND parent_kind = 'short_term_event'
                ORDER BY created_at ASC
                LIMIT 1
                """,
                (str(c.confirmation_id),),
            ) as cur:
                row = await cur.fetchone()
            if row is not None:
                self._conf_source_events[c.confirmation_id] = str(row[0])

    async def create_goal(
        self,
        *,
        stream_id: str,
        owner_person_id: str | None,
        visibility_scope: str,
        summary: str,
        source_event_id: str | None = None,
        extra_parent_event_ids: tuple[str, ...] = (),
        preapproved_actions: tuple[PreApprovedAction, ...] = (),
        ephemeral: bool = False,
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
        parent_ids = list(
            dict.fromkeys(
                [*([] if source_event_id is None else [source_event_id]), *extra_parent_event_ids]
            )
        )
        if self._store.is_fenced([str(goal.goal_id), *parent_ids]):
            return goal
        self._goals[goal.goal_id] = goal
        if parent_ids:
            self._goal_source_events[goal.goal_id] = parent_ids
        if ephemeral:
            self._ephemeral_goal_ids.add(goal.goal_id)
            return goal

        persisted = await self._store.upsert_goal(goal, source_event_ids=parent_ids)
        if not persisted:
            self._goals.pop(goal.goal_id, None)
            self._goal_source_events.pop(goal.goal_id, None)
            return goal
        for pid in parent_ids:
            await self._store.add_derivation_edge(
                parent_id=pid,
                parent_kind="short_term_event",
                child_id=str(goal.goal_id),
                child_kind="goal",
                now=ts,
            )
        if self._store.is_fenced([str(goal.goal_id), *parent_ids]):
            self._goals.pop(goal.goal_id, None)
            self._goal_source_events.pop(goal.goal_id, None)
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
        reminder_owner_lookup: Callable[[str], str | None] | None = None,
        now: datetime | None = None,
    ) -> GoalRecord | None:
        """
        Validate and freeze exact PreApprovedActions onto GoalRecord.
        Refuses ALL new grants when context_tainted == True or speaker lacks permission/ACL.
        """
        goal = self._goals.get(goal_id)
        if goal is None or not proposed or context_tainted or speaker_person_id is None:
            return goal

        ts = now or utc_now()
        accepted: list[PreApprovedAction] = list(goal.preapproved_actions)
        for spec in proposed:
            derived_res = derive_target_resource(
                spec.tool_name,
                spec.arguments,
                caller_person_id=speaker_person_id,
                reminder_owner_lookup=reminder_owner_lookup,
            )
            if policy.can_preapprove(
                call=spec,
                speaker_person_id=speaker_person_id,
                speaker_permission=speaker_permission,
                identity_confidence=identity_confidence,
                context_tainted=context_tainted,
                reminder_owner_lookup=reminder_owner_lookup,
            ):
                accepted.append(
                    PreApprovedAction(
                        toolset=spec.toolset,
                        tool_name=spec.tool_name,
                        target_resource=derived_res,
                        arguments=canonicalize_tool_arguments(spec.tool_name, spec.arguments),
                        authorized_by_person_id=speaker_person_id,
                        authorized_at=ts,
                    )
                )
        updated = goal.model_copy(
            update={"preapproved_actions": tuple(accepted), "updated_at": ts}
        )
        if goal_id not in self._ephemeral_goal_ids:
            src_ids = self._goal_source_events.get(goal_id, ())
            persisted = await self._store.upsert_goal(updated, source_event_ids=src_ids)
            if not persisted:
                self._goals.pop(goal_id, None)
                self._goal_source_events.pop(goal_id, None)
                return None
        self._goals[goal_id] = updated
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
        ephemeral = goal_id in self._ephemeral_goal_ids
        src_ids = tuple(self._goal_source_events.get(goal_id, ()))
        if status in ("completed", "cancelled", "superseded"):
            self._goals.pop(goal_id, None)
            self._ephemeral_goal_ids.discard(goal_id)
        else:
            self._goals[goal_id] = updated
        if not ephemeral:
            await self._store.upsert_goal(updated, source_event_ids=src_ids)
        return updated

    async def _delete_confirmation_record(self, confirmation_id: UUID) -> None:
        self._confirmations.pop(confirmation_id, None)
        self._conf_source_events.pop(confirmation_id, None)
        if confirmation_id in self._ephemeral_conf_ids:
            self._ephemeral_conf_ids.discard(confirmation_id)
        else:
            await self._store.delete_pending_confirmation(confirmation_id)

    async def cancel_goals(
        self,
        goal_ids: tuple[UUID, ...],
        *,
        actions: ActionLedger | None = None,
        now: datetime | None = None,
    ) -> list[GoalRecord]:
        """Bump goal_version, mark cancelled, purge open confirmations, and cancel PROPOSED actions."""
        cancelled: list[GoalRecord] = []
        ts = now or utc_now()
        for gid in goal_ids:
            updated = await self.update_status(gid, "cancelled", bump_version=True, now=ts)
            if updated is not None:
                cancelled.append(updated)
            stale_confs = [c for c in self._confirmations.values() if c.goal_id == gid]
            cancelled_action_ids: set[UUID] = set()
            for conf in stale_confs:
                await self._delete_confirmation_record(conf.confirmation_id)
                if actions is not None:
                    act = await actions.get(conf.action_id)
                    if act is not None and act.state == ActionState.PROPOSED:
                        await actions.transition(
                            act,
                            ActionState.CANCELLED,
                            receipt_summary="goal_cancelled",
                            now=ts,
                        )
                        cancelled_action_ids.add(act.action_id)
            if actions is not None:
                for act in await actions.list_for_goal(gid):
                    if (
                        act.state == ActionState.PROPOSED
                        and act.action_id not in cancelled_action_ids
                    ):
                        await actions.transition(
                            act,
                            ActionState.CANCELLED,
                            receipt_summary="goal_cancelled",
                            now=ts,
                        )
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

    def assign_handles(
        self,
        stream_id: str,
        *,
        allowed_scopes: tuple[str, ...] | None = None,
    ) -> tuple[dict[str, UUID], str]:
        """Map active stream goals to short handles ('g1', 'g2', ...) for Executive prompts (H2)."""
        goals = self.active_goals_for_stream(stream_id)
        if allowed_scopes is not None:
            allowed_set = set(allowed_scopes)
            goals = tuple(g for g in goals if g.visibility_scope in allowed_set)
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

    def format_pending_confirmations(
        self,
        stream_id: str,
        *,
        now: datetime | None = None,
        allowed_scopes: tuple[str, ...] | None = None,
    ) -> str:
        """Render unexpired PendingConfirmations for Executive visibility (Review M5, Pass 3 H2)."""
        confs = self.pending_confirmations_for_stream(stream_id, now=now)
        if allowed_scopes is not None:
            allowed_set = set(allowed_scopes)
            filtered: list[PendingConfirmation] = []
            for c in confs:
                parent_goal = self._goals.get(c.goal_id)
                if parent_goal is not None:
                    if parent_goal.visibility_scope in allowed_set:
                        filtered.append(c)
                elif "household" in allowed_set:
                    filtered.append(c)
            confs = tuple(filtered)
        if not confs:
            return ""
        lines = ["Open PendingConfirmations (require exact allowlist approval by listed approver):"]
        for idx, c in enumerate(confs, start=1):
            approvers = ", ".join(c.required_approver_ids)
            lines.append(
                f"  c{idx}: {c.action_summary} | approvers=[{approvers}] | reason={c.reason}"
            )
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # PendingConfirmations (Action-bound + Version-checked + TTL + Confidence)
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
        ephemeral: bool = False,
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
        is_eph = ephemeral or (action.goal_id in self._ephemeral_goal_ids)
        src_ids = (source_event_id,) if source_event_id is not None else ()
        if self._store.is_fenced(
            [str(conf.confirmation_id), str(action.action_id), str(action.goal_id), *src_ids]
        ):
            return conf
        if is_eph:
            self._confirmations[conf.confirmation_id] = conf
            if source_event_id is not None:
                self._conf_source_events[conf.confirmation_id] = source_event_id
            self._ephemeral_conf_ids.add(conf.confirmation_id)
        else:
            persisted = await self._store.upsert_pending_confirmation(
                conf, source_event_ids=src_ids
            )
            if not persisted:
                return conf
            self._confirmations[conf.confirmation_id] = conf
            if source_event_id is not None:
                self._conf_source_events[conf.confirmation_id] = source_event_id
        await self.update_status(action.goal_id, "awaiting_confirmation", now=ts)
        if source_event_id is not None and not is_eph:
            await self._store.add_derivation_edge(
                parent_id=source_event_id,
                parent_kind="short_term_event",
                child_id=str(conf.confirmation_id),
                child_kind="pending_confirmation",
                now=ts,
            )
        if self._store.is_fenced(
            [str(conf.confirmation_id), str(action.action_id), str(action.goal_id), *src_ids]
        ):
            self._confirmations.pop(conf.confirmation_id, None)
            self._conf_source_events.pop(conf.confirmation_id, None)
            self._ephemeral_conf_ids.discard(conf.confirmation_id)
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

    def has_open_confirmations(self, goal_id: UUID, *, now: datetime | None = None) -> bool:
        """Return whether any unexpired PendingConfirmation still exists for `goal_id`."""
        ts = now or utc_now()
        return any(
            c.goal_id == goal_id and c.expires_at >= ts for c in self._confirmations.values()
        )

    def get_confirmation(self, confirmation_id: UUID) -> PendingConfirmation | None:
        return self._confirmations.get(confirmation_id)

    async def sweep_expired_confirmations(
        self,
        *,
        now: datetime | None = None,
        actions: ActionLedger | None = None,
        bus: EventBus | None = None,
    ) -> list[PendingConfirmation]:
        """
        Cleanly expire past-TTL PendingConfirmations (Review M5): deletes them from RAM & SQLite,
        cancels stranded PROPOSED actions, unsticks `awaiting_confirmation` goals, and emits
        InternalEvent(confirmation_expired).
        """
        ts = now or utc_now()
        expired = [c for c in self._confirmations.values() if c.expires_at < ts]
        for conf in expired:
            await self._delete_confirmation_record(conf.confirmation_id)
            if actions is not None:
                act = await actions.get(conf.action_id)
                if act is not None and act.state == ActionState.PROPOSED:
                    await actions.transition(
                        act, ActionState.CANCELLED, receipt_summary="confirmation_expired", now=ts
                    )
            goal = self._goals.get(conf.goal_id)
            if (
                goal is not None
                and goal.status == "awaiting_confirmation"
                and not self.has_open_confirmations(conf.goal_id, now=ts)
            ):
                await self.update_status(conf.goal_id, "cancelled", bump_version=True, now=ts)
            if bus is not None:
                await bus.publish_internal(
                    InternalEvent(
                        cause="confirmation_expired",
                        goal_id=conf.goal_id,
                        goal_version=conf.goal_version,
                        stream_id=conf.stream_id,
                        priority="normal",
                        rate_limit_key=f"conf_exp:{conf.confirmation_id}",
                        payload={"action_summary": conf.action_summary},
                        created_at=ts,
                    )
                )
        return expired

    async def approve_confirmation(
        self,
        confirmation_id: UUID,
        *,
        approver_person_id: str | None,
        approver_confidence: float = 1.0,
        required_confidence: float = 0.75,
        actions: ActionLedger | None = None,
        bus: EventBus | None = None,
        now: datetime | None = None,
    ) -> tuple[PendingConfirmation | None, str]:
        """Validate approver, identity_confidence (CRITICAL-1), TTL, and goal_version."""
        ts = now or utc_now()
        conf = self._confirmations.get(confirmation_id)
        if conf is None:
            return None, "confirmation_not_found"
        if conf.expires_at < ts:
            await self._delete_confirmation_record(confirmation_id)
            if actions is not None:
                act = await actions.get(conf.action_id)
                if act is not None and act.state == ActionState.PROPOSED:
                    await actions.transition(
                        act,
                        ActionState.CANCELLED,
                        receipt_summary="confirmation_expired",
                        now=ts,
                    )
            goal = self._goals.get(conf.goal_id)
            if (
                goal is not None
                and goal.status == "awaiting_confirmation"
                and not self.has_open_confirmations(conf.goal_id, now=ts)
            ):
                await self.update_status(conf.goal_id, "cancelled", bump_version=True, now=ts)
            if bus is not None:
                await bus.publish_internal(
                    InternalEvent(
                        cause="confirmation_expired",
                        goal_id=conf.goal_id,
                        goal_version=conf.goal_version,
                        stream_id=conf.stream_id,
                        priority="normal",
                        rate_limit_key=f"conf_exp:{conf.confirmation_id}",
                        payload={"action_summary": conf.action_summary},
                        created_at=ts,
                    )
                )
            return None, "confirmation_expired"
        if approver_person_id is None or approver_person_id not in conf.required_approver_ids:
            return None, "unauthorized_approver"
        if approver_confidence < required_confidence:
            return None, "insufficient_identity_confidence"
        if not self.verify_version(conf.goal_id, conf.goal_version):
            await self._delete_confirmation_record(confirmation_id)
            if actions is not None:
                act = await actions.get(conf.action_id)
                if act is not None and act.state == ActionState.PROPOSED:
                    await actions.transition(
                        act,
                        ActionState.CANCELLED,
                        receipt_summary="stale_goal_version",
                        now=ts,
                    )
            goal = self._goals.get(conf.goal_id)
            if (
                goal is not None
                and goal.status == "awaiting_confirmation"
                and not self.has_open_confirmations(conf.goal_id, now=ts)
            ):
                await self.update_status(conf.goal_id, "cancelled", bump_version=True, now=ts)
            return None, "stale_goal_version"

        await self._delete_confirmation_record(confirmation_id)
        next_status: Literal["active", "awaiting_confirmation"] = (
            "awaiting_confirmation"
            if self.has_open_confirmations(conf.goal_id, now=ts)
            else "active"
        )
        await self.update_status(conf.goal_id, next_status, now=ts)
        return conf, "approved"

    def evict_ids(self, purged_ids: set[str], *, cascade: bool = True) -> set[str]:
        evicted_goals: set[str] = set()
        for gid in [
            g
            for g in self._goals
            if str(g) in purged_ids
            or (
                cascade
                and any(ev in purged_ids for ev in self._goal_source_events.get(g, ()))
            )
        ]:
            self._goals.pop(gid, None)
            self._ephemeral_goal_ids.discard(gid)
            self._goal_source_events.pop(gid, None)
            evicted_goals.add(str(gid))
        expanded = purged_ids | evicted_goals
        for gid in list(self._goal_source_events):
            if str(gid) in expanded:
                self._goal_source_events.pop(gid, None)
            else:
                remaining = [ev for ev in self._goal_source_events[gid] if ev not in expanded]
                if remaining:
                    self._goal_source_events[gid] = remaining
                else:
                    self._goal_source_events.pop(gid, None)
        for cid in [
            c_id
            for c_id, c in self._confirmations.items()
            if str(c_id) in expanded
            or str(c.goal_id) in expanded
            or (cascade and self._conf_source_events.get(c_id) in expanded)
        ]:
            self._confirmations.pop(cid, None)
            self._ephemeral_conf_ids.discard(cid)
            self._conf_source_events.pop(cid, None)
        for cid in [
            c_id
            for c_id, src_ev in self._conf_source_events.items()
            if str(c_id) in expanded or src_ev in expanded
        ]:
            self._conf_source_events.pop(cid, None)
        return evicted_goals

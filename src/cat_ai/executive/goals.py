"""
Versioned CAS GoalManager & Persisted PendingConfirmation Registry
(ARCHITECTURE.md v2.3 §5.3, §6.2, §6.3, §8.1).

- Serializes state mutations with SQLite CAS (`upsert_goal_cas`) + `asyncio.Lock` RAM sync so
  stale equal-version writes NEVER resurrect `cancelled`, `superseded`, or `completed` goals (M5, ADD-1).
- Freezes bounded `PreApprovedAction` grants (`remaining_uses=1`, bound to exact `goal_version`,
  code-derived `target_resource`, canonicalized args) with TOCTOU protection (M5, HIGH-4).
- Refuses ambiguous simultaneous `PendingConfirmation` approvals (`find_unique_pending_confirmation`, P7).
- Supports atomic confirmation consumption via `claim_action_for_execution(..., consume_confirmation_id=...)`.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Literal
from uuid import UUID

from cat_ai.bus.event_bus import EventBus
from cat_ai.executive.actions import ActionLedger
from cat_ai.memory.sqlite_store import SqliteCognitiveStore
from cat_ai.schemas.common import ActionState, InformationLabel, PermissionTier, utc_now
from cat_ai.schemas.executive import (
    ActionRecord,
    DirectToolCallSpec,
    GoalRecord,
    PendingConfirmation,
    PreApprovedAction,
)
from cat_ai.schemas.perception import InternalEvent
from cat_ai.security.context_assembler import FAIL_CLOSED_SCOPE
from cat_ai.security.policy import (
    SecurityPolicyEngine,
    canonicalize_tool_arguments,
    derive_target_resource,
)

ACTIVE_GOAL_STATUSES: tuple[str, ...] = ("active", "awaiting_worker", "awaiting_confirmation")
ACTIVE_STATUSES: tuple[str, ...] = ACTIVE_GOAL_STATUSES
TERMINAL_GOAL_STATUSES: frozenset[str] = frozenset({"completed", "cancelled", "superseded"})


def _goal_permitted_for_scopes(goal: GoalRecord, allowed_set: set[str]) -> bool:
    """
    Fail-closed conjunction check over `goal.visibility_constraints` (and `goal.label`).
    Every constraint on the goal must be non-empty, non-fail-closed, and in `allowed_set`.
    """
    if not allowed_set:
        return False
    constraints = (
        goal.visibility_constraints
        if goal.visibility_constraints
        else ((goal.visibility_scope,) if goal.visibility_scope else ())
    )
    if not constraints:
        return False
    if not all(bool(c) and c != FAIL_CLOSED_SCOPE and c in allowed_set for c in constraints):
        return False
    if goal.label is not None:
        if not goal.label.visibility_constraints:
            return False
        if not all(
            bool(c) and c != FAIL_CLOSED_SCOPE and c in allowed_set
            for c in goal.label.visibility_constraints
        ):
            return False
    return True


class GoalManager:
    """Manages independent concurrent versioned goals and action-bound confirmations."""

    def __init__(self, store: SqliteCognitiveStore) -> None:
        self._store = store
        self._state_lock = asyncio.Lock()
        self._goals: dict[UUID, GoalRecord] = {}
        self._confirmations: dict[UUID, PendingConfirmation] = {}
        self._ephemeral_goal_ids: set[UUID] = set()
        self._ephemeral_conf_ids: set[UUID] = set()
        self._goal_source_events: dict[UUID, list[str]] = {}
        self._conf_source_events: dict[UUID, str] = {}
        self._goal_audience_revisions: dict[UUID, int] = {}
        self._goal_labels: dict[UUID, InformationLabel] = {}

    def _restore_ram_goal_metadata(self, db_goal: GoalRecord) -> GoalRecord:
        """Preserve RAM-bound `audience_revision` and `label` across SQLite reloads."""
        updates: dict[str, object] = {}
        if db_goal.audience_revision is None:
            rev = self._goal_audience_revisions.get(db_goal.goal_id)
            if rev is not None:
                updates["audience_revision"] = rev
        if db_goal.label is None:
            lbl = self._goal_labels.get(db_goal.goal_id)
            if lbl is not None:
                updates["label"] = lbl
        return db_goal.model_copy(update=updates) if updates else db_goal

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
        async with self._state_lock:
            tracked = self._goal_source_events.setdefault(goal_id, [])
            if source_event_id not in tracked:
                tracked.append(source_event_id)
            is_eph = ephemeral or goal_id in self._ephemeral_goal_ids
        if is_eph:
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
        active_goals = await self._store.list_active_goals()
        goal_sources: dict[UUID, list[str]] = {}
        for g in active_goals:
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
                goal_sources[g.goal_id] = pids

        confs = await self._store.list_pending_confirmations()
        conf_sources: dict[UUID, str] = {}
        for c in confs:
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
                conf_sources[c.confirmation_id] = str(row[0])

        async with self._state_lock:
            self._goals.clear()
            self._confirmations.clear()
            self._ephemeral_goal_ids.clear()
            self._ephemeral_conf_ids.clear()
            self._goal_source_events.clear()
            self._conf_source_events.clear()
            self._goal_audience_revisions.clear()
            self._goal_labels.clear()
            for g in active_goals:
                self._goals[g.goal_id] = g
                if g.goal_id in goal_sources:
                    self._goal_source_events[g.goal_id] = goal_sources[g.goal_id]
            for c in confs:
                self._confirmations[c.confirmation_id] = c
                if c.confirmation_id in conf_sources:
                    self._conf_source_events[c.confirmation_id] = conf_sources[c.confirmation_id]

    async def refresh_goal_from_store(self, goal_id: UUID) -> GoalRecord | None:
        """
        Reload `goal_id` from SQLite and synchronize RAM cache so callers always observe
        post-claim `remaining_uses` decrements, version bumps, or terminal status transitions.
        Returns the refreshed `GoalRecord` (including terminal status if still in SQLite) or
        `None` if missing, tombstoned, or fenced.
        """
        async with self._state_lock:
            if goal_id in self._ephemeral_goal_ids:
                return self._goals.get(goal_id)
            src_ids = tuple(self._goal_source_events.get(goal_id, ()))

        if self._store.is_fenced([str(goal_id), *src_ids]):
            async with self._state_lock:
                self._goals.pop(goal_id, None)
                self._ephemeral_goal_ids.discard(goal_id)
                self._goal_source_events.pop(goal_id, None)
                self._goal_audience_revisions.pop(goal_id, None)
                self._goal_labels.pop(goal_id, None)
            return None

        db_goal = await self._store.get_goal(goal_id)
        async with self._state_lock:
            src_ids_now = tuple(self._goal_source_events.get(goal_id, ()))
            if db_goal is None or self._store.is_fenced([str(goal_id), *src_ids_now]):
                self._goals.pop(goal_id, None)
                self._ephemeral_goal_ids.discard(goal_id)
                self._goal_source_events.pop(goal_id, None)
                self._goal_audience_revisions.pop(goal_id, None)
                self._goal_labels.pop(goal_id, None)
                return None
            db_goal = self._restore_ram_goal_metadata(db_goal)
            if db_goal.status in TERMINAL_GOAL_STATUSES:
                self._goals.pop(goal_id, None)
                self._ephemeral_goal_ids.discard(goal_id)
                self._goal_audience_revisions.pop(goal_id, None)
                self._goal_labels.pop(goal_id, None)
                return db_goal
            self._goals[goal_id] = db_goal
            return db_goal

    async def create_goal(
        self,
        *,
        stream_id: str,
        owner_person_id: str | None,
        visibility_scope: str,
        summary: str,
        visibility_constraints: tuple[str, ...] = (),
        audience_revision: int | None = None,
        label: InformationLabel | None = None,
        source_event_id: str | None = None,
        extra_parent_event_ids: tuple[str, ...] = (),
        preapproved_actions: tuple[PreApprovedAction, ...] = (),
        ephemeral: bool = False,
        now: datetime | None = None,
    ) -> GoalRecord:
        ts = now or utc_now()
        normalized_grants = tuple(
            g.model_copy(
                update={
                    "goal_version": g.goal_version or 1,
                    "arguments": canonicalize_tool_arguments(g.tool_name, g.arguments),
                }
            )
            for g in preapproved_actions
        )
        goal = GoalRecord(
            stream_id=stream_id,
            owner_person_id=owner_person_id,
            visibility_scope=visibility_scope,
            visibility_constraints=visibility_constraints,
            summary=summary,
            preapproved_actions=normalized_grants,
            status="active",
            audience_revision=audience_revision,
            label=label,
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

        if ephemeral:
            async with self._state_lock:
                if self._store.is_fenced([str(goal.goal_id), *parent_ids]):
                    return goal
                self._goals[goal.goal_id] = goal
                if audience_revision is not None:
                    self._goal_audience_revisions[goal.goal_id] = audience_revision
                if label is not None:
                    self._goal_labels[goal.goal_id] = label
                if parent_ids:
                    self._goal_source_events[goal.goal_id] = parent_ids
                self._ephemeral_goal_ids.add(goal.goal_id)
            return goal

        persisted = await self._store.upsert_goal_cas(
            goal, expected_version=None, source_event_ids=parent_ids
        )
        if not persisted:
            return goal

        for pid in parent_ids:
            await self._store.add_derivation_edge(
                parent_id=pid,
                parent_kind="short_term_event",
                child_id=str(goal.goal_id),
                child_kind="goal",
                now=ts,
            )

        async with self._state_lock:
            if self._store.is_fenced([str(goal.goal_id), *parent_ids]):
                self._goals.pop(goal.goal_id, None)
                self._goal_source_events.pop(goal.goal_id, None)
                self._goal_audience_revisions.pop(goal.goal_id, None)
                self._goal_labels.pop(goal.goal_id, None)
                return goal
            self._goals[goal.goal_id] = goal
            if audience_revision is not None:
                self._goal_audience_revisions[goal.goal_id] = audience_revision
            if label is not None:
                self._goal_labels[goal.goal_id] = label
            if parent_ids:
                self._goal_source_events[goal.goal_id] = parent_ids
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
        Validate and freeze exact bounded PreApprovedActions (`remaining_uses=1`, exact
        `goal_version`, canonicalized args, code-derived `target_resource`) onto GoalRecord.

        Uses CAS (`upsert_goal_cas` with `expected_version` and `ACTIVE_GOAL_STATUSES`) plus
        post-await RAM re-checking so a concurrent cancellation/completion can NEVER be
        resurrected by a stale freeze (M5, ADD-1).
        """
        async with self._state_lock:
            goal = self._goals.get(goal_id)
            if goal is None or goal.status not in ACTIVE_GOAL_STATUSES:
                return None
            if not proposed or context_tainted or speaker_person_id is None:
                return goal
            snap_version = goal.goal_version
            is_eph = goal_id in self._ephemeral_goal_ids
            src_ids = tuple(self._goal_source_events.get(goal_id, ()))

        if self._store.is_fenced([str(goal_id), *src_ids]):
            async with self._state_lock:
                self._goals.pop(goal_id, None)
                self._ephemeral_goal_ids.discard(goal_id)
                self._goal_source_events.pop(goal_id, None)
                self._goal_audience_revisions.pop(goal_id, None)
                self._goal_labels.pop(goal_id, None)
            return None

        ts = now or utc_now()
        accepted: list[PreApprovedAction] = list(goal.preapproved_actions)
        for spec in proposed:
            canon_args = canonicalize_tool_arguments(spec.tool_name, spec.arguments)
            derived_res = derive_target_resource(
                spec.tool_name,
                canon_args,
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
                        arguments=canon_args,
                        authorized_by_person_id=speaker_person_id,
                        authorized_at=ts,
                        goal_version=snap_version,
                        remaining_uses=1,
                    )
                )

        updated = goal.model_copy(
            update={"preapproved_actions": tuple(accepted), "updated_at": ts}
        )

        if is_eph:
            async with self._state_lock:
                cur = self._goals.get(goal_id)
                if (
                    cur is None
                    or cur.status not in ACTIVE_GOAL_STATUSES
                    or cur.goal_version != snap_version
                    or self._store.is_fenced([str(goal_id), *src_ids])
                ):
                    return None
                self._goals[goal_id] = updated
                return updated

        persisted = await self._store.upsert_goal_cas(
            updated,
            expected_version=snap_version,
            allowed_statuses=ACTIVE_GOAL_STATUSES,
            source_event_ids=src_ids,
        )
        if not persisted:
            # CAS failed (goal cancelled/superseded/completed/bumped/fenced): never resurrect RAM!
            await self.refresh_goal_from_store(goal_id)
            return None

        db_goal = await self._store.get_goal(goal_id)
        async with self._state_lock:
            if db_goal is not None:
                db_goal = self._restore_ram_goal_metadata(db_goal)
            cur_ram = self._goals.get(goal_id)
            if (
                db_goal is None
                or db_goal.status not in ACTIVE_GOAL_STATUSES
                or db_goal.goal_version != snap_version
                or cur_ram is None
                or cur_ram.status not in ACTIVE_GOAL_STATUSES
                or cur_ram.goal_version != snap_version
                or self._store.is_fenced([str(goal_id), *src_ids])
            ):
                if db_goal is None or db_goal.status in TERMINAL_GOAL_STATUSES:
                    self._goals.pop(goal_id, None)
                    self._ephemeral_goal_ids.discard(goal_id)
                    self._goal_audience_revisions.pop(goal_id, None)
                    self._goal_labels.pop(goal_id, None)
                return None
            self._goals[goal_id] = db_goal
            return db_goal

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
        expected_version: int | None = None,
        now: datetime | None = None,
    ) -> GoalRecord | None:
        async with self._state_lock:
            goal = self._goals.get(goal_id)
            ephemeral = goal_id in self._ephemeral_goal_ids
            src_ids = tuple(self._goal_source_events.get(goal_id, ()))

        if goal is None and not ephemeral:
            db_goal = await self._store.get_goal(goal_id)
            if db_goal is None or db_goal.status not in ACTIVE_GOAL_STATUSES:
                return None
            async with self._state_lock:
                goal = self._restore_ram_goal_metadata(db_goal)

        if goal is None or goal.status not in ACTIVE_GOAL_STATUSES:
            return None

        prev_version = expected_version if expected_version is not None else goal.goal_version
        if goal.goal_version != prev_version:
            return None

        ts = now or utc_now()
        updated = goal.model_copy(
            update={
                "status": status,
                "goal_version": prev_version + (1 if bump_version else 0),
                "updated_at": ts,
            }
        )

        if ephemeral:
            async with self._state_lock:
                cur = self._goals.get(goal_id)
                if (
                    cur is None
                    or cur.status not in ACTIVE_GOAL_STATUSES
                    or cur.goal_version != prev_version
                ):
                    return None
                if status in TERMINAL_GOAL_STATUSES:
                    self._goals.pop(goal_id, None)
                    self._ephemeral_goal_ids.discard(goal_id)
                    self._goal_audience_revisions.pop(goal_id, None)
                    self._goal_labels.pop(goal_id, None)
                else:
                    self._goals[goal_id] = updated
                return updated

        persisted = await self._store.upsert_goal_cas(
            updated,
            expected_version=prev_version,
            allowed_statuses=ACTIVE_GOAL_STATUSES,
            source_event_ids=src_ids,
        )
        if not persisted:
            await self.refresh_goal_from_store(goal_id)
            return None

        async with self._state_lock:
            if status in TERMINAL_GOAL_STATUSES:
                self._goals.pop(goal_id, None)
                self._ephemeral_goal_ids.discard(goal_id)
                self._goal_audience_revisions.pop(goal_id, None)
                self._goal_labels.pop(goal_id, None)
                return updated
            cur = self._goals.get(goal_id)
            if (
                cur is not None
                and cur.status in ACTIVE_GOAL_STATUSES
                and cur.goal_version == prev_version
                and not self._store.is_fenced([str(goal_id), *src_ids])
            ):
                self._goals[goal_id] = updated
                return updated
            if cur is None and not self._store.is_fenced([str(goal_id), *src_ids]):
                # Goal was loaded from store rather than RAM cache; verify store isn't terminal
                pass
            else:
                return None

        # Verify DB did not turn terminal between CAS and lock re-acquire
        refreshed = await self.refresh_goal_from_store(goal_id)
        if refreshed is None or refreshed.status not in ACTIVE_GOAL_STATUSES:
            return None
        return refreshed

    async def _delete_confirmation_record(self, confirmation_id: UUID) -> None:
        async with self._state_lock:
            self._confirmations.pop(confirmation_id, None)
            self._conf_source_events.pop(confirmation_id, None)
            was_eph = confirmation_id in self._ephemeral_conf_ids
            self._ephemeral_conf_ids.discard(confirmation_id)
        if not was_eph:
            await self._store.delete_pending_confirmation(confirmation_id)

    async def cancel_goal(
        self,
        goal_id: UUID,
        *,
        actions: ActionLedger | None = None,
        now: datetime | None = None,
    ) -> GoalRecord | None:
        """
        CAS-cancel a single goal (`goal_version += 1`), revoke all its `PreApprovedAction`
        grants, delete open confirmations, and cancel unclaimed PROPOSED/AUTHORIZED actions.
        """
        ts = now or utc_now()
        was_ephemeral = self.is_ephemeral(goal_id)
        updated = await self.update_status(goal_id, "cancelled", bump_version=True, now=ts)
        if not was_ephemeral:
            await self._store.revoke_goal_grants(goal_id, now=ts)

        async with self._state_lock:
            stale_confs = [c for c in self._confirmations.values() if c.goal_id == goal_id]
        cancelled_action_ids: set[UUID] = set()
        for conf in stale_confs:
            await self._delete_confirmation_record(conf.confirmation_id)
            if actions is not None:
                act = await actions.get(conf.action_id)
                if act is not None and act.state in (ActionState.PROPOSED, ActionState.AUTHORIZED):
                    await actions.transition(
                        act,
                        ActionState.CANCELLED,
                        receipt_summary="goal_cancelled",
                        now=ts,
                    )
                    cancelled_action_ids.add(act.action_id)

        if actions is not None:
            for act in await actions.list_for_goal(goal_id):
                if (
                    act.state in (ActionState.PROPOSED, ActionState.AUTHORIZED)
                    and act.action_id not in cancelled_action_ids
                ):
                    await actions.transition(
                        act,
                        ActionState.CANCELLED,
                        receipt_summary="goal_cancelled",
                        now=ts,
                    )
        return updated

    async def cancel_goals(
        self,
        goal_ids: tuple[UUID, ...],
        *,
        actions: ActionLedger | None = None,
        now: datetime | None = None,
    ) -> list[GoalRecord]:
        """Bump goal_version, CAS-cancel, revoke grants, purge confirmations, and cancel actions."""
        cancelled: list[GoalRecord] = []
        ts = now or utc_now()
        for gid in goal_ids:
            updated = await self.cancel_goal(gid, actions=actions, now=ts)
            if updated is not None:
                cancelled.append(updated)
        return cancelled

    async def cancel_goals_for_speaker(
        self,
        stream_id: str,
        speaker_person_id: str | None,
        *,
        cancel_all: bool = False,
        speaker_is_owner: bool = False,
        actions: ActionLedger | None = None,
        now: datetime | None = None,
    ) -> list[GoalRecord]:
        """
        Speaker-scoped goal cancellation (ARCHITECTURE.md v2.3 §8.1):
        - Singular (`cancel_all=False`): cancels ONLY the most recently active goal owned by
          `speaker_person_id` in `stream_id`.
        - Plural (`cancel_all=True`): cancels all active goals owned by `speaker_person_id`
          in `stream_id`, or all active goals in `stream_id` when `speaker_is_owner=True`.
        """
        stream_goals = self.active_goals_for_stream(stream_id)
        if cancel_all and speaker_is_owner:
            targets = stream_goals
        elif speaker_person_id is not None:
            owned = tuple(g for g in stream_goals if g.owner_person_id == speaker_person_id)
            targets = owned if cancel_all else owned[:1]
        else:
            targets = ()
        if not targets:
            return []
        return await self.cancel_goals(
            tuple(g.goal_id for g in targets),
            actions=actions,
            now=now,
        )

    def verify_version(self, goal_id: UUID, expected_version: int) -> bool:
        goal = self._goals.get(goal_id)
        return (
            goal is not None
            and goal.status in ACTIVE_GOAL_STATUSES
            and goal.goal_version == expected_version
        )

    def get_goal(self, goal_id: UUID) -> GoalRecord | None:
        return self._goals.get(goal_id)

    def active_goals_for_stream(self, stream_id: str) -> tuple[GoalRecord, ...]:
        goals = [
            g
            for g in self._goals.values()
            if g.stream_id == stream_id and g.status in ACTIVE_GOAL_STATUSES
        ]
        goals.sort(key=lambda g: g.updated_at, reverse=True)
        return tuple(goals)

    def active_goal_ids(self) -> tuple[UUID, ...]:
        return tuple(
            gid for gid, g in self._goals.items() if g.status in ACTIVE_GOAL_STATUSES
        )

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
            goals = tuple(g for g in goals if _goal_permitted_for_scopes(g, allowed_set))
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
        approver_person_id: str | None = None,
    ) -> str:
        """Render unexpired PendingConfirmations for Executive visibility (Review M5, Pass 3 H2, MEDIUM-3)."""
        confs = self.pending_confirmations_for_stream(stream_id, now=now)
        if allowed_scopes is not None or approver_person_id is not None:
            allowed_set = set(allowed_scopes) if allowed_scopes is not None else None
            filtered: list[PendingConfirmation] = []
            for c in confs:
                if (
                    approver_person_id is not None
                    and approver_person_id not in c.required_approver_ids
                ):
                    continue
                if allowed_set is not None:
                    parent_goal = self._goals.get(c.goal_id)
                    if (
                        parent_goal is None
                        or parent_goal.status not in ACTIVE_GOAL_STATUSES
                        or parent_goal.goal_version != c.goal_version
                        or not _goal_permitted_for_scopes(parent_goal, allowed_set)
                    ):
                        continue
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
        canon_args = canonicalize_tool_arguments(action.tool_name, action.arguments)
        conf = PendingConfirmation(
            action_id=action.action_id,
            goal_id=action.goal_id,
            goal_version=action.goal_version,
            stream_id=stream_id,
            toolset=action.toolset,
            tool_name=action.tool_name,
            target_resource=action.target_resource,
            arguments=canon_args,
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
            async with self._state_lock:
                parent = self._goals.get(action.goal_id)
                if (
                    parent is not None
                    and (
                        parent.status not in ACTIVE_GOAL_STATUSES
                        or parent.goal_version != action.goal_version
                    )
                ):
                    return conf
                self._confirmations[conf.confirmation_id] = conf
                if source_event_id is not None:
                    self._conf_source_events[conf.confirmation_id] = source_event_id
                self._ephemeral_conf_ids.add(conf.confirmation_id)
        else:
            fresh_goal = await self.refresh_goal_from_store(action.goal_id)
            if (
                fresh_goal is None
                or fresh_goal.status not in ACTIVE_GOAL_STATUSES
                or fresh_goal.goal_version != action.goal_version
            ):
                return conf
            persisted = await self._store.upsert_pending_confirmation(
                conf, source_event_ids=src_ids
            )
            if not persisted:
                return conf
            async with self._state_lock:
                self._confirmations[conf.confirmation_id] = conf
                if source_event_id is not None:
                    self._conf_source_events[conf.confirmation_id] = source_event_id

        updated_goal = await self.update_status(
            action.goal_id,
            "awaiting_confirmation",
            expected_version=action.goal_version,
            now=ts,
        )
        if updated_goal is None and not is_eph:
            # Goal was cancelled/bumped concurrently while registering confirmation: clean up!
            await self._delete_confirmation_record(conf.confirmation_id)
            return conf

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
            await self._delete_confirmation_record(conf.confirmation_id)
        return conf

    def pending_confirmations_for_stream(
        self, stream_id: str, *, now: datetime | None = None
    ) -> tuple[PendingConfirmation, ...]:
        ts = now or utc_now()
        return tuple(
            c
            for c in self._confirmations.values()
            if c.stream_id == stream_id and c.expires_at > ts
        )

    def find_unique_pending_confirmation(
        self,
        stream_id: str,
        *,
        approver_person_id: str | None = None,
        allowed_scopes: tuple[str, ...] | None = None,
        now: datetime | None = None,
    ) -> tuple[PendingConfirmation | None, Literal["unique", "ambiguous", "none"]]:
        """
        Locate a unique unexpired, goal-active confirmation in `stream_id` (P7).
        Returns:
          - `(conf, "unique")` when exactly one eligible confirmation matches
          - `(None, "ambiguous")` when more than one exists (NEVER guessing by recency!)
          - `(None, "none")` when zero eligible confirmations exist.
        """
        confs = self.pending_confirmations_for_stream(stream_id, now=now)
        allowed_set = set(allowed_scopes) if allowed_scopes is not None else None
        eligible: list[PendingConfirmation] = []
        for c in confs:
            goal = self._goals.get(c.goal_id)
            if (
                goal is None
                or goal.status not in ACTIVE_GOAL_STATUSES
                or goal.goal_version != c.goal_version
            ):
                continue
            if approver_person_id is not None and approver_person_id not in c.required_approver_ids:
                continue
            if allowed_set is not None and not _goal_permitted_for_scopes(goal, allowed_set):
                continue
            eligible.append(c)

        if len(eligible) == 1:
            return eligible[0], "unique"
        if len(eligible) > 1:
            return None, "ambiguous"
        return None, "none"

    def pending_confirmation_ids(self) -> tuple[UUID, ...]:
        return tuple(self._confirmations.keys())

    def has_open_confirmations(self, goal_id: UUID, *, now: datetime | None = None) -> bool:
        """Return whether any unexpired PendingConfirmation still exists for `goal_id`."""
        ts = now or utc_now()
        return any(
            c.goal_id == goal_id and c.expires_at > ts for c in self._confirmations.values()
        )

    def get_confirmation(self, confirmation_id: UUID) -> PendingConfirmation | None:
        return self._confirmations.get(confirmation_id)

    async def finalize_consumed_confirmation(
        self,
        confirmation_id: UUID,
        *,
        goal_id: UUID,
        update_goal_status: bool = True,
        now: datetime | None = None,
    ) -> None:
        """
        Sync RAM state after `claim_action_for_execution(..., consume_confirmation_id=...)`
        atomically consumed the confirmation in SQLite (or confirmed it was already gone).
        """
        ts = now or utc_now()
        async with self._state_lock:
            self._confirmations.pop(confirmation_id, None)
            self._conf_source_events.pop(confirmation_id, None)
            self._ephemeral_conf_ids.discard(confirmation_id)
        if update_goal_status:
            next_status: Literal["active", "awaiting_confirmation"] = (
                "awaiting_confirmation"
                if self.has_open_confirmations(goal_id, now=ts)
                else "active"
            )
            await self.update_status(goal_id, next_status, now=ts)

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
        async with self._state_lock:
            expired = [c for c in self._confirmations.values() if c.expires_at <= ts]
        for conf in expired:
            await self._delete_confirmation_record(conf.confirmation_id)
            if actions is not None:
                act = await actions.get(conf.action_id)
                if act is not None and act.state in (ActionState.PROPOSED, ActionState.AUTHORIZED):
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
        consume: bool = True,
        now: datetime | None = None,
    ) -> tuple[PendingConfirmation | None, str]:
        """
        Validate approver, identity_confidence (CRITICAL-1), TTL, privacy fence, and active
        `goal_version` against live store state.

        When `consume=False` (used by `MCPRegistry.execute_approved_confirmation` for durable
        confirmations), the SQLite `pending_confirmations` row is NOT deleted here so that
        `claim_action_for_execution(..., consume_confirmation_id=confirmation_id)` consumes it
        atomically inside SQLite's `BEGIN IMMEDIATE` dispatch transaction (preventing replay).
        """
        ts = now or utc_now()
        conf = self._confirmations.get(confirmation_id)
        if conf is None:
            return None, "confirmation_not_found"

        src_ids = [str(confirmation_id), str(conf.action_id), str(conf.goal_id)]
        conf_src = self.source_event_for_confirmation(confirmation_id)
        if conf_src is not None:
            src_ids.append(conf_src)
        if self._store.is_fenced(src_ids):
            await self._delete_confirmation_record(confirmation_id)
            return None, "fenced"

        if conf.expires_at <= ts:
            await self._delete_confirmation_record(confirmation_id)
            if actions is not None:
                act = await actions.get(conf.action_id)
                if act is not None and act.state in (ActionState.PROPOSED, ActionState.AUTHORIZED):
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

        is_eph = self.is_confirmation_ephemeral(confirmation_id)
        fresh_goal = (
            self._goals.get(conf.goal_id)
            if is_eph
            else await self.refresh_goal_from_store(conf.goal_id)
        )
        if (
            fresh_goal is None
            or fresh_goal.status not in ACTIVE_GOAL_STATUSES
            or fresh_goal.goal_version != conf.goal_version
        ):
            await self._delete_confirmation_record(confirmation_id)
            if actions is not None:
                act = await actions.get(conf.action_id)
                if act is not None and act.state in (ActionState.PROPOSED, ActionState.AUTHORIZED):
                    await actions.transition(
                        act,
                        ActionState.CANCELLED,
                        receipt_summary="stale_goal_version",
                        now=ts,
                    )
            if (
                fresh_goal is not None
                and fresh_goal.status == "awaiting_confirmation"
                and not self.has_open_confirmations(conf.goal_id, now=ts)
            ):
                await self.update_status(conf.goal_id, "cancelled", bump_version=True, now=ts)
            return None, "stale_goal_version"

        if consume:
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
            self._goal_audience_revisions.pop(gid, None)
            self._goal_labels.pop(gid, None)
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

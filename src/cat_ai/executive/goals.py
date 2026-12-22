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
from collections.abc import Callable, Collection, Sequence
from datetime import datetime, timedelta
from typing import Literal
from uuid import UUID

from cat_ai.bus.event_bus import EventBus
from cat_ai.executive.actions import ActionLedger
from cat_ai.memory.sqlite_store import SqliteCognitiveStore
from cat_ai.schemas.common import (
    ActionState,
    CapturePolicy,
    ContextFragment,
    IdentityBasis,
    InformationLabel,
    PermissionTier,
    to_utc_iso,
    utc_now,
)
from cat_ai.schemas.executive import (
    ActionRecord,
    DirectToolCallSpec,
    GoalRecord,
    PendingConfirmation,
    PreApprovedAction,
)
from cat_ai.schemas.perception import InternalEvent
from cat_ai.security.context_assembler import (
    FAIL_CLOSED_SCOPE,
    combine_labels,
    label_permits_persistence,
)
from cat_ai.security.policy import (
    SecurityPolicyEngine,
    canonicalize_tool_arguments,
    derive_target_resource,
)

ACTIVE_GOAL_STATUSES: tuple[str, ...] = ("active", "awaiting_worker", "awaiting_confirmation")
ACTIVE_STATUSES: tuple[str, ...] = ACTIVE_GOAL_STATUSES
TERMINAL_GOAL_STATUSES: frozenset[str] = frozenset({"completed", "cancelled", "superseded"})


def strictest_goal_visibility_scope(
    fallback_scope: str,
    constraints: Sequence[str],
) -> str:
    """Select the narrowest single scope string consistent with `constraints` for SQLite `goals`."""
    clean = [s for s in constraints if s]
    if not clean or FAIL_CLOSED_SCOPE in clean:
        return FAIL_CLOSED_SCOPE
    private_scopes = [s for s in clean if s.startswith("private:")]
    if private_scopes:
        if fallback_scope in private_scopes:
            return fallback_scope
        return private_scopes[0]
    if fallback_scope in clean:
        return fallback_scope
    stream_scopes = [s for s in clean if s.startswith("stream:")]
    if stream_scopes:
        return stream_scopes[0]
    return clean[0]


def unclassified_goal_label(
    goal: GoalRecord,
    *,
    source_ids: Sequence[str] = (),
    no_store: bool = False,
) -> InformationLabel:
    """
    Conservative label floor for a goal with no recorded label (C3).

    Since schema v4 every goal the runtime creates carries its label in SQLite, so an
    unlabelled goal is a legacy v3 row whose provenance, taint and expiry are unknown. Code
    that combines a goal's label must use this floor rather than skipping the goal or
    assuming it clean: it keeps the goal's visibility constraints and counts it as tainted,
    inferred content. It is never stored as the goal's label, so the goal stays unclassified
    and its summary stays withheld from prompts (see `assign_handles`).
    """
    constraints = goal.visibility_constraints or (
        (goal.visibility_scope,) if goal.visibility_scope else (FAIL_CLOSED_SCOPE,)
    )
    if no_store:
        capture = CapturePolicy.NO_STORE
    elif any(c.startswith("private:") for c in constraints):
        capture = CapturePolicy.PRIVATE_ONLY
    else:
        capture = CapturePolicy.NORMAL
    return InformationLabel(
        visibility_constraints=tuple(constraints),
        capture_policy=capture,
        provenance="inferred",
        context_tainted=True,
        retention_class="derived",
        content_expires_at=None,
        source_ids=tuple(source_ids),
    )



def confirmation_proposal_label(
    conf: PendingConfirmation, goal: GoalRecord
) -> InformationLabel:
    """
    P4B-1: the label a pending confirmation's proposal ran under, which approval folds into the
    approved action's stored output and reply. A confirmation stored before schema v7 has none;
    it counts as the goal's unclassified floor (tainted, inferred), never as clean.
    """
    return conf.label if conf.label is not None else unclassified_goal_label(goal)

def goal_label_or_floor(goal: GoalRecord) -> InformationLabel:
    """The goal's recorded label, or the fail-closed `unclassified_goal_label` floor."""
    return goal.label if goal.label is not None else unclassified_goal_label(goal)


# R-IF1: kinds of the labelled ContextFragments that carry rendered goal / confirmation text.
GOAL_FRAGMENT_KIND = "active_goal"
CONFIRMATION_FRAGMENT_KIND = "pending_confirmation"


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
        self._goal_active_worker_job_ids: dict[UUID, tuple[UUID, ...]] = {}

    def _restore_ram_goal_metadata(self, db_goal: GoalRecord) -> GoalRecord:
        """
        Preserve RAM-bound `audience_revision`, `label`, and `active_worker_job_ids`
        across SQLite reloads (Contract C9.5 / H1).
        """
        updates: dict[str, object] = {}
        if db_goal.audience_revision is None:
            rev = self._goal_audience_revisions.get(db_goal.goal_id)
            if rev is not None:
                updates["audience_revision"] = rev
        if db_goal.label is None:
            lbl = self._goal_labels.get(db_goal.goal_id)
            if lbl is not None:
                updates["label"] = lbl
        if not db_goal.active_worker_job_ids and db_goal.status not in TERMINAL_GOAL_STATUSES:
            jids = self._goal_active_worker_job_ids.get(db_goal.goal_id)
            if jids:
                updates["active_worker_job_ids"] = jids
        return db_goal.model_copy(update=updates) if updates else db_goal

    async def add_active_worker_jobs(
        self,
        goal_id: UUID,
        job_ids: Sequence[UUID],
        *,
        expected_version: int | None = None,
    ) -> GoalRecord | None:
        """Attach active Slot 2 worker job IDs to a live goal in RAM (preserved across reloads)."""
        clean_jids = tuple(dict.fromkeys(job_ids))
        if not clean_jids:
            return self._goals.get(goal_id)
        async with self._state_lock:
            cur_g = self._goals.get(goal_id)
            if (
                cur_g is None
                or cur_g.status not in ACTIVE_GOAL_STATUSES
                or (expected_version is not None and cur_g.goal_version != expected_version)
            ):
                return None
            merged_jids = tuple(
                dict.fromkeys(
                    [
                        *self._goal_active_worker_job_ids.get(goal_id, ()),
                        *cur_g.active_worker_job_ids,
                        *clean_jids,
                    ]
                )
            )
            self._goal_active_worker_job_ids[goal_id] = merged_jids
            updated = cur_g.model_copy(update={"active_worker_job_ids": merged_jids})
            self._goals[goal_id] = updated
            return updated

    async def remove_active_worker_job(
        self,
        goal_id: UUID,
        job_id: UUID,
    ) -> GoalRecord | None:
        """Remove one completed/cancelled Slot 2 worker job ID from a goal's active tracking."""
        async with self._state_lock:
            existing = self._goal_active_worker_job_ids.get(goal_id, ())
            cur_g = self._goals.get(goal_id)
            combined = tuple(
                dict.fromkeys(
                    [
                        *existing,
                        *(cur_g.active_worker_job_ids if cur_g is not None else ()),
                    ]
                )
            )
            rem_jids = tuple(jid for jid in combined if jid != job_id)
            if rem_jids and cur_g is not None and cur_g.status not in TERMINAL_GOAL_STATUSES:
                self._goal_active_worker_job_ids[goal_id] = rem_jids
            else:
                self._goal_active_worker_job_ids.pop(goal_id, None)
            if cur_g is not None:
                updated = cur_g.model_copy(update={"active_worker_job_ids": rem_jids})
                self._goals[goal_id] = updated
                return updated
            return None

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
        node_kinds = await self._store.classify_node_kinds([source_event_id])
        await self._store.add_derivation_edge(
            parent_id=source_event_id,
            parent_kind=node_kinds.get(source_event_id, "short_term_event"),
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
            self._goal_active_worker_job_ids.clear()
            for g in active_goals:
                self._goals[g.goal_id] = g
                if g.goal_id in goal_sources:
                    self._goal_source_events[g.goal_id] = goal_sources[g.goal_id]
            for c in confs:
                self._confirmations[c.confirmation_id] = c
                if c.confirmation_id in conf_sources:
                    self._conf_source_events[c.confirmation_id] = conf_sources[c.confirmation_id]

        # R-WK1 / D-I: no worker job survives a restart, so every reloaded `awaiting_worker`
        # goal is stranded. Release each one to `active` with a version bump.
        load_ts = utc_now()
        for g in active_goals:
            if g.status == "awaiting_worker":
                await self.release_stranded_worker_goal(
                    g.goal_id, expected_version=g.goal_version, now=load_ts
                )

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
                self._goal_active_worker_job_ids.pop(goal_id, None)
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
                self._goal_active_worker_job_ids.pop(goal_id, None)
                return None
            db_goal = self._restore_ram_goal_metadata(db_goal)
            if db_goal.status in TERMINAL_GOAL_STATUSES:
                self._goals.pop(goal_id, None)
                self._ephemeral_goal_ids.discard(goal_id)
                self._goal_audience_revisions.pop(goal_id, None)
                self._goal_labels.pop(goal_id, None)
                self._goal_active_worker_job_ids.pop(goal_id, None)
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
        effective_constraints = visibility_constraints
        if label is not None and label.visibility_constraints:
            if effective_constraints:
                merged_vis = sorted(
                    {c for c in (*effective_constraints, *label.visibility_constraints) if c}
                )
                if len(merged_vis) > 1 and "public" in merged_vis:
                    merged_vis = [c for c in merged_vis if c != "public"]
                effective_constraints = tuple(merged_vis)
            else:
                effective_constraints = label.visibility_constraints
        effective_vis_scope = (
            strictest_goal_visibility_scope(visibility_scope, effective_constraints)
            if effective_constraints
            else visibility_scope
        )
        is_ephemeral_goal = ephemeral or (
            label is not None and not label_permits_persistence(label)
        )
        goal = GoalRecord(
            stream_id=stream_id,
            owner_person_id=owner_person_id,
            visibility_scope=effective_vis_scope,
            visibility_constraints=effective_constraints,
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

        if is_ephemeral_goal:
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

        node_kinds = (
            await self._store.classify_node_kinds(parent_ids) if parent_ids else {}
        )
        stm_check_parents = [
            pid for pid in parent_ids if node_kinds.get(pid) != "source_anchor"
        ]
        persisted = await self._store.upsert_goal_cas(
            goal, expected_version=None, source_event_ids=stm_check_parents
        )
        if not persisted:
            return goal

        for pid in parent_ids:
            await self._store.add_derivation_edge(
                parent_id=pid,
                parent_kind=node_kinds.get(pid, "short_term_event"),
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
                self._goal_active_worker_job_ids.pop(goal.goal_id, None)
                return goal
            self._goals[goal.goal_id] = goal
            if audience_revision is not None:
                self._goal_audience_revisions[goal.goal_id] = audience_revision
            if label is not None:
                self._goal_labels[goal.goal_id] = label
            if parent_ids:
                self._goal_source_events[goal.goal_id] = parent_ids
        return goal

    async def narrow_goal_label(
        self,
        goal_id: UUID,
        new_label: InformationLabel,
        *,
        ephemeral: bool = False,
        now: datetime | None = None,
    ) -> GoalRecord | None:
        """
        Monotonically narrow an active GoalRecord's InformationLabel, visibility_scope,
        visibility_constraints, capture_policy, provenance, taint, expiry, and source lineage
        in BOTH RAM and SQLite (Contract C9.5 / H4).

        - Preserves `goal_version` via CAS (`expected_version = snap_version`,
          `allowed_statuses = ACTIVE_GOAL_STATUSES`) so active grants stay consistent while
          cancelled/completed/superseded goals can NEVER be resurrected.
        - If `ephemeral` is True OR `not label_permits_persistence(combined)` (`NO_STORE`),
          converts the goal to RAM-only ephemeral state and removes/wipes its persisted SQLite
          row (plus grants/confirmations/edges) so zero `NO_STORE` goals remain in SQLite.
        """
        async with self._state_lock:
            existing = self._goals.get(goal_id)
            was_ephemeral = goal_id in self._ephemeral_goal_ids
            src_ids = tuple(self._goal_source_events.get(goal_id, ()))

        if existing is None and not was_ephemeral:
            db_goal = await self._store.get_goal(goal_id)
            if db_goal is None or db_goal.status not in ACTIVE_GOAL_STATUSES:
                return None
            async with self._state_lock:
                existing = self._restore_ram_goal_metadata(db_goal)

        if existing is None or existing.status not in ACTIVE_GOAL_STATUSES:
            return None

        snap_version = existing.goal_version
        existing_constraints = existing.visibility_constraints or (
            (existing.visibility_scope,) if existing.visibility_scope else (FAIL_CLOSED_SCOPE,)
        )
        if existing.label is not None:
            if set(existing_constraints).issubset(set(existing.label.visibility_constraints)):
                existing_label = existing.label
            else:
                merged_existing_vis = sorted(
                    {c for c in (*existing.label.visibility_constraints, *existing_constraints) if c}
                )
                if len(merged_existing_vis) > 1 and "public" in merged_existing_vis:
                    merged_existing_vis = [c for c in merged_existing_vis if c != "public"]
                existing_label = existing.label.model_copy(
                    update={
                        "visibility_constraints": (
                            tuple(merged_existing_vis)
                            if merged_existing_vis
                            else (FAIL_CLOSED_SCOPE,)
                        )
                    }
                )
            if was_ephemeral and existing_label.capture_policy != CapturePolicy.NO_STORE:
                existing_label = existing_label.model_copy(
                    update={"capture_policy": CapturePolicy.NO_STORE}
                )
        else:
            # C3: an unlabelled goal is unclassifiable (legacy v3 row). Narrow from the
            # fail-closed floor, never from an assumed-clean label.
            existing_label = unclassified_goal_label(
                existing, source_ids=src_ids, no_store=was_ephemeral
            )
        # An unclassifiable goal stays unclassified: narrowing still tightens its visibility
        # (and may make it ephemeral), but no label is attached or stored for it.
        keeps_unclassified = existing.label is None

        combined = combine_labels([existing_label, new_label], retention_class="derived")
        becomes_ephemeral = (
            ephemeral or was_ephemeral or not label_permits_persistence(combined)
        )
        if becomes_ephemeral and combined.capture_policy != CapturePolicy.NO_STORE:
            combined = combined.model_copy(update={"capture_policy": CapturePolicy.NO_STORE})

        strictest_vis = strictest_goal_visibility_scope(
            existing.visibility_scope, combined.visibility_constraints
        )
        all_source_ids = tuple(
            dict.fromkeys([*src_ids, *(s for s in combined.source_ids if s)])
        )
        check_ids = [str(goal_id), *all_source_ids]
        if self._store.is_fenced(check_ids):
            async with self._state_lock:
                self._goals.pop(goal_id, None)
                self._ephemeral_goal_ids.discard(goal_id)
                self._goal_source_events.pop(goal_id, None)
                self._goal_audience_revisions.pop(goal_id, None)
                self._goal_labels.pop(goal_id, None)
                self._goal_active_worker_job_ids.pop(goal_id, None)
            return None

        ts = now or utc_now()
        updated = existing.model_copy(
            update={
                "visibility_scope": strictest_vis,
                "visibility_constraints": combined.visibility_constraints,
                "label": None if keeps_unclassified else combined,
                "preapproved_actions": () if becomes_ephemeral else existing.preapproved_actions,
                "updated_at": ts,
            }
        )

        if becomes_ephemeral:
            if not was_ephemeral:
                gid_str = str(goal_id)
                ts_iso = to_utc_iso(ts)
                cas_failed = False
                fenced_in_tx = False
                async with self._store.transaction() as conn:
                    if self._store.is_fenced(check_ids):
                        fenced_in_tx = True
                    else:
                        async with conn.execute(
                            "SELECT status, goal_version, tombstoned_at FROM goals WHERE goal_id = ?",
                            (gid_str,),
                        ) as cur:
                            row = await cur.fetchone()
                        if (
                            row is None
                            or row[2] is not None
                            or str(row[0]) not in ACTIVE_GOAL_STATUSES
                            or int(row[1]) != snap_version
                        ):
                            cas_failed = True
                        else:
                            async with conn.execute(
                                """
                                SELECT COUNT(*) FROM action_records
                                WHERE goal_id = ?
                                  AND state IN ('executing', 'succeeded', 'outcome_unknown')
                                """,
                                (gid_str,),
                            ) as cur:
                                exec_cnt_row = await cur.fetchone()
                            has_executed_actions = bool(exec_cnt_row and int(exec_cnt_row[0]) > 0)

                            await conn.execute(
                                "DELETE FROM preapproved_grants WHERE goal_id = ?",
                                (gid_str,),
                            )
                            await conn.execute(
                                "DELETE FROM action_grant_claims WHERE goal_id = ?",
                                (gid_str,),
                            )
                            await conn.execute(
                                "DELETE FROM pending_confirmations WHERE goal_id = ?",
                                (gid_str,),
                            )
                            await conn.execute(
                                """
                                DELETE FROM derivation_edges
                                WHERE (child_id = ? AND child_kind = 'goal')
                                   OR (parent_id = ? AND parent_kind = 'goal')
                                """,
                                (gid_str, gid_str),
                            )
                            if has_executed_actions:
                                await conn.execute(
                                    """
                                    UPDATE goals
                                    SET summary = '',
                                        preapproved_actions_json = '[]',
                                        label_json = NULL,
                                        visibility_scope = ?,
                                        visibility_constraints_json = ?,
                                        status = 'cancelled',
                                        tombstoned_at = ?,
                                        updated_at = ?
                                    WHERE goal_id = ?
                                    """,
                                    (
                                        FAIL_CLOSED_SCOPE,
                                        f'["{FAIL_CLOSED_SCOPE}"]',
                                        ts_iso,
                                        ts_iso,
                                        gid_str,
                                    ),
                                )
                            else:
                                await conn.execute(
                                    "DELETE FROM goals WHERE goal_id = ?",
                                    (gid_str,),
                                )
                if fenced_in_tx:
                    async with self._state_lock:
                        self._goals.pop(goal_id, None)
                        self._ephemeral_goal_ids.discard(goal_id)
                        self._goal_source_events.pop(goal_id, None)
                        self._goal_audience_revisions.pop(goal_id, None)
                        self._goal_labels.pop(goal_id, None)
                        self._goal_active_worker_job_ids.pop(goal_id, None)
                    return None
                if cas_failed:
                    await self.refresh_goal_from_store(goal_id)
                    return None

            async with self._state_lock:
                cur = self._goals.get(goal_id)
                if self._store.is_fenced(check_ids) or (
                    cur is not None
                    and (
                        cur.status not in ACTIVE_GOAL_STATUSES
                        or cur.goal_version != snap_version
                    )
                ):
                    return None
                merged_jids = tuple(
                    dict.fromkeys(
                        [
                            *self._goal_active_worker_job_ids.get(goal_id, ()),
                            *(cur.active_worker_job_ids if cur is not None else ()),
                            *updated.active_worker_job_ids,
                        ]
                    )
                )
                if merged_jids:
                    self._goal_active_worker_job_ids[goal_id] = merged_jids
                    updated = updated.model_copy(update={"active_worker_job_ids": merged_jids})
                self._ephemeral_goal_ids.add(goal_id)
                for cid, conf in self._confirmations.items():
                    if conf.goal_id == goal_id:
                        self._ephemeral_conf_ids.add(cid)
                if not keeps_unclassified:
                    self._goal_labels[goal_id] = combined
                if all_source_ids:
                    self._goal_source_events[goal_id] = list(all_source_ids)
                self._goals[goal_id] = updated
                return updated

        node_kinds = (
            await self._store.classify_node_kinds(all_source_ids) if all_source_ids else {}
        )
        stm_check_sources = [
            sid for sid in all_source_ids if node_kinds.get(sid) != "source_anchor"
        ]
        persisted = await self._store.upsert_goal_cas(
            updated,
            expected_version=snap_version,
            allowed_statuses=ACTIVE_GOAL_STATUSES,
            source_event_ids=stm_check_sources,
        )
        if not persisted:
            await self.refresh_goal_from_store(goal_id)
            return None

        db_goal = await self._store.get_goal(goal_id)
        async with self._state_lock:
            if db_goal is None or self._store.is_fenced(check_ids):
                if db_goal is None:
                    self._goals.pop(goal_id, None)
                    self._ephemeral_goal_ids.discard(goal_id)
                    self._goal_audience_revisions.pop(goal_id, None)
                    self._goal_labels.pop(goal_id, None)
                    self._goal_active_worker_job_ids.pop(goal_id, None)
                return None
            cur_ram = self._goals.get(goal_id)
            if (
                db_goal.status not in ACTIVE_GOAL_STATUSES
                or db_goal.goal_version != snap_version
                or (
                    cur_ram is not None
                    and (
                        cur_ram.status not in ACTIVE_GOAL_STATUSES
                        or cur_ram.goal_version != snap_version
                    )
                )
            ):
                if db_goal.status in TERMINAL_GOAL_STATUSES:
                    self._goals.pop(goal_id, None)
                    self._ephemeral_goal_ids.discard(goal_id)
                    self._goal_audience_revisions.pop(goal_id, None)
                    self._goal_labels.pop(goal_id, None)
                    self._goal_active_worker_job_ids.pop(goal_id, None)
                return None
            if not keeps_unclassified:
                self._goal_labels[goal_id] = combined
            if all_source_ids:
                self._goal_source_events[goal_id] = list(all_source_ids)
            db_goal = self._restore_ram_goal_metadata(db_goal)
            self._goals[goal_id] = db_goal
            return db_goal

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
        identity_basis: IdentityBasis = "authenticated",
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
                self._goal_active_worker_job_ids.pop(goal_id, None)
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
                identity_basis=identity_basis,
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
                    self._goal_active_worker_job_ids.pop(goal_id, None)
                return None
            self._goals[goal_id] = db_goal
            return db_goal

    async def resync_goals_from_store(self, goal_ids: Collection[str]) -> set[UUID]:
        """
        H1-P3 (C3): reload goals the retention sweep changed in place (redacted, or cancelled
        as orphaned awaiting_confirmation goals) so RAM never keeps a redacted summary, a stale
        label or a version the store has moved past. Only goals already held in RAM are
        reloaded: the sweep must not add a goal to RAM. Returns the goals reloaded.
        """
        reloaded: set[UUID] = set()
        for raw in goal_ids:
            try:
                gid = UUID(str(raw))
            except ValueError:
                continue
            async with self._state_lock:
                if gid not in self._goals or gid in self._ephemeral_goal_ids:
                    continue
            refreshed = await self.refresh_goal_from_store(gid)
            reloaded.add(gid)
            if refreshed is None:
                continue
            async with self._state_lock:
                if refreshed.label is not None:
                    self._goal_labels[gid] = refreshed.label
                else:
                    self._goal_labels.pop(gid, None)
                if refreshed.status != "awaiting_worker":
                    self._goal_active_worker_job_ids.pop(gid, None)
                    current = self._goals.get(gid)
                    if current is not None and current.active_worker_job_ids:
                        self._goals[gid] = current.model_copy(
                            update={"active_worker_job_ids": ()}
                        )
        return reloaded

    async def release_stranded_worker_goal(
        self,
        goal_id: UUID,
        *,
        expected_version: int,
        now: datetime | None = None,
    ) -> GoalRecord | None:
        """
        R-WK1 / decision D-I: return a goal whose worker work was dropped to `active`.

        CAS from exactly `awaiting_worker` at `expected_version` to `active`, bumping
        `goal_version` so a late completion of the dropped job (bound to the old version) can no
        longer match, and clearing the goal's active worker job IDs. A goal that still has an
        active worker job is left alone. If cancellation or purge already ended the goal, the
        CAS fails and the terminal state stands. Bumping the version also leaves any grants
        bound to the old version unusable: authority can shrink here, never grow.
        """
        async with self._state_lock:
            cur = self._goals.get(goal_id)
            if self._goal_active_worker_job_ids.get(goal_id) or (
                cur is not None and cur.active_worker_job_ids
            ):
                return None
        released = await self.update_status(
            goal_id,
            "active",
            bump_version=True,
            expected_version=expected_version,
            from_statuses=("awaiting_worker",),
            now=now,
        )
        if released is not None:
            async with self._state_lock:
                self._goal_active_worker_job_ids.pop(goal_id, None)
        return released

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
        from_statuses: Sequence[str] = ACTIVE_GOAL_STATUSES,
        now: datetime | None = None,
    ) -> GoalRecord | None:
        """
        CAS the goal's status. `from_statuses` (a subset of ACTIVE_GOAL_STATUSES) restricts which
        current statuses may transition, in RAM and in the SQLite CAS; by default any active one.
        """
        allowed_from = tuple(s for s in from_statuses if s in ACTIVE_GOAL_STATUSES)
        if not allowed_from:
            return None
        async with self._state_lock:
            goal = self._goals.get(goal_id)
            ephemeral = goal_id in self._ephemeral_goal_ids
            src_ids = tuple(self._goal_source_events.get(goal_id, ()))

        if goal is None and not ephemeral:
            db_goal = await self._store.get_goal(goal_id)
            if db_goal is None or db_goal.status not in allowed_from:
                return None
            async with self._state_lock:
                goal = self._restore_ram_goal_metadata(db_goal)

        if goal is None or goal.status not in allowed_from:
            return None

        prev_version = expected_version if expected_version is not None else goal.goal_version
        if goal.goal_version != prev_version:
            return None

        ts = now or utc_now()
        update_fields: dict[str, object] = {
            "status": status,
            "goal_version": prev_version + (1 if bump_version else 0),
            "updated_at": ts,
        }
        if status in TERMINAL_GOAL_STATUSES:
            update_fields["active_worker_job_ids"] = ()
        updated = goal.model_copy(update=update_fields)

        if ephemeral:
            async with self._state_lock:
                cur = self._goals.get(goal_id)
                if (
                    cur is None
                    or cur.status not in allowed_from
                    or cur.goal_version != prev_version
                ):
                    return None
                if status in TERMINAL_GOAL_STATUSES:
                    self._goals.pop(goal_id, None)
                    self._ephemeral_goal_ids.discard(goal_id)
                    self._goal_audience_revisions.pop(goal_id, None)
                    self._goal_labels.pop(goal_id, None)
                    self._goal_active_worker_job_ids.pop(goal_id, None)
                else:
                    self._goals[goal_id] = updated
                return updated

        persisted = await self._store.upsert_goal_cas(
            updated,
            expected_version=prev_version,
            allowed_statuses=allowed_from,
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
                self._goal_active_worker_job_ids.pop(goal_id, None)
                return updated
            cur = self._goals.get(goal_id)
            if (
                cur is not None
                and cur.status in allowed_from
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
        admitted_ids: Collection[str] | None = None,
    ) -> tuple[dict[str, UUID], str]:
        """
        Map active stream goals to short handles ('g1', 'g2', ...) for Executive prompts (H2).

        `admitted_ids` (R-IF1) restricts rendering to the goals whose `active_goal` fragments
        the context assembler admitted, so the rendered block matches the bundle label. A goal
        without a label has no fragment: it keeps its handle (so it can still be cancelled or
        continued) but its summary is withheld, so no unlabelled text enters the prompt.
        """
        goals = self.active_goals_for_stream(stream_id)
        if allowed_scopes is not None:
            allowed_set = set(allowed_scopes)
            goals = tuple(g for g in goals if _goal_permitted_for_scopes(g, allowed_set))
        admitted = set(admitted_ids) if admitted_ids is not None else None
        if admitted is not None:
            goals = tuple(g for g in goals if str(g.goal_id) in admitted or g.label is None)
        mapping: dict[str, UUID] = {}
        lines: list[str] = []
        for idx, g in enumerate(goals, start=1):
            handle = f"g{idx}"
            mapping[handle] = g.goal_id
            summary = (
                "(summary withheld: unlabelled goal)"
                if admitted is not None and str(g.goal_id) not in admitted
                else g.summary
            )
            lines.append(
                f"  {handle}: [{g.status}] owner={g.owner_person_id or 'unknown'} "
                f"v{g.goal_version} — {summary}"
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
        admitted_ids: Collection[str] | None = None,
    ) -> str:
        """
        Render unexpired PendingConfirmations for Executive visibility (Review M5, Pass 3 H2,
        MEDIUM-3). `admitted_ids` (R-IF1) restricts rendering to admitted
        `pending_confirmation` fragments.
        """
        confs = self._visible_confirmations(
            stream_id,
            now=now,
            allowed_scopes=allowed_scopes,
            approver_person_id=approver_person_id,
        )
        if admitted_ids is not None:
            admitted = set(admitted_ids)
            confs = tuple(c for c in confs if str(c.confirmation_id) in admitted)
        if not confs:
            return ""
        lines = ["Open PendingConfirmations (require exact allowlist approval by listed approver):"]
        for idx, c in enumerate(confs, start=1):
            approvers = ", ".join(c.required_approver_ids)
            lines.append(
                f"  c{idx}: {c.action_summary} | approvers=[{approvers}] | reason={c.reason}"
            )
        return "\n".join(lines)

    def context_fragments(
        self,
        stream_id: str,
        *,
        allowed_scopes: tuple[str, ...],
        now: datetime | None = None,
        approver_person_id: str | None = None,
    ) -> tuple[ContextFragment, ...]:
        """
        Labelled ContextFragments for the goal and confirmation text an Executive prompt
        renders for `stream_id` (R-IF1, plan §5.2).

        Each active goal yields an `active_goal` fragment (its summary under the goal's
        label); each visible PendingConfirmation yields a `pending_confirmation` fragment (its
        action summary under its parent goal's label). Callers pass these through the context
        assembler with every other fragment, then render only what was admitted, so the
        rendered blocks and the bundle's aggregate label, expiry and source IDs agree.

        A goal without a label is unclassifiable: it yields no fragment and its confirmations
        are excluded, rather than rendered under a guessed label (`assign_handles` lists it
        with its summary withheld). Since schema v4 labels are stored with the goal, so only
        legacy v3 goals are unlabelled after a restart.
        """
        allowed_set = set(allowed_scopes)
        frags: list[ContextFragment] = []
        for g in self.active_goals_for_stream(stream_id):
            if g.label is None or not _goal_permitted_for_scopes(g, allowed_set):
                continue
            frags.append(
                ContextFragment(
                    fragment_id=str(g.goal_id),
                    kind=GOAL_FRAGMENT_KIND,
                    content=g.summary,
                    label=g.label,
                )
            )
        for c in self._visible_confirmations(
            stream_id,
            now=now,
            allowed_scopes=allowed_scopes,
            approver_person_id=approver_person_id,
        ):
            parent = self._goals.get(c.goal_id)
            if parent is None or parent.label is None:
                continue
            # P4C-1: the summary is the proposal's own text, so it carries the proposal's label
            # (schema v7) as well as the goal's; a confirmation stored before v7 counts as
            # tainted, as at approval. Worker re-entry never narrows the goal's label.
            frags.append(
                ContextFragment(
                    fragment_id=str(c.confirmation_id),
                    kind=CONFIRMATION_FRAGMENT_KIND,
                    content=c.action_summary,
                    label=combine_labels(
                        [parent.label, confirmation_proposal_label(c, parent)],
                        retention_class="derived",
                    ),
                )
            )
        return tuple(frags)

    def _visible_confirmations(
        self,
        stream_id: str,
        *,
        now: datetime | None,
        allowed_scopes: tuple[str, ...] | None,
        approver_person_id: str | None,
    ) -> tuple[PendingConfirmation, ...]:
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
        return confs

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
        label: InformationLabel | None = None,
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
            label=label,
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
            self._goal_active_worker_job_ids.pop(gid, None)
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

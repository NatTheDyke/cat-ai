"""
Retention sweep planning and application (Phase 2 refactor C12).

`PrivacyManager.sweep_expired_retention` stays the public entry and runs one sweep in one
`BEGIN IMMEDIATE` transaction on the store's write connection:

1. `RetentionSweepPlanner.collect_roots`: clock and expired roots.
2. `RetentionSweepPlanner.plan`: dependency closure and dispositions, as a `SweepPlan` of IDs
   and dispositions bound to that transaction. Planning only reads.
3. The manager fences the plan's wiped IDs (less the surviving anchors), then
   `RetentionSweepApplier.apply` checks the plan is for this transaction and makes every write.
4. After the commit, the manager evicts RAM, resyncs changed goals and checkpoints the WAL.
"""

from __future__ import annotations

import json
from collections import deque
from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import aiosqlite

from cat_ai.memory.sqlite_store import SourceAnchor
from cat_ai.schemas.common import (
    ActionState,
    PermissionTier,
    ReminderDeliveryState,
    RetentionClass,
    to_utc_iso,
)

SQL_CHUNK_SIZE = 500
_PROTECTED_RETENTION_TIERS = frozenset(
    {PermissionTier.OWNER, PermissionTier.HOUSEHOLD}
)
UNTRUSTED_OR_GUEST_TIERS = frozenset(
    {PermissionTier.GUEST, PermissionTier.UNTRUSTED}
)
_UNEXECUTED_ACTION_STATES = frozenset(
    {
        ActionState.PROPOSED.value,
        ActionState.AUTHORIZED.value,
        ActionState.DENIED.value,
        ActionState.CANCELLED.value,
    }
)


def chunked(seq: Iterable[str], size: int = SQL_CHUNK_SIZE) -> Iterator[list[str]]:
    """Yield batches of at most `size` string IDs to stay under SQLite's variable limit (M4)."""
    items = list(seq)
    for idx in range(0, len(items), size):
        yield items[idx : idx + size]


@dataclass(frozen=True)
class _UntrustedStageResult:
    """Decisions of `_CommitmentRetentionPhase.untrusted_root_stage`."""

    wipe_action_ids: set[str]
    wipe_conf_ids: set[str]
    redact_action_ids: set[str]
    extra_trace_ids: set[str]
    # H1-P3 (C3): untrusted-derived goals of protected owners.
    wipe_goal_ids: set[str]
    redact_goal_ids: set[str]
    # Non-approved_ltm efference copies attached to those goals by goal_id.
    wipe_efference_ids: set[str]
    # C3 follow-up: untrusted-derived reminders and watch items (supersets of those passed in).
    wipe_watch_ids: set[str]
    wipe_reminder_ids: set[str]
    # Expiring untrusted roots and every descendant reached from them.
    untrusted_nodes: set[str]


class _CommitmentRetentionPhase:
    """
    The retention sweep's goal / commitment filtering phase (refactor plan C12a).

    Given candidate goals, actions, pending confirmations, watch items and reminders reached
    from expiring sources, decides which are wiped. It has two stages:

    - Owner-tier filters (`unprotected_*`): a candidate survives automatic expiry while its
      owner, or its parent goal's owner, holds a protected tier (`_PROTECTED_RETENTION_TIERS`).
      The sweep applies them to the initial candidates and again at each step of the expiry
      cascade.
    - The untrusted-root stage (`untrusted_root_stage`): actions and confirmations descending
      from an expiring untrusted, tainted or guest root are wiped (unexecuted) or redacted
      (executed) even on a protected owner's goal. Since C3 (H1-P3) goals descending from such
      a root are handled there too (`untrusted_goal_stage`), and reminders and watch items
      descending from one are wiped: an owner's tier no longer exempts them.

    Every query runs on the sweep's own connection, inside its single transaction.
    """

    def __init__(
        self,
        *,
        select_ids: Callable[[aiosqlite.Connection, str, set[str]], Awaitable[set[str]]],
        collect_descendants: Callable[[list[str]], Awaitable[dict[str, set[str]]]],
        person_tiers: dict[str, PermissionTier],
    ) -> None:
        self._select_ids = select_ids
        self._collect_descendants = collect_descendants
        self._person_tiers = person_tiers

    def tier_for(self, person_id: str | None) -> PermissionTier:
        if person_id is None:
            return PermissionTier.UNTRUSTED
        return self._person_tiers.get(str(person_id), PermissionTier.UNTRUSTED)

    def is_protected_owner(self, person_id: str | None) -> bool:
        if person_id is None:
            return False
        return self._person_tiers.get(str(person_id)) in _PROTECTED_RETENTION_TIERS

    async def unprotected_goals(self, conn: aiosqlite.Connection, ids: set[str]) -> set[str]:
        """Live candidate goals whose owner is not protected."""
        out: set[str] = set()
        for batch in chunked(ids):
            ph = ",".join("?" for _ in batch)
            async with conn.execute(
                f"""
                SELECT goal_id, owner_person_id
                FROM goals
                WHERE goal_id IN ({ph}) AND tombstoned_at IS NULL
                """,
                batch,
            ) as cur:
                for gid, owner_id in await cur.fetchall():
                    if not self.is_protected_owner(owner_id):
                        out.add(str(gid))
        return out

    async def unprotected_actions(self, conn: aiosqlite.Connection, ids: set[str]) -> set[str]:
        """Live candidate actions whose goal's owner is not protected."""
        out: set[str] = set()
        for batch in chunked(ids):
            ph = ",".join("?" for _ in batch)
            async with conn.execute(
                f"""
                SELECT a.action_id, g.owner_person_id
                FROM action_records a
                LEFT JOIN goals g ON g.goal_id = a.goal_id
                WHERE a.action_id IN ({ph}) AND a.tombstoned_at IS NULL
                """,
                batch,
            ) as cur:
                for aid, goal_owner_id in await cur.fetchall():
                    if not self.is_protected_owner(goal_owner_id):
                        out.add(str(aid))
        return out

    async def unprotected_confirmations(
        self, conn: aiosqlite.Connection, ids: set[str]
    ) -> set[str]:
        """Candidate pending confirmations whose goal's owner is not protected."""
        out: set[str] = set()
        for batch in chunked(ids):
            ph = ",".join("?" for _ in batch)
            async with conn.execute(
                f"""
                SELECT c.confirmation_id, g.owner_person_id
                FROM pending_confirmations c
                LEFT JOIN goals g ON g.goal_id = c.goal_id
                WHERE c.confirmation_id IN ({ph})
                """,
                batch,
            ) as cur:
                for cid, goal_owner_id in await cur.fetchall():
                    if not self.is_protected_owner(goal_owner_id):
                        out.add(str(cid))
        return out

    async def unprotected_watches(self, conn: aiosqlite.Connection, ids: set[str]) -> set[str]:
        """Live candidate watch items protected by neither their owner nor their goal's owner."""
        out: set[str] = set()
        for batch in chunked(ids):
            ph = ",".join("?" for _ in batch)
            async with conn.execute(
                f"""
                SELECT w.watch_id, w.owner_person_id, g.owner_person_id
                FROM watch_items w
                LEFT JOIN goals g ON g.goal_id = w.source_goal_id
                WHERE w.watch_id IN ({ph}) AND w.tombstoned_at IS NULL
                """,
                batch,
            ) as cur:
                for wid, owner_id, goal_owner_id in await cur.fetchall():
                    if not self.is_protected_owner(owner_id) and not self.is_protected_owner(
                        goal_owner_id
                    ):
                        out.add(str(wid))
        return out

    async def unprotected_reminders(
        self, conn: aiosqlite.Connection, ids: set[str]
    ) -> set[str]:
        """Live candidate reminders protected by neither their owner nor their goal's owner."""
        out: set[str] = set()
        for batch in chunked(ids):
            ph = ",".join("?" for _ in batch)
            async with conn.execute(
                f"""
                SELECT r.reminder_id, r.owner_person_id, g.owner_person_id
                FROM reminders r
                LEFT JOIN goals g ON g.goal_id = r.goal_id
                WHERE r.reminder_id IN ({ph}) AND r.tombstoned_at IS NULL
                """,
                batch,
            ) as cur:
                for rid, owner_id, goal_owner_id in await cur.fetchall():
                    if not self.is_protected_owner(owner_id) and not self.is_protected_owner(
                        goal_owner_id
                    ):
                        out.add(str(rid))
        return out

    async def untrusted_goal_stage(
        self,
        conn: aiosqlite.Connection,
        goal_ids: set[str],
        *,
        untrusted_nodes: set[str],
        wipe_action_ids: set[str],
        wipe_watch_ids: set[str],
        wipe_reminder_ids: set[str],
    ) -> tuple[set[str], set[str]]:
        """
        H1-P3 (C3): decide the fate of live goals descending from an expiring untrusted root.

        Such goals usually reach here only when their owner is protected (any other owner's
        goal was already wiped by the owner-tier filter). The owner's tier no longer exempts
        them. A goal is kept, as a redacted stub, only while an independent clean commitment
        still refers to it: an executed, unredacted action, a reminder or a watch item that is
        live, not being wiped, and not itself derived from the expiring untrusted lineage. Any
        other such goal is wiped.

        Returns `(wipe_goal_ids, redact_goal_ids)`.
        """
        if not goal_ids:
            return set(), set()
        live = await self._select_ids(
            conn,
            "SELECT goal_id FROM goals WHERE goal_id IN ({ph}) AND tombstoned_at IS NULL",
            goal_ids,
        )
        if not live:
            return set(), set()
        kept: set[str] = set()
        for batch in chunked(live):
            ph = ",".join("?" for _ in batch)
            async with conn.execute(
                f"""
                SELECT goal_id, action_id, state
                FROM action_records
                WHERE goal_id IN ({ph}) AND tombstoned_at IS NULL AND redacted_reason IS NULL
                """,
                batch,
            ) as cur:
                for gid, aid, state in await cur.fetchall():
                    aid_s = str(aid)
                    if (
                        str(state) not in _UNEXECUTED_ACTION_STATES
                        and aid_s not in wipe_action_ids
                        and aid_s not in untrusted_nodes
                    ):
                        kept.add(str(gid))
            async with conn.execute(
                f"""
                SELECT goal_id, reminder_id
                FROM reminders
                WHERE goal_id IN ({ph}) AND tombstoned_at IS NULL
                """,
                batch,
            ) as cur:
                for gid, rid in await cur.fetchall():
                    rid_s = str(rid)
                    if rid_s not in wipe_reminder_ids and rid_s not in untrusted_nodes:
                        kept.add(str(gid))
            async with conn.execute(
                f"""
                SELECT source_goal_id, watch_id
                FROM watch_items
                WHERE source_goal_id IN ({ph}) AND tombstoned_at IS NULL
                """,
                batch,
            ) as cur:
                for gid, wid in await cur.fetchall():
                    wid_s = str(wid)
                    if wid_s not in wipe_watch_ids and wid_s not in untrusted_nodes:
                        kept.add(str(gid))
        return live - kept, live & kept

    async def untrusted_root_stage(
        self,
        conn: aiosqlite.Connection,
        *,
        expired_stm_rows: Sequence[Sequence[object]],
        expired_set: set[str],
        wipe_stm_ids: set[str],
        expired_anchor_authors: dict[str, str | None],
        wipe_belief_ids: set[str],
        wipe_episode_ids: set[str],
        cand_action_ids: set[str],
        cand_conf_ids: set[str],
        direct_expired_anchor_actions: set[str],
        direct_expired_confs: set[str],
        direct_expired_anchor_confs: set[str],
        wipe_action_ids: set[str],
        wipe_conf_ids: set[str],
        wipe_goal_ids: set[str],
        wipe_watch_ids: set[str],
        wipe_reminder_ids: set[str],
    ) -> _UntrustedStageResult:
        """
        M2-P2 (C10.3): untrusted / guest / expired-anchor action and confirmation sweep, plus
        unconditional cleanup of expired pending confirmations. H1-P3 (C3): the same lineage
        decides untrusted-derived goals (`untrusted_goal_stage`). Every goal wiped or redacted
        here also loses its pending confirmations, its unexecuted actions and its non-LTM
        efference copies: the context they were proposed or said in has expired, so they no
        longer evidence authority.

        Reminders and watch items derived from that lineage are wiped whoever owns them: those
        reached by derivation edges, and those whose `source_event_id` is an expiring root or
        one of its descendants. A wiped goal's reminders and watch items go with it. They are
        decided before the goals, so an untrusted-derived reminder or watch never keeps a goal.

        The returned action, confirmation, watch and reminder wipe sets are supersets of those
        passed in.
        """
        wipe_action_ids = set(wipe_action_ids)
        wipe_conf_ids = set(wipe_conf_ids)
        wipe_watch_ids = set(wipe_watch_ids)
        wipe_reminder_ids = set(wipe_reminder_ids)
        untrusted_expiring_roots: set[str] = set()
        for r in expired_stm_rows:
            eid = str(r[0])
            spk = str(r[1]) if r[1] is not None else None
            is_eff_row = bool(r[4]) or spk == "self"
            prov = str(r[7])
            ctx_tainted = bool(r[8])
            if (
                prov == "external_untrusted"
                or ctx_tainted
                or (not is_eff_row and self.tier_for(spk) in UNTRUSTED_OR_GUEST_TIERS)
                or (
                    spk not in (None, "self")
                    and self.tier_for(spk) in UNTRUSTED_OR_GUEST_TIERS
                )
            ):
                untrusted_expiring_roots.add(eid)
        extra_wiped_stm = wipe_stm_ids - expired_set
        if extra_wiped_stm:
            untrusted_expiring_roots |= await self._select_ids(
                conn,
                "SELECT event_id FROM short_term_events "
                "WHERE event_id IN ({ph}) AND tombstoned_at IS NULL "
                "AND (provenance = 'external_untrusted' OR context_tainted != 0)",
                extra_wiped_stm,
            )
        for aid, auth_pid in expired_anchor_authors.items():
            if auth_pid is None or self.tier_for(auth_pid) in UNTRUSTED_OR_GUEST_TIERS:
                untrusted_expiring_roots.add(aid)
        if wipe_belief_ids:
            untrusted_expiring_roots |= await self._select_ids(
                conn,
                "SELECT assertion_id FROM belief_assertions "
                "WHERE assertion_id IN ({ph}) AND tombstoned_at IS NULL "
                "AND (provenance = 'external_untrusted' OR context_tainted != 0)",
                wipe_belief_ids,
            )
        if wipe_episode_ids:
            untrusted_expiring_roots |= await self._select_ids(
                conn,
                "SELECT episode_summary_id FROM ltm_episodes "
                "WHERE episode_summary_id IN ({ph}) AND tombstoned_at IS NULL "
                "AND (provenance = 'external_untrusted' OR context_tainted != 0)",
                wipe_episode_ids,
            )

        untrusted_cand_actions: set[str] = set()
        untrusted_cand_confs: set[str] = set()
        untrusted_cand_goals: set[str] = set()
        untrusted_cand_watches: set[str] = set()
        untrusted_cand_reminders: set[str] = set()
        extra_trace_ids: set[str] = set()
        untrusted_nodes: set[str] = set(untrusted_expiring_roots)
        if untrusted_expiring_roots:
            untrusted_desc = await self._collect_descendants(list(untrusted_expiring_roots))
            untrusted_cand_actions = set(untrusted_desc.get("action_record", set()))
            untrusted_cand_confs = set(untrusted_desc.get("pending_confirmation", set()))
            untrusted_cand_goals = set(untrusted_desc.get("goal", set()))
            untrusted_cand_watches = set(untrusted_desc.get("watch_item", set()))
            untrusted_cand_reminders = set(untrusted_desc.get("reminder", set()))
            extra_trace_ids = set(untrusted_desc.get("cognitive_trace", set()))
            for ids in untrusted_desc.values():
                untrusted_nodes |= ids

        # C3 follow-up: untrusted-derived reminders and watch items, whoever owns them.
        if untrusted_cand_watches:
            wipe_watch_ids |= await self._select_ids(
                conn,
                "SELECT watch_id FROM watch_items "
                "WHERE watch_id IN ({ph}) AND tombstoned_at IS NULL",
                untrusted_cand_watches,
            )
        if untrusted_cand_reminders:
            wipe_reminder_ids |= await self._select_ids(
                conn,
                "SELECT reminder_id FROM reminders "
                "WHERE reminder_id IN ({ph}) AND tombstoned_at IS NULL",
                untrusted_cand_reminders,
            )
        if untrusted_nodes:
            wipe_watch_ids |= await self._select_ids(
                conn,
                "SELECT watch_id FROM watch_items "
                "WHERE source_event_id IN ({ph}) AND tombstoned_at IS NULL",
                untrusted_nodes,
            )
            wipe_reminder_ids |= await self._select_ids(
                conn,
                "SELECT reminder_id FROM reminders "
                "WHERE source_event_id IN ({ph}) AND tombstoned_at IS NULL",
                untrusted_nodes,
            )

        # H1-P3 (C3): untrusted-derived goals that survived the owner-tier filter.
        new_wipe_goals, redact_goal_ids = await self.untrusted_goal_stage(
            conn,
            untrusted_cand_goals - wipe_goal_ids,
            untrusted_nodes=untrusted_nodes,
            wipe_action_ids=wipe_action_ids,
            wipe_watch_ids=wipe_watch_ids,
            wipe_reminder_ids=wipe_reminder_ids,
        )
        if new_wipe_goals:
            wipe_watch_ids |= await self._select_ids(
                conn,
                "SELECT watch_id FROM watch_items "
                "WHERE source_goal_id IN ({ph}) AND tombstoned_at IS NULL",
                new_wipe_goals,
            )
            wipe_reminder_ids |= await self._select_ids(
                conn,
                "SELECT reminder_id FROM reminders "
                "WHERE goal_id IN ({ph}) AND tombstoned_at IS NULL",
                new_wipe_goals,
            )
        affected_goals = new_wipe_goals | redact_goal_ids
        goal_conf_cands: set[str] = set()
        wipe_efference_ids: set[str] = set()
        if affected_goals:
            for batch in chunked(affected_goals):
                ph = ",".join("?" for _ in batch)
                async with conn.execute(
                    f"""
                    SELECT action_id, state
                    FROM action_records
                    WHERE goal_id IN ({ph}) AND tombstoned_at IS NULL
                    """,
                    batch,
                ) as cur:
                    for aid, state in await cur.fetchall():
                        if str(state) in _UNEXECUTED_ACTION_STATES:
                            wipe_action_ids.add(str(aid))
            goal_conf_cands = await self._select_ids(
                conn,
                "SELECT confirmation_id FROM pending_confirmations WHERE goal_id IN ({ph})",
                affected_goals,
            )
            wipe_efference_ids = await self._select_ids(
                conn,
                "SELECT event_id FROM short_term_events "
                "WHERE goal_id IN ({ph}) AND is_efference_copy = 1 "
                "AND tombstoned_at IS NULL "
                "AND COALESCE(retention_class, 'derived') != 'approved_ltm'",
                affected_goals,
            )

        redact_action_ids: set[str] = set()
        eval_action_ids = (
            cand_action_ids | direct_expired_anchor_actions | untrusted_cand_actions
        ) - wipe_action_ids
        if eval_action_ids:
            for batch in chunked(eval_action_ids):
                ph = ",".join("?" for _ in batch)
                async with conn.execute(
                    f"""
                    SELECT a.action_id, a.state, a.consumed_grant_id,
                           a.redacted_reason, g.owner_person_id
                    FROM action_records a
                    LEFT JOIN goals g ON g.goal_id = a.goal_id
                    WHERE a.action_id IN ({ph}) AND a.tombstoned_at IS NULL
                    """,
                    batch,
                ) as cur:
                    for aid, state, consumed_gid, red_reason, goal_owner_id in (
                        await cur.fetchall()
                    ):
                        aid_s = str(aid)
                        if not self.is_protected_owner(goal_owner_id):
                            wipe_action_ids.add(aid_s)
                        elif aid_s in untrusted_cand_actions:
                            if str(state) in _UNEXECUTED_ACTION_STATES:
                                wipe_action_ids.add(aid_s)
                            elif consumed_gid is None and red_reason is None:
                                redact_action_ids.add(aid_s)

        if wipe_action_ids:
            wipe_conf_ids |= await self._select_ids(
                conn,
                "SELECT confirmation_id FROM pending_confirmations WHERE action_id IN ({ph})",
                wipe_action_ids,
            )
        unconditional_conf_cands = (
            direct_expired_confs
            | untrusted_cand_confs
            | direct_expired_anchor_confs
            | goal_conf_cands
        ) - wipe_conf_ids
        if unconditional_conf_cands:
            wipe_conf_ids |= await self._select_ids(
                conn,
                "SELECT confirmation_id FROM pending_confirmations WHERE confirmation_id IN ({ph})",
                unconditional_conf_cands,
            )
        remaining_conf_cands = cand_conf_ids - wipe_conf_ids
        if remaining_conf_cands:
            wipe_conf_ids |= await self.unprotected_confirmations(conn, remaining_conf_cands)
        return _UntrustedStageResult(
            wipe_action_ids=wipe_action_ids,
            wipe_conf_ids=wipe_conf_ids,
            redact_action_ids=redact_action_ids,
            extra_trace_ids=extra_trace_ids,
            wipe_goal_ids=new_wipe_goals,
            redact_goal_ids=redact_goal_ids,
            wipe_efference_ids=wipe_efference_ids,
            wipe_watch_ids=wipe_watch_ids,
            wipe_reminder_ids=wipe_reminder_ids,
            untrusted_nodes=untrusted_nodes,
        )


class SweepTransaction:
    """
    Binds a `SweepPlan` to the transaction it was planned in. A plan applies once, on the
    same connection, while that transaction is still open.
    """

    __slots__ = ("_applied", "_conn", "_open")

    def __init__(self, conn: aiosqlite.Connection) -> None:
        self._conn = conn
        self._open = True
        self._applied = False

    def close(self) -> None:
        self._open = False

    def check(self, conn: aiosqlite.Connection) -> None:
        if conn is not self._conn or not self._open or not conn.in_transaction:
            raise RuntimeError(
                "retention sweep plan applied outside the transaction it was planned in"
            )
        if self._applied:
            raise RuntimeError("retention sweep plan already applied")
        self._applied = True


@dataclass(frozen=True, slots=True)
class SweepRoots:
    """Phase 1 output: IDs of expired roots and of expired source anchors' descendants."""

    expired_stm_rows: tuple[Any, ...]
    direct_expired_beliefs: frozenset[str]
    direct_expired_episodes: frozenset[str]
    direct_expired_confs: frozenset[str]
    expired_anchor_ids: tuple[str, ...]
    expired_anchor_authors: Mapping[str, str | None]
    expired_anchor_set: frozenset[str]
    direct_expired_anchor_stm: frozenset[str]
    direct_expired_anchor_traces: frozenset[str]
    direct_expired_anchor_actions: frozenset[str]
    direct_expired_anchor_confs: frozenset[str]
    direct_expired_anchor_commitments: frozenset[str]

    def is_empty(self) -> bool:
        """True when nothing expired: the sweep only collects orphan source anchors."""
        return (
            not self.expired_stm_rows
            and not self.direct_expired_beliefs
            and not self.direct_expired_episodes
            and not self.direct_expired_anchor_stm
            and not self.direct_expired_anchor_traces
            and not self.direct_expired_confs
            and not self.direct_expired_anchor_actions
            and not self.direct_expired_anchor_confs
            and not self.direct_expired_anchor_commitments
        )


@dataclass(frozen=True, slots=True)
class SweepPlan:
    """
    A retention sweep's dispositions: IDs, never row content. `expired_stm_meta` and
    `anchors_needed` carry only the author, scope, timestamps and expiry the content-free
    source anchors are written from.
    """

    tx: SweepTransaction
    now_dt: datetime
    now_iso: str
    expired_ids: tuple[str, ...]
    ltm_expiry_tightenings: tuple[tuple[str, str, str, str], ...]
    direct_surviving_edges: tuple[tuple[str, str, str, str], ...]
    anchors_needed: Mapping[str, tuple[tuple[str, str, datetime | None], ...]]
    expired_stm_meta: Mapping[str, tuple[str | None, str, str]]
    clear_reminder_source_ids: frozenset[str]
    clear_watch_source_ids: frozenset[str]
    wipe_stm_ids: frozenset[str]
    wipe_goal_ids: frozenset[str]
    redact_goal_ids: frozenset[str]
    wipe_action_ids: frozenset[str]
    redact_action_ids: frozenset[str]
    wipe_conf_ids: frozenset[str]
    wipe_watch_ids: frozenset[str]
    wipe_reminder_ids: frozenset[str]
    wipe_belief_ids: frozenset[str]
    wipe_episode_ids: frozenset[str]
    wipe_trace_ids: frozenset[str]
    wiped_context_ids: frozenset[str]
    untrusted_nodes: frozenset[str]
    expired_anchor_set: frozenset[str]
    all_wiped: frozenset[str]
    surviving_anchor_ids: frozenset[str]


@dataclass(frozen=True, slots=True)
class SweepApplyResult:
    """What `RetentionSweepApplier.apply` changed: the report's counters and the IDs RAM needs."""

    stm_purged: int = 0
    fts_deleted: int = 0
    goals_purged: int = 0
    actions_purged: int = 0
    actions_redacted_stubs: int = 0
    confs_del: int = 0
    watch_purged: int = 0
    reminders_purged: int = 0
    beliefs_purged: int = 0
    episodes_purged: int = 0
    traces_purged: int = 0
    anchors_removed: int = 0
    edges_deleted: int = 0
    ltm_fts_deleted: int = 0
    episode_vecs_deleted: int = 0
    belief_vecs_deleted: int = 0
    goals_redacted: int = 0
    goals_reconciled: int = 0
    changed_goal_ids: frozenset[str] = frozenset()
    gc_removed_anchors: frozenset[str] = frozenset()


class RetentionSweepPlanner:
    """Phases 1-3 of the retention sweep: reads only."""

    def __init__(
        self,
        *,
        select_ids: Callable[[aiosqlite.Connection, str, set[str]], Awaitable[set[str]]],
        collect_descendants: Callable[[list[str]], Awaitable[dict[str, set[str]]]],
        compute_ltm_retention_expiry: Callable[[datetime, PermissionTier], datetime | None],
    ) -> None:
        self._select_ids = select_ids
        self._collect_descendants = collect_descendants
        self._compute_ltm_retention_expiry = compute_ltm_retention_expiry

    @staticmethod
    async def _collect_ltm_source_ancestors_in_tx(
        conn: aiosqlite.Connection, ltm_id: str
    ) -> set[str]:
        """Walk DERIVATION_EDGES upwards from an LTM row to find all STM/anchor source IDs."""
        visited: set[str] = {ltm_id}
        queue: deque[str] = deque([ltm_id])
        sources: set[str] = set()
        while queue:
            cid = queue.popleft()
            async with conn.execute(
                "SELECT parent_id, parent_kind FROM derivation_edges WHERE child_id = ?",
                (cid,),
            ) as cur:
                rows = await cur.fetchall()
            for pid, pkind in rows:
                pid_s = str(pid)
                if pkind in ("short_term_event", "source_anchor"):
                    sources.add(pid_s)
                if pid_s not in visited:
                    visited.add(pid_s)
                    queue.append(pid_s)
        return sources

    async def _untrusted_anchor_commitments_in_tx(
        self,
        conn: aiosqlite.Connection,
        expired_anchor_authors: dict[str, str | None],
    ) -> set[str]:
        """
        Live goals, reminders and watch items descending from expired source anchors whose
        author is a guest, untrusted or unregistered person, or unrecorded (C3 follow-up).

        The untrusted-root stage treats those anchors as expiring roots, but the sweep only
        reaches it when something else expires; an anchor whose only live descendants are
        commitments would otherwise never be processed. Anchors authored by `self` (efference)
        are left out: an anchor records no taint, so an AI reply's anchor is not evidence of
        untrusted lineage.
        """
        authors = {a for a in expired_anchor_authors.values() if a is not None and a != "self"}
        tiers: dict[str, PermissionTier] = {}
        for batch in chunked(authors):
            ph = ",".join("?" for _ in batch)
            async with conn.execute(
                f"SELECT person_id, permission_tier FROM persons WHERE person_id IN ({ph})",
                batch,
            ) as cur:
                for pid, tier in await cur.fetchall():
                    tiers[str(pid)] = PermissionTier(str(tier))
        untrusted_anchor_ids = [
            aid
            for aid, author in expired_anchor_authors.items()
            if author != "self"
            and (
                author is None
                or tiers.get(author, PermissionTier.UNTRUSTED) in UNTRUSTED_OR_GUEST_TIERS
            )
        ]
        if not untrusted_anchor_ids:
            return set()
        desc = await self._collect_descendants(untrusted_anchor_ids)
        out: set[str] = set()
        for kind, table, pk_col in (
            ("goal", "goals", "goal_id"),
            ("reminder", "reminders", "reminder_id"),
            ("watch_item", "watch_items", "watch_id"),
        ):
            ids = desc.get(kind, set())
            if ids:
                out |= await self._select_ids(
                    conn,
                    f"SELECT {pk_col} FROM {table} "
                    f"WHERE {pk_col} IN ({{ph}}) AND tombstoned_at IS NULL",
                    ids,
                )
        return out

    async def collect_roots(self, conn: aiosqlite.Connection, *, now_iso: str) -> SweepRoots:
        """Phase 1: the expired roots, and the descendants of expired source anchors."""
        async with conn.execute(
            """
            SELECT event_id, speaker_person_id, visibility_scope, event_timestamp,
                   is_efference_copy, retention_class, retention_expires_at,
                   provenance, context_tainted
            FROM short_term_events
            WHERE retention_expires_at IS NOT NULL
              AND retention_expires_at <= ?
              AND tombstoned_at IS NULL
            """,
            (now_iso,),
        ) as cur:
            expired_stm_rows = await cur.fetchall()

        async with conn.execute(
            """
            SELECT assertion_id
            FROM belief_assertions
            WHERE content_expires_at IS NOT NULL
              AND content_expires_at <= ?
              AND tombstoned_at IS NULL
            """,
            (now_iso,),
        ) as cur:
            direct_expired_beliefs = {str(r[0]) for r in await cur.fetchall()}

        async with conn.execute(
            """
            SELECT episode_summary_id
            FROM ltm_episodes
            WHERE content_expires_at IS NOT NULL
              AND content_expires_at <= ?
              AND tombstoned_at IS NULL
            """,
            (now_iso,),
        ) as cur:
            direct_expired_episodes = {str(r[0]) for r in await cur.fetchall()}

        async with conn.execute(
            """
            SELECT confirmation_id
            FROM pending_confirmations
            WHERE expires_at <= ?
            """,
            (now_iso,),
        ) as cur:
            direct_expired_confs = {str(r[0]) for r in await cur.fetchall()}

        # Defense-in-depth: if any source_anchor passed its own content_expires_at,
        # evaluate its live LTM/efference/trace/action/confirmation descendants against
        # Decision 1 ceilings even if a legacy LTM row lacked content_expires_at.
        async with conn.execute(
            """
            SELECT source_id, author_person_id
            FROM source_anchors
            WHERE content_expires_at IS NOT NULL
              AND content_expires_at <= ?
            """,
            (now_iso,),
        ) as cur:
            expired_anchor_rows = await cur.fetchall()
        expired_anchor_ids = [str(r[0]) for r in expired_anchor_rows]
        expired_anchor_authors: dict[str, str | None] = {
            str(r[0]): (str(r[1]) if r[1] is not None else None)
            for r in expired_anchor_rows
        }
        expired_anchor_set = set(expired_anchor_ids)
        direct_expired_anchor_stm: set[str] = set()
        direct_expired_anchor_traces: set[str] = set()
        direct_expired_anchor_actions: set[str] = set()
        direct_expired_anchor_confs: set[str] = set()
        direct_expired_anchor_commitments: set[str] = set()
        if expired_anchor_ids:
            anchor_desc = await self._collect_descendants(expired_anchor_ids)
            cand_ab = anchor_desc.get("belief_assertion", set()) - direct_expired_beliefs
            if cand_ab:
                direct_expired_beliefs |= await self._select_ids(
                    conn,
                    "SELECT assertion_id FROM belief_assertions "
                    "WHERE assertion_id IN ({ph}) AND tombstoned_at IS NULL",
                    cand_ab,
                )
            cand_ae = anchor_desc.get("ltm_episode", set()) - direct_expired_episodes
            if cand_ae:
                direct_expired_episodes |= await self._select_ids(
                    conn,
                    "SELECT episode_summary_id FROM ltm_episodes "
                    "WHERE episode_summary_id IN ({ph}) AND tombstoned_at IS NULL",
                    cand_ae,
                )
            cand_as = anchor_desc.get("short_term_event", set())
            if cand_as:
                direct_expired_anchor_stm = await self._select_ids(
                    conn,
                    "SELECT event_id FROM short_term_events "
                    "WHERE event_id IN ({ph}) "
                    "AND is_efference_copy = 1 "
                    "AND COALESCE(retention_class, 'derived') != 'approved_ltm' "
                    "AND tombstoned_at IS NULL",
                    cand_as,
                )
            cand_at = set(anchor_desc.get("cognitive_trace", set()))
            cand_at |= await self._select_ids(
                conn,
                "SELECT trace_row_id FROM trace_context_events "
                "WHERE context_event_id IN ({ph})",
                expired_anchor_set,
            )
            if cand_at:
                direct_expired_anchor_traces = await self._select_ids(
                    conn,
                    "SELECT trace_row_id FROM cognitive_traces "
                    "WHERE trace_row_id IN ({ph}) AND tombstoned_at IS NULL",
                    cand_at,
                )
            cand_aa = anchor_desc.get("action_record", set())
            if cand_aa:
                direct_expired_anchor_actions = await self._select_ids(
                    conn,
                    "SELECT action_id FROM action_records "
                    "WHERE action_id IN ({ph}) AND tombstoned_at IS NULL "
                    "AND (state IN ('proposed', 'authorized', 'denied', 'cancelled') "
                    "OR (consumed_grant_id IS NULL AND redacted_reason IS NULL))",
                    cand_aa,
                )
            cand_ac = anchor_desc.get("pending_confirmation", set())
            if cand_ac:
                direct_expired_anchor_confs = await self._select_ids(
                    conn,
                    "SELECT confirmation_id FROM pending_confirmations "
                    "WHERE confirmation_id IN ({ph})",
                    cand_ac,
                )
            direct_expired_anchor_commitments = (
                await self._untrusted_anchor_commitments_in_tx(
                    conn, expired_anchor_authors
                )
            )

        return SweepRoots(
            expired_stm_rows=tuple(expired_stm_rows),
            direct_expired_beliefs=frozenset(direct_expired_beliefs),
            direct_expired_episodes=frozenset(direct_expired_episodes),
            direct_expired_confs=frozenset(direct_expired_confs),
            expired_anchor_ids=tuple(expired_anchor_ids),
            expired_anchor_authors=dict(expired_anchor_authors),
            expired_anchor_set=frozenset(expired_anchor_set),
            direct_expired_anchor_stm=frozenset(direct_expired_anchor_stm),
            direct_expired_anchor_traces=frozenset(direct_expired_anchor_traces),
            direct_expired_anchor_actions=frozenset(direct_expired_anchor_actions),
            direct_expired_anchor_confs=frozenset(direct_expired_anchor_confs),
            direct_expired_anchor_commitments=frozenset(direct_expired_anchor_commitments),
        )

    async def plan(
        self,
        conn: aiosqlite.Connection,
        roots: SweepRoots,
        *,
        tx: SweepTransaction,
        now_dt: datetime,
        now_iso: str,
    ) -> SweepPlan:
        """
        Phases 2-3: dependency closure and dispositions. Reads only; the two writes the
        sweep used to make while planning (tightened LTM expiries, and lineage anchors with
        cleared source IDs) are recorded in the plan and made by `RetentionSweepApplier`.
        """
        expired_stm_rows = list(roots.expired_stm_rows)
        direct_expired_beliefs = set(roots.direct_expired_beliefs)
        direct_expired_episodes = set(roots.direct_expired_episodes)
        direct_expired_confs = set(roots.direct_expired_confs)
        expired_anchor_authors = dict(roots.expired_anchor_authors)
        expired_anchor_set = set(roots.expired_anchor_set)
        direct_expired_anchor_stm = set(roots.direct_expired_anchor_stm)
        direct_expired_anchor_traces = set(roots.direct_expired_anchor_traces)
        direct_expired_anchor_actions = set(roots.direct_expired_anchor_actions)
        direct_expired_anchor_confs = set(roots.direct_expired_anchor_confs)
        expired_ids: list[str] = []
        ltm_expiry_tightenings: list[tuple[str, str, str, str]] = []
        expired_stm_meta: dict[str, tuple[str | None, str, str]] = {}
        for r in expired_stm_rows:
            eid = str(r[0])
            expired_ids.append(eid)
            expired_stm_meta[eid] = (
                str(r[1]) if r[1] is not None else None,
                str(r[2]),
                str(r[3]),
            )
        expired_set = set(expired_ids)

        # Lookup static permission tiers for owner protection & LTM retention caps
        async with conn.execute(
            "SELECT person_id, permission_tier FROM persons"
        ) as cur:
            person_tiers: dict[str, PermissionTier] = {
                str(r[0]): PermissionTier(str(r[1])) for r in await cur.fetchall()
            }

        # C12a: goal / commitment filtering phase (owner-tier + untrusted-root stages)
        commitment_phase = _CommitmentRetentionPhase(
            select_ids=self._select_ids,
            collect_descendants=self._collect_descendants,
            person_tiers=person_tiers,
        )
        _tier_for = commitment_phase.tier_for

        descendants = (
            await self._collect_descendants(expired_ids)
            if expired_ids
            else {}
        )
        cand_stm_ids = (
            set(descendants.get("short_term_event", set()))
            | direct_expired_anchor_stm
        ) - expired_set
        cand_goal_ids = set(descendants.get("goal", set()))
        cand_action_ids = (
            set(descendants.get("action_record", set()))
            | direct_expired_anchor_actions
        )
        cand_conf_ids = (
            set(descendants.get("pending_confirmation", set()))
            | direct_expired_anchor_confs
        )
        cand_watch_ids = set(descendants.get("watch_item", set()))
        cand_reminder_ids = set(descendants.get("reminder", set()))
        cand_belief_ids = (
            set(descendants.get("belief_assertion", set())) | direct_expired_beliefs
        )
        cand_episode_ids = (
            set(descendants.get("ltm_episode", set())) | direct_expired_episodes
        )
        cand_trace_ids = (
            set(descendants.get("cognitive_trace", set()))
            | direct_expired_anchor_traces
        )

        if expired_set:
            cand_watch_ids |= await self._select_ids(
                conn,
                "SELECT watch_id FROM watch_items WHERE source_event_id IN ({ph})",
                expired_set,
            )
            cand_reminder_ids |= await self._select_ids(
                conn,
                "SELECT reminder_id FROM reminders WHERE source_event_id IN ({ph})",
                expired_set,
            )

        # Filter goals: preserve every goal owned by an OWNER or HOUSEHOLD user.
        wipe_goal_ids: set[str] = set()
        if cand_goal_ids:
            wipe_goal_ids |= await commitment_phase.unprotected_goals(
                conn, cand_goal_ids
            )

        if wipe_goal_ids:
            cand_action_ids |= await self._select_ids(
                conn,
                "SELECT action_id FROM action_records WHERE goal_id IN ({ph})",
                wipe_goal_ids,
            )
            cand_conf_ids |= await self._select_ids(
                conn,
                "SELECT confirmation_id FROM pending_confirmations "
                "WHERE goal_id IN ({ph})",
                wipe_goal_ids,
            )
            cand_watch_ids |= await self._select_ids(
                conn,
                "SELECT watch_id FROM watch_items WHERE source_goal_id IN ({ph})",
                wipe_goal_ids,
            )
            cand_reminder_ids |= await self._select_ids(
                conn,
                "SELECT reminder_id FROM reminders WHERE goal_id IN ({ph})",
                wipe_goal_ids,
            )
            cand_stm_ids |= (
                await self._select_ids(
                    conn,
                    "SELECT event_id FROM short_term_events "
                    "WHERE goal_id IN ({ph}) AND is_efference_copy = 1 "
                    "AND tombstoned_at IS NULL",
                    wipe_goal_ids,
                )
                - expired_set
            )

        # Filter action_records: preserve actions attached to OWNER/HOUSEHOLD goals.
        wipe_action_ids: set[str] = set()
        if cand_action_ids:
            wipe_action_ids |= await commitment_phase.unprotected_actions(
                conn, cand_action_ids
            )

        if wipe_action_ids:
            cand_conf_ids |= await self._select_ids(
                conn,
                "SELECT confirmation_id FROM pending_confirmations "
                "WHERE action_id IN ({ph})",
                wipe_action_ids,
            )

        # Filter pending_confirmations
        wipe_conf_ids: set[str] = set()
        if cand_conf_ids:
            wipe_conf_ids |= await commitment_phase.unprotected_confirmations(
                conn, cand_conf_ids
            )

        # Filter watch_items
        wipe_watch_ids: set[str] = set()
        if cand_watch_ids:
            wipe_watch_ids |= await commitment_phase.unprotected_watches(
                conn, cand_watch_ids
            )

        # Filter reminders
        wipe_reminder_ids: set[str] = set()
        if cand_reminder_ids:
            wipe_reminder_ids |= await commitment_phase.unprotected_reminders(
                conn, cand_reminder_ids
            )

        # Filter derived short_term_events (raw/derived efference copies inherit min(E(x))):
        # any efference copy derived from an expiring parent expires with it!
        wipe_stm_ids = set(expired_set)
        if cand_stm_ids:
            stm_meta: dict[str, tuple[bool, str, str | None, str | None, str, str]] = {}
            for batch in chunked(cand_stm_ids):
                ph = ",".join("?" for _ in batch)
                async with conn.execute(
                    f"""
                    SELECT event_id, is_efference_copy, retention_class,
                           goal_id, speaker_person_id, visibility_scope, event_timestamp
                    FROM short_term_events
                    WHERE event_id IN ({ph}) AND tombstoned_at IS NULL
                    """,
                    batch,
                ) as cur:
                    for eid, is_eff, ret_cls, gid, spk, vscope, ev_ts in (
                        await cur.fetchall()
                    ):
                        stm_meta[str(eid)] = (
                            bool(is_eff),
                            str(ret_cls or "derived"),
                            str(gid) if gid is not None else None,
                            str(spk) if spk is not None else None,
                            str(vscope),
                            str(ev_ts),
                        )

            stm_parents: dict[str, set[str]] = {}
            for batch in chunked(cand_stm_ids):
                ph = ",".join("?" for _ in batch)
                async with conn.execute(
                    f"""
                    SELECT child_id, parent_id
                    FROM derivation_edges
                    WHERE child_id IN ({ph}) AND child_kind = 'short_term_event'
                    """,
                    batch,
                ) as cur:
                    for cid, pid in await cur.fetchall():
                        stm_parents.setdefault(str(cid), set()).add(str(pid))

            changed = True
            while changed:
                changed = False
                wipe_nodes_now = wipe_stm_ids | wipe_goal_ids | expired_anchor_set
                for eid, (is_eff, ret_cls, gid, spk, vscope, ev_ts) in stm_meta.items():
                    if eid in wipe_stm_ids or not is_eff:
                        continue
                    if ret_cls == "approved_ltm":
                        continue
                    parents = stm_parents.get(eid, set())
                    if (parents & wipe_nodes_now) or (
                        gid is not None and gid in wipe_goal_ids
                    ):
                        wipe_stm_ids.add(eid)
                        expired_stm_meta.setdefault(eid, (spk, vscope, ev_ts))
                        changed = True

        wipe_nodes = wipe_stm_ids | wipe_goal_ids | expired_anchor_set

        # Decision 1: Evaluate LTM beliefs & episodes against policy ceilings + anchors!
        anchors_needed: dict[str, list[tuple[str, str, datetime | None]]] = {}
        direct_surviving_edges: list[tuple[str, str, str, str]] = []

        async def _evaluate_ltm_table(
            table: str,
            pk_col: str,
            child_kind: str,
            cand_ids: set[str],
        ) -> set[str]:
            if not cand_ids:
                return set()
            wipe_ids: set[str] = set()
            rows_meta: dict[str, tuple[str, str | None]] = {}
            for batch in chunked(cand_ids):
                ph = ",".join("?" for _ in batch)
                async with conn.execute(
                    f"""
                    SELECT {pk_col}, retention_class, content_expires_at
                    FROM {table}
                    WHERE {pk_col} IN ({ph}) AND tombstoned_at IS NULL
                    """,
                    batch,
                ) as cur:
                    for rid, ret_cls, exp_iso in await cur.fetchall():
                        rows_meta[str(rid)] = (
                            str(ret_cls or "approved_ltm"),
                            str(exp_iso) if exp_iso is not None else None,
                        )

            if not rows_meta:
                return set()

            # Collect source ancestors for every candidate LTM row
            ltm_sources: dict[str, set[str]] = {}
            all_source_ids: set[str] = set()
            for rid in rows_meta:
                srcs = await self._collect_ltm_source_ancestors_in_tx(conn, rid)
                ltm_sources[rid] = srcs
                all_source_ids |= srcs

            # Fetch author + timestamp + expiry + efference/anchor flags for all ancestors
            # Tuple: (author_pid, vscope, ts_iso, exp_iso, is_efference, is_anchor)
            source_info: dict[
                str, tuple[str | None, str, str, str | None, bool, bool]
            ] = {}
            if all_source_ids:
                for batch in chunked(all_source_ids):
                    ph = ",".join("?" for _ in batch)
                    async with conn.execute(
                        f"""
                        SELECT event_id, speaker_person_id, visibility_scope,
                               event_timestamp, is_efference_copy, retention_expires_at
                        FROM short_term_events
                        WHERE event_id IN ({ph})
                        """,
                        batch,
                    ) as cur:
                        for eid, spk, vscope, ev_ts, is_eff, ret_exp in (
                            await cur.fetchall()
                        ):
                            spk_s = str(spk) if spk is not None else None
                            source_info[str(eid)] = (
                                spk_s,
                                str(vscope),
                                str(ev_ts),
                                str(ret_exp) if ret_exp is not None else None,
                                bool(is_eff) or spk_s == "self",
                                False,
                            )
                    async with conn.execute(
                        f"""
                        SELECT source_id, author_person_id, visibility_scope,
                               created_at, content_expires_at
                        FROM source_anchors
                        WHERE source_id IN ({ph})
                        """,
                        batch,
                    ) as cur:
                        for sid, auth, vscope, c_at, c_exp in await cur.fetchall():
                            auth_s = str(auth) if auth is not None else None
                            source_info[str(sid)] = (
                                auth_s,
                                str(vscope),
                                str(c_at),
                                str(c_exp) if c_exp is not None else None,
                                auth_s == "self",
                                True,
                            )

            for rid, (ret_cls, own_exp_iso) in rows_meta.items():
                srcs = ltm_sources.get(rid, set())
                deadlines: list[datetime] = []
                own_exp_dt = (
                    datetime.fromisoformat(own_exp_iso)
                    if own_exp_iso is not None
                    else None
                )
                if own_exp_dt is not None:
                    deadlines.append(own_exp_dt)

                non_efference_srcs = [
                    sid
                    for sid in srcs
                    if sid in source_info and not source_info[sid][4]
                ]
                efference_srcs = [
                    sid
                    for sid in srcs
                    if sid in source_info and source_info[sid][4]
                ]

                if ret_cls != "approved_ltm":
                    # Non-approved derived assertions/episodes expire with parents
                    if srcs & wipe_nodes:
                        deadlines.append(now_dt)
                else:
                    # Approved LTM: enforce earliest policy cap across human/anchor
                    # ancestors, skipping AI efference ("self") rows whenever at least
                    # one non-efference human or source_anchor ancestor exists (HIGH-2).
                    if non_efference_srcs:
                        for sid in non_efference_srcs:
                            author_pid, _vscope, src_ts_iso, _exp_iso, _ie, _ia = (
                                source_info[sid]
                            )
                            src_dt = datetime.fromisoformat(src_ts_iso)
                            tier = _tier_for(author_pid)
                            cap_dt = self._compute_ltm_retention_expiry(src_dt, tier)
                            if cap_dt is not None:
                                deadlines.append(cap_dt)
                    else:
                        # Fallback ONLY when zero non-efference/anchor ancestors exist:
                        # respect efference row's own retention_expires_at conservatively
                        # instead of misclassifying "self" as UNTRUSTED 1-day.
                        for sid in efference_srcs:
                            _auth, _vscope, _src_ts, eff_exp_iso, _ie, _ia = (
                                source_info[sid]
                            )
                            if eff_exp_iso is not None:
                                deadlines.append(datetime.fromisoformat(eff_exp_iso))
                            elif sid in wipe_stm_ids:
                                deadlines.append(now_dt)

                eff_exp_dt = min(deadlines) if deadlines else None
                if eff_exp_dt is not None and eff_exp_dt <= now_dt:
                    wipe_ids.add(rid)
                else:
                    # Survives! Tighten stored content_expires_at if policy ceiling is tighter
                    if eff_exp_dt is not None and (
                        own_exp_dt is None or eff_exp_dt < own_exp_dt
                    ):
                        ltm_expiry_tightenings.append(
                            (table, pk_col, rid, to_utc_iso(eff_exp_dt))
                        )
                    # Create/keep content-free anchor for expiring human ancestors,
                    # and preserve direct edges if an intermediate efference expires.
                    if non_efference_srcs:
                        non_eff_set = set(non_efference_srcs)
                        for sid in non_eff_set & wipe_stm_ids:
                            anchors_needed.setdefault(sid, []).append(
                                (rid, child_kind, eff_exp_dt)
                            )
                        if set(efference_srcs) & wipe_stm_ids:
                            for anc_id in non_eff_set - wipe_stm_ids:
                                parent_kind = (
                                    "source_anchor"
                                    if source_info[anc_id][5]
                                    else "short_term_event"
                                )
                                direct_surviving_edges.append(
                                    (anc_id, parent_kind, rid, child_kind)
                                )
                    else:
                        for sid in set(efference_srcs) & wipe_stm_ids:
                            anchors_needed.setdefault(sid, []).append(
                                (rid, child_kind, eff_exp_dt)
                            )
            return wipe_ids

        wipe_belief_ids = await _evaluate_ltm_table(
            "belief_assertions", "assertion_id", "belief_assertion", cand_belief_ids
        )
        wipe_episode_ids = await _evaluate_ltm_table(
            "ltm_episodes", "episode_summary_id", "ltm_episode", cand_episode_ids
        )

        # H3: Cascade expiring LTM rows (wipe_belief_ids | wipe_episode_ids) to fixed
        # point across derivation_edges into derived STM efference copies (strictly
        # is_efference_copy=1 AND retention_class != 'approved_ltm' — NEVER wiping
        # unrelated human STM turns!), derived LTM beliefs/episodes, non-protected
        # goals/actions/confirmations/watches/reminders, and traces BEFORE computing
        # anchors_needed, wiping rows, and GC'ing orphan source_anchors.
        if wipe_belief_ids or wipe_episode_ids:
            cascade_wiped_nodes: set[str] = set(wipe_belief_ids) | set(wipe_episode_ids)
            cascade_expanded: set[str] = set()
            cascade_fk_goals_expanded: set[str] = set()
            cascade_fk_actions_expanded: set[str] = set()
            cascade_fk_stm_expanded: set[str] = set()

            while True:
                frontier = cascade_wiped_nodes - cascade_expanded
                if not frontier:
                    break
                cascade_expanded |= frontier

                step_stm: set[str] = set()
                step_beliefs: set[str] = set()
                step_episodes: set[str] = set()
                step_goals: set[str] = set()
                step_actions: set[str] = set()
                step_confs: set[str] = set()
                step_watches: set[str] = set()
                step_reminders: set[str] = set()

                for batch in chunked(frontier):
                    ph = ",".join("?" for _ in batch)
                    async with conn.execute(
                        f"""
                        SELECT child_id, child_kind
                        FROM derivation_edges
                        WHERE parent_id IN ({ph})
                        """,
                        batch,
                    ) as cur:
                        for child_id, child_kind in await cur.fetchall():
                            cid = str(child_id)
                            ck = str(child_kind)
                            if ck == "short_term_event":
                                step_stm.add(cid)
                            elif ck == "belief_assertion":
                                step_beliefs.add(cid)
                            elif ck == "ltm_episode":
                                step_episodes.add(cid)
                            elif ck == "goal":
                                step_goals.add(cid)
                            elif ck == "action_record":
                                step_actions.add(cid)
                            elif ck == "pending_confirmation":
                                step_confs.add(cid)
                            elif ck == "watch_item":
                                step_watches.add(cid)
                            elif ck == "reminder":
                                step_reminders.add(cid)
                            elif ck == "cognitive_trace":
                                cand_trace_ids.add(cid)

                # Derived STM efference copies ONLY (never human turns or approved_ltm!)
                stm_to_check = step_stm - cascade_wiped_nodes
                if stm_to_check:
                    for batch in chunked(stm_to_check):
                        ph = ",".join("?" for _ in batch)
                        async with conn.execute(
                            f"""
                            SELECT event_id, is_efference_copy, retention_class,
                                   speaker_person_id, visibility_scope, event_timestamp
                            FROM short_term_events
                            WHERE event_id IN ({ph}) AND tombstoned_at IS NULL
                            """,
                            batch,
                        ) as cur:
                            for eid, is_eff, ret_cls, spk, vscope, ev_ts in (
                                await cur.fetchall()
                            ):
                                if not bool(is_eff):
                                    continue
                                if str(ret_cls or "derived") == "approved_ltm":
                                    continue
                                eid_s = str(eid)
                                wipe_stm_ids.add(eid_s)
                                expired_stm_meta.setdefault(
                                    eid_s,
                                    (
                                        str(spk) if spk is not None else None,
                                        str(vscope),
                                        str(ev_ts),
                                    ),
                                )
                                cascade_wiped_nodes.add(eid_s)

                # Derived LTM beliefs & episodes (cannot outlive expiring LTM parents)
                belief_to_check = step_beliefs - cascade_wiped_nodes
                if belief_to_check:
                    live_b = await self._select_ids(
                        conn,
                        "SELECT assertion_id FROM belief_assertions "
                        "WHERE assertion_id IN ({ph}) AND tombstoned_at IS NULL",
                        belief_to_check,
                    )
                    wipe_belief_ids |= live_b
                    cascade_wiped_nodes |= live_b

                episode_to_check = step_episodes - cascade_wiped_nodes
                if episode_to_check:
                    live_ep = await self._select_ids(
                        conn,
                        "SELECT episode_summary_id FROM ltm_episodes "
                        "WHERE episode_summary_id IN ({ph}) AND tombstoned_at IS NULL",
                        episode_to_check,
                    )
                    wipe_episode_ids |= live_ep
                    cascade_wiped_nodes |= live_ep

                # Non-protected goals (preserve OWNER/HOUSEHOLD goals!)
                cand_goal_ids |= step_goals
                goal_to_check = step_goals - cascade_wiped_nodes
                if goal_to_check:
                    step_wiped = await commitment_phase.unprotected_goals(
                        conn, goal_to_check
                    )
                    wipe_goal_ids |= step_wiped
                    cascade_wiped_nodes |= step_wiped

                # Expand FK children of newly wiped cascade goals
                unexpanded_goals = (
                    wipe_goal_ids & cascade_wiped_nodes
                ) - cascade_fk_goals_expanded
                if unexpanded_goals:
                    cascade_fk_goals_expanded |= unexpanded_goals
                    step_actions |= await self._select_ids(
                        conn,
                        "SELECT action_id FROM action_records WHERE goal_id IN ({ph})",
                        unexpanded_goals,
                    )
                    step_confs |= await self._select_ids(
                        conn,
                        "SELECT confirmation_id FROM pending_confirmations "
                        "WHERE goal_id IN ({ph})",
                        unexpanded_goals,
                    )
                    step_watches |= await self._select_ids(
                        conn,
                        "SELECT watch_id FROM watch_items "
                        "WHERE source_goal_id IN ({ph})",
                        unexpanded_goals,
                    )
                    step_reminders |= await self._select_ids(
                        conn,
                        "SELECT reminder_id FROM reminders WHERE goal_id IN ({ph})",
                        unexpanded_goals,
                    )
                    for batch in chunked(unexpanded_goals):
                        ph = ",".join("?" for _ in batch)
                        async with conn.execute(
                            f"""
                            SELECT event_id, retention_class, speaker_person_id,
                                   visibility_scope, event_timestamp
                            FROM short_term_events
                            WHERE goal_id IN ({ph})
                              AND is_efference_copy = 1
                              AND tombstoned_at IS NULL
                            """,
                            batch,
                        ) as cur:
                            for eid, ret_cls, spk, vscope, ev_ts in (
                                await cur.fetchall()
                            ):
                                if str(ret_cls or "derived") == "approved_ltm":
                                    continue
                                eid_s = str(eid)
                                wipe_stm_ids.add(eid_s)
                                expired_stm_meta.setdefault(
                                    eid_s,
                                    (
                                        str(spk) if spk is not None else None,
                                        str(vscope),
                                        str(ev_ts),
                                    ),
                                )
                                cascade_wiped_nodes.add(eid_s)

                # Expand FK children of newly wiped cascade STM events
                unexpanded_stm = (
                    wipe_stm_ids & cascade_wiped_nodes
                ) - cascade_fk_stm_expanded
                if unexpanded_stm:
                    cascade_fk_stm_expanded |= unexpanded_stm
                    step_watches |= await self._select_ids(
                        conn,
                        "SELECT watch_id FROM watch_items "
                        "WHERE source_event_id IN ({ph})",
                        unexpanded_stm,
                    )
                    step_reminders |= await self._select_ids(
                        conn,
                        "SELECT reminder_id FROM reminders "
                        "WHERE source_event_id IN ({ph})",
                        unexpanded_stm,
                    )

                # Non-protected actions
                cand_action_ids |= step_actions
                action_to_check = step_actions - cascade_wiped_nodes
                if action_to_check:
                    step_wiped = await commitment_phase.unprotected_actions(
                        conn, action_to_check
                    )
                    wipe_action_ids |= step_wiped
                    cascade_wiped_nodes |= step_wiped

                unexpanded_actions = (
                    wipe_action_ids & cascade_wiped_nodes
                ) - cascade_fk_actions_expanded
                if unexpanded_actions:
                    cascade_fk_actions_expanded |= unexpanded_actions
                    step_confs |= await self._select_ids(
                        conn,
                        "SELECT confirmation_id FROM pending_confirmations "
                        "WHERE action_id IN ({ph})",
                        unexpanded_actions,
                    )

                # Non-protected confirmations
                cand_conf_ids |= step_confs
                conf_to_check = step_confs - wipe_conf_ids
                if conf_to_check:
                    wipe_conf_ids |= await commitment_phase.unprotected_confirmations(
                        conn, conf_to_check
                    )

                # Non-protected watch_items
                cand_watch_ids |= step_watches
                watch_to_check = step_watches - cascade_wiped_nodes
                if watch_to_check:
                    step_wiped = await commitment_phase.unprotected_watches(
                        conn, watch_to_check
                    )
                    wipe_watch_ids |= step_wiped
                    cascade_wiped_nodes |= step_wiped

                # Non-protected reminders
                cand_reminder_ids |= step_reminders
                rem_to_check = step_reminders - cascade_wiped_nodes
                if rem_to_check:
                    step_wiped = await commitment_phase.unprotected_reminders(
                        conn, rem_to_check
                    )
                    wipe_reminder_ids |= step_wiped
                    cascade_wiped_nodes |= step_wiped

        # M2-P2 (C10.3): Untrusted/guest/expired-anchor action & confirmation sweep,
        # plus unconditional cleanup of expired pending_confirmations (expires_at <= now).
        # H1-P3 (C3): untrusted-derived goals are wiped or redacted in the same stage.
        untrusted_stage = await commitment_phase.untrusted_root_stage(
            conn,
            expired_stm_rows=expired_stm_rows,
            expired_set=expired_set,
            wipe_stm_ids=wipe_stm_ids,
            expired_anchor_authors=expired_anchor_authors,
            wipe_belief_ids=wipe_belief_ids,
            wipe_episode_ids=wipe_episode_ids,
            cand_action_ids=cand_action_ids,
            cand_conf_ids=cand_conf_ids,
            direct_expired_anchor_actions=direct_expired_anchor_actions,
            direct_expired_confs=direct_expired_confs,
            direct_expired_anchor_confs=direct_expired_anchor_confs,
            wipe_action_ids=wipe_action_ids,
            wipe_conf_ids=wipe_conf_ids,
            wipe_goal_ids=wipe_goal_ids,
            wipe_watch_ids=wipe_watch_ids,
            wipe_reminder_ids=wipe_reminder_ids,
        )
        wipe_action_ids = untrusted_stage.wipe_action_ids
        wipe_conf_ids = untrusted_stage.wipe_conf_ids
        redact_action_ids = untrusted_stage.redact_action_ids
        cand_trace_ids |= untrusted_stage.extra_trace_ids
        wipe_goal_ids |= untrusted_stage.wipe_goal_ids
        redact_goal_ids = untrusted_stage.redact_goal_ids
        untrusted_nodes = untrusted_stage.untrusted_nodes
        wipe_stm_ids |= untrusted_stage.wipe_efference_ids
        wipe_watch_ids = untrusted_stage.wipe_watch_ids
        wipe_reminder_ids = untrusted_stage.wipe_reminder_ids

        # Prune any anchors/edges that pointed to LTM/commitment children later wiped
        # by the LTM expiry cascade, and refresh wipe_nodes for trace evaluation.
        wiped_non_trace = (
            wipe_stm_ids
            | wipe_goal_ids
            | wipe_action_ids
            | wipe_watch_ids
            | wipe_reminder_ids
            | wipe_belief_ids
            | wipe_episode_ids
        )
        if anchors_needed:
            pruned_anchors: dict[str, list[tuple[str, str, datetime | None]]] = {}
            for src_id, children in anchors_needed.items():
                kept = [entry for entry in children if entry[0] not in wiped_non_trace]
                if kept:
                    pruned_anchors[src_id] = kept
            anchors_needed = pruned_anchors
        if direct_surviving_edges:
            direct_surviving_edges = [
                edge
                for edge in direct_surviving_edges
                if edge[0] not in wiped_non_trace and edge[2] not in wiped_non_trace
            ]
        wipe_nodes = wiped_non_trace | expired_anchor_set

        # HIGH-3: Anchor surviving protected commitments (reminders, watch_items, goals)
        # before wiping expiring raw STM rows and clear reminders/watch_items.source_event_id
        # so claim_reminder_due & restart recovery are never bricked by expired STM.
        clear_reminder_source_ids: set[str] = set()
        clear_watch_source_ids: set[str] = set()
        if wipe_stm_ids:
            for batch in chunked(wipe_stm_ids):
                ph = ",".join("?" for _ in batch)
                async with conn.execute(
                    f"""
                    SELECT reminder_id, source_event_id
                    FROM reminders
                    WHERE source_event_id IN ({ph}) AND tombstoned_at IS NULL
                    """,
                    batch,
                ) as cur:
                    for rem_id, src_ev_id in await cur.fetchall():
                        rid_s = str(rem_id)
                        if rid_s not in wipe_reminder_ids:
                            clear_reminder_source_ids.add(rid_s)
                            anchors_needed.setdefault(str(src_ev_id), []).append(
                                (rid_s, "reminder", None)
                            )
                async with conn.execute(
                    f"""
                    SELECT watch_id, source_event_id
                    FROM watch_items
                    WHERE source_event_id IN ({ph}) AND tombstoned_at IS NULL
                    """,
                    batch,
                ) as cur:
                    for watch_id, src_ev_id in await cur.fetchall():
                        wid_s = str(watch_id)
                        if wid_s not in wipe_watch_ids:
                            clear_watch_source_ids.add(wid_s)
                            anchors_needed.setdefault(str(src_ev_id), []).append(
                                (wid_s, "watch_item", None)
                            )

            for child_kind, surv_cands, table, pk_col in (
                ("reminder", cand_reminder_ids - wipe_reminder_ids, "reminders", "reminder_id"),
                ("watch_item", cand_watch_ids - wipe_watch_ids, "watch_items", "watch_id"),
                ("goal", cand_goal_ids - wipe_goal_ids, "goals", "goal_id"),
            ):
                if not surv_cands:
                    continue
                live_surv = await self._select_ids(
                    conn,
                    f"SELECT {pk_col} FROM {table} "
                    f"WHERE {pk_col} IN ({{ph}}) AND tombstoned_at IS NULL",
                    surv_cands,
                )
                if not live_surv:
                    continue
                for batch in chunked(live_surv):
                    ph = ",".join("?" for _ in batch)
                    async with conn.execute(
                        f"""
                        SELECT parent_id, child_id
                        FROM derivation_edges
                        WHERE child_id IN ({ph})
                          AND child_kind = ?
                          AND parent_kind = 'short_term_event'
                        """,
                        [*batch, child_kind],
                    ) as cur:
                        for pid, cid in await cur.fetchall():
                            pid_s = str(pid)
                            if pid_s not in wipe_stm_ids:
                                continue
                            # H1-P3 (C3): a redacted goal keeps no lineage to the
                            # expiring untrusted material it was redacted for.
                            if (
                                child_kind == "goal"
                                and str(cid) in redact_goal_ids
                                and pid_s in untrusted_nodes
                            ):
                                continue
                            anchors_needed.setdefault(pid_s, []).append(
                                (str(cid), child_kind, None)
                            )

        # Collect cognitive_traces referencing wiped STM/LTM/watch/goal/anchor rows
        # (prompt exposure NEVER cascades back to goals/reminders/events!)
        wipe_trace_ids: set[str] = set(direct_expired_anchor_traces)
        if wipe_stm_ids:
            wipe_trace_ids |= await self._select_ids(
                conn,
                "SELECT trace_row_id FROM cognitive_traces "
                "WHERE tombstoned_at IS NULL AND event_id IN ({ph})",
                wipe_stm_ids,
            )
        wiped_context_ids = (
            wipe_stm_ids
            | wipe_goal_ids
            | wipe_belief_ids
            | wipe_episode_ids
            | wipe_watch_ids
            | expired_anchor_set
        )
        if wiped_context_ids:
            wipe_trace_ids |= await self._select_ids(
                conn,
                "SELECT trace_row_id FROM trace_context_events "
                "WHERE context_event_id IN ({ph})",
                wiped_context_ids,
            )
        if cand_trace_ids:
            tr_parents: dict[str, set[str]] = {}
            for batch in chunked(cand_trace_ids):
                ph = ",".join("?" for _ in batch)
                async with conn.execute(
                    f"""
                    SELECT child_id, parent_id
                    FROM derivation_edges
                    WHERE child_id IN ({ph}) AND child_kind = 'cognitive_trace'
                    """,
                    batch,
                ) as cur_tp:
                    for cid, pid in await cur_tp.fetchall():
                        tr_parents.setdefault(str(cid), set()).add(str(pid))
            for tid in cand_trace_ids:
                parents = tr_parents.get(tid, set())
                if parents & wipe_nodes:
                    wipe_trace_ids.add(tid)

        all_wiped = (
            wipe_stm_ids
            | wipe_goal_ids
            | wipe_action_ids
            | wipe_conf_ids
            | wipe_watch_ids
            | wipe_reminder_ids
            | wipe_belief_ids
            | wipe_episode_ids
            | wipe_trace_ids
        )
        # Surviving source_anchors written for retained approved_ltm or protected
        # commitments remain valid lineage roots for post-Day-90 re-consolidation and
        # explicit forgetting; their raw STM rows are tombstoned in SQLite and evicted
        # from RAM, while _purge_fence blocks truly erased IDs and GC'd orphan anchors.
        surviving_anchor_ids = set(anchors_needed.keys())

        return SweepPlan(
            tx=tx,
            now_dt=now_dt,
            now_iso=now_iso,
            expired_ids=tuple(expired_ids),
            ltm_expiry_tightenings=tuple(ltm_expiry_tightenings),
            direct_surviving_edges=tuple(direct_surviving_edges),
            anchors_needed={k: tuple(v) for k, v in anchors_needed.items()},
            expired_stm_meta=dict(expired_stm_meta),
            clear_reminder_source_ids=frozenset(clear_reminder_source_ids),
            clear_watch_source_ids=frozenset(clear_watch_source_ids),
            wipe_stm_ids=frozenset(wipe_stm_ids),
            wipe_goal_ids=frozenset(wipe_goal_ids),
            redact_goal_ids=frozenset(redact_goal_ids),
            wipe_action_ids=frozenset(wipe_action_ids),
            redact_action_ids=frozenset(redact_action_ids),
            wipe_conf_ids=frozenset(wipe_conf_ids),
            wipe_watch_ids=frozenset(wipe_watch_ids),
            wipe_reminder_ids=frozenset(wipe_reminder_ids),
            wipe_belief_ids=frozenset(wipe_belief_ids),
            wipe_episode_ids=frozenset(wipe_episode_ids),
            wipe_trace_ids=frozenset(wipe_trace_ids),
            wiped_context_ids=frozenset(wiped_context_ids),
            untrusted_nodes=frozenset(untrusted_nodes),
            expired_anchor_set=frozenset(expired_anchor_set),
            all_wiped=frozenset(all_wiped),
            surviving_anchor_ids=frozenset(surviving_anchor_ids),
        )


class RetentionSweepApplier:
    """Phase 4 of the retention sweep: every write, in the original order."""

    def __init__(
        self,
        *,
        select_ids: Callable[[aiosqlite.Connection, str, set[str]], Awaitable[set[str]]],
        wipe: Callable[[aiosqlite.Connection, str, set[str], list[str]], Awaitable[int]],
        upsert_source_anchor: Callable[[aiosqlite.Connection, SourceAnchor], Awaitable[None]],
        gc_orphan_source_anchors: Callable[..., Awaitable[tuple[int, int]]],
    ) -> None:
        self._select_ids = select_ids
        self._wipe = wipe
        self._upsert_source_anchor = upsert_source_anchor
        self._gc_orphan_source_anchors = gc_orphan_source_anchors

    async def _redact_untrusted_goals_in_tx(
        self,
        conn: aiosqlite.Connection,
        goal_ids: set[str],
        *,
        untrusted_nodes: set[str],
        wiped_ids: set[str],
        now_iso: str,
    ) -> int:
        """
        H1-P3 (C3): redact live goals derived from expiring untrusted material that an
        independent clean commitment still refers to. The summary, preapproved actions and
        frozen grants are removed and the lineage edges from the untrusted material severed.
        The label keeps its taint and expiry, minus source ids wiped by this sweep. The version
        is bumped, so a writer holding the old copy cannot CAS the summary back and grants
        bound to the old version stay unusable; an `awaiting_worker` goal returns to `active`
        (R-WK1), since its worker's completion can no longer match the version.
        """
        redacted = 0
        for gid in sorted(goal_ids):
            async with conn.execute(
                "SELECT label_json FROM goals WHERE goal_id = ? AND tombstoned_at IS NULL",
                (gid,),
            ) as cur:
                row = await cur.fetchone()
            if row is None:
                continue
            label_json = row[0]
            if label_json is not None:
                try:
                    label_data = json.loads(label_json)
                except (json.JSONDecodeError, TypeError):
                    label_data = None
                if isinstance(label_data, dict) and isinstance(label_data.get("source_ids"), list):
                    label_data["source_ids"] = [
                        sid for sid in label_data["source_ids"] if str(sid) not in wiped_ids
                    ]
                    label_json = json.dumps(label_data, default=str)
            async with conn.execute(
                """
                UPDATE goals
                SET summary = '', preapproved_actions_json = '[]', label_json = ?,
                    goal_version = goal_version + 1,
                    status = CASE WHEN status = 'awaiting_worker' THEN 'active' ELSE status END,
                    updated_at = ?
                WHERE goal_id = ? AND tombstoned_at IS NULL
                """,
                (label_json, now_iso, gid),
            ) as cur:
                redacted += max(cur.rowcount, 0)
        await self._wipe(
            conn, "DELETE FROM preapproved_grants WHERE goal_id IN ({ph})", goal_ids, []
        )
        if untrusted_nodes:
            half_chunk = SQL_CHUNK_SIZE // 2
            for p_batch in chunked(untrusted_nodes, size=half_chunk):
                ph_p = ",".join("?" for _ in p_batch)
                for c_batch in chunked(goal_ids, size=half_chunk):
                    ph_c = ",".join("?" for _ in c_batch)
                    await conn.execute(
                        f"""
                        DELETE FROM derivation_edges
                        WHERE parent_id IN ({ph_p})
                          AND child_id IN ({ph_c})
                          AND child_kind = 'goal'
                        """,
                        [*p_batch, *c_batch],
                    )
        return redacted

    async def _cancel_orphaned_confirmation_goals_in_tx(
        self, conn: aiosqlite.Connection, goal_ids: set[str], *, now_iso: str
    ) -> set[str]:
        """
        H1-P3 (C3): a live `awaiting_confirmation` goal whose pending confirmations this sweep
        deleted, leaving none, is cancelled with a version bump. This matches the runtime
        confirmation-expiry rule (`GoalManager.sweep_expired_confirmations`): the authority the
        goal was waiting on is no longer evidenced, and nothing is reopened automatically.
        """
        waiting = await self._select_ids(
            conn,
            "SELECT goal_id FROM goals WHERE goal_id IN ({ph}) "
            "AND status = 'awaiting_confirmation' AND tombstoned_at IS NULL",
            goal_ids,
        )
        if not waiting:
            return set()
        orphaned = waiting - await self._select_ids(
            conn,
            "SELECT goal_id FROM pending_confirmations WHERE goal_id IN ({ph})",
            waiting,
        )
        if orphaned:
            await self._wipe(
                conn,
                """
                UPDATE goals
                SET status = 'cancelled', goal_version = goal_version + 1, updated_at = ?
                WHERE goal_id IN ({ph})
                  AND status = 'awaiting_confirmation'
                  AND tombstoned_at IS NULL
                """,
                orphaned,
                [now_iso],
            )
        return orphaned

    async def apply(self, conn: aiosqlite.Connection, plan: SweepPlan) -> SweepApplyResult:
        """
        Phase 4: apply a validated plan. The caller has already fenced `plan.all_wiped`
        less the surviving anchors; it fences the orphan anchors this removes.
        """
        plan.tx.check(conn)
        now_dt = plan.now_dt
        now_iso = plan.now_iso
        anchors_needed = plan.anchors_needed
        expired_stm_meta = plan.expired_stm_meta
        direct_surviving_edges = plan.direct_surviving_edges
        clear_reminder_source_ids = set(plan.clear_reminder_source_ids)
        clear_watch_source_ids = set(plan.clear_watch_source_ids)
        wipe_stm_ids = set(plan.wipe_stm_ids)
        wipe_goal_ids = set(plan.wipe_goal_ids)
        redact_goal_ids = set(plan.redact_goal_ids)
        wipe_action_ids = set(plan.wipe_action_ids)
        redact_action_ids = set(plan.redact_action_ids)
        wipe_conf_ids = set(plan.wipe_conf_ids)
        wipe_watch_ids = set(plan.wipe_watch_ids)
        wipe_reminder_ids = set(plan.wipe_reminder_ids)
        wipe_belief_ids = set(plan.wipe_belief_ids)
        wipe_episode_ids = set(plan.wipe_episode_ids)
        wipe_trace_ids = set(plan.wipe_trace_ids)
        wiped_context_ids = set(plan.wiped_context_ids)
        untrusted_nodes = set(plan.untrusted_nodes)
        expired_anchor_set = set(plan.expired_anchor_set)
        all_wiped = set(plan.all_wiped)
        actions_redacted_stubs = 0
        goals_redacted = 0
        goals_reconciled = 0
        changed_goal_ids: set[str] = set()
        traces_purged = 0
        anchors_removed = 0
        edges_deleted = 0
        gc_removed_anchors: set[str] = set()

        # Writes the planning phase used to make in place, in their original order. Nothing
        # the planner reads after them depends on them (refactor plan C12): planning reads
        # LTM rows only by ID and `tombstoned_at`, and trace lineage only through
        # `cognitive_trace` edges, which these writes never add.
        for table, pk_col, rid, expires_iso in plan.ltm_expiry_tightenings:
            await conn.execute(
                f"UPDATE {table} SET content_expires_at = ? "
                f"WHERE {pk_col} = ? AND tombstoned_at IS NULL",
                (expires_iso, rid),
            )

        for anc_id, anc_kind, child_id, child_kind in direct_surviving_edges:
            await conn.execute(
                """
                INSERT OR IGNORE INTO derivation_edges (
                    parent_id, parent_kind, child_id, child_kind, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (anc_id, anc_kind, child_id, child_kind, now_iso),
            )

        # Write content-free source_anchors and preserve anchor -> surviving edges
        for src_id, surviving_children in anchors_needed.items():
            meta = expired_stm_meta.get(src_id)
            if meta is None:
                async with conn.execute(
                    """
                    SELECT speaker_person_id, visibility_scope, event_timestamp
                    FROM short_term_events
                    WHERE event_id = ?
                    """,
                    (src_id,),
                ) as cur:
                    srow = await cur.fetchone()
                if srow is None:
                    continue
                meta = (
                    str(srow[0]) if srow[0] is not None else None,
                    str(srow[1]),
                    str(srow[2]),
                )
            author_pid, vscope, ev_ts = meta
            has_ltm_child = any(
                ck in ("belief_assertion", "ltm_episode")
                for _, ck, _ in surviving_children
            )
            anchor_ret_class: RetentionClass = (
                "approved_ltm" if has_ltm_child else "derived"
            )
            child_exps = [exp for _, _, exp in surviving_children if exp is not None]
            anchor_exp_iso = to_utc_iso(min(child_exps)) if child_exps else None
            await self._upsert_source_anchor(
                conn,
                SourceAnchor(
                    source_id=src_id,
                    author_person_id=author_pid,
                    visibility_scope=vscope,
                    retention_class=anchor_ret_class,
                    created_at=ev_ts,
                    content_expires_at=anchor_exp_iso,
                ),
            )
            seen_edges: set[tuple[str, str]] = set()
            for child_id, child_kind, _ in surviving_children:
                edge_key = (child_id, child_kind)
                if edge_key in seen_edges:
                    continue
                seen_edges.add(edge_key)
                await conn.execute(
                    """
                    INSERT OR IGNORE INTO derivation_edges (
                        parent_id, parent_kind, child_id, child_kind, created_at
                    ) VALUES (?, 'source_anchor', ?, ?, ?)
                    """,
                    (src_id, child_id, child_kind, now_iso),
                )

        if clear_reminder_source_ids:
            await self._wipe(
                conn,
                "UPDATE reminders SET source_event_id = NULL "
                "WHERE reminder_id IN ({ph}) AND tombstoned_at IS NULL",
                clear_reminder_source_ids,
                [],
            )
        if clear_watch_source_ids:
            await self._wipe(
                conn,
                "UPDATE watch_items SET source_event_id = NULL "
                "WHERE watch_id IN ({ph}) AND tombstoned_at IS NULL",
                clear_watch_source_ids,
                [],
            )

        # P6-MED-1: Strip retention-expired STM source_ids and expired raw
        # content_expires_at from ALL surviving watch_items.label_json rows in SQLite
        # (whether linked via source_event_id, source_goal_id, or derivation_edges)
        # so post-Day-91 live & post-restart watch replies remain valid & persistable!
        if wipe_stm_ids:
            async with conn.execute(
                """
                SELECT watch_id, label_json, expires_at
                FROM watch_items
                WHERE tombstoned_at IS NULL
                  AND label_json IS NOT NULL
                """
            ) as cur_wl:
                watch_label_rows = await cur_wl.fetchall()
            for wid, lbl_json, w_exp in watch_label_rows:
                if str(wid) in wipe_watch_ids:
                    continue
                try:
                    lbl_data = json.loads(lbl_json)
                except (json.JSONDecodeError, TypeError):
                    continue
                if not isinstance(lbl_data, dict):
                    continue
                orig_srcs = lbl_data.get("source_ids")
                had_wiped_src = isinstance(orig_srcs, list) and any(
                    str(s) in wipe_stm_ids for s in orig_srcs
                )
                if not had_wiped_src and str(wid) not in clear_watch_source_ids:
                    continue
                changed = False
                if isinstance(orig_srcs, list):
                    kept_srcs = [
                        s for s in orig_srcs if str(s) not in wipe_stm_ids
                    ]
                    if kept_srcs != orig_srcs:
                        lbl_data["source_ids"] = kept_srcs
                        changed = True
                cur_exp = lbl_data.get("content_expires_at")
                if isinstance(cur_exp, str):
                    try:
                        exp_dt = datetime.fromisoformat(cur_exp)
                    except ValueError:
                        exp_dt = None
                    if exp_dt is not None and exp_dt <= now_dt:
                        lbl_data["content_expires_at"] = w_exp
                        changed = True
                if changed:
                    await conn.execute(
                        "UPDATE watch_items SET label_json = ? WHERE watch_id = ?",
                        (json.dumps(lbl_data, default=str), wid),
                    )

        stm_purged = await self._wipe(
            conn,
            """
            UPDATE short_term_events
            SET raw_content = '', parsed_json = NULL, trainable = 0, tombstoned_at = ?
            WHERE event_id IN ({ph}) AND tombstoned_at IS NULL
            """,
            wipe_stm_ids,
            [now_iso],
        )
        fts_deleted = await self._wipe(
            conn,
            "DELETE FROM short_term_events_fts WHERE event_id IN ({ph})",
            wipe_stm_ids,
            [],
        )
        goals_purged = await self._wipe(
            conn,
            """
            UPDATE goals
            SET summary = '', preapproved_actions_json = '[]', label_json = NULL,
                visibility_constraints_json = '["private:__none__"]',
                status = 'cancelled', tombstoned_at = ?, updated_at = ?
            WHERE goal_id IN ({ph}) AND tombstoned_at IS NULL
            """,
            wipe_goal_ids,
            [now_iso, now_iso],
        )
        if wipe_goal_ids:
            await self._wipe(
                conn,
                "DELETE FROM preapproved_grants WHERE goal_id IN ({ph})",
                wipe_goal_ids,
                [],
            )
            await self._wipe(
                conn,
                "DELETE FROM action_grant_claims WHERE goal_id IN ({ph})",
                wipe_goal_ids,
                [],
            )
        redact_goal_ids -= wipe_goal_ids
        if redact_goal_ids:
            goals_redacted = await self._redact_untrusted_goals_in_tx(
                conn,
                redact_goal_ids,
                untrusted_nodes=untrusted_nodes,
                wiped_ids=all_wiped,
                now_iso=now_iso,
            )
            changed_goal_ids |= redact_goal_ids
        if wipe_action_ids:
            await self._wipe(
                conn,
                "DELETE FROM action_grant_claims WHERE action_id IN ({ph})",
                wipe_action_ids,
                [],
            )
        actions_purged = await self._wipe(
            conn,
            """
            UPDATE action_records
            SET arguments_json = '{{}}', target_resource = NULL, receipt_summary = NULL,
                reconciliation_hint = NULL, consumed_grant_id = NULL,
                state = CASE
                    WHEN state IN ('proposed', 'authorized') THEN 'cancelled'
                    ELSE state
                END,
                tombstoned_at = ?, updated_at = ?
            WHERE action_id IN ({ph}) AND tombstoned_at IS NULL
            """,
            wipe_action_ids,
            [now_iso, now_iso],
        )
        if redact_action_ids:
            actions_redacted_stubs = await self._wipe(
                conn,
                """
                UPDATE action_records
                SET arguments_json = '{{}}', target_resource = NULL,
                    receipt_summary = NULL, reconciliation_hint = NULL,
                    redacted_reason = 'retention_expired_untrusted_args',
                    updated_at = ?
                WHERE action_id IN ({ph})
                  AND tombstoned_at IS NULL
                  AND redacted_reason IS NULL
                """,
                redact_action_ids,
                [now_iso],
            )
            if expired_anchor_set:
                half_chunk = SQL_CHUNK_SIZE // 2
                for p_batch in chunked(expired_anchor_set, size=half_chunk):
                    ph_p = ",".join("?" for _ in p_batch)
                    for c_batch in chunked(redact_action_ids, size=half_chunk):
                        ph_c = ",".join("?" for _ in c_batch)
                        async with conn.execute(
                            f"""
                            DELETE FROM derivation_edges
                            WHERE parent_id IN ({ph_p})
                              AND child_id IN ({ph_c})
                            """,
                            [*p_batch, *c_batch],
                        ) as cur_re:
                            edges_deleted += cur_re.rowcount
        conf_goal_ids: set[str] = set()
        if wipe_conf_ids:
            conf_goal_ids = await self._select_ids(
                conn,
                "SELECT goal_id FROM pending_confirmations "
                "WHERE confirmation_id IN ({ph})",
                wipe_conf_ids,
            )
        confs_del = await self._wipe(
            conn,
            "DELETE FROM pending_confirmations WHERE confirmation_id IN ({ph})",
            wipe_conf_ids,
            [],
        )
        reconcile_goal_ids = conf_goal_ids - wipe_goal_ids
        if reconcile_goal_ids:
            reconciled = await self._cancel_orphaned_confirmation_goals_in_tx(
                conn, reconcile_goal_ids, now_iso=now_iso
            )
            goals_reconciled = len(reconciled)
            changed_goal_ids |= reconciled
        watch_purged = await self._wipe(
            conn,
            """
            UPDATE watch_items
            SET description = '', match_hints_json = '[]', label_json = NULL,
                tombstoned_at = ?
            WHERE watch_id IN ({ph}) AND tombstoned_at IS NULL
            """,
            wipe_watch_ids,
            [now_iso],
        )
        reminders_purged = await self._wipe(
            conn,
            """
            UPDATE reminders
            SET text = '', due_at_label = '', status = ?, tombstoned_at = ?
            WHERE reminder_id IN ({ph}) AND tombstoned_at IS NULL
            """,
            wipe_reminder_ids,
            [ReminderDeliveryState.PURGED.value, now_iso],
        )
        beliefs_purged = await self._wipe(
            conn,
            """
            UPDATE belief_assertions
            SET subject_key = '', predicate = '', object_value = '',
                visibility_scope = 'private:__none__',
                visibility_constraints_json = '["private:__none__"]',
                superseded_by_id = NULL,
                assertion_status = 'retracted',
                invalidated_at = ?, tombstoned_at = ?
            WHERE assertion_id IN ({ph}) AND tombstoned_at IS NULL
            """,
            wipe_belief_ids,
            [now_iso, now_iso],
        )
        if wipe_belief_ids:
            await self._wipe(
                conn,
                "UPDATE belief_assertions SET superseded_by_id = NULL "
                "WHERE superseded_by_id IN ({ph})",
                wipe_belief_ids,
                [],
            )
        belief_vecs_deleted = await self._wipe(
            conn,
            "DELETE FROM belief_assertions_vec WHERE assertion_id IN ({ph})",
            wipe_belief_ids,
            [],
        )
        episodes_purged = await self._wipe(
            conn,
            """
            UPDATE ltm_episodes
            SET stream_id = '', summary_text = '', participant_ids_json = '[]',
                visibility_scope = 'private:__none__',
                visibility_constraints_json = '["private:__none__"]',
                tombstoned_at = ?
            WHERE episode_summary_id IN ({ph}) AND tombstoned_at IS NULL
            """,
            wipe_episode_ids,
            [now_iso],
        )
        ltm_fts_deleted = await self._wipe(
            conn,
            "DELETE FROM ltm_episodes_fts WHERE episode_summary_id IN ({ph})",
            wipe_episode_ids,
            [],
        )
        episode_vecs_deleted = await self._wipe(
            conn,
            "DELETE FROM ltm_episodes_vec WHERE episode_summary_id IN ({ph})",
            wipe_episode_ids,
            [],
        )
        if wipe_trace_ids:
            traces_purged += await self._wipe(
                conn,
                """
                UPDATE cognitive_traces
                SET payload_json = '{{}}', trainable = 0, tombstoned_at = ?
                WHERE trace_row_id IN ({ph}) AND tombstoned_at IS NULL
                """,
                wipe_trace_ids,
                [now_iso],
            )
            await self._wipe(
                conn,
                "DELETE FROM trace_context_events WHERE trace_row_id IN ({ph})",
                wipe_trace_ids,
                [],
            )
        if wiped_context_ids:
            await self._wipe(
                conn,
                "DELETE FROM trace_context_events WHERE context_event_id IN ({ph})",
                wiped_context_ids,
                [],
            )
        # Delete obsolete edges while preserving `parent_kind = 'source_anchor'` edges
        # pointing to surviving approved_ltm rows!
        if all_wiped:
            edges_deleted += await self._wipe(
                conn,
                "DELETE FROM derivation_edges "
                "WHERE parent_id IN ({ph}) AND parent_kind != 'source_anchor'",
                all_wiped,
                [],
            )
            edges_deleted += await self._wipe(
                conn,
                "DELETE FROM derivation_edges WHERE child_id IN ({ph})",
                all_wiped,
                [],
            )

        # GC any source_anchors left without live descendants (e.g., Day 366 LTM expiry)
        gc_removed_anchors.clear()
        gc_anchors, gc_edges = await self._gc_orphan_source_anchors(
            conn, removed_ids_out=gc_removed_anchors
        )
        anchors_removed += gc_anchors
        edges_deleted += gc_edges

        return SweepApplyResult(
            stm_purged=stm_purged,
            fts_deleted=fts_deleted,
            goals_purged=goals_purged,
            actions_purged=actions_purged,
            actions_redacted_stubs=actions_redacted_stubs,
            confs_del=confs_del,
            watch_purged=watch_purged,
            reminders_purged=reminders_purged,
            beliefs_purged=beliefs_purged,
            episodes_purged=episodes_purged,
            traces_purged=traces_purged,
            anchors_removed=anchors_removed,
            edges_deleted=edges_deleted,
            ltm_fts_deleted=ltm_fts_deleted,
            episode_vecs_deleted=episode_vecs_deleted,
            belief_vecs_deleted=belief_vecs_deleted,
            goals_redacted=goals_redacted,
            goals_reconciled=goals_reconciled,
            changed_goal_ids=frozenset(changed_goal_ids),
            gc_removed_anchors=frozenset(gc_removed_anchors),
        )

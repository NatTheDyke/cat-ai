"""
PrivacyManager: pre-capture enforcement, atomic cascading deletion across DERIVATION_EDGES,
in-RAM Purge Fence, retention sweeper, and WAL truncation (ARCHITECTURE.md v2.2 §7.3).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime

import aiosqlite

from cat_ai.memory.sqlite_store import SqliteCognitiveStore
from cat_ai.schemas.common import PermissionTier, to_utc_iso, utc_now

_PROTECTED_RETENTION_TIERS = frozenset(
    {PermissionTier.OWNER.value, PermissionTier.HOUSEHOLD.value}
)


@dataclass(frozen=True)
class PurgeReport:
    root_event_ids: tuple[str, ...]
    stm_purged: int
    fts_deleted: int
    goals_purged: int
    actions_purged: int
    confirmations_deleted: int
    watch_items_purged: int
    beliefs_purged: int
    episodes_purged: int
    traces_purged: int
    reminders_purged: int = 0
    wal_truncated: bool = True


class PrivacyManager:
    """Enforces cascading 'forget that' purges and prevents in-flight re-introduction."""

    def __init__(
        self,
        store: SqliteCognitiveStore,
        *,
        on_ram_evict: Callable[[set[str]], None] | None = None,
        on_retention_ram_evict: Callable[[set[str]], None] | None = None,
    ) -> None:
        self._store = store
        self._on_ram_evict = on_ram_evict
        self._on_retention_ram_evict = on_retention_ram_evict
        self._purge_fence: set[str] = set()
        self._store.set_purge_fence_checker(self.any_parent_fenced)

    def is_fenced(self, record_id: str) -> bool:
        """Return True if a record (or its parent) was recently purged."""
        return record_id in self._purge_fence

    def any_parent_fenced(self, parent_ids: Sequence[str]) -> bool:
        return any(pid in self._purge_fence for pid in parent_ids)

    def add_to_purge_fence(self, record_ids: set[str] | list[str]) -> None:
        """Record RAM-only / ephemeral evicted IDs in the Purge Fence as well (CRITICAL-3)."""
        self._purge_fence.update(record_ids)

    @staticmethod
    async def _select_ids(
        conn: aiosqlite.Connection, sql_template: str, ids: set[str]
    ) -> set[str]:
        if not ids:
            return set()
        ph = ",".join("?" for _ in ids)
        async with conn.execute(sql_template.format(ph=ph), list(ids)) as cur:
            return {str(r[0]) for r in await cur.fetchall()}

    @staticmethod
    async def _wipe(
        conn: aiosqlite.Connection,
        sql_template: str,
        ids: set[str],
        extra_params: list[str],
    ) -> int:
        if not ids:
            return 0
        ph = ",".join("?" for _ in ids)
        async with conn.execute(sql_template.format(ph=ph), [*extra_params, *ids]) as cur:
            return cur.rowcount

    async def purge_events(
        self,
        event_ids: list[str],
        *,
        now: datetime | None = None,
    ) -> PurgeReport:
        """
        Atomically purge `event_ids` and ALL recursively derived rows across:
        short_term_events, short_term_events_fts, goals, action_records,
        pending_confirmations, watch_items, reminders, belief_assertions, ltm_episodes,
        and cognitive_traces — then run PRAGMA wal_checkpoint(TRUNCATE).
        """
        if not event_ids:
            return PurgeReport((), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, True)

        now_iso = to_utc_iso(now or utc_now())
        root_ids = [str(eid) for eid in event_ids]

        # Populate Purge Fence immediately with root_ids BEFORE awaiting write_lock
        # so concurrent tasks see the root fence immediately (HIGH-1), while tracking
        # newly added IDs so any rolled-back failure cleanly restores _purge_fence (H3).
        pre_added = {eid for eid in root_ids if eid not in self._purge_fence}
        self._purge_fence.update(pre_added)
        added_to_fence = set(pre_added)
        all_purged: set[str] = set()

        try:
            async with self._store.transaction() as conn:
                # Walk DERIVATION_EDGES INSIDE transaction/write_lock so no concurrent writer
                # can slip a new edge in between discovery and deletion (HIGH-1 / H3).
                descendants = await self._store.collect_descendants(root_ids)

                stm_ids = set(root_ids) | set(descendants.get("short_term_event", set()))
                goal_ids = set(descendants.get("goal", set()))
                action_ids = set(descendants.get("action_record", set()))
                conf_ids = set(descendants.get("pending_confirmation", set()))
                watch_ids = set(descendants.get("watch_item", set()))
                reminder_ids = set(descendants.get("reminder", set()))
                belief_ids = set(descendants.get("belief_assertion", set()))
                episode_ids = set(descendants.get("ltm_episode", set()))
                trace_row_ids = set(descendants.get("cognitive_trace", set()))

                # Collect FK-matched rows BEFORE updating Purge Fence and wiping so
                # both the Purge Fence and RAM eviction cover every wiped record (HIGH-1/HIGH-2).
                if goal_ids:
                    action_ids |= await self._select_ids(
                        conn,
                        "SELECT action_id FROM action_records WHERE goal_id IN ({ph})",
                        goal_ids,
                    )
                    conf_ids |= await self._select_ids(
                        conn,
                        "SELECT confirmation_id FROM pending_confirmations WHERE goal_id IN ({ph})",
                        goal_ids,
                    )
                    watch_ids |= await self._select_ids(
                        conn,
                        "SELECT watch_id FROM watch_items WHERE source_goal_id IN ({ph})",
                        goal_ids,
                    )
                    reminder_ids |= await self._select_ids(
                        conn,
                        "SELECT reminder_id FROM reminders WHERE goal_id IN ({ph})",
                        goal_ids,
                    )
                if action_ids:
                    conf_ids |= await self._select_ids(
                        conn,
                        "SELECT confirmation_id FROM pending_confirmations WHERE action_id IN ({ph})",
                        action_ids,
                    )
                if stm_ids:
                    watch_ids |= await self._select_ids(
                        conn,
                        "SELECT watch_id FROM watch_items WHERE source_event_id IN ({ph})",
                        stm_ids,
                    )
                    reminder_ids |= await self._select_ids(
                        conn,
                        "SELECT reminder_id FROM reminders WHERE source_event_id IN ({ph})",
                        stm_ids,
                    )
                    ph_stm = ",".join("?" for _ in stm_ids)
                    async with conn.execute(
                        f"""
                        SELECT trace_row_id FROM cognitive_traces
                        WHERE event_id IN ({ph_stm})
                           OR trace_row_id IN (
                               SELECT trace_row_id FROM trace_context_events
                               WHERE context_event_id IN ({ph_stm})
                           )
                        """,
                        [*stm_ids, *stm_ids],
                    ) as cur_tr:
                        trace_row_ids |= {str(r[0]) for r in await cur_tr.fetchall()}

                all_purged = (
                    stm_ids
                    | goal_ids
                    | action_ids
                    | conf_ids
                    | watch_ids
                    | reminder_ids
                    | belief_ids
                    | episode_ids
                    | trace_row_ids
                )
                newly_fenced = all_purged - self._purge_fence
                self._purge_fence.update(newly_fenced)
                added_to_fence |= newly_fenced

                stm_purged = await self._wipe(
                    conn,
                    """
                    UPDATE short_term_events
                    SET raw_content = '', parsed_json = NULL, trainable = 0, tombstoned_at = ?
                    WHERE event_id IN ({ph}) AND tombstoned_at IS NULL
                    """,
                    stm_ids,
                    [now_iso],
                )
                fts_deleted = await self._wipe(
                    conn,
                    "DELETE FROM short_term_events_fts WHERE event_id IN ({ph})",
                    stm_ids,
                    [],
                )
                goals_purged = await self._wipe(
                    conn,
                    """
                    UPDATE goals
                    SET summary = '', preapproved_actions_json = '[]', status = 'cancelled',
                        tombstoned_at = ?, updated_at = ?
                    WHERE goal_id IN ({ph}) AND tombstoned_at IS NULL
                    """,
                    goal_ids,
                    [now_iso, now_iso],
                )
                actions_purged = await self._wipe(
                    conn,
                    """
                    UPDATE action_records
                    SET arguments_json = '{{}}', target_resource = NULL, receipt_summary = NULL,
                        reconciliation_hint = NULL, tombstoned_at = ?, updated_at = ?
                    WHERE action_id IN ({ph}) AND tombstoned_at IS NULL
                    """,
                    action_ids,
                    [now_iso, now_iso],
                )
                if goal_ids:
                    actions_purged += await self._wipe(
                        conn,
                        """
                        UPDATE action_records
                        SET arguments_json = '{{}}', target_resource = NULL, receipt_summary = NULL,
                            reconciliation_hint = NULL, tombstoned_at = ?, updated_at = ?
                        WHERE goal_id IN ({ph}) AND tombstoned_at IS NULL
                        """,
                        goal_ids,
                        [now_iso, now_iso],
                    )
                # Also delete pending confirmations linked by confirmation_id, goal_id, or action_id
                confs_del = await self._wipe(
                    conn,
                    "DELETE FROM pending_confirmations WHERE confirmation_id IN ({ph})",
                    conf_ids,
                    [],
                )
                if goal_ids:
                    confs_del += await self._wipe(
                        conn,
                        "DELETE FROM pending_confirmations WHERE goal_id IN ({ph})",
                        goal_ids,
                        [],
                    )
                if action_ids:
                    confs_del += await self._wipe(
                        conn,
                        "DELETE FROM pending_confirmations WHERE action_id IN ({ph})",
                        action_ids,
                        [],
                    )
                watch_purged = 0
                if watch_ids:
                    watch_purged += await self._wipe(
                        conn,
                        """
                        UPDATE watch_items
                        SET description = '', match_hints_json = '[]', tombstoned_at = ?
                        WHERE watch_id IN ({ph}) AND tombstoned_at IS NULL
                        """,
                        watch_ids,
                        [now_iso],
                    )
                if stm_ids:
                    watch_purged += await self._wipe(
                        conn,
                        """
                        UPDATE watch_items
                        SET description = '', match_hints_json = '[]', tombstoned_at = ?
                        WHERE source_event_id IN ({ph}) AND tombstoned_at IS NULL
                        """,
                        stm_ids,
                        [now_iso],
                    )
                if goal_ids:
                    # Review HIGH-4: also purge watch_items linked solely via source_goal_id!
                    watch_purged += await self._wipe(
                        conn,
                        """
                        UPDATE watch_items
                        SET description = '', match_hints_json = '[]', tombstoned_at = ?
                        WHERE source_goal_id IN ({ph}) AND tombstoned_at IS NULL
                        """,
                        goal_ids,
                        [now_iso],
                    )
                reminders_purged = 0
                if reminder_ids:
                    reminders_purged += await self._wipe(
                        conn,
                        """
                        UPDATE reminders
                        SET text = '', due_at_label = '', status = 'deleted', tombstoned_at = ?
                        WHERE reminder_id IN ({ph}) AND tombstoned_at IS NULL
                        """,
                        reminder_ids,
                        [now_iso],
                    )
                if stm_ids:
                    reminders_purged += await self._wipe(
                        conn,
                        """
                        UPDATE reminders
                        SET text = '', due_at_label = '', status = 'deleted', tombstoned_at = ?
                        WHERE source_event_id IN ({ph}) AND tombstoned_at IS NULL
                        """,
                        stm_ids,
                        [now_iso],
                    )
                if goal_ids:
                    reminders_purged += await self._wipe(
                        conn,
                        """
                        UPDATE reminders
                        SET text = '', due_at_label = '', status = 'deleted', tombstoned_at = ?
                        WHERE goal_id IN ({ph}) AND tombstoned_at IS NULL
                        """,
                        goal_ids,
                        [now_iso],
                    )

                beliefs_purged = await self._wipe(
                    conn,
                    """
                    UPDATE belief_assertions
                    SET subject_key = '', predicate = '', object_value = '',
                        assertion_status = 'retracted',
                        invalidated_at = ?, tombstoned_at = ?
                    WHERE assertion_id IN ({ph}) AND tombstoned_at IS NULL
                    """,
                    belief_ids,
                    [now_iso, now_iso],
                )
                episodes_purged = await self._wipe(
                    conn,
                    """
                    UPDATE ltm_episodes
                    SET summary_text = '', tombstoned_at = ?
                    WHERE episode_summary_id IN ({ph}) AND tombstoned_at IS NULL
                    """,
                    episode_ids,
                    [now_iso],
                )

                traces_purged = 0
                if trace_row_ids:
                    traces_purged += await self._wipe(
                        conn,
                        """
                        UPDATE cognitive_traces
                        SET payload_json = '{{}}', trainable = 0, tombstoned_at = ?
                        WHERE trace_row_id IN ({ph}) AND tombstoned_at IS NULL
                        """,
                        trace_row_ids,
                        [now_iso],
                    )
                    await self._wipe(
                        conn,
                        "DELETE FROM trace_context_events WHERE trace_row_id IN ({ph})",
                        trace_row_ids,
                        [],
                    )
                if stm_ids:
                    ph = ",".join("?" for _ in stm_ids)
                    async with conn.execute(
                        f"""
                        UPDATE cognitive_traces
                        SET payload_json = '{{}}', trainable = 0, tombstoned_at = ?
                        WHERE tombstoned_at IS NULL
                          AND (
                            event_id IN ({ph})
                            OR trace_row_id IN (
                                SELECT trace_row_id FROM trace_context_events
                                WHERE context_event_id IN ({ph})
                            )
                          )
                        """,
                        [now_iso, *stm_ids, *stm_ids],
                    ) as cur:
                        traces_purged += cur.rowcount
                    await conn.execute(
                        f"DELETE FROM trace_context_events WHERE context_event_id IN ({ph})",
                        list(stm_ids),
                    )
        except BaseException:
            self._purge_fence.difference_update(added_to_fence)
            raise

        # Evict RAM ONLY after the SQLite transaction has committed cleanly (H3).
        if self._on_ram_evict is not None:
            self._on_ram_evict(all_purged)

        wal_truncated = await self._store.checkpoint_wal_truncate()

        return PurgeReport(
            root_event_ids=tuple(root_ids),
            stm_purged=stm_purged,
            fts_deleted=fts_deleted,
            goals_purged=goals_purged,
            actions_purged=actions_purged,
            confirmations_deleted=confs_del,
            watch_items_purged=watch_purged,
            beliefs_purged=beliefs_purged,
            episodes_purged=episodes_purged,
            traces_purged=traces_purged,
            reminders_purged=reminders_purged,
            wal_truncated=wal_truncated,
        )

    async def sweep_expired_retention(self, *, now: datetime | None = None) -> PurgeReport:
        """
        Run a retention-scoped TTL expiry sweep (Pass 3 H4).

        Unlike explicit `"forget that"` (`purge_events`), automatic TTL retention wipes
        expired raw `short_term_events`, their FTS5 entries, directly referencing
        `cognitive_traces` / `trace_context_events`, and derived rows owned by
        non-protected (GUEST / UNTRUSTED / NULL) principals — while NEVER deleting
        `goals`, `reminders`, `action_records`, or `watch_items` owned by `OWNER` or
        `HOUSEHOLD` users.
        """
        now_dt = now or utc_now()
        now_iso = to_utc_iso(now_dt)

        added_to_fence: set[str] = set()
        expired_ids: list[str] = []
        all_wiped: set[str] = set()
        stm_purged = 0
        fts_deleted = 0
        goals_purged = 0
        actions_purged = 0
        confs_del = 0
        watch_purged = 0
        reminders_purged = 0
        beliefs_purged = 0
        episodes_purged = 0
        traces_purged = 0

        try:
            async with self._store.transaction() as conn:
                async with conn.execute(
                    """
                    SELECT event_id, speaker_person_id
                    FROM short_term_events
                    WHERE retention_expires_at IS NOT NULL
                      AND retention_expires_at <= ?
                      AND tombstoned_at IS NULL
                    """,
                    (now_iso,),
                ) as cur:
                    expired_rows = await cur.fetchall()

                if not expired_rows:
                    return PurgeReport((), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, True)

                expired_ids = [str(r[0]) for r in expired_rows]
                expired_set = set(expired_ids)

                # Lookup static permission tiers for owner protection inside the locked tx.
                async with conn.execute(
                    "SELECT person_id, permission_tier FROM persons"
                ) as cur:
                    person_tiers: dict[str, str] = {
                        str(r[0]): str(r[1]) for r in await cur.fetchall()
                    }

                def _is_protected_owner(person_id: str | None) -> bool:
                    if person_id is None:
                        return False
                    return person_tiers.get(str(person_id)) in _PROTECTED_RETENTION_TIERS

                def _is_protected_scope(scope: str | None) -> bool:
                    if not scope or not scope.startswith("private:"):
                        return False
                    return _is_protected_owner(scope.removeprefix("private:"))

                descendants = await self._store.collect_descendants(expired_ids)
                cand_stm_ids = set(descendants.get("short_term_event", set())) - expired_set
                cand_goal_ids = set(descendants.get("goal", set()))
                cand_action_ids = set(descendants.get("action_record", set()))
                cand_conf_ids = set(descendants.get("pending_confirmation", set()))
                cand_watch_ids = set(descendants.get("watch_item", set()))
                cand_reminder_ids = set(descendants.get("reminder", set()))
                cand_belief_ids = set(descendants.get("belief_assertion", set()))
                cand_episode_ids = set(descendants.get("ltm_episode", set()))
                cand_trace_ids = set(descendants.get("cognitive_trace", set()))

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
                    ph_g = ",".join("?" for _ in cand_goal_ids)
                    async with conn.execute(
                        f"""
                        SELECT goal_id, owner_person_id
                        FROM goals
                        WHERE goal_id IN ({ph_g}) AND tombstoned_at IS NULL
                        """,
                        list(cand_goal_ids),
                    ) as cur:
                        for gid, owner_id in await cur.fetchall():
                            if not _is_protected_owner(owner_id):
                                wipe_goal_ids.add(str(gid))

                if wipe_goal_ids:
                    cand_action_ids |= await self._select_ids(
                        conn,
                        "SELECT action_id FROM action_records WHERE goal_id IN ({ph})",
                        wipe_goal_ids,
                    )
                    cand_conf_ids |= await self._select_ids(
                        conn,
                        "SELECT confirmation_id FROM pending_confirmations WHERE goal_id IN ({ph})",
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

                # Filter action_records: preserve any action attached to an OWNER/HOUSEHOLD goal.
                wipe_action_ids: set[str] = set()
                if cand_action_ids:
                    ph_a = ",".join("?" for _ in cand_action_ids)
                    async with conn.execute(
                        f"""
                        SELECT a.action_id, g.owner_person_id
                        FROM action_records a
                        LEFT JOIN goals g ON g.goal_id = a.goal_id
                        WHERE a.action_id IN ({ph_a}) AND a.tombstoned_at IS NULL
                        """,
                        list(cand_action_ids),
                    ) as cur:
                        for aid, goal_owner_id in await cur.fetchall():
                            if not _is_protected_owner(goal_owner_id):
                                wipe_action_ids.add(str(aid))

                if wipe_action_ids:
                    cand_conf_ids |= await self._select_ids(
                        conn,
                        "SELECT confirmation_id FROM pending_confirmations WHERE action_id IN ({ph})",
                        wipe_action_ids,
                    )

                # Filter pending_confirmations: preserve any confirmation for an OWNER/HOUSEHOLD goal.
                wipe_conf_ids: set[str] = set()
                if cand_conf_ids:
                    ph_c = ",".join("?" for _ in cand_conf_ids)
                    async with conn.execute(
                        f"""
                        SELECT c.confirmation_id, g.owner_person_id
                        FROM pending_confirmations c
                        LEFT JOIN goals g ON g.goal_id = c.goal_id
                        WHERE c.confirmation_id IN ({ph_c})
                        """,
                        list(cand_conf_ids),
                    ) as cur:
                        for cid, goal_owner_id in await cur.fetchall():
                            if not _is_protected_owner(goal_owner_id):
                                wipe_conf_ids.add(str(cid))

                # Filter watch_items: preserve any watch item owned by OWNER/HOUSEHOLD.
                wipe_watch_ids: set[str] = set()
                if cand_watch_ids:
                    ph_w = ",".join("?" for _ in cand_watch_ids)
                    async with conn.execute(
                        f"""
                        SELECT w.watch_id, w.owner_person_id, g.owner_person_id
                        FROM watch_items w
                        LEFT JOIN goals g ON g.goal_id = w.source_goal_id
                        WHERE w.watch_id IN ({ph_w}) AND w.tombstoned_at IS NULL
                        """,
                        list(cand_watch_ids),
                    ) as cur:
                        for wid, owner_id, goal_owner_id in await cur.fetchall():
                            if not _is_protected_owner(owner_id) and not _is_protected_owner(
                                goal_owner_id
                            ):
                                wipe_watch_ids.add(str(wid))

                # Filter reminders: preserve any reminder owned by OWNER/HOUSEHOLD.
                wipe_reminder_ids: set[str] = set()
                if cand_reminder_ids:
                    ph_r = ",".join("?" for _ in cand_reminder_ids)
                    async with conn.execute(
                        f"""
                        SELECT r.reminder_id, r.owner_person_id, g.owner_person_id
                        FROM reminders r
                        LEFT JOIN goals g ON g.goal_id = r.goal_id
                        WHERE r.reminder_id IN ({ph_r}) AND r.tombstoned_at IS NULL
                        """,
                        list(cand_reminder_ids),
                    ) as cur:
                        for rid, owner_id, goal_owner_id in await cur.fetchall():
                            if not _is_protected_owner(owner_id) and not _is_protected_owner(
                                goal_owner_id
                            ):
                                wipe_reminder_ids.add(str(rid))

                # Filter derived short_term_events (efference copies): wipe only efference copies
                # with no OWNER/HOUSEHOLD goal whose derivation parents are all being wiped.
                wipe_stm_ids = set(expired_set)
                if cand_stm_ids:
                    ph_s = ",".join("?" for _ in cand_stm_ids)
                    stm_meta: dict[str, tuple[bool, str | None, str | None]] = {}
                    async with conn.execute(
                        f"""
                        SELECT e.event_id, e.is_efference_copy, e.goal_id, g.owner_person_id
                        FROM short_term_events e
                        LEFT JOIN goals g ON g.goal_id = e.goal_id
                        WHERE e.event_id IN ({ph_s}) AND e.tombstoned_at IS NULL
                        """,
                        list(cand_stm_ids),
                    ) as cur:
                        for eid, is_eff, gid, goal_owner_id in await cur.fetchall():
                            stm_meta[str(eid)] = (
                                bool(is_eff),
                                str(gid) if gid is not None else None,
                                str(goal_owner_id) if goal_owner_id is not None else None,
                            )

                    stm_parents: dict[str, set[str]] = {}
                    async with conn.execute(
                        f"""
                        SELECT child_id, parent_id
                        FROM derivation_edges
                        WHERE child_id IN ({ph_s}) AND child_kind = 'short_term_event'
                        """,
                        list(cand_stm_ids),
                    ) as cur:
                        for cid, pid in await cur.fetchall():
                            stm_parents.setdefault(str(cid), set()).add(str(pid))

                    changed = True
                    while changed:
                        changed = False
                        wipe_nodes = wipe_stm_ids | wipe_goal_ids
                        for eid, (is_eff, gid, goal_owner_id) in stm_meta.items():
                            if eid in wipe_stm_ids or not is_eff:
                                continue
                            if _is_protected_owner(goal_owner_id):
                                continue
                            parents = stm_parents.get(eid, set())
                            if (parents and parents.issubset(wipe_nodes)) or (
                                not parents and gid is not None and gid in wipe_goal_ids
                            ):
                                wipe_stm_ids.add(eid)
                                changed = True

                wipe_nodes = wipe_stm_ids | wipe_goal_ids

                # Filter beliefs & episodes derived solely from wiped nodes (and not private OWNER/HOUSEHOLD).
                wipe_belief_ids: set[str] = set()
                if cand_belief_ids:
                    ph_b = ",".join("?" for _ in cand_belief_ids)
                    belief_scopes: dict[str, str] = {}
                    async with conn.execute(
                        f"""
                        SELECT assertion_id, visibility_scope
                        FROM belief_assertions
                        WHERE assertion_id IN ({ph_b}) AND tombstoned_at IS NULL
                        """,
                        list(cand_belief_ids),
                    ) as cur:
                        for bid, scope in await cur.fetchall():
                            belief_scopes[str(bid)] = str(scope)
                    belief_parents: dict[str, set[str]] = {}
                    async with conn.execute(
                        f"""
                        SELECT child_id, parent_id
                        FROM derivation_edges
                        WHERE child_id IN ({ph_b}) AND child_kind = 'belief_assertion'
                        """,
                        list(cand_belief_ids),
                    ) as cur:
                        for cid, pid in await cur.fetchall():
                            belief_parents.setdefault(str(cid), set()).add(str(pid))
                    for bid, scope in belief_scopes.items():
                        parents = belief_parents.get(bid, set())
                        if (
                            not _is_protected_scope(scope)
                            and parents
                            and parents.issubset(wipe_nodes)
                        ):
                            wipe_belief_ids.add(bid)

                wipe_episode_ids: set[str] = set()
                if cand_episode_ids:
                    ph_ep = ",".join("?" for _ in cand_episode_ids)
                    ep_scopes: dict[str, str] = {}
                    async with conn.execute(
                        f"""
                        SELECT episode_summary_id, visibility_scope
                        FROM ltm_episodes
                        WHERE episode_summary_id IN ({ph_ep}) AND tombstoned_at IS NULL
                        """,
                        list(cand_episode_ids),
                    ) as cur:
                        for epid, scope in await cur.fetchall():
                            ep_scopes[str(epid)] = str(scope)
                    ep_parents: dict[str, set[str]] = {}
                    async with conn.execute(
                        f"""
                        SELECT child_id, parent_id
                        FROM derivation_edges
                        WHERE child_id IN ({ph_ep}) AND child_kind = 'ltm_episode'
                        """,
                        list(cand_episode_ids),
                    ) as cur:
                        for cid, pid in await cur.fetchall():
                            ep_parents.setdefault(str(cid), set()).add(str(pid))
                    for epid, scope in ep_scopes.items():
                        parents = ep_parents.get(epid, set())
                        if (
                            not _is_protected_scope(scope)
                            and parents
                            and parents.issubset(wipe_nodes)
                        ):
                            wipe_episode_ids.add(epid)

                # Collect cognitive_traces directly referencing wiped STM rows (or solely derived from them).
                wipe_trace_ids: set[str] = set()
                if wipe_stm_ids:
                    ph_stm = ",".join("?" for _ in wipe_stm_ids)
                    async with conn.execute(
                        f"""
                        SELECT trace_row_id FROM cognitive_traces
                        WHERE tombstoned_at IS NULL
                          AND (
                            event_id IN ({ph_stm})
                            OR trace_row_id IN (
                                SELECT trace_row_id FROM trace_context_events
                                WHERE context_event_id IN ({ph_stm})
                            )
                          )
                        """,
                        [*wipe_stm_ids, *wipe_stm_ids],
                    ) as cur_tr:
                        wipe_trace_ids |= {str(r[0]) for r in await cur_tr.fetchall()}
                if cand_trace_ids:
                    ph_tr = ",".join("?" for _ in cand_trace_ids)
                    tr_parents: dict[str, set[str]] = {}
                    async with conn.execute(
                        f"""
                        SELECT child_id, parent_id
                        FROM derivation_edges
                        WHERE child_id IN ({ph_tr}) AND child_kind = 'cognitive_trace'
                        """,
                        list(cand_trace_ids),
                    ) as cur_tp:
                        for cid, pid in await cur_tp.fetchall():
                            tr_parents.setdefault(str(cid), set()).add(str(pid))
                    for tid in cand_trace_ids:
                        parents = tr_parents.get(tid, set())
                        if parents and parents.issubset(wipe_nodes):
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
                newly_fenced = all_wiped - self._purge_fence
                self._purge_fence.update(newly_fenced)
                added_to_fence |= newly_fenced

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
                    SET summary = '', preapproved_actions_json = '[]', status = 'cancelled',
                        tombstoned_at = ?, updated_at = ?
                    WHERE goal_id IN ({ph}) AND tombstoned_at IS NULL
                    """,
                    wipe_goal_ids,
                    [now_iso, now_iso],
                )
                actions_purged = await self._wipe(
                    conn,
                    """
                    UPDATE action_records
                    SET arguments_json = '{{}}', target_resource = NULL, receipt_summary = NULL,
                        reconciliation_hint = NULL, tombstoned_at = ?, updated_at = ?
                    WHERE action_id IN ({ph}) AND tombstoned_at IS NULL
                    """,
                    wipe_action_ids,
                    [now_iso, now_iso],
                )
                confs_del = await self._wipe(
                    conn,
                    "DELETE FROM pending_confirmations WHERE confirmation_id IN ({ph})",
                    wipe_conf_ids,
                    [],
                )
                watch_purged = await self._wipe(
                    conn,
                    """
                    UPDATE watch_items
                    SET description = '', match_hints_json = '[]', tombstoned_at = ?
                    WHERE watch_id IN ({ph}) AND tombstoned_at IS NULL
                    """,
                    wipe_watch_ids,
                    [now_iso],
                )
                reminders_purged = await self._wipe(
                    conn,
                    """
                    UPDATE reminders
                    SET text = '', due_at_label = '', status = 'deleted', tombstoned_at = ?
                    WHERE reminder_id IN ({ph}) AND tombstoned_at IS NULL
                    """,
                    wipe_reminder_ids,
                    [now_iso],
                )
                beliefs_purged = await self._wipe(
                    conn,
                    """
                    UPDATE belief_assertions
                    SET subject_key = '', predicate = '', object_value = '',
                        assertion_status = 'retracted',
                        invalidated_at = ?, tombstoned_at = ?
                    WHERE assertion_id IN ({ph}) AND tombstoned_at IS NULL
                    """,
                    wipe_belief_ids,
                    [now_iso, now_iso],
                )
                episodes_purged = await self._wipe(
                    conn,
                    """
                    UPDATE ltm_episodes
                    SET summary_text = '', tombstoned_at = ?
                    WHERE episode_summary_id IN ({ph}) AND tombstoned_at IS NULL
                    """,
                    wipe_episode_ids,
                    [now_iso],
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
                if wipe_stm_ids:
                    await self._wipe(
                        conn,
                        "DELETE FROM trace_context_events WHERE context_event_id IN ({ph})",
                        wipe_stm_ids,
                        [],
                    )
                if all_wiped:
                    await self._wipe(
                        conn,
                        "DELETE FROM derivation_edges WHERE parent_id IN ({ph})",
                        all_wiped,
                        [],
                    )
                    await self._wipe(
                        conn,
                        "DELETE FROM derivation_edges WHERE child_id IN ({ph})",
                        all_wiped,
                        [],
                    )
        except BaseException:
            self._purge_fence.difference_update(added_to_fence)
            raise

        # Evict ONLY the actually-wiped IDs from RAM after commit succeeds.
        evictor = self._on_retention_ram_evict or self._on_ram_evict
        if evictor is not None and all_wiped:
            evictor(all_wiped)

        wal_truncated = await self._store.checkpoint_wal_truncate()

        return PurgeReport(
            root_event_ids=tuple(expired_ids),
            stm_purged=stm_purged,
            fts_deleted=fts_deleted,
            goals_purged=goals_purged,
            actions_purged=actions_purged,
            confirmations_deleted=confs_del,
            watch_items_purged=watch_purged,
            beliefs_purged=beliefs_purged,
            episodes_purged=episodes_purged,
            traces_purged=traces_purged,
            reminders_purged=reminders_purged,
            wal_truncated=wal_truncated,
        )

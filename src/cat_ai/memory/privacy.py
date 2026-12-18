"""
PrivacyManager: pre-capture enforcement, atomic cascading deletion across DERIVATION_EDGES,
in-RAM Purge Fence, retention sweeper, and WAL truncation (ARCHITECTURE.md v2.2 §7.3).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime

from cat_ai.memory.sqlite_store import SqliteCognitiveStore
from cat_ai.schemas.common import to_utc_iso, utc_now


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
    ) -> None:
        self._store = store
        self._on_ram_evict = on_ram_evict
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

    async def purge_events(
        self,
        event_ids: list[str],
        *,
        now: datetime | None = None,
    ) -> PurgeReport:
        """
        Atomically purge `event_ids` and ALL recursively derived rows across:
        short_term_events, short_term_events_fts, goals, action_records,
        pending_confirmations, watch_items, belief_assertions, ltm_episodes,
        and cognitive_traces — then run PRAGMA wal_checkpoint(TRUNCATE).
        """
        if not event_ids:
            return PurgeReport((), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, True)

        now_iso = to_utc_iso(now or utc_now())
        root_ids = [str(eid) for eid in event_ids]

        # Populate Purge Fence immediately with root_ids BEFORE awaiting write_lock
        # so concurrent tasks see the root fence immediately (HIGH-1).
        self._purge_fence.update(root_ids)

        conn = self._store.conn

        async def _select_ids(sql_template: str, ids: set[str]) -> set[str]:
            if not ids:
                return set()
            ph = ",".join("?" for _ in ids)
            cur = await conn.execute(sql_template.format(ph=ph), list(ids))
            return {r[0] for r in await cur.fetchall()}

        async def _wipe(sql_template: str, ids: set[str], extra_params: list[str]) -> int:
            if not ids:
                return 0
            ph = ",".join("?" for _ in ids)
            cur = await conn.execute(sql_template.format(ph=ph), [*extra_params, *ids])
            return cur.rowcount

        async with self._store.write_lock:
            # Walk DERIVATION_EDGES INSIDE write_lock so no concurrent writer can
            # slip a new edge in between discovery and deletion (HIGH-1).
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
                action_ids |= await _select_ids(
                    "SELECT action_id FROM action_records WHERE goal_id IN ({ph})",
                    goal_ids,
                )
                conf_ids |= await _select_ids(
                    "SELECT confirmation_id FROM pending_confirmations WHERE goal_id IN ({ph})",
                    goal_ids,
                )
                watch_ids |= await _select_ids(
                    "SELECT watch_id FROM watch_items WHERE source_goal_id IN ({ph})",
                    goal_ids,
                )
                reminder_ids |= await _select_ids(
                    "SELECT reminder_id FROM reminders WHERE goal_id IN ({ph})",
                    goal_ids,
                )
            if action_ids:
                conf_ids |= await _select_ids(
                    "SELECT confirmation_id FROM pending_confirmations WHERE action_id IN ({ph})",
                    action_ids,
                )
            if stm_ids:
                watch_ids |= await _select_ids(
                    "SELECT watch_id FROM watch_items WHERE source_event_id IN ({ph})",
                    stm_ids,
                )
                reminder_ids |= await _select_ids(
                    "SELECT reminder_id FROM reminders WHERE source_event_id IN ({ph})",
                    stm_ids,
                )
                ph_stm = ",".join("?" for _ in stm_ids)
                cur_tr = await conn.execute(
                    f"""
                    SELECT trace_row_id FROM cognitive_traces
                    WHERE event_id IN ({ph_stm})
                       OR trace_row_id IN (
                           SELECT trace_row_id FROM trace_context_events
                           WHERE context_event_id IN ({ph_stm})
                       )
                    """,
                    [*stm_ids, *stm_ids],
                )
                trace_row_ids |= {r[0] for r in await cur_tr.fetchall()}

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
            self._purge_fence.update(all_purged)

            stm_purged = await _wipe(
                """
                UPDATE short_term_events
                SET raw_content = '', parsed_json = NULL, trainable = 0, tombstoned_at = ?
                WHERE event_id IN ({ph}) AND tombstoned_at IS NULL
                """,
                stm_ids,
                [now_iso],
            )
            fts_deleted = await _wipe(
                "DELETE FROM short_term_events_fts WHERE event_id IN ({ph})",
                stm_ids,
                [],
            )
            goals_purged = await _wipe(
                """
                UPDATE goals
                SET summary = '', preapproved_actions_json = '[]', status = 'cancelled',
                    tombstoned_at = ?, updated_at = ?
                WHERE goal_id IN ({ph}) AND tombstoned_at IS NULL
                """,
                goal_ids,
                [now_iso, now_iso],
            )
            actions_purged = await _wipe(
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
                actions_purged += await _wipe(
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
            confs_del = await _wipe(
                "DELETE FROM pending_confirmations WHERE confirmation_id IN ({ph})",
                conf_ids,
                [],
            )
            if goal_ids:
                confs_del += await _wipe(
                    "DELETE FROM pending_confirmations WHERE goal_id IN ({ph})",
                    goal_ids,
                    [],
                )
            if action_ids:
                confs_del += await _wipe(
                    "DELETE FROM pending_confirmations WHERE action_id IN ({ph})",
                    action_ids,
                    [],
                )
            watch_purged = 0
            if watch_ids:
                watch_purged += await _wipe(
                    """
                    UPDATE watch_items
                    SET description = '', match_hints_json = '[]', tombstoned_at = ?
                    WHERE watch_id IN ({ph}) AND tombstoned_at IS NULL
                    """,
                    watch_ids,
                    [now_iso],
                )
            if stm_ids:
                watch_purged += await _wipe(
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
                watch_purged += await _wipe(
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
                reminders_purged += await _wipe(
                    """
                    UPDATE reminders
                    SET text = '', due_at_label = '', status = 'deleted', tombstoned_at = ?
                    WHERE reminder_id IN ({ph}) AND tombstoned_at IS NULL
                    """,
                    reminder_ids,
                    [now_iso],
                )
            if stm_ids:
                reminders_purged += await _wipe(
                    """
                    UPDATE reminders
                    SET text = '', due_at_label = '', status = 'deleted', tombstoned_at = ?
                    WHERE source_event_id IN ({ph}) AND tombstoned_at IS NULL
                    """,
                    stm_ids,
                    [now_iso],
                )
            if goal_ids:
                reminders_purged += await _wipe(
                    """
                    UPDATE reminders
                    SET text = '', due_at_label = '', status = 'deleted', tombstoned_at = ?
                    WHERE goal_id IN ({ph}) AND tombstoned_at IS NULL
                    """,
                    goal_ids,
                    [now_iso],
                )

            beliefs_purged = await _wipe(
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
            episodes_purged = await _wipe(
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
                traces_purged += await _wipe(
                    """
                    UPDATE cognitive_traces
                    SET payload_json = '{{}}', trainable = 0, tombstoned_at = ?
                    WHERE trace_row_id IN ({ph}) AND tombstoned_at IS NULL
                    """,
                    trace_row_ids,
                    [now_iso],
                )
                await _wipe(
                    "DELETE FROM trace_context_events WHERE trace_row_id IN ({ph})",
                    trace_row_ids,
                    [],
                )
            if stm_ids:
                ph = ",".join("?" for _ in stm_ids)
                cur = await conn.execute(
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
                )
                traces_purged += cur.rowcount
                await conn.execute(
                    f"DELETE FROM trace_context_events WHERE context_event_id IN ({ph})",
                    list(stm_ids),
                )

            await conn.commit()
            ckpt = await conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            ckpt_row = await ckpt.fetchone()
            wal_truncated = bool(
                ckpt_row is not None and ckpt_row[0] == 0 and ckpt_row[2] >= ckpt_row[1]
            )

            if self._on_ram_evict is not None:
                self._on_ram_evict(all_purged)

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
        """Purge all short_term_events whose retention_expires_at has passed."""
        now_dt = now or utc_now()
        cur = await self._store.conn.execute(
            """
            SELECT event_id FROM short_term_events
            WHERE retention_expires_at IS NOT NULL
              AND retention_expires_at <= ?
              AND tombstoned_at IS NULL
            """,
            (to_utc_iso(now_dt),),
        )
        expired_ids = [r[0] for r in await cur.fetchall()]
        return await self.purge_events(expired_ids, now=now_dt)

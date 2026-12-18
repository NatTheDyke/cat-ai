"""
SQLite-persisted AttentionAgendaManager (ARCHITECTURE.md v2.2 §5.1 & §8.2).

Maintains a bounded list (<=12) of WatchItems with cooldown (`fired_at`) and expiration
(`expires_at`), recovered cleanly across restarts and evictable by PrivacyManager.
"""

from __future__ import annotations

from datetime import datetime
from uuid import UUID

from cat_ai.memory.sqlite_store import SqliteCognitiveStore
from cat_ai.schemas.common import utc_now
from cat_ai.schemas.state import AttentionAgenda, WatchItem


class AttentionAgendaManager:
    """Manages active WatchItems persisted in WATCH_ITEMS."""

    def __init__(self, store: SqliteCognitiveStore, *, max_items: int = 12) -> None:
        self._store = store
        self._max_items = max_items
        self._items: dict[UUID, WatchItem] = {}

    async def load_from_store(self) -> None:
        """Restore persisted non-tombstoned WatchItems on startup/restart."""
        self._items.clear()
        for item in await self._store.list_watch_items():
            self._items[item.watch_id] = item

    async def add_watch_item(self, item: WatchItem) -> WatchItem:
        """Persist a new WatchItem, enforcing the hard cap of max_items."""
        if len(self._items) >= self._max_items and item.watch_id not in self._items:
            # Drop lowest-priority oldest item to preserve hard prefix token budget
            priority_rank = {"high": 0, "normal": 1, "low": 2}
            victim = max(
                self._items.values(),
                key=lambda w: (priority_rank[w.priority], str(w.watch_id)),
            )
            self._items.pop(victim.watch_id, None)

        self._items[item.watch_id] = item
        await self._store.upsert_watch_item(item)
        if item.source_event_id is not None:
            await self._store.add_derivation_edge(
                parent_id=str(item.source_event_id),
                parent_kind="short_term_event",
                child_id=str(item.watch_id),
                child_kind="watch_item",
            )
        if item.source_goal_id is not None:
            await self._store.add_derivation_edge(
                parent_id=str(item.source_goal_id),
                parent_kind="goal",
                child_id=str(item.watch_id),
                child_kind="watch_item",
            )
        return item

    async def mark_fired(self, watch_id: UUID, *, now: datetime | None = None) -> WatchItem | None:
        """Stamp fired_at in RAM and SQLite so the item enters cooldown."""
        item = self._items.get(watch_id)
        if item is None:
            return None
        updated = item.model_copy(update={"fired_at": now or utc_now()})
        self._items[watch_id] = updated
        await self._store.upsert_watch_item(updated)
        return updated

    def active_agenda(self, *, now: datetime | None = None) -> AttentionAgenda:
        """Return non-expired, non-cooldown WatchItems (including private items for Stage 1)."""
        ts = now or utc_now()
        priority_rank = {"high": 0, "normal": 1, "low": 2}
        eligible: list[WatchItem] = []
        for item in self._items.values():
            if item.expires_at is not None and item.expires_at <= ts:
                continue
            if item.fired_at is not None and item.cooldown_sec > 0:
                elapsed = (ts - item.fired_at).total_seconds()
                if elapsed < item.cooldown_sec:
                    continue
            eligible.append(item)
        eligible.sort(key=lambda w: (priority_rank[w.priority], str(w.watch_id)))
        return AttentionAgenda(items=tuple(eligible[: self._max_items]), updated_at=ts)

    def evict_ids(self, purged_ids: set[str]) -> int:
        """Drop any tombstoned watch items from RAM immediately."""
        to_remove = [
            wid
            for wid, w in self._items.items()
            if str(wid) in purged_ids
            or (w.source_event_id is not None and str(w.source_event_id) in purged_ids)
            or (w.source_goal_id is not None and str(w.source_goal_id) in purged_ids)
        ]
        for wid in to_remove:
            self._items.pop(wid, None)
        return len(to_remove)

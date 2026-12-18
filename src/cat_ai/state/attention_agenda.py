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
from cat_ai.schemas.state import AttentionAgenda, SituationalState, WatchItem


class AttentionAgendaManager:
    """Manages active WatchItems persisted in WATCH_ITEMS."""

    def __init__(self, store: SqliteCognitiveStore, *, max_items: int = 12) -> None:
        self._store = store
        self._max_items = max_items
        self._items: dict[UUID, WatchItem] = {}

    async def load_from_store(self, now: datetime | None = None) -> None:
        """Restore persisted non-tombstoned, non-expired WatchItems on startup/restart (M4)."""
        ts = now or utc_now()
        self._items.clear()
        priority_rank = {"high": 0, "normal": 1, "low": 2}
        loaded: list[WatchItem] = []
        for item in await self._store.list_watch_items():
            if item.expires_at is not None and item.expires_at <= ts:
                continue
            loaded.append(item)
        loaded.sort(key=lambda w: (priority_rank[w.priority], str(w.watch_id)))
        for item in loaded[: self._max_items]:
            self._items[item.watch_id] = item

    async def add_watch_item(self, item: WatchItem) -> WatchItem:
        """Persist a new WatchItem, enforcing the hard cap of max_items (M4)."""
        fenced_ids = [
            str(item.watch_id),
            str(item.source_goal_id) if item.source_goal_id else None,
            str(item.source_event_id) if item.source_event_id else None,
        ]
        persisted = await self._store.upsert_watch_item(item)
        if not persisted:
            self._items.pop(item.watch_id, None)
            return item

        if len(self._items) >= self._max_items and item.watch_id not in self._items:
            # Drop lowest-priority oldest item from RAM AND tombstone in SQLite so it never resurrects (M4)
            priority_rank = {"high": 0, "normal": 1, "low": 2}
            victim = max(
                self._items.values(),
                key=lambda w: (priority_rank[w.priority], str(w.watch_id)),
            )
            self._items.pop(victim.watch_id, None)
            await self._store.tombstone_watch_item(victim.watch_id)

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
        if not self._store.is_fenced(fenced_ids):
            self._items[item.watch_id] = item
        return item

    async def mark_fired(
        self,
        watch_id: UUID,
        *,
        now: datetime | None = None,
        persist: bool = True,
    ) -> WatchItem | None:
        """Stamp fired_at in RAM (and SQLite unless persist=False for NO_STORE turns)."""
        item = self._items.get(watch_id)
        if item is None:
            return None
        ts = now or utc_now()
        updated = item.model_copy(update={"fired_at": ts})
        self._items[watch_id] = updated
        if persist:
            await self._store.mark_watch_item_fired(watch_id, fired_at=ts)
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

    def eligible_agenda(
        self,
        *,
        situation: SituationalState,
        allowed_scopes: tuple[str, ...] | None = None,
        now: datetime | None = None,
    ) -> AttentionAgenda:
        """Return active WatchItems filtered strictly by stream audience & scope eligibility."""
        active = self.active_agenda(now=now)
        allowed_set = set(allowed_scopes) if allowed_scopes is not None else None
        stream_scope = f"stream:{situation.stream_id}"
        filtered: list[WatchItem] = []
        for item in active.items:
            scope = item.visibility_scope
            if scope.startswith("private:"):
                owner = scope.split(":", 1)[1]
                if not owner:
                    continue
                if situation.audience_mode == "partial_unknown":
                    if item.delivery_policy != "private_dm_only":
                        continue
                elif situation.audience_mode == "private_dm":
                    if owner not in situation.known_audience_ids:
                        continue
                    if allowed_set is not None and scope not in allowed_set:
                        continue
                elif situation.audience_mode == "complete_member_list":
                    if owner not in situation.known_audience_ids:
                        continue
                    if allowed_set is not None:
                        if len(situation.known_audience_ids) == 1:
                            if scope not in allowed_set:
                                continue
                        elif scope not in allowed_set and not (
                            item.delivery_policy == "private_dm_only"
                            and stream_scope in allowed_set
                        ):
                            continue
                else:
                    continue
            elif scope == "household":
                if allowed_set is not None and "household" not in allowed_set:
                    continue
            elif scope.startswith("stream:"):
                if scope != stream_scope:
                    continue
                if allowed_set is not None and scope not in allowed_set:
                    continue
            elif allowed_set is not None and scope not in allowed_set:
                continue
            filtered.append(item)
        return AttentionAgenda(items=tuple(filtered), updated_at=active.updated_at)

    def evict_ids(self, purged_ids: set[str], *, cascade: bool = True) -> int:
        """Drop any tombstoned watch items from RAM immediately."""
        to_remove = [
            wid
            for wid, w in self._items.items()
            if str(wid) in purged_ids
            or (
                cascade
                and (
                    (w.source_event_id is not None and str(w.source_event_id) in purged_ids)
                    or (w.source_goal_id is not None and str(w.source_goal_id) in purged_ids)
                )
            )
        ]
        for wid in to_remove:
            self._items.pop(wid, None)
        return len(to_remove)

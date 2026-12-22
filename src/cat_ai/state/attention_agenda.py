"""
SQLite-persisted AttentionAgendaManager (ARCHITECTURE.md v2.3 §5.1 & §8.2, M9).

Maintains a bounded list (<=12) of WatchItems with serialized lock-protected cap enforcement,
priority-preserving deterministic eviction, cooldown (`fired_at`), and expiration (`expires_at`),
recovered cleanly across restarts and evictable by PrivacyManager.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from uuid import UUID

from cat_ai.memory.sqlite_store import SqliteCognitiveStore
from cat_ai.schemas.common import utc_now
from cat_ai.schemas.state import AttentionAgenda, SituationalState, WatchItem
from cat_ai.security.commitment_labels import commitment_storage_label
from cat_ai.security.context_assembler import label_not_expired, label_permitted_for_audience

_PRIORITY_RANK: dict[str, int] = {"low": 0, "normal": 1, "high": 2}
_MAX_UTC_DT = datetime.max.replace(tzinfo=UTC)


def _eviction_key(item: WatchItem) -> tuple[int, datetime, datetime, str]:
    """
    Deterministic eviction key (smallest item is evicted first):
    lowest priority first -> soonest `expires_at` (None last) -> oldest `created_at` -> watch_id.
    """
    return (
        _PRIORITY_RANK[item.priority],
        item.expires_at if item.expires_at is not None else _MAX_UTC_DT,
        item.created_at if item.created_at is not None else _MAX_UTC_DT,
        str(item.watch_id),
    )


def _with_storage_label(item: WatchItem) -> WatchItem:
    """`item` with the label a durable commitment keeps (`commitment_storage_label`)."""
    label = commitment_storage_label(item.label)
    return item if label is item.label else item.model_copy(update={"label": label})


class AttentionAgendaManager:
    """Manages active WatchItems persisted in WATCH_ITEMS."""

    def __init__(self, store: SqliteCognitiveStore, *, max_items: int = 12) -> None:
        self._store = store
        self._max_items = max_items
        self._items: dict[UUID, WatchItem] = {}
        self._lock = asyncio.Lock()
        self._pending_evictions: set[str] = set()

    async def load_from_store(self, now: datetime | None = None) -> None:
        """Restore persisted non-tombstoned, non-expired WatchItems on startup/restart (M4, M9)."""
        async with self._lock:
            try:
                ts = now or utc_now()
                self._items.clear()
                loaded: list[WatchItem] = []
                for item in await self._store.list_watch_items():
                    if item.expires_at is not None and item.expires_at <= ts:
                        continue
                    # A watch stored before this rule keeps a trusted source's expiry: drop it.
                    item = _with_storage_label(item)
                    if (
                        str(item.watch_id) in self._pending_evictions
                        or (
                            item.source_event_id is not None
                            and str(item.source_event_id) in self._pending_evictions
                        )
                        or (
                            item.source_goal_id is not None
                            and str(item.source_goal_id) in self._pending_evictions
                        )
                        or (
                            item.label is not None
                            and any(sid in self._pending_evictions for sid in item.label.source_ids)
                        )
                    ):
                        continue
                    loaded.append(item)
                if self._max_items <= 0:
                    return
                if len(loaded) > self._max_items:
                    loaded.sort(key=_eviction_key)
                    loaded = loaded[len(loaded) - self._max_items :]
                for item in loaded:
                    self._items[item.watch_id] = item
            finally:
                self._pending_evictions.clear()

    async def add_watch_item(
        self,
        item: WatchItem,
        *,
        now: datetime | None = None,
    ) -> WatchItem | None:
        """
        Persist a WatchItem under `self._lock`, enforcing the hard cap of `max_items` (M4, M9):
        - Stamps `created_at` when unset.
        - Never evicts a strictly higher-priority existing item for a lower-priority incoming item
          (rejects incoming item and returns `None` without writing to SQLite).
        - Among lowest-priority eviction candidates, tie-breaks deterministically by
          `(priority_rank, expires_at or max_dt, created_at or max_dt, str(watch_id))`.
        """
        # A watch from trusted content outlives its sources' own expiry (P4E-2 rule); its
        # lifetime is its own `expires_at`.
        item = _with_storage_label(item)
        async with self._lock:
            try:
                existing = self._items.get(item.watch_id)
                if item.created_at is None:
                    stamped_created = (
                        existing.created_at
                        if (existing is not None and existing.created_at is not None)
                        else (now or utc_now())
                    )
                    item = item.model_copy(update={"created_at": stamped_created})

                # P4G-1: the watch also derives from its label's own sources (a recalled fact the
                # assistant quoted back, folded in by P4F-2), so the purge and the retention
                # sweep reach it through them, as for a reminder (P4B-1).
                direct_ids = {
                    str(item.watch_id),
                    str(item.source_goal_id) if item.source_goal_id else "",
                    str(item.source_event_id) if item.source_event_id else "",
                }
                label_parents = [
                    sid
                    for sid in dict.fromkeys(item.label.source_ids if item.label else ())
                    if sid and sid not in direct_ids
                ]
                fenced_ids = [
                    str(item.watch_id),
                    str(item.source_goal_id) if item.source_goal_id else None,
                    str(item.source_event_id) if item.source_event_id else None,
                    *label_parents,
                ]
                if self._store.is_fenced(fenced_ids):
                    self._items.pop(item.watch_id, None)
                    return None

                victim: WatchItem | None = None
                if item.watch_id not in self._items:
                    if self._max_items <= 0:
                        return None
                    if len(self._items) >= self._max_items:
                        victim = min(self._items.values(), key=_eviction_key)
                        if _PRIORITY_RANK[victim.priority] > _PRIORITY_RANK[item.priority]:
                            return None

                persisted = await self._store.upsert_watch_item(item)
                if not persisted:
                    self._items.pop(item.watch_id, None)
                    return None

                if victim is not None:
                    # Drop lowest-priority oldest/soonest-expiring victim from RAM AND SQLite (M4, M9)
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
                if label_parents:
                    kinds = await self._store.classify_node_kinds(label_parents)
                    for pid in label_parents:
                        await self._store.add_derivation_edge(
                            parent_id=pid,
                            parent_kind=kinds.get(pid, "short_term_event"),
                            child_id=str(item.watch_id),
                            child_kind="watch_item",
                        )

                evicted_concurrently = any(
                    fid in self._pending_evictions for fid in fenced_ids if fid
                )
                if self._store.is_fenced(fenced_ids) or evicted_concurrently:
                    self._items.pop(item.watch_id, None)
                    return None

                self._items[item.watch_id] = item
                return item
            finally:
                self._pending_evictions.clear()

    async def remove_watch_item(
        self,
        watch_id: UUID,
        *,
        tombstone: bool = True,
    ) -> WatchItem | None:
        """Remove a WatchItem from RAM (and optionally tombstone in SQLite) under `self._lock`."""
        async with self._lock:
            try:
                removed = self._items.pop(watch_id, None)
                if tombstone:
                    await self._store.tombstone_watch_item(watch_id)
                return removed
            finally:
                self._pending_evictions.clear()

    async def mark_fired(
        self,
        watch_id: UUID,
        *,
        now: datetime | None = None,
        persist: bool = True,
    ) -> WatchItem | None:
        """Stamp fired_at in RAM (and SQLite unless persist=False for NO_STORE turns)."""
        async with self._lock:
            try:
                item = self._items.get(watch_id)
                if item is None:
                    return None
                ts = now or utc_now()
                updated = item.model_copy(update={"fired_at": ts})
                if persist:
                    await self._store.mark_watch_item_fired(watch_id, fired_at=ts)
                if str(watch_id) in self._pending_evictions or self._store.is_fenced(
                    [str(watch_id)]
                ):
                    self._items.pop(watch_id, None)
                    return None
                self._items[watch_id] = updated
                return updated
            finally:
                self._pending_evictions.clear()

    def active_agenda(self, *, now: datetime | None = None) -> AttentionAgenda:
        """Return non-expired, non-cooldown WatchItems (including private items for Stage 1)."""
        ts = now or utc_now()
        eligible: list[WatchItem] = []
        for item in self._items.values():
            if item.expires_at is not None and item.expires_at <= ts:
                continue
            if item.fired_at is not None and item.cooldown_sec > 0:
                elapsed = (ts - item.fired_at).total_seconds()
                if elapsed < item.cooldown_sec:
                    continue
            eligible.append(item)
        eligible.sort(
            key=lambda w: (
                -_PRIORITY_RANK[w.priority],
                w.created_at if w.created_at is not None else _MAX_UTC_DT,
                str(w.watch_id),
            )
        )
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
            if item.label is not None and not label_not_expired(item.label, now=active.updated_at):
                continue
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
            if (
                item.label is not None
                and allowed_scopes is not None
                and not scope.startswith("private:")
                and not label_permitted_for_audience(item.label, allowed_scopes)
            ):
                continue
            filtered.append(item)
        return AttentionAgenda(items=tuple(filtered), updated_at=active.updated_at)

    def evict_ids(self, purged_ids: set[str], *, cascade: bool = True) -> int:
        """Drop any tombstoned watch items from RAM immediately (sync-safe for purge hooks)."""
        if self._lock.locked():
            self._pending_evictions.update(purged_ids)
        to_remove = [
            wid
            for wid, w in self._items.items()
            if str(wid) in purged_ids
            or (
                cascade
                and (
                    (w.source_event_id is not None and str(w.source_event_id) in purged_ids)
                    or (w.source_goal_id is not None and str(w.source_goal_id) in purged_ids)
                    # P4G-1: or any source its label records.
                    or (w.label is not None and any(s in purged_ids for s in w.label.source_ids))
                )
            )
        ]
        for wid in to_remove:
            self._items.pop(wid, None)
        return len(to_remove)

    async def evict_ids_async(self, purged_ids: set[str], *, cascade: bool = True) -> int:
        """Lock-serialized async variant of `evict_ids` (M9)."""
        async with self._lock:
            return self.evict_ids(purged_ids, cascade=cascade)

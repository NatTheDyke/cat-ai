"""
Deterministic present-tense WorldStateManager (ARCHITECTURE.md v2.2 §1 & §5.1).

Maintains:
- Per-stream SituationalState (audience_mode, known_audience_ids, recent speakers,
  floor holder, capture_policy, last AI turn, observed device/resource states)
- In-RAM rolling adjacency ring buffer (8-20 turns) with event_id links for purge eviction
- SQLite checkpointing of OBSERVED_ENTITIES for crash/restart continuity
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Literal
from uuid import UUID

from cat_ai.memory.sqlite_store import SqliteCognitiveStore
from cat_ai.schemas.common import CapturePolicy, PermissionTier, utc_now
from cat_ai.schemas.state import (
    AttentionAgenda,
    ObservedEntityState,
    OperationalState,
    SituationalState,
    WorldState,
)


@dataclass(frozen=True)
class WindowTurn:
    event_id: str
    stream_id: str
    speaker_person_id: str | None
    speaker_label: str
    speaker_permission: PermissionTier
    identity_confidence: float
    content: str
    is_efference_copy: bool
    timestamp: datetime


class WorldStateManager:
    """Deterministic runtime store for 'what is happening right now?'"""

    def __init__(
        self,
        store: SqliteCognitiveStore,
        *,
        window_capacity: int = 20,
    ) -> None:
        self._store = store
        self._window_capacity = window_capacity
        self._situations: dict[str, SituationalState] = {}
        self._windows: dict[str, deque[WindowTurn]] = {}
        self._active_output_streams: set[str] = set()
        self._global_entities: dict[str, ObservedEntityState] = {}

    async def load_from_store(self) -> None:
        """Restore persisted stream situations and checkpointed OBSERVED_ENTITIES on startup/restart (HIGH-5)."""
        for sit in await self._store.list_stream_situations():
            self._situations[sit.stream_id] = sit
            self._windows.setdefault(sit.stream_id, deque(maxlen=self._window_capacity))

        rows = await self._store.list_observed_entities()
        for stream_id, entity in rows:
            self._global_entities[entity.entity_id] = entity
            sit = self.ensure_stream(stream_id)
            updated_entities = dict(sit.observed_entities)
            updated_entities[entity.entity_id] = entity
            self._situations[stream_id] = sit.model_copy(
                update={
                    "observed_entities": updated_entities,
                    "updated_at": max(sit.updated_at, entity.observed_at),
                }
            )
        if self._global_entities:
            for sid, s in list(self._situations.items()):
                merged = dict(self._global_entities)
                merged.update(s.observed_entities)
                if merged != s.observed_entities:
                    self._situations[sid] = s.model_copy(update={"observed_entities": merged})

    async def persist_situation(self, stream_id: str) -> None:
        """Persist SituationalState policy/audience metadata to SQLite across restarts (HIGH-5)."""
        sit = self._situations.get(stream_id)
        if sit is None:
            return
        await self._store.upsert_stream_situation(sit)

    async def persist_all_situations(self) -> None:
        """Persist all known SituationalState policies/audience configs cleanly on shutdown."""
        for sit in list(self._situations.values()):
            await self._store.upsert_stream_situation(sit)

    def ensure_stream(
        self,
        stream_id: str,
        *,
        audience_mode: Literal["private_dm", "complete_member_list", "partial_unknown"] = (
            "partial_unknown"
        ),
        known_audience_ids: tuple[str, ...] = (),
        capture_policy: CapturePolicy | None = None,
    ) -> SituationalState:
        if stream_id not in self._situations:
            default_cap = (
                CapturePolicy.PRIVATE_ONLY
                if audience_mode == "private_dm"
                else CapturePolicy.NORMAL
            )
            self._situations[stream_id] = SituationalState(
                stream_id=stream_id,
                capture_policy=capture_policy or default_cap,
                audience_mode=audience_mode,
                known_audience_ids=known_audience_ids,
                observed_entities=dict(self._global_entities),
                updated_at=utc_now(),
            )
            self._windows[stream_id] = deque(maxlen=self._window_capacity)
        return self._situations[stream_id]

    def configure_stream(
        self,
        stream_id: str,
        *,
        audience_mode: Literal["private_dm", "complete_member_list", "partial_unknown"] | None = None,
        known_audience_ids: tuple[str, ...] | None = None,
        capture_policy: CapturePolicy | None = None,
    ) -> SituationalState:
        sit = self.ensure_stream(stream_id)
        updates: dict[str, object] = {"updated_at": utc_now()}
        if audience_mode is not None:
            updates["audience_mode"] = audience_mode
        if known_audience_ids is not None:
            updates["known_audience_ids"] = known_audience_ids
        if capture_policy is not None:
            updates["capture_policy"] = capture_policy
        new_sit = sit.model_copy(update=updates)
        self._situations[stream_id] = new_sit
        return new_sit

    def get_situation(self, stream_id: str) -> SituationalState:
        return self.ensure_stream(stream_id)

    def record_turn(self, turn: WindowTurn) -> SituationalState:
        sit = self.ensure_stream(turn.stream_id)
        self._windows[turn.stream_id].append(turn)

        recent_speakers = list(sit.recent_speaker_ids)
        if turn.speaker_person_id and not turn.is_efference_copy:
            if turn.speaker_person_id in recent_speakers:
                recent_speakers.remove(turn.speaker_person_id)
            recent_speakers.append(turn.speaker_person_id)
            recent_speakers = recent_speakers[-8:]

        updates: dict[str, object] = {
            "recent_speaker_ids": tuple(recent_speakers),
            "floor_holder_person_id": "self" if turn.is_efference_copy else turn.speaker_person_id,
            "updated_at": turn.timestamp,
        }
        if turn.is_efference_copy:
            updates["last_ai_utterance_at"] = turn.timestamp

        new_sit = sit.model_copy(update=updates)
        self._situations[turn.stream_id] = new_sit
        return new_sit

    def get_recent_turns(self, stream_id: str, limit: int = 8) -> tuple[WindowTurn, ...]:
        buf = self._windows.get(stream_id)
        if not buf:
            return ()
        return tuple(list(buf)[-limit:])

    def get_recent_history_lines(self, stream_id: str, limit: int = 8) -> tuple[str, ...]:
        return tuple(f"{t.speaker_label}: {t.content}" for t in self.get_recent_turns(stream_id, limit))

    async def update_observed_entity(
        self,
        stream_id: str,
        entity: ObservedEntityState,
        *,
        ephemeral: bool = False,
    ) -> None:
        sit = self.ensure_stream(stream_id)
        is_no_store = ephemeral or sit.capture_policy == CapturePolicy.NO_STORE
        if is_no_store:
            merged = dict(sit.observed_entities)
            merged[entity.entity_id] = entity
            self._situations[stream_id] = sit.model_copy(
                update={"observed_entities": merged, "updated_at": entity.observed_at}
            )
            return

        self._global_entities[entity.entity_id] = entity
        for sid, s in list(self._situations.items()):
            if sid != stream_id and s.capture_policy == CapturePolicy.NO_STORE:
                continue
            merged = dict(s.observed_entities)
            merged[entity.entity_id] = entity
            self._situations[sid] = s.model_copy(
                update={"observed_entities": merged, "updated_at": entity.observed_at}
            )
        await self._store.upsert_observed_entity(sit.stream_id, entity)
        await self._store.upsert_stream_situation(self._situations[sit.stream_id])

    def set_output_active(self, stream_id: str, active: bool) -> None:
        if active:
            self._active_output_streams.add(stream_id)
        else:
            self._active_output_streams.discard(stream_id)

    def is_output_active(self, stream_id: str) -> bool:
        return stream_id in self._active_output_streams

    def evict_ids(self, purged_ids: set[str]) -> int:
        """Remove any forgotten event IDs from every stream's in-RAM ring buffer."""
        removed = 0
        for sid, buf in self._windows.items():
            kept = [t for t in buf if t.event_id not in purged_ids]
            removed += len(buf) - len(kept)
            self._windows[sid] = deque(kept, maxlen=self._window_capacity)
        return removed

    def snapshot_world_state(
        self,
        *,
        agenda: AttentionAgenda,
        active_goal_ids: tuple[UUID, ...] = (),
        open_action_ids: tuple[UUID, ...] = (),
        pending_confirmation_ids: tuple[UUID, ...] = (),
    ) -> WorldState:
        now = utc_now()
        op = OperationalState(
            active_goal_ids=active_goal_ids,
            open_action_ids=open_action_ids,
            pending_confirmation_ids=pending_confirmation_ids,
            active_output_streams=tuple(sorted(self._active_output_streams)),
            attention_agenda=agenda,
            updated_at=now,
        )
        return WorldState(
            situational=dict(self._situations),
            operational=op,
            checkpointed_at=now,
        )

    def format_present_snapshot(
        self,
        stream_id: str,
        *,
        now: datetime | None = None,
        entity_filter: Callable[[str], bool] | None = None,
    ) -> str:
        """Render a compact (~150-250 token) present-tense operational snapshot for Executive."""
        ts = now or utc_now()
        sit = self.ensure_stream(stream_id)
        lines = [
            (
                f"Stream: {sit.stream_id} | audience_mode={sit.audience_mode} | "
                f"capture_policy={sit.capture_policy.value}"
            ),
            (
                f"Floor holder: {sit.floor_holder_person_id or 'none'} | "
                f"Recent speakers: {', '.join(sit.recent_speaker_ids) or 'none'}"
            ),
        ]
        if sit.known_audience_ids:
            lines.append(f"Known audience: {', '.join(sit.known_audience_ids)}")
        if sit.observed_entities:
            visible_entities = [
                (eid, ent)
                for eid, ent in sorted(sit.observed_entities.items())
                if entity_filter is None or entity_filter(eid)
            ]
            if visible_entities:
                lines.append("Observed device/resource states:")
                for eid, ent in visible_entities:
                    age_s = int((ts - ent.observed_at).total_seconds())
                    stale_tag = " [STALE]" if age_s > ent.stale_after_sec else ""
                    lines.append(
                        f"  - {eid}: {ent.state} (source={ent.source}, {age_s}s ago, "
                        f"{ent.uncertainty}{stale_tag})"
                    )
        return "\n".join(lines)

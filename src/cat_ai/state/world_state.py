"""
Deterministic present-tense WorldStateManager (ARCHITECTURE.md v2.3 §1, §5.1, §6.1, §6.4).

Maintains:
- Per-stream SituationalState (audience_mode, known_audience_ids, audience_revision,
  recent speakers, floor holder, capture_policy, last AI turn, observed device/resource states)
- In-RAM rolling adjacency ring buffer (8-20 turns) with code-assigned InformationLabels
  and event_id links for audience filtering and purge eviction
- Per-stream monotonic last AI utterance timestamps for live latch intervals (M10)
- SQLite checkpointing of OBSERVED_ENTITIES for crash/restart continuity
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Literal
from uuid import UUID

from cat_ai.memory.sqlite_store import SqliteCognitiveStore
from cat_ai.schemas.common import (
    CapturePolicy,
    IdentityBasis,
    InformationLabel,
    PermissionTier,
    ProvenanceLevel,
    utc_now,
)
from cat_ai.schemas.state import (
    AttentionAgenda,
    ObservedEntityState,
    OperationalState,
    SituationalState,
    WorldState,
)
from cat_ai.security.context_assembler import (
    FAIL_CLOSED_SCOPE,
    fail_closed_label,
    label_not_expired,
    label_permits_persistence,
    label_permitted_for_audience,
)
from cat_ai.security.policy import is_sender_admitted_to_stream, visibility_scope_for_capture


@dataclass(frozen=True)
class InheritedRestriction:
    """
    A label an efference copy inherited, with the stream turn sequence number (`WindowTurn.seq`)
    of the turn that introduced it (decision D-G, R-IF2). Later replies inherit it
    unconditionally while that turn is among the stream's last `EFFERENCE_HORIZON_TURNS` turns.
    """

    label: InformationLabel
    introduced_seq: int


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
    label: InformationLabel | None = None
    identity_basis: IdentityBasis = "authenticated"
    # Per-stream turn sequence number, assigned by `WorldStateManager.record_turn` (D-G).
    seq: int = 0
    # Efference copies only: the restrictions the reply inherited, each with its introducing
    # turn (D-G). Empty means untracked: treated as one restriction introduced at `seq`.
    restrictions: tuple[InheritedRestriction, ...] = ()

    @property
    def effective_label(self) -> InformationLabel:
        """Return explicit label if set, otherwise fail-closed NO_STORE/private:__none__ label."""
        if self.label is not None:
            return self.label
        return fail_closed_label(retention_class="raw")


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
        self._last_ai_utterance_mono: dict[str, float] = {}
        self._ai_turn_mono: dict[str, float] = {}
        # Monotonic per-stream turn counters (D-G). RAM windows are not restored on restart,
        # so the counters restart with them; a restriction can only re-enter a post-restart
        # reply through recall, which reintroduces it.
        self._turn_seq: dict[str, int] = {}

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
        physical_audience_unverified: bool = False,
    ) -> SituationalState:
        if stream_id not in self._situations:
            if physical_audience_unverified:
                default_cap = CapturePolicy.NO_STORE
            elif audience_mode == "private_dm":
                default_cap = CapturePolicy.PRIVATE_ONLY
            else:
                default_cap = CapturePolicy.NORMAL
            self._situations[stream_id] = SituationalState(
                stream_id=stream_id,
                capture_policy=capture_policy or default_cap,
                audience_mode=audience_mode,
                physical_audience_unverified=physical_audience_unverified,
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
        audience_mode: Literal["private_dm", "complete_member_list", "partial_unknown"]
        | None = None,
        known_audience_ids: tuple[str, ...] | None = None,
        capture_policy: CapturePolicy | None = None,
        physical_audience_unverified: bool | None = None,
    ) -> SituationalState:
        if stream_id not in self._situations:
            return self.ensure_stream(
                stream_id,
                audience_mode=audience_mode or "partial_unknown",
                known_audience_ids=known_audience_ids or (),
                capture_policy=capture_policy,
                physical_audience_unverified=bool(physical_audience_unverified),
            )

        sit = self._situations[stream_id]
        old_mode = sit.audience_mode
        old_audience = sit.known_audience_ids
        old_capture = sit.capture_policy
        old_phys = sit.physical_audience_unverified

        new_mode = audience_mode if audience_mode is not None else old_mode
        new_audience = known_audience_ids if known_audience_ids is not None else old_audience
        new_capture = capture_policy if capture_policy is not None else old_capture
        new_phys = (
            physical_audience_unverified if physical_audience_unverified is not None else old_phys
        )

        mode_changed = new_mode != old_mode
        audience_changed = new_audience != old_audience
        capture_changed = new_capture != old_capture
        phys_changed = new_phys != old_phys
        if not (mode_changed or audience_changed or capture_changed or phys_changed):
            return sit

        leaving_no_store = (
            old_capture == CapturePolicy.NO_STORE and new_capture != CapturePolicy.NO_STORE
        )
        added_members = set(new_audience) - set(old_audience)

        if new_phys:
            # A-C2: Physical audience unverified -> never retain household or private:* turns.
            safe_scopes: tuple[str, ...] = (f"stream:{stream_id}", "public")
        elif new_mode == "private_dm":
            if len(new_audience) == 1 and new_audience[0]:
                safe_scopes = (
                    f"private:{new_audience[0]}",
                    f"stream:{stream_id}",
                    "public",
                )
                if not added_members:
                    safe_scopes = (*safe_scopes, "household")
            else:
                safe_scopes = ("public",)
        elif new_mode == "complete_member_list":
            if len(new_audience) == 1 and new_audience[0]:
                safe_scopes = (
                    f"private:{new_audience[0]}",
                    f"stream:{stream_id}",
                    "public",
                )
                if not added_members:
                    safe_scopes = (*safe_scopes, "household")
            elif len(new_audience) > 1:
                safe_scopes = (f"stream:{stream_id}", "public")
                if not added_members:
                    safe_scopes = (*safe_scopes, "household")
            else:
                safe_scopes = ("public",)
        else:
            # partial_unknown: never keep private:* turns; keep household only if staying in
            # partial_unknown without new audience additions.
            if old_mode == "partial_unknown" and not added_members and not old_phys:
                safe_scopes = ("household", f"stream:{stream_id}", "public")
            else:
                safe_scopes = (f"stream:{stream_id}", "public")

        buf = self._windows.get(stream_id)
        evicted_any = False
        kept_turns: list[WindowTurn] = []
        if buf:
            for turn in buf:
                lbl = turn.effective_label
                if leaving_no_store and lbl.capture_policy == CapturePolicy.NO_STORE:
                    evicted_any = True
                    continue
                if not label_permitted_for_audience(lbl, safe_scopes):
                    evicted_any = True
                    continue
                kept_turns.append(turn)
            if evicted_any:
                self._windows[stream_id] = deque(kept_turns, maxlen=self._window_capacity)

        updates: dict[str, object] = {
            "audience_mode": new_mode,
            "physical_audience_unverified": new_phys,
            "known_audience_ids": new_audience,
            "capture_policy": new_capture,
            "audience_revision": sit.audience_revision + 1,
            "updated_at": utc_now(),
        }
        if leaving_no_store:
            # Drop ephemeral entities added/overwritten during NO_STORE; keep only persisted global state
            updates["observed_entities"] = dict(self._global_entities)

        if evicted_any:
            recent_speakers: list[str] = []
            for t in kept_turns:
                if t.speaker_person_id and not t.is_efference_copy:
                    if t.speaker_person_id in recent_speakers:
                        recent_speakers.remove(t.speaker_person_id)
                    recent_speakers.append(t.speaker_person_id)
            updates["recent_speaker_ids"] = tuple(recent_speakers[-8:])
            if kept_turns:
                last_t = kept_turns[-1]
                updates["floor_holder_person_id"] = (
                    "self" if last_t.is_efference_copy else last_t.speaker_person_id
                )
            else:
                updates["floor_holder_person_id"] = None
            ai_turns = [t for t in kept_turns if t.is_efference_copy]
            if ai_turns:
                updates["last_ai_utterance_at"] = ai_turns[-1].timestamp
            else:
                updates["last_ai_utterance_at"] = None
                self._last_ai_utterance_mono.pop(stream_id, None)

        new_sit = sit.model_copy(update=updates)
        self._situations[stream_id] = new_sit
        return new_sit

    def get_audience_revision(self, stream_id: str) -> int:
        return self.ensure_stream(stream_id).audience_revision

    def bump_audience_revision(self, stream_id: str) -> int:
        sit = self.ensure_stream(stream_id)
        new_rev = sit.audience_revision + 1
        self._situations[stream_id] = sit.model_copy(
            update={"audience_revision": new_rev, "updated_at": utc_now()}
        )
        return new_rev

    def mark_ai_utterance_mono(self, stream_id: str, mono_ts: float | None = None) -> float:
        """Record monotonic clock timestamp for the latest AI utterance in `stream_id` (M10)."""
        ts = time.monotonic() if mono_ts is None else mono_ts
        self._last_ai_utterance_mono[stream_id] = ts
        return ts

    def get_last_ai_utterance_mono(self, stream_id: str) -> float | None:
        return self._last_ai_utterance_mono.get(stream_id)

    def get_situation(self, stream_id: str) -> SituationalState:
        return self.ensure_stream(stream_id)

    @staticmethod
    def _default_label_for_turn(sit: SituationalState, turn: WindowTurn) -> InformationLabel:
        """Compute a conservative code-assigned label when a legacy caller omits `turn.label`."""
        source_ids = (turn.event_id,) if turn.event_id else ()
        if turn.is_efference_copy:
            if sit.audience_mode == "private_dm":
                vis = (
                    f"private:{sit.known_audience_ids[0]}"
                    if len(sit.known_audience_ids) == 1 and sit.known_audience_ids[0]
                    else FAIL_CLOSED_SCOPE
                )
            elif sit.capture_policy == CapturePolicy.PRIVATE_ONLY:
                vis = (
                    f"private:{sit.known_audience_ids[0]}"
                    if len(sit.known_audience_ids) == 1 and sit.known_audience_ids[0]
                    else f"stream:{turn.stream_id}"
                )
            else:
                vis = f"stream:{turn.stream_id}"
            return InformationLabel(
                visibility_constraints=(vis,),
                capture_policy=sit.capture_policy,
                provenance="self_output",
                context_tainted=False,
                retention_class="derived",
                content_expires_at=None,
                source_ids=source_ids,
            )

        admitted = is_sender_admitted_to_stream(
            sit,
            speaker_person_id=turn.speaker_person_id,
            identity_confidence=turn.identity_confidence,
        )
        effective_capture = (
            CapturePolicy.NO_STORE
            if (sit.audience_mode in ("private_dm", "complete_member_list") and not admitted)
            else sit.capture_policy
        )
        vis = visibility_scope_for_capture(
            situation=sit,
            speaker_person_id=turn.speaker_person_id,
            speaker_permission=turn.speaker_permission,
            identity_confidence=turn.identity_confidence,
            effective_capture=effective_capture,
        )
        is_trusted = (
            turn.speaker_permission in (PermissionTier.OWNER, PermissionTier.HOUSEHOLD)
            and turn.identity_confidence >= 0.80
        )
        provenance: ProvenanceLevel = "user_stated" if is_trusted else "external_untrusted"
        return InformationLabel(
            visibility_constraints=(vis,),
            capture_policy=effective_capture,
            provenance=provenance,
            context_tainted=not is_trusted,
            retention_class="raw",
            content_expires_at=None,
            source_ids=source_ids,
        )

    def latest_turn_seq(self, stream_id: str) -> int:
        """Sequence number of the most recently recorded turn in `stream_id` (0 if none)."""
        return self._turn_seq.get(stream_id, 0)

    def record_turn(self, turn: WindowTurn) -> SituationalState:
        sit = self.ensure_stream(turn.stream_id)
        seq = self._turn_seq.get(turn.stream_id, 0) + 1
        self._turn_seq[turn.stream_id] = seq
        stamped = replace(
            turn,
            seq=seq,
            label=(
                turn.label if turn.label is not None else self._default_label_for_turn(sit, turn)
            ),
        )
        self._windows[turn.stream_id].append(stamped)

        recent_speakers = list(sit.recent_speaker_ids)
        if stamped.speaker_person_id and not stamped.is_efference_copy:
            if stamped.speaker_person_id in recent_speakers:
                recent_speakers.remove(stamped.speaker_person_id)
            recent_speakers.append(stamped.speaker_person_id)
            recent_speakers = recent_speakers[-8:]

        updates: dict[str, object] = {
            "recent_speaker_ids": tuple(recent_speakers),
            "floor_holder_person_id": (
                "self" if stamped.is_efference_copy else stamped.speaker_person_id
            ),
            "updated_at": stamped.timestamp,
        }
        if stamped.is_efference_copy:
            updates["last_ai_utterance_at"] = stamped.timestamp
            mono_ts = self.mark_ai_utterance_mono(stamped.stream_id)
            if stamped.event_id:
                self._ai_turn_mono[stamped.event_id] = mono_ts

        new_sit = sit.model_copy(update=updates)
        self._situations[stamped.stream_id] = new_sit
        return new_sit

    def get_recent_turns(
        self,
        stream_id: str,
        limit: int = 8,
        *,
        allowed_scopes: Sequence[str] | None = None,
        include_no_store: bool = True,
        now: datetime | None = None,
        include_expired: bool = False,
    ) -> tuple[WindowTurn, ...]:
        if limit <= 0:
            return ()
        buf = self._windows.get(stream_id)
        if not buf:
            return ()
        ts = now if now is not None else utc_now()
        turns: list[WindowTurn] = []
        for t in buf:
            lbl = t.effective_label
            if not include_expired and not label_not_expired(lbl, now=ts):
                continue
            if allowed_scopes is not None and not label_permitted_for_audience(lbl, allowed_scopes):
                continue
            if not include_no_store and not label_permits_persistence(lbl):
                continue
            turns.append(t)
        return tuple(turns[-limit:])

    def get_recent_history_lines(
        self,
        stream_id: str,
        limit: int = 8,
        *,
        allowed_scopes: Sequence[str] | None = None,
        include_no_store: bool = True,
        now: datetime | None = None,
        include_expired: bool = False,
    ) -> tuple[str, ...]:
        return tuple(
            f"{t.speaker_label}: {t.content}"
            for t in self.get_recent_turns(
                stream_id,
                limit,
                allowed_scopes=allowed_scopes,
                include_no_store=include_no_store,
                now=now,
                include_expired=include_expired,
            )
        )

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

    def evict_ids(self, purged_ids: set[str], *, cascade: bool = True) -> int:
        """
        Remove forgotten event IDs (and, when `cascade=True`, any RAM turns whose
        `effective_label.source_ids` depend on them) from every stream's in-RAM ring buffer,
        recomputing per-stream situational speaker/floor/AI-turn state whenever turns are removed.
        """
        if not purged_ids:
            return 0
        evict_set = set(purged_ids)
        if cascade:
            changed = True
            while changed:
                changed = False
                for buf in self._windows.values():
                    for t in buf:
                        if t.event_id not in evict_set and (
                            set(t.effective_label.source_ids) & evict_set
                        ):
                            evict_set.add(t.event_id)
                            changed = True

        removed = 0
        for sid, buf in self._windows.items():
            prev_last_ai = next((t for t in reversed(buf) if t.is_efference_copy), None)
            if cascade:
                kept = [
                    t
                    for t in buf
                    if t.event_id not in evict_set
                    and not (set(t.effective_label.source_ids) & evict_set)
                ]
            else:
                kept = [t for t in buf if t.event_id not in evict_set]
            evicted_count = len(buf) - len(kept)
            if evicted_count <= 0:
                continue
            removed += evicted_count
            for t in buf:
                if t.event_id in evict_set or (
                    cascade and bool(set(t.effective_label.source_ids) & evict_set)
                ):
                    self._ai_turn_mono.pop(t.event_id, None)
            self._windows[sid] = deque(kept, maxlen=self._window_capacity)

            sit = self._situations.get(sid)
            if sit is not None:
                recent_speakers: list[str] = []
                for t in kept:
                    if t.speaker_person_id and not t.is_efference_copy:
                        if t.speaker_person_id in recent_speakers:
                            recent_speakers.remove(t.speaker_person_id)
                        recent_speakers.append(t.speaker_person_id)
                if kept:
                    last_t = kept[-1]
                    floor_holder: str | None = (
                        "self" if last_t.is_efference_copy else last_t.speaker_person_id
                    )
                else:
                    floor_holder = None
                ai_turns = [t for t in kept if t.is_efference_copy]
                if ai_turns:
                    last_ai_turn = ai_turns[-1]
                    last_ai_at: datetime | None = last_ai_turn.timestamp
                    if prev_last_ai is None or last_ai_turn.event_id != prev_last_ai.event_id:
                        restored_mono = self._ai_turn_mono.get(last_ai_turn.event_id)
                        if restored_mono is not None:
                            self._last_ai_utterance_mono[sid] = restored_mono
                        else:
                            self._last_ai_utterance_mono.pop(sid, None)
                else:
                    last_ai_at = None
                    self._last_ai_utterance_mono.pop(sid, None)
                self._situations[sid] = sit.model_copy(
                    update={
                        "recent_speaker_ids": tuple(recent_speakers[-8:]),
                        "floor_holder_person_id": floor_holder,
                        "last_ai_utterance_at": last_ai_at,
                        "updated_at": utc_now(),
                    }
                )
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

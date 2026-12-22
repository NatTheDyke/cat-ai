"""
Deterministic OutputCoordinator (ARCHITECTURE.md v2.3 §6.1, §9).

- Zero LLM calls (no redundant synthesis pass)
- Live token streaming callbacks wired from SafeReplyStreamer with Purge Fence,
  audience_revision chunk-boundary revalidation, and SpeechStop (HIGH-3, P2)
- Honors SpeechStopSignal immediately while separating playback stop from reminder
  delivery lifecycle (`SpeechStop` defers playback or falls back to eligible text sink
  without silently marking reminders delivered — HIGH-6 / P8)
- Routes private WatchItem nudges to `dm:<owner>` so shared rooms never hear private context
- Respects InformationLabel & CapturePolicy.NO_STORE / retention deadlines on Efference
  Copies (CRITICAL-1, ADD-3)
- Persists labelled Efference Copies to WorldState (with monotonic timestamp — M10) &
  Raw STM with DERIVATION_EDGES back to ALL source AND recalled event IDs (HIGH-4)
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal
from uuid import UUID, uuid4

from cat_ai.memory.privacy import PrivacyManager
from cat_ai.memory.sqlite_store import SqliteCognitiveStore
from cat_ai.schemas.common import (
    CapturePolicy,
    InformationLabel,
    Modality,
    PermissionTier,
    ProvenanceLevel,
    utc_now,
)
from cat_ai.schemas.executive import OutgoingAction
from cat_ai.schemas.state import SituationalState
from cat_ai.security.context_assembler import (
    CAPTURE_POLICY_RANK,
    FAIL_CLOSED_SCOPE,
    PROVENANCE_RANK,
    label_not_expired,
    label_permits_persistence,
    label_permitted_for_audience,
)
from cat_ai.state.world_state import InheritedRestriction, WindowTurn, WorldStateManager

logger = logging.getLogger(__name__)

OutputSink = Callable[[OutgoingAction], Awaitable[None]]
StreamDeltaSink = Callable[[str, str], Awaitable[None]]  # (target_stream_id, delta_text)
StreamEndSink = Callable[[str, bool], Awaitable[None]]  # (target_stream_id, was_aborted)
PlaybackStatus = Literal["completed", "interrupted", "failed"]
PlaybackEpochListener = Callable[[str, int, str], None]  # (stream_id, new_epoch, reason)


@dataclass(frozen=True)
class DeliveryAuthorization:
    """
    Snapshot of what authorized one `emit()` (Phase 2 refactor plan §5.3).

    A claim to re-validate before every adapter send, not a capability that stays valid: the
    coordinator re-checks it against current fences, audience revision, expiry and the caller's
    abort handle before each sink. Content an adapter has already accepted is not recalled.
    """

    target_stream_id: str
    purpose: Literal["chat", "reminder", "nudge"]
    audience_revision: int
    label: InformationLabel
    allowed_scopes: tuple[str, ...] | None
    source_ids: tuple[str, ...]
    abort_event: asyncio.Event | None
    issued_at: datetime
    issued_monotonic: float


@dataclass(frozen=True)
class PlaybackTicket:
    """
    Per-delivery revocable authorization envelope for acoustic playback (Phase 3.3 A-C3).

    Wraps the coordinator's `DeliveryAuthorization` with a unique `playback_id`, `delivery_id`,
    and monotonic `playback_epoch`. Sinks re-validate via `revalidate_playback_ticket()` before
    synthesis, PCM enqueue, and playback commitment, while device callbacks gate on the atomic
    `playback_epoch` integer without touching SQLite or `asyncio`.
    """

    playback_id: UUID
    turn_token: UUID | None
    delivery_id: str | None
    target_stream_id: str
    playback_epoch: int
    audience_revision: int
    label: InformationLabel
    source_ids: tuple[str, ...]
    expires_at: datetime | None
    authorization: DeliveryAuthorization


@dataclass(frozen=True)
class PlaybackAck:
    """Per-session acoustic playback outcome returned by an `AudioPlaybackSink` (A-C3 / P8)."""

    playback_id: UUID
    target_stream_id: str
    delivery_id: str | None
    playback_epoch: int
    status: PlaybackStatus
    delivered_text: str | None = None
    reason: str = ""


AudioPlaybackSink = Callable[[OutgoingAction, PlaybackTicket], Awaitable[PlaybackAck]]


@dataclass
class _ActiveStream:
    """Per-turn active stream registration preventing overlapping-turn collisions (M5, P2)."""

    token: UUID
    abort_event: asyncio.Event
    source_event_ids: list[str]
    aborted_by_speech_stop: bool = False
    audience_revision: int | None = None
    label: InformationLabel | None = None
    allowed_scopes: tuple[str, ...] | None = None
    clock_offset: timedelta = timedelta(0)
    end_notified: bool = False


def _strictest_visibility_scope(
    fallback_scope: str,
    constraints: Sequence[str],
) -> str:
    """Select the narrowest single scope string consistent with `constraints` for SQLite/FTS5."""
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


def _synthesize_efference_label(
    *,
    label: InformationLabel | None,
    situation: SituationalState,
    visibility_scope: str,
    retention_expires_at: datetime | None,
    src_ids: Sequence[str],
) -> InformationLabel:
    """Compute conservative derived efference InformationLabel (CRITICAL-1 / ADD-3)."""
    dedup_sources = tuple(dict.fromkeys(s for s in src_ids if s))
    if label is None:
        vis = (visibility_scope,) if visibility_scope else (FAIL_CLOSED_SCOPE,)
        return InformationLabel(
            visibility_constraints=vis,
            capture_policy=situation.capture_policy,
            provenance="self_output",
            context_tainted=False,
            retention_class="derived",
            content_expires_at=retention_expires_at,
            source_ids=dedup_sources,
        )

    vis = label.visibility_constraints or (FAIL_CLOSED_SCOPE,)
    eff_capture = (
        label.capture_policy
        if CAPTURE_POLICY_RANK[label.capture_policy]
        >= CAPTURE_POLICY_RANK[situation.capture_policy]
        else situation.capture_policy
    )
    eff_provenance: ProvenanceLevel = (
        label.provenance
        if PROVENANCE_RANK.get(label.provenance, 0) < PROVENANCE_RANK["self_output"]
        else "self_output"
    )
    eff_tainted = label.context_tainted or (label.provenance == "external_untrusted")
    expiries = [dt for dt in (label.content_expires_at, retention_expires_at) if dt is not None]
    eff_expiry = min(expiries) if expiries else None
    all_sources = tuple(dict.fromkeys([*dedup_sources, *(s for s in label.source_ids if s)]))
    return InformationLabel(
        visibility_constraints=vis,
        capture_policy=eff_capture,
        provenance=eff_provenance,
        context_tainted=eff_tainted,
        retention_class="derived",
        content_expires_at=eff_expiry,
        source_ids=all_sources,
    )


class OutputCoordinator:
    """Deterministic output delivery, live streaming, SpeechStop handling, and Efference Copies."""

    def __init__(
        self,
        *,
        store: SqliteCognitiveStore,
        world_state: WorldStateManager,
        privacy: PrivacyManager,
    ) -> None:
        self._store = store
        self._world_state = world_state
        self._privacy = privacy
        self._sinks: list[OutputSink] = []
        self._text_sinks: list[OutputSink] = []
        self._audio_sinks: list[AudioPlaybackSink] = []
        self._playback_epoch_listeners: list[PlaybackEpochListener] = []
        self._stream_sinks: list[StreamDeltaSink] = []
        self._stream_end_sinks: list[StreamEndSink] = []
        self._stopped_streams: set[str] = set()
        self._active_streams: dict[str, dict[UUID, _ActiveStream]] = {}
        self._active_emits: dict[str, int] = {}
        self._playback_epochs: dict[str, int] = {}
        self._active_playbacks: dict[str, dict[UUID, PlaybackTicket]] = {}
        self._playback_acks: OrderedDict[UUID, PlaybackAck] = OrderedDict()

    def _has_active_playback(self, stream_id: str) -> bool:
        return bool(self._active_playbacks.get(stream_id))

    def _refresh_output_active(self, stream_id: str) -> None:
        is_active = (
            self._has_running_stream(stream_id)
            or self._active_emits.get(stream_id, 0) > 0
            or self._has_active_playback(stream_id)
        )
        self._world_state.set_output_active(stream_id, is_active)

    def _resolve_active_stream(
        self, stream_id: str, turn_token: UUID | None
    ) -> _ActiveStream | None:
        streams = self._active_streams.get(stream_id)
        if not streams:
            return None
        if turn_token is not None:
            return streams.get(turn_token)
        return next(reversed(streams.values()))

    def _has_running_stream(self, stream_id: str) -> bool:
        streams = self._active_streams.get(stream_id)
        return bool(streams) and any(not s.abort_event.is_set() for s in streams.values())

    def _has_aborted_stream(self, stream_id: str) -> bool:
        streams = self._active_streams.get(stream_id)
        return bool(streams) and any(s.aborted_by_speech_stop for s in streams.values())

    def _authorization_violation(self, auth: DeliveryAuthorization) -> str | None:
        """Return why `auth` no longer holds, or None if delivery may proceed (plan §5.3)."""
        if auth.abort_event is not None and auth.abort_event.is_set():
            return "aborted"
        if auth.source_ids and self._privacy.any_parent_fenced(list(auth.source_ids)):
            return "purge_fenced"
        if self._world_state.get_audience_revision(auth.target_stream_id) != auth.audience_revision:
            return "audience_revision_changed"
        if auth.allowed_scopes is not None and not label_permitted_for_audience(
            auth.label, auth.allowed_scopes
        ):
            return "audience_scope"
        elapsed = timedelta(seconds=time.monotonic() - auth.issued_monotonic)
        if not label_not_expired(auth.label, now=auth.issued_at + elapsed):
            return "expired"
        return None

    def _entry_violation(self, stream_id: str, entry: _ActiveStream) -> str | None:
        """Chunk/sink-boundary re-validation of an active stream registration."""
        if entry.abort_event.is_set():
            return "aborted"
        if (
            entry.audience_revision is not None
            and self._world_state.get_audience_revision(stream_id) != entry.audience_revision
        ):
            return "audience_revision_changed"
        if self._entry_is_fenced(entry):
            return "purge_fenced"
        if (
            entry.label is not None
            and entry.allowed_scopes is not None
            and not label_permitted_for_audience(entry.label, entry.allowed_scopes)
        ):
            return "audience_scope"
        if entry.label is not None and not label_not_expired(
            entry.label, now=utc_now() + entry.clock_offset
        ):
            return "expired"
        return None

    def _entry_is_fenced(self, entry: _ActiveStream) -> bool:
        check_ids = list(entry.source_event_ids)
        if entry.label is not None and entry.label.source_ids:
            check_ids.extend(entry.label.source_ids)
        return bool(check_ids) and self._privacy.any_parent_fenced(check_ids)

    async def _abort_active_entry(self, stream_id: str, entry: _ActiveStream) -> bool:
        """Abort `entry` immediately and invoke `on_end(stream_id, True)` at most once."""
        entry.abort_event.set()
        self._refresh_output_active(stream_id)
        if entry.end_notified:
            return False
        entry.end_notified = True
        await self._notify_stream_end(stream_id, True)
        return True

    async def _notify_stream_end(self, stream_id: str, aborted: bool) -> None:
        """Tell every stream-end sink; one that raises (a client gone away) is logged and
        skipped, so it cannot abort the turn that owns the stream (P4-3)."""
        for end_sink in self._stream_end_sinks:
            try:
                await end_sink(stream_id, aborted)
            except Exception as exc:  # noqa: BLE001 - fail closed on adapter sink failure (P4-3)
                logger.warning("Stream end sink failed for stream %s: %s", stream_id, exc)

    def register_sink(self, sink: OutputSink) -> None:
        self._sinks.append(sink)

    def register_text_sink(self, sink: OutputSink) -> None:
        """Register a non-audio text/private fallback sink usable for reminders under SpeechStop."""
        self._text_sinks.append(sink)

    def register_audio_sink(
        self,
        sink: AudioPlaybackSink,
        *,
        on_epoch_invalidated: PlaybackEpochListener | None = None,
    ) -> None:
        """
        Register a revocable finalized-speech acoustic sink (A-C3 / A-C4).

        Audio sinks receive ONLY finalized, validated `OutgoingAction`s paired with a
        `PlaybackTicket`—never speculative `StreamDeltaSink` token chunks.
        """
        self._audio_sinks.append(sink)
        if on_epoch_invalidated is not None:
            self._playback_epoch_listeners.append(on_epoch_invalidated)

    def unregister_audio_sink(
        self,
        sink: AudioPlaybackSink,
        *,
        on_epoch_invalidated: PlaybackEpochListener | None = None,
    ) -> None:
        """Remove a previously registered audio sink and optional epoch listener."""
        self._audio_sinks = [s for s in self._audio_sinks if s != sink]
        if on_epoch_invalidated is not None:
            self.unregister_playback_epoch_listener(on_epoch_invalidated)

    def register_playback_epoch_listener(self, listener: PlaybackEpochListener) -> None:
        """Register a synchronous callback-safe listener notified on every epoch bump (A-C3)."""
        if listener not in self._playback_epoch_listeners:
            self._playback_epoch_listeners.append(listener)

    def unregister_playback_epoch_listener(self, listener: PlaybackEpochListener) -> None:
        """Unregister a previously registered playback epoch listener."""
        self._playback_epoch_listeners = [
            fn for fn in self._playback_epoch_listeners if fn != listener
        ]

    def register_stream_sink(
        self, sink: StreamDeltaSink, *, on_end: StreamEndSink | None = None
    ) -> None:
        """Register an incremental token sink receiving safe streamed deltas before JSON finishes."""
        self._stream_sinks.append(sink)
        if on_end is not None:
            self._stream_end_sinks.append(on_end)

    @property
    def has_output_sinks(self) -> bool:
        return bool(self._sinks)

    @property
    def has_text_sinks(self) -> bool:
        return bool(self._text_sinks)

    @property
    def has_audio_sinks(self) -> bool:
        return bool(self._audio_sinks)

    @property
    def has_stream_sinks(self) -> bool:
        return bool(self._stream_sinks)

    def current_playback_epoch(self, stream_id: str) -> int:
        """Return the current monotonic playback epoch for `stream_id` (O(1), callback-safe)."""
        return self._playback_epochs.get(stream_id, 1)

    def invalidate_playback_epoch(
        self,
        stream_id: str,
        *,
        reason: str = "playback_invalidated",
        target_epoch: int | None = None,
    ) -> int:
        """
        Synchronously advance `stream_id`'s playback epoch and notify device epoch gates (A-C3).

        If `target_epoch` is strictly older than the current epoch, the stale invalidation is
        ignored so a delayed stop from an earlier turn cannot disrupt a newer playback session.
        """
        cur = self.current_playback_epoch(stream_id)
        if target_epoch is not None and target_epoch < cur:
            return cur
        new_epoch = cur + 1
        self._playback_epochs[stream_id] = new_epoch
        active = self._active_playbacks.get(stream_id)
        if active:
            stale_ids = [pid for pid, t in active.items() if t.playback_epoch <= cur]
            for pid in stale_ids:
                active.pop(pid, None)
            if not active:
                self._active_playbacks.pop(stream_id, None)
        self._refresh_output_active(stream_id)
        for listener in list(self._playback_epoch_listeners):
            try:
                listener(stream_id, new_epoch, reason)
            except Exception as exc:  # noqa: BLE001 - isolate playback epoch listener faults
                logger.warning("Playback epoch listener failed for %s: %s", stream_id, exc)
        return new_epoch

    def handle_local_playback_interrupt(
        self,
        stream_id: str,
        *,
        route_id: str = "local_room_audio",
        target_epoch: int | None = None,
        reason: str = "vad_barge_in",
    ) -> int:
        """
        Scoped physical playback interrupt (A-H2 / A-C3): invalidates only the acoustic
        playback epoch on `stream_id` without aborting unrelated turns or cancelling goals.
        """
        return self.invalidate_playback_epoch(
            stream_id,
            reason=f"{route_id}:{reason}",
            target_epoch=target_epoch,
        )

    def invalidate_fenced_playbacks(self, fenced_ids: set[str]) -> int:
        """Synchronously revoke active playback epochs derived from newly purged/expired IDs."""
        if not fenced_ids or not self._active_playbacks:
            return 0
        invalidated = 0
        for stream_id, tickets in list(self._active_playbacks.items()):
            if any(
                (set(t.source_ids) & fenced_ids)
                or (t.source_ids and self._privacy.any_parent_fenced(list(t.source_ids)))
                for t in tickets.values()
            ):
                self.invalidate_playback_epoch(stream_id, reason="purge_fenced")
                invalidated += 1
        return invalidated

    def revalidate_playback_ticket(self, ticket: PlaybackTicket) -> str | None:
        """Re-check a `PlaybackTicket` against live epoch, SpeechStop, fences, audience & expiry."""
        if self.current_playback_epoch(ticket.target_stream_id) != ticket.playback_epoch:
            return "playback_epoch_invalidated"
        if ticket.target_stream_id in self._stopped_streams:
            return "speech_stopped"
        return self._authorization_violation(ticket.authorization)

    def acknowledge_playback(self, ack: PlaybackAck) -> bool:
        """
        Record per-session playback completion/interruption/failure for `ack.playback_id` (A-C3).

        Ignores stale/delayed acknowledgements from superseded epochs without disturbing active
        sessions in newer epochs, while recording the first terminal ack for `ack.playback_id`.
        """
        if ack.playback_id not in self._playback_acks:
            self._playback_acks[ack.playback_id] = ack
            while len(self._playback_acks) > 256:
                self._playback_acks.popitem(last=False)
        active = self._active_playbacks.get(ack.target_stream_id)
        if not active or ack.playback_id not in active:
            return False
        ticket = active[ack.playback_id]
        if ticket.playback_epoch != ack.playback_epoch:
            return False
        active.pop(ack.playback_id, None)
        if not active:
            self._active_playbacks.pop(ack.target_stream_id, None)
        self._refresh_output_active(ack.target_stream_id)
        return True

    def get_playback_ack(self, playback_id: UUID) -> PlaybackAck | None:
        return self._playback_acks.get(playback_id)

    def _mint_playback_ticket(
        self,
        auth: DeliveryAuthorization,
        *,
        delivery_id: str | None,
        turn_token: UUID | None = None,
    ) -> PlaybackTicket:
        return PlaybackTicket(
            playback_id=uuid4(),
            turn_token=turn_token,
            delivery_id=delivery_id,
            target_stream_id=auth.target_stream_id,
            playback_epoch=self.current_playback_epoch(auth.target_stream_id),
            audience_revision=auth.audience_revision,
            label=auth.label,
            source_ids=auth.source_ids,
            expires_at=auth.label.content_expires_at,
            authorization=auth,
        )

    def is_speech_stopped(self, stream_id: str) -> bool:
        return stream_id in self._stopped_streams

    def begin_stream(
        self,
        stream_id: str,
        *,
        source_event_ids: list[str] | None = None,
        turn_token: UUID | None = None,
        audience_revision: int | None = None,
        label: InformationLabel | None = None,
        allowed_scopes: tuple[str, ...] | None = None,
        now: datetime | None = None,
    ) -> asyncio.Event:
        """Create a fresh abort_event for an upcoming Executive turn on `stream_id`."""
        self._stopped_streams.discard(stream_id)
        token = turn_token if turn_token is not None else uuid4()
        ev = asyncio.Event()
        merged_sources = list(
            dict.fromkeys(
                [
                    *(source_event_ids or ()),
                    *(label.source_ids if label is not None else ()),
                ]
            )
        )
        clock_offset = timedelta(0)
        if now is not None:
            delta = now - utc_now()
            if abs(delta.total_seconds()) > 10.0:
                clock_offset = delta
        streams = self._active_streams.setdefault(stream_id, {})
        streams.pop(token, None)
        streams[token] = _ActiveStream(
            token=token,
            abort_event=ev,
            source_event_ids=merged_sources,
            audience_revision=audience_revision,
            label=label,
            allowed_scopes=allowed_scopes,
            clock_offset=clock_offset,
        )
        self._world_state.set_output_active(stream_id, True)
        return ev

    async def invalidate_stream(
        self,
        stream_id: str,
        *,
        reason: str = "audience_or_policy_changed",
        force: bool = False,
    ) -> int:
        """
        Abort active streams on `stream_id` whose `audience_revision` is stale (or all
        unpinned/fenced/forced streams on policy change), invoking abort callbacks once (P2).
        """
        _ = reason
        streams = self._active_streams.get(stream_id)
        current_rev = self._world_state.get_audience_revision(stream_id)
        if self._has_active_playback(stream_id):
            has_stale_playback = force or any(
                t.audience_revision != current_rev
                or self._authorization_violation(t.authorization) is not None
                for t in self._active_playbacks[stream_id].values()
            )
            if has_stale_playback:
                self.invalidate_playback_epoch(stream_id, reason=reason)
        if not streams:
            return 0
        aborted_count = 0
        for entry in list(streams.values()):
            rev_mismatch = entry.audience_revision is None or entry.audience_revision != current_rev
            fenced = self._entry_is_fenced(entry)
            scope_violation = (
                entry.label is not None
                and entry.allowed_scopes is not None
                and not label_permitted_for_audience(entry.label, entry.allowed_scopes)
            )
            expired = entry.label is not None and not label_not_expired(
                entry.label, now=utc_now() + entry.clock_offset
            )
            if not (force or rev_mismatch or fenced or scope_violation or expired):
                continue
            if await self._abort_active_entry(stream_id, entry):
                aborted_count += 1
        return aborted_count

    async def end_stream(
        self,
        stream_id: str,
        *,
        aborted: bool = False,
        turn_token: UUID | None = None,
    ) -> None:
        popped_entry: _ActiveStream | None = None
        streams = self._active_streams.get(stream_id)
        if streams:
            if turn_token is not None:
                popped_entry = streams.pop(turn_token, None)
            else:
                last_token = next(reversed(streams))
                popped_entry = streams.pop(last_token, None)
            if not streams:
                self._active_streams.pop(stream_id, None)

        # Clear _stopped_streams once all SpeechStop-aborted streams & active emits have ended (HIGH-4/M4)
        if (
            aborted
            and self._active_emits.get(stream_id, 0) == 0
            and not self._has_aborted_stream(stream_id)
        ):
            self._stopped_streams.discard(stream_id)

        self._refresh_output_active(stream_id)

        if popped_entry is None or not popped_entry.end_notified:
            await self._notify_stream_end(stream_id, aborted)

    async def emit_stream_delta(
        self,
        stream_id: str,
        delta: str,
        *,
        turn_token: UUID | None = None,
    ) -> bool:
        """
        Forward a safe incremental reply chunk with chunk-boundary revalidation of
        `audience_revision`, Purge Fence, `InformationLabel`, and `SpeechStop` (HIGH-3, M5, P2).
        Returns True iff the chunk was admitted and delivered, False if aborted/suppressed.
        """
        entry = self._resolve_active_stream(stream_id, turn_token)
        if entry is not None:
            if entry.abort_event.is_set():
                return False
            if self._entry_violation(stream_id, entry) is not None:
                await self._abort_active_entry(stream_id, entry)
                return False
        elif turn_token is not None or stream_id in self._stopped_streams:
            return False

        if not delta:
            return True

        for sink in self._stream_sinks:
            # Re-validate before every sink, not once per chunk (plan §5.3, R-OUT1).
            if entry is not None:
                if entry.abort_event.is_set():
                    return False
                if self._entry_violation(stream_id, entry) is not None:
                    await self._abort_active_entry(stream_id, entry)
                    return False
            try:
                await sink(stream_id, delta)
            except Exception as exc:  # noqa: BLE001 - fail closed on adapter sink failure (P4-3)
                # Like a failed text sink: the reply is not delivered. Abort the stream so the
                # deliberation ends as aborted and the turn settles its goal (P4-3).
                logger.warning("Stream sink failed for stream %s: %s", stream_id, exc)
                if entry is not None:
                    await self._abort_active_entry(stream_id, entry)
                return False
        return True

    def handle_speech_stop(self, stream_id: str) -> None:
        """Stop output playback (and abort active SSE streams) while keeping background goals alive."""
        self._stopped_streams.add(stream_id)
        streams = self._active_streams.get(stream_id)
        if streams:
            for entry in streams.values():
                entry.aborted_by_speech_stop = True
                entry.abort_event.set()
        self.invalidate_playback_epoch(stream_id, reason="speech_stop")

    def clear_speech_stop(self, stream_id: str) -> None:
        self._stopped_streams.discard(stream_id)

    async def emit(
        self,
        *,
        trace_id: UUID,
        goal_id: UUID,
        target_stream_id: str,
        text: str | None,
        verbatim_block: str | None = None,
        action_ids: tuple[UUID, ...] = (),
        source_event_ids: list[str] | None = None,
        visibility_scope: str = "household",
        modality: Modality = Modality.TEXT,
        persist_efference: bool = True,
        label: InformationLabel | None = None,
        expected_audience_revision: int | None = None,
        delivery_kind: Literal["chat", "reminder", "nudge"] = "chat",
        delivery_id: str | None = None,
        retention_expires_at: datetime | None = None,
        allowed_scopes: tuple[str, ...] | None = None,
        now: datetime | None = None,
        abort_event: asyncio.Event | None = None,
        efference_restrictions: tuple[InheritedRestriction, ...] = (),
    ) -> OutgoingAction | None:
        """
        Emit an OutgoingAction with audience/label/expiry/fence revalidation, playback vs. reminder
        delivery separation (HIGH-6 / P8), sink failure detection, verbatim_block preservation,
        and labelled Efference Copy persistence (CRITICAL-1 / ADD-3 / C7.2).

        The checks are captured as a `DeliveryAuthorization` and re-validated before every
        sink, together with `abort_event` (the caller's turn or goal lifecycle handle, if any).
        Once any check fails, no further sink receives the action and no Efference Copy is
        recorded; sinks that already received it are not retracted (plan §5.3).

        `efference_restrictions` (D-G) are attached to the recorded Efference Copy so later
        replies can bound what they inherit from it; leave empty when not tracked.
        """
        effective_now = now or utc_now()

        # Respect Purge Fence: never emit an action derived from already-forgotten source events
        raw_src_ids = list(source_event_ids or ())
        if label is not None and label.source_ids:
            raw_src_ids.extend(label.source_ids)
        src_ids = list(dict.fromkeys(s for s in raw_src_ids if s))
        if src_ids and self._privacy.any_parent_fenced(src_ids):
            return None

        sit = self._world_state.get_situation(target_stream_id)
        if (
            expected_audience_revision is not None
            and expected_audience_revision != sit.audience_revision
        ):
            return None

        if (
            label is not None
            and allowed_scopes is not None
            and not label_permitted_for_audience(label, allowed_scopes)
        ):
            return None

        if label is not None and not label_not_expired(label, now=effective_now):
            return None

        eff_label = _synthesize_efference_label(
            label=label,
            situation=sit,
            visibility_scope=visibility_scope,
            retention_expires_at=retention_expires_at,
            src_ids=src_ids,
        )
        if allowed_scopes is not None and not label_permitted_for_audience(
            eff_label, allowed_scopes
        ):
            return None
        if not label_not_expired(eff_label, now=effective_now):
            return None

        auth = DeliveryAuthorization(
            target_stream_id=target_stream_id,
            purpose=delivery_kind,
            audience_revision=(
                expected_audience_revision
                if expected_audience_revision is not None
                else sit.audience_revision
            ),
            label=eff_label,
            allowed_scopes=allowed_scopes,
            source_ids=tuple(src_ids),
            abort_event=abort_event,
            issued_at=effective_now,
            issued_monotonic=time.monotonic(),
        )
        if self._authorization_violation(auth) is not None:
            return None

        # HIGH-6 / P8: Separate SpeechStop playback suppression from reminder delivery lifecycle
        using_text_fallback = False
        if target_stream_id in self._stopped_streams:
            if delivery_kind == "reminder":
                if self._text_sinks:
                    using_text_fallback = True
                else:
                    # Keep stream stopped & return None so caller leaves reminder in DUE state
                    return None
            else:
                self._stopped_streams.discard(target_stream_id)
                return None

        target_sinks = (
            []
            if using_text_fallback
            else (
                list(self._sinks)
                if self._sinks
                else (
                    list(self._text_sinks)
                    if (delivery_kind == "reminder" and not self._audio_sinks)
                    else []
                )
            )
        )
        audio_sinks = [] if using_text_fallback else list(self._audio_sinks)
        effective_modality = (
            Modality.TEXT
            if using_text_fallback
            else (Modality.AUDIO if (not target_sinks and audio_sinks) else modality)
        )

        out_action = OutgoingAction(
            trace_id=trace_id,
            goal_id=goal_id,
            target_stream_id=target_stream_id,
            target_modality=effective_modality,
            text=text,
            verbatim_block=verbatim_block,
            action_ids=action_ids,
            audience_revision=sit.audience_revision,
            delivery_id=delivery_id,
            label=eff_label,
            created_at=effective_now,
        )

        delivered_ok = True
        stopped_mid_emit = False
        if using_text_fallback:
            if not self._text_sinks:
                delivered_ok = False
            for text_sink in self._text_sinks:
                if self._authorization_violation(auth) is not None:
                    delivered_ok = False
                    break
                try:
                    await text_sink(out_action)
                except Exception as exc:  # noqa: BLE001 - fail closed on adapter sink failure (P8)
                    logger.warning(
                        "Text fallback sink failed for stream %s (delivery_kind=%s): %s",
                        target_stream_id,
                        delivery_kind,
                        exc,
                    )
                    delivered_ok = False
                    break
        else:
            if delivery_kind == "reminder" and not target_sinks and not audio_sinks:
                return None
            self._active_emits[target_stream_id] = self._active_emits.get(target_stream_id, 0) + 1
            self._world_state.set_output_active(target_stream_id, True)
            non_audio_delivered = False
            audio_failed_or_interrupted = False
            try:
                for sink in target_sinks:
                    if target_stream_id in self._stopped_streams:
                        stopped_mid_emit = True
                        delivered_ok = False
                        break
                    violation = self._authorization_violation(auth)
                    if violation is not None:
                        logger.debug(
                            "Stopped emit to %s before sink: %s", target_stream_id, violation
                        )
                        delivered_ok = False
                        break
                    try:
                        await sink(out_action)
                    except Exception as exc:  # noqa: BLE001 - fail closed on adapter sink failure (P8)
                        logger.warning(
                            "Output sink failed for stream %s (delivery_kind=%s): %s",
                            target_stream_id,
                            delivery_kind,
                            exc,
                        )
                        delivered_ok = False
                        break
                    non_audio_delivered = True
                    if delivery_kind == "reminder" and target_stream_id in self._stopped_streams:
                        stopped_mid_emit = True
                        delivered_ok = False
                        break

                if delivered_ok and audio_sinks:
                    for audio_sink in audio_sinks:
                        if target_stream_id in self._stopped_streams:
                            stopped_mid_emit = True
                            audio_failed_or_interrupted = True
                            break
                        violation = self._authorization_violation(auth)
                        if violation is not None:
                            logger.debug(
                                "Stopped audio emit to %s before sink: %s",
                                target_stream_id,
                                violation,
                            )
                            audio_failed_or_interrupted = True
                            break
                        ticket = self._mint_playback_ticket(auth, delivery_id=delivery_id)
                        self._active_playbacks.setdefault(target_stream_id, {})[
                            ticket.playback_id
                        ] = ticket
                        self._world_state.set_output_active(target_stream_id, True)
                        ack: PlaybackAck | None = None
                        try:
                            ack = await audio_sink(out_action, ticket)
                        except Exception as exc:  # noqa: BLE001 - fail closed on audio sink failure
                            logger.warning(
                                "Audio sink failed for stream %s (delivery_kind=%s): %s",
                                target_stream_id,
                                delivery_kind,
                                exc,
                            )
                            ack = PlaybackAck(
                                playback_id=ticket.playback_id,
                                target_stream_id=target_stream_id,
                                delivery_id=delivery_id,
                                playback_epoch=ticket.playback_epoch,
                                status="failed",
                                reason=str(exc),
                            )
                        finally:
                            if (
                                ack is not None
                                and ack.playback_id == ticket.playback_id
                                and ack.target_stream_id == target_stream_id
                            ):
                                effective_ack = ack
                            else:
                                # Always retire the minted ticket on missing/mismatched ack so it
                                # cannot leak in `_active_playbacks` or corrupt another playback's ack.
                                effective_ack = PlaybackAck(
                                    playback_id=ticket.playback_id,
                                    target_stream_id=target_stream_id,
                                    delivery_id=delivery_id,
                                    playback_epoch=ticket.playback_epoch,
                                    status="failed",
                                    reason="no_ack" if ack is None else "mismatched_ack",
                                )
                            self.acknowledge_playback(effective_ack)

                        post_violation = self.revalidate_playback_ticket(ticket)
                        if (
                            ack is None
                            or ack.status != "completed"
                            or ack.playback_id != ticket.playback_id
                            or ack.target_stream_id != target_stream_id
                            or ack.playback_epoch != ticket.playback_epoch
                            or post_violation is not None
                        ):
                            audio_failed_or_interrupted = True
                            if target_stream_id in self._stopped_streams:
                                stopped_mid_emit = True
                            break

                if audio_failed_or_interrupted:
                    if delivery_kind == "reminder" and non_audio_delivered:
                        # A-C3 / P8: A non-audio sink already delivered this reminder; preserve
                        # delivery success so callers do not leave it DUE and re-deliver duplicates.
                        delivered_ok = True
                    elif delivery_kind == "reminder" and not non_audio_delivered and self._text_sinks:
                        # A-C3 / P8: Interrupted/failed audio reminder falls back to eligible text
                        # sinks; if those also fail or auth is violated, reminder remains DUE.
                        fallback_action = out_action.model_copy(
                            update={"target_modality": Modality.TEXT}
                        )
                        fallback_ok = True
                        for text_sink in self._text_sinks:
                            if self._authorization_violation(auth) is not None:
                                fallback_ok = False
                                break
                            try:
                                await text_sink(fallback_action)
                            except Exception as exc:  # noqa: BLE001 - fail closed on fallback error
                                logger.warning(
                                    "Reminder text fallback after audio interrupt failed on %s: %s",
                                    target_stream_id,
                                    exc,
                                )
                                fallback_ok = False
                                break
                        delivered_ok = fallback_ok
                        if fallback_ok:
                            out_action = fallback_action
                    else:
                        delivered_ok = False
            finally:
                remaining_emits = self._active_emits.get(target_stream_id, 1) - 1
                if remaining_emits <= 0:
                    self._active_emits.pop(target_stream_id, None)
                    # Clear SpeechStop flag triggered during this active emit() once no aborted stream
                    # remains, so subsequent non-streaming emits are not silently swallowed (Pass 3 M4).
                    # Keep stream stopped when SpeechStop interrupted a reminder emit so callers leave
                    # the reminder in DUE state rather than marking it DELIVERED (MEDIUM-4).
                    if not self._has_aborted_stream(target_stream_id) and not (
                        delivery_kind == "reminder" and stopped_mid_emit
                    ):
                        self._stopped_streams.discard(target_stream_id)
                else:
                    self._active_emits[target_stream_id] = remaining_emits
                self._refresh_output_active(target_stream_id)

        if not delivered_ok:
            return None

        # Record labelled Efference Copy back into WorldState + Raw STM (CRITICAL-1 / ADD-3 / M10)
        if text and verbatim_block:
            efference_text = f"{text}\n{verbatim_block}"
        elif verbatim_block:
            efference_text = verbatim_block
        else:
            efference_text = text or ""

        if efference_text:
            if src_ids and self._privacy.any_parent_fenced(src_ids):
                return None
            sit_after = self._world_state.get_situation(target_stream_id)
            if (
                expected_audience_revision is not None
                and sit_after.audience_revision != expected_audience_revision
            ):
                return None

            eff_event_id = str(uuid4())
            self._world_state.record_turn(
                WindowTurn(
                    event_id=eff_event_id,
                    stream_id=target_stream_id,
                    speaker_person_id="self",
                    speaker_label="cat-ai",
                    speaker_permission=PermissionTier.OWNER,
                    identity_confidence=1.0,
                    content=efference_text,
                    is_efference_copy=True,
                    timestamp=effective_now,
                    label=eff_label,
                    restrictions=efference_restrictions,
                )
            )
            self._world_state.mark_ai_utterance_mono(target_stream_id)

            should_persist = (
                persist_efference
                and sit_after.capture_policy != CapturePolicy.NO_STORE
                and eff_label.capture_policy != CapturePolicy.NO_STORE
                and label_permits_persistence(eff_label)
            )
            if should_persist:
                eff_vis_scope = _strictest_visibility_scope(
                    visibility_scope, eff_label.visibility_constraints
                )
                exp_candidates = [
                    dt
                    for dt in (eff_label.content_expires_at, retention_expires_at)
                    if dt is not None
                ]
                eff_retention_expires_at = min(exp_candidates) if exp_candidates else None
                node_kinds = await self._store.classify_node_kinds(src_ids) if src_ids else {}
                if src_ids and self._privacy.any_parent_fenced(src_ids):
                    self._world_state.evict_ids({eff_event_id})
                    return None
                stm_parent_ids = [pid for pid in src_ids if node_kinds.get(pid) != "source_anchor"]
                persisted = await self._store.append_short_term_event(
                    event_id=eff_event_id,
                    trace_id=str(trace_id),
                    goal_id=str(goal_id),
                    stream_id=target_stream_id,
                    visibility_scope=eff_vis_scope,
                    visibility_constraints=eff_label.visibility_constraints,
                    speaker_person_id="self",
                    raw_content=efference_text,
                    provenance=eff_label.provenance,
                    context_tainted=eff_label.context_tainted,
                    retention_class="derived",
                    retention_expires_at=eff_retention_expires_at,
                    event_timestamp=effective_now,
                    is_efference_copy=True,
                    capture_policy=eff_label.capture_policy,
                    parent_event_ids=stm_parent_ids,
                )
                if persisted:
                    for pid in src_ids:
                        await self._store.add_derivation_edge(
                            parent_id=pid,
                            parent_kind=node_kinds.get(pid, "short_term_event"),
                            child_id=eff_event_id,
                            child_kind="short_term_event",
                            now=effective_now,
                        )
                else:
                    self._world_state.evict_ids({eff_event_id})

        return out_action

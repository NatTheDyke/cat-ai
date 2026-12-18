"""
Deterministic OutputCoordinator (ARCHITECTURE.md v2.2 §9).

- Zero LLM calls (no redundant synthesis pass)
- Live token streaming callbacks wired from SafeReplyStreamer with Purge Fence & SpeechStop (HIGH-3)
- Honors SpeechStopSignal immediately (aborting active streams while preserving goals)
- Routes private WatchItem nudges to `dm:<owner>` so shared rooms never hear private context
- Respects CapturePolicy.NO_STORE / ephemeral turns (CRITICAL-3)
- Persists Efference Copies to WorldState & Raw STM with DERIVATION_EDGES back to ALL source
  AND recalled event IDs (HIGH-4)
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from uuid import UUID, uuid4

from cat_ai.memory.privacy import PrivacyManager
from cat_ai.memory.sqlite_store import SqliteCognitiveStore
from cat_ai.schemas.common import CapturePolicy, Modality, PermissionTier, utc_now
from cat_ai.schemas.executive import OutgoingAction
from cat_ai.state.world_state import WindowTurn, WorldStateManager

OutputSink = Callable[[OutgoingAction], Awaitable[None]]
StreamDeltaSink = Callable[[str, str], Awaitable[None]]  # (target_stream_id, delta_text)
StreamEndSink = Callable[[str, bool], Awaitable[None]]  # (target_stream_id, was_aborted)


@dataclass
class _ActiveStream:
    """Per-turn active stream registration preventing overlapping-turn collisions (M5)."""

    token: UUID
    abort_event: asyncio.Event
    source_event_ids: list[str]
    aborted_by_speech_stop: bool = False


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
        self._stream_sinks: list[StreamDeltaSink] = []
        self._stream_end_sinks: list[StreamEndSink] = []
        self._stopped_streams: set[str] = set()
        self._active_streams: dict[str, dict[UUID, _ActiveStream]] = {}
        self._active_emits: dict[str, int] = {}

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

    def register_sink(self, sink: OutputSink) -> None:
        self._sinks.append(sink)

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
    def has_stream_sinks(self) -> bool:
        return bool(self._stream_sinks)

    def begin_stream(
        self,
        stream_id: str,
        *,
        source_event_ids: list[str] | None = None,
        turn_token: UUID | None = None,
    ) -> asyncio.Event:
        """Create a fresh abort_event for an upcoming Executive turn on `stream_id`."""
        self._stopped_streams.discard(stream_id)
        token = turn_token if turn_token is not None else uuid4()
        ev = asyncio.Event()
        streams = self._active_streams.setdefault(stream_id, {})
        streams.pop(token, None)
        streams[token] = _ActiveStream(
            token=token,
            abort_event=ev,
            source_event_ids=list(source_event_ids or ()),
        )
        self._world_state.set_output_active(stream_id, True)
        return ev

    async def end_stream(
        self,
        stream_id: str,
        *,
        aborted: bool = False,
        turn_token: UUID | None = None,
    ) -> None:
        streams = self._active_streams.get(stream_id)
        if streams:
            if turn_token is not None:
                streams.pop(turn_token, None)
            else:
                last_token = next(reversed(streams))
                streams.pop(last_token, None)
            if not streams:
                self._active_streams.pop(stream_id, None)

        # Clear _stopped_streams once all SpeechStop-aborted streams & active emits have ended (HIGH-4/M4)
        if (
            aborted
            and self._active_emits.get(stream_id, 0) == 0
            and not self._has_aborted_stream(stream_id)
        ):
            self._stopped_streams.discard(stream_id)

        if not self._has_running_stream(stream_id) and self._active_emits.get(stream_id, 0) == 0:
            self._world_state.set_output_active(stream_id, False)

        for end_sink in self._stream_end_sinks:
            await end_sink(stream_id, aborted)

    async def emit_stream_delta(
        self,
        stream_id: str,
        delta: str,
        *,
        turn_token: UUID | None = None,
    ) -> None:
        """Forward a safe incremental reply chunk, honoring SpeechStop AND Purge Fence (HIGH-3/M5)."""
        if not delta:
            return
        entry = self._resolve_active_stream(stream_id, turn_token)
        if entry is not None:
            if entry.abort_event.is_set():
                return
            if entry.source_event_ids and self._privacy.any_parent_fenced(entry.source_event_ids):
                entry.abort_event.set()
                return
        elif turn_token is not None or stream_id in self._stopped_streams:
            return
        for sink in self._stream_sinks:
            await sink(stream_id, delta)

    def handle_speech_stop(self, stream_id: str) -> None:
        """Stop output playback (and abort active SSE streams) while keeping background goals alive."""
        self._stopped_streams.add(stream_id)
        streams = self._active_streams.get(stream_id)
        if streams:
            for entry in streams.values():
                entry.aborted_by_speech_stop = True
                entry.abort_event.set()
        self._world_state.set_output_active(stream_id, False)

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
    ) -> OutgoingAction | None:
        """Emit an OutgoingAction and record its Efference Copy + lineage edges."""
        # Respect Purge Fence: never emit an action derived from already-forgotten source events
        src_ids = list(dict.fromkeys(source_event_ids or ()))
        if src_ids and self._privacy.any_parent_fenced(src_ids):
            return None

        if target_stream_id in self._stopped_streams:
            self._stopped_streams.discard(target_stream_id)
            return None

        now = utc_now()
        out_action = OutgoingAction(
            trace_id=trace_id,
            goal_id=goal_id,
            target_stream_id=target_stream_id,
            target_modality=modality,
            text=text,
            verbatim_block=verbatim_block,
            action_ids=action_ids,
            created_at=now,
        )

        self._active_emits[target_stream_id] = self._active_emits.get(target_stream_id, 0) + 1
        self._world_state.set_output_active(target_stream_id, True)
        try:
            for sink in self._sinks:
                if target_stream_id in self._stopped_streams:
                    break
                await sink(out_action)
        finally:
            remaining_emits = self._active_emits.get(target_stream_id, 1) - 1
            if remaining_emits <= 0:
                self._active_emits.pop(target_stream_id, None)
                # Clear SpeechStop flag triggered during this active emit() once no aborted stream
                # remains, so subsequent non-streaming emits are not silently swallowed (Pass 3 M4)
                if not self._has_aborted_stream(target_stream_id):
                    self._stopped_streams.discard(target_stream_id)
            else:
                self._active_emits[target_stream_id] = remaining_emits
            if not self._has_running_stream(target_stream_id) and remaining_emits <= 0:
                self._world_state.set_output_active(target_stream_id, False)

        # Record Efference Copy back into WorldState + Raw STM (respecting CapturePolicy & NO_STORE!)
        efference_text = text or ""
        if verbatim_block:
            efference_text = f"{efference_text}\n{verbatim_block}".strip()

        if efference_text:
            if src_ids and self._privacy.any_parent_fenced(src_ids):
                return None
            eff_event_id = str(uuid4())
            sit = self._world_state.get_situation(target_stream_id)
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
                    timestamp=now,
                )
            )
            if persist_efference and sit.capture_policy != CapturePolicy.NO_STORE:
                persisted = await self._store.append_short_term_event(
                    event_id=eff_event_id,
                    trace_id=str(trace_id),
                    goal_id=str(goal_id),
                    stream_id=target_stream_id,
                    visibility_scope=visibility_scope,
                    speaker_person_id="self",
                    raw_content=efference_text,
                    provenance="self_output",
                    event_timestamp=now,
                    is_efference_copy=True,
                    capture_policy=sit.capture_policy,
                    parent_event_ids=src_ids,
                )
                if persisted:
                    for pid in src_ids:
                        await self._store.add_derivation_edge(
                            parent_id=pid,
                            parent_kind="short_term_event",
                            child_id=eff_event_id,
                            child_kind="short_term_event",
                            now=now,
                        )
                else:
                    self._world_state.evict_ids({eff_event_id})

        return out_action

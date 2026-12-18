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
from uuid import UUID, uuid4

from cat_ai.memory.privacy import PrivacyManager
from cat_ai.memory.sqlite_store import SqliteCognitiveStore
from cat_ai.schemas.common import CapturePolicy, Modality, PermissionTier, utc_now
from cat_ai.schemas.executive import OutgoingAction
from cat_ai.state.world_state import WindowTurn, WorldStateManager

OutputSink = Callable[[OutgoingAction], Awaitable[None]]
StreamDeltaSink = Callable[[str, str], Awaitable[None]]  # (target_stream_id, delta_text)
StreamEndSink = Callable[[str, bool], Awaitable[None]]  # (target_stream_id, was_aborted)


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
        self._stream_aborts: dict[str, asyncio.Event] = {}
        self._stream_sources: dict[str, list[str]] = {}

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
        self, stream_id: str, *, source_event_ids: list[str] | None = None
    ) -> asyncio.Event:
        """Create a fresh abort_event for an upcoming Executive stream on `stream_id`."""
        self._stopped_streams.discard(stream_id)
        ev = asyncio.Event()
        self._stream_aborts[stream_id] = ev
        self._stream_sources[stream_id] = list(source_event_ids or ())
        self._world_state.set_output_active(stream_id, True)
        return ev

    async def end_stream(self, stream_id: str, *, aborted: bool = False) -> None:
        self._stream_aborts.pop(stream_id, None)
        self._stream_sources.pop(stream_id, None)
        self._world_state.set_output_active(stream_id, False)
        for end_sink in self._stream_end_sinks:
            await end_sink(stream_id, aborted)

    async def emit_stream_delta(self, stream_id: str, delta: str) -> None:
        """Forward a safe incremental reply chunk, honoring SpeechStop AND Purge Fence (HIGH-3)."""
        if not delta or stream_id in self._stopped_streams:
            return
        src_ids = self._stream_sources.get(stream_id, [])
        if src_ids and self._privacy.any_parent_fenced(src_ids):
            ev = self._stream_aborts.get(stream_id)
            if ev is not None:
                ev.set()
            return
        for sink in self._stream_sinks:
            await sink(stream_id, delta)

    def handle_speech_stop(self, stream_id: str) -> None:
        """Stop output playback (and abort active SSE stream) while keeping background goals alive."""
        self._stopped_streams.add(stream_id)
        ev = self._stream_aborts.get(stream_id)
        if ev is not None:
            ev.set()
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

        self._world_state.set_output_active(target_stream_id, True)
        try:
            for sink in self._sinks:
                await sink(out_action)
        finally:
            self._world_state.set_output_active(target_stream_id, False)

        # Record Efference Copy back into WorldState + Raw STM (respecting CapturePolicy & NO_STORE!)
        efference_text = text or ""
        if verbatim_block:
            efference_text = f"{efference_text}\n{verbatim_block}".strip()

        if efference_text:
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
                await self._store.append_short_term_event(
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
                )
                for pid in src_ids:
                    await self._store.add_derivation_edge(
                        parent_id=pid,
                        parent_kind="short_term_event",
                        child_id=eff_event_id,
                        child_kind="short_term_event",
                        now=now,
                    )

        return out_action

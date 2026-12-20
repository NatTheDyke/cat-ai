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
        if not self._has_running_stream(stream_id) and self._active_emits.get(stream_id, 0) == 0:
            self._world_state.set_output_active(stream_id, False)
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
    def has_stream_sinks(self) -> bool:
        return bool(self._stream_sinks)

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
        if not streams:
            return 0
        current_rev = self._world_state.get_audience_revision(stream_id)
        aborted_count = 0
        for entry in list(streams.values()):
            rev_mismatch = (
                entry.audience_revision is None or entry.audience_revision != current_rev
            )
            fenced = self._entry_is_fenced(entry)
            scope_violation = (
                entry.label is not None
                and entry.allowed_scopes is not None
                and not label_permitted_for_audience(entry.label, entry.allowed_scopes)
            )
            expired = (
                entry.label is not None
                and not label_not_expired(entry.label, now=utc_now() + entry.clock_offset)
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

        if not self._has_running_stream(stream_id) and self._active_emits.get(stream_id, 0) == 0:
            self._world_state.set_output_active(stream_id, False)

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

        out_action = OutgoingAction(
            trace_id=trace_id,
            goal_id=goal_id,
            target_stream_id=target_stream_id,
            target_modality=Modality.TEXT if using_text_fallback else modality,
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
            target_sinks = (
                list(self._sinks)
                if self._sinks
                else (list(self._text_sinks) if delivery_kind == "reminder" else [])
            )
            if delivery_kind == "reminder" and not target_sinks:
                return None
            self._active_emits[target_stream_id] = self._active_emits.get(target_stream_id, 0) + 1
            self._world_state.set_output_active(target_stream_id, True)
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
                    if delivery_kind == "reminder" and target_stream_id in self._stopped_streams:
                        stopped_mid_emit = True
                        delivered_ok = False
                        break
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
                if not self._has_running_stream(target_stream_id) and remaining_emits <= 0:
                    self._world_state.set_output_active(target_stream_id, False)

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
                node_kinds = (
                    await self._store.classify_node_kinds(src_ids) if src_ids else {}
                )
                if src_ids and self._privacy.any_parent_fenced(src_ids):
                    self._world_state.evict_ids({eff_event_id})
                    return None
                stm_parent_ids = [
                    pid for pid in src_ids if node_kinds.get(pid) != "source_anchor"
                ]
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

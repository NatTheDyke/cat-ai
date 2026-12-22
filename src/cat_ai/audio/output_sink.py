"""
Phase 3.3 Milestone A2 — Revocable finalized-only `AudioOutputSink` (`A-C3`, `A-C4`, `P8`).

Hard Delivery & Security Contracts:
- **A-C4 (Finalized-only speech):** Implements `AudioPlaybackSink` ONLY — NEVER registered as a
  `StreamDeltaSink`. Receives strictly schema-validated, receipt-grounded, authorized
  `OutgoingAction`s from `OutputCoordinator.emit()`, splitting finalized text into bounded sentences.
- **A-C3 (5-stage revocable lifecycle):**
  1. Re-validate `PlaybackTicket` before synthesis.
  2. Synthesize sentence with primary CPU TTS (falling back to secondary TTS on fault/timeout).
  3. Re-validate `PlaybackTicket` + mute + active epoch AFTER synthesis, BEFORE PCM enqueue.
     If revoked mid-synthesis, discard synthesized PCM and trigger epoch invalidation so any
     earlier chunk of this playback is immediately silenced.
  4. Enqueue labeled `PlaybackSegment(playback_id, sequence_num, playback_epoch, ...)` into
     `RealtimeAudioSeam`'s bounded epoch-gated playback ring.
  5. Await the exact device-level `PlaybackCompletionEvent` for `ticket.playback_id` (`P8`:
     enqueue/synthesis is NEVER treated as completed delivery!).
- Tracks `delivered_text` separately from generated text and records `reply_latency_ms` on first
  audible device emission (`A-H2`).
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import OrderedDict
from typing import Self
from uuid import UUID

from cat_ai.audio.allocator import StaleAudioJobError
from cat_ai.audio.engines import TtsEngine, split_sentences
from cat_ai.audio.realtime_seam import RealtimeAudioSeam
from cat_ai.audio.resampler import resample_pcm16_mono
from cat_ai.audio.ring_buffer import CoalescedWakeup
from cat_ai.audio.types import PlaybackCompletionEvent, PlaybackSegment
from cat_ai.config import AudioTtsConfig
from cat_ai.output.coordinator import OutputCoordinator, PlaybackAck, PlaybackTicket
from cat_ai.schemas.executive import OutgoingAction

logger = logging.getLogger(__name__)


class AudioOutputSink:
    """
    Revocable finalized-speech acoustic sink connecting `OutputCoordinator` to `RealtimeAudioSeam`.
    """

    def __init__(
        self,
        *,
        seam: RealtimeAudioSeam,
        output_coordinator: OutputCoordinator,
        tts_config: AudioTtsConfig,
        primary_tts: TtsEngine,
        fallback_tts: TtsEngine | None = None,
        playback_timeout_sec: float = 60.0,
        backpressure_retry_interval_sec: float = 0.01,
    ) -> None:
        self._seam = seam
        self._output_coordinator = output_coordinator
        self._tts_config = tts_config
        self._primary_tts = primary_tts
        self._fallback_tts = fallback_tts
        self._playback_timeout_sec = max(0.5, float(playback_timeout_sec))
        self._backpressure_retry_interval_sec = max(0.001, float(backpressure_retry_interval_sec))

        self._running = False
        self._event_wakeup: CoalescedWakeup | None = None
        self._enqueue_lock = asyncio.Lock()
        self._pending: dict[UUID, asyncio.Future[PlaybackCompletionEvent]] = {}
        self._buffered_events: dict[UUID, PlaybackCompletionEvent] = {}
        # Keyed by `trace_id` so overlapping turns never overwrite/leak reply endpoints (#5).
        self._reply_endpoints_by_trace: OrderedDict[UUID, float] = OrderedDict()
        self._delivered_history: list[tuple[UUID, str]] = []
        self._primary_failures: int = 0
        self._fallback_uses: int = 0

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def pending_playback_count(self) -> int:
        return len(self._pending)

    @property
    def primary_failures(self) -> int:
        return self._primary_failures

    @property
    def fallback_uses(self) -> int:
        return self._fallback_uses

    @property
    def delivered_history(self) -> tuple[tuple[UUID, str], ...]:
        return tuple(self._delivered_history)

    def note_utterance_endpoint(self, trace_id: UUID, endpoint_mono: float) -> None:
        """Record an utterance endpoint keyed by `trace_id` for `reply_latency_ms` (A-H2)."""
        self._reply_endpoints_by_trace[trace_id] = float(endpoint_mono)
        while len(self._reply_endpoints_by_trace) > 256:
            self._reply_endpoints_by_trace.popitem(last=False)

    async def start(self) -> None:
        """Attach coalesced completion wakeup to `seam.playback_ring`."""
        if self._running:
            return
        loop = asyncio.get_running_loop()
        self._event_wakeup = CoalescedWakeup(loop=loop, on_wake=self.poll_playback_events)
        self._seam.playback_ring.set_event_wakeup(self._event_wakeup)
        self._running = True

    async def stop(self) -> None:
        """Detach wakeup and fail all awaiting playback futures cleanly (zero leaked futures)."""
        self._running = False
        self._seam.playback_ring.set_event_wakeup(None)
        self._event_wakeup = None
        self.poll_playback_events()
        now_mono = time.monotonic()
        for pb_id, fut in list(self._pending.items()):
            if not fut.done():
                fut.set_result(
                    PlaybackCompletionEvent(
                        playback_id=pb_id,
                        stream_id=self._seam.stream_id,
                        delivery_id=None,
                        playback_epoch=self._seam.playback_ring.active_epoch,
                        status="failed",
                        completed_at_mono=now_mono,
                        reason="sink_stopped",
                    )
                )
        self._pending.clear()
        self._buffered_events.clear()
        self._reply_endpoints_by_trace.clear()

    async def __aenter__(self) -> Self:
        await self.start()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.stop()

    def poll_playback_events(self) -> int:
        """Drain device completion/interruption/fault events and resolve awaiting futures."""
        events = self._seam.playback_ring.drain_events()
        resolved = 0
        for evt in events:
            fut = self._pending.get(evt.playback_id)
            if fut is not None and not fut.done():
                fut.set_result(evt)
                resolved += 1
            else:
                self._buffered_events[evt.playback_id] = evt
                while len(self._buffered_events) > 512:
                    oldest_key = next(iter(self._buffered_events))
                    self._buffered_events.pop(oldest_key, None)
        return resolved

    def _ticket_revocation_reason(self, ticket: PlaybackTicket) -> str | None:
        if not self._running:
            return "sink_stopped"
        if self._seam.listening_mode == "muted":
            return "muted"
        if ticket.target_stream_id != self._seam.stream_id:
            return "stream_mismatch"
        if ticket.playback_epoch != self._seam.playback_ring.active_epoch:
            return "playback_epoch_stale"
        return self._output_coordinator.revalidate_playback_ticket(ticket)

    async def _synthesize_with_fallback(
        self, sentence: str, ticket: PlaybackTicket
    ) -> tuple[bytes, int] | tuple[None, str]:
        """Synthesize one validated sentence with primary TTS and optional CPU fallback."""
        voice = self._tts_config.voice
        timeout = self._tts_config.timeout_sec
        try:
            pcm = await asyncio.wait_for(
                self._primary_tts.synthesize_sentence(sentence, voice=voice),
                timeout=timeout,
            )
            return pcm, self._primary_tts.sample_rate_hz
        except StaleAudioJobError as exc:
            return None, f"revoked:{exc}"
        except Exception as exc:  # noqa: BLE001 - fall back or fail closed cleanly
            revoked = self._ticket_revocation_reason(ticket)
            if revoked is not None:
                return None, f"revoked:{revoked}"
            self._primary_failures += 1
            logger.warning(
                "Primary TTS failed for playback %s on %s: %s",
                ticket.playback_id,
                ticket.target_stream_id,
                exc,
            )
            if self._fallback_tts is None:
                return None, f"tts_failed:{exc}"

        # Revalidate before attempting fallback synthesis so revoked tickets abort immediately.
        revoked = self._ticket_revocation_reason(ticket)
        if revoked is not None:
            return None, f"revoked:{revoked}"

        try:
            self._fallback_uses += 1
            pcm = await asyncio.wait_for(
                self._fallback_tts.synthesize_sentence(sentence, voice=voice),
                timeout=timeout,
            )
            return pcm, self._fallback_tts.sample_rate_hz
        except StaleAudioJobError as exc:
            return None, f"revoked:{exc}"
        except Exception as exc:  # noqa: BLE001
            revoked = self._ticket_revocation_reason(ticket)
            if revoked is not None:
                return None, f"revoked:{revoked}"
            logger.warning(
                "Fallback TTS failed for playback %s on %s: %s",
                ticket.playback_id,
                ticket.target_stream_id,
                exc,
            )
            return None, f"fallback_tts_failed:{exc}"

    async def _enqueue_with_backpressure(
        self,
        segment: PlaybackSegment,
        ticket: PlaybackTicket,
    ) -> tuple[bool, str]:
        """Enqueue a labeled PCM segment, retrying briefly on ring backpressure unless revoked."""
        deadline = time.monotonic() + self._playback_timeout_sec
        while True:
            revoked = self._ticket_revocation_reason(ticket)
            if revoked is not None:
                return False, f"revoked:{revoked}"
            if self._seam.enqueue_playback_segment(segment):
                return True, ""
            # Distinguish stale-epoch rejection from full-ring backpressure.
            if ticket.playback_epoch != self._seam.playback_ring.active_epoch:
                return False, "revoked:playback_epoch_stale"
            if time.monotonic() >= deadline:
                return False, "playback_backpressure_timeout"
            await asyncio.sleep(self._backpressure_retry_interval_sec)

    async def __call__(self, action: OutgoingAction, ticket: PlaybackTicket) -> PlaybackAck:
        """
        Synthesize and play one finalized, validated `OutgoingAction` bound to `ticket` (A-C3/A-C4).

        Returns `status="completed"` ONLY after the output device reports final-chunk completion
        under an unbroken `playback_epoch` and post-playback revalidation passes (`P8`).
        """
        # 1. Pre-synthesis validation (A-C3)
        revoked = self._ticket_revocation_reason(ticket)
        if revoked is not None:
            return PlaybackAck(
                playback_id=ticket.playback_id,
                target_stream_id=ticket.target_stream_id,
                delivery_id=ticket.delivery_id,
                playback_epoch=ticket.playback_epoch,
                status="interrupted",
                reason=revoked,
            )

        speak_text = (action.text or "").strip()
        if not speak_text:
            # P8 (#1): Never fabricate acoustic completion when no audio block was played.
            self._reply_endpoints_by_trace.pop(action.trace_id, None)
            return PlaybackAck(
                playback_id=ticket.playback_id,
                target_stream_id=ticket.target_stream_id,
                delivery_id=ticket.delivery_id,
                playback_epoch=ticket.playback_epoch,
                status="failed",
                delivered_text=None,
                reason="empty_speakable_text",
            )

        sentences = split_sentences(speak_text, max_sentences=self._tts_config.max_queued_sentences)
        if not sentences:
            self._reply_endpoints_by_trace.pop(action.trace_id, None)
            return PlaybackAck(
                playback_id=ticket.playback_id,
                target_stream_id=ticket.target_stream_id,
                delivery_id=ticket.delivery_id,
                playback_epoch=ticket.playback_epoch,
                status="failed",
                delivered_text=None,
                reason="empty_sentences",
            )

        loop = asyncio.get_running_loop()
        completion_fut: asyncio.Future[PlaybackCompletionEvent] = loop.create_future()
        self._pending[ticket.playback_id] = completion_fut
        enqueued_any = False
        enqueued_sentences: list[str] = []
        dst_rate = self._seam.playback_ring.sample_rate_hz

        try:
            # Serialize sentence synthesis + enqueue per physical speaker so overlapping replies
            # never interleave mid-sentence, while awaiting device playback drain outside the lock.
            async with self._enqueue_lock:
                for idx, sentence in enumerate(sentences):
                    revoked = self._ticket_revocation_reason(ticket)
                    if revoked is not None:
                        if enqueued_any:
                            self._output_coordinator.invalidate_playback_epoch(
                                ticket.target_stream_id,
                                target_epoch=ticket.playback_epoch,
                                reason=revoked,
                            )
                        return PlaybackAck(
                            playback_id=ticket.playback_id,
                            target_stream_id=ticket.target_stream_id,
                            delivery_id=ticket.delivery_id,
                            playback_epoch=ticket.playback_epoch,
                            status="interrupted",
                            reason=revoked,
                        )

                    pcm_or_none, rate_or_err = await self._synthesize_with_fallback(
                        sentence, ticket
                    )
                    if pcm_or_none is None:
                        err_reason = str(rate_or_err)
                        is_revoked = err_reason.startswith("revoked:")
                        if enqueued_any:
                            self._output_coordinator.invalidate_playback_epoch(
                                ticket.target_stream_id,
                                target_epoch=ticket.playback_epoch,
                                reason=err_reason,
                            )
                        return PlaybackAck(
                            playback_id=ticket.playback_id,
                            target_stream_id=ticket.target_stream_id,
                            delivery_id=ticket.delivery_id,
                            playback_epoch=ticket.playback_epoch,
                            status="interrupted" if is_revoked else "failed",
                            reason=err_reason.removeprefix("revoked:"),
                        )

                    # Stage 3: Mandatory post-synthesis / pre-enqueue revalidation (A-C3).
                    revoked_post = self._ticket_revocation_reason(ticket)
                    if revoked_post is not None:
                        # Discard synthesized PCM immediately; never enqueue revoked speech!
                        if enqueued_any:
                            self._output_coordinator.invalidate_playback_epoch(
                                ticket.target_stream_id,
                                target_epoch=ticket.playback_epoch,
                                reason=revoked_post,
                            )
                        return PlaybackAck(
                            playback_id=ticket.playback_id,
                            target_stream_id=ticket.target_stream_id,
                            delivery_id=ticket.delivery_id,
                            playback_epoch=ticket.playback_epoch,
                            status="interrupted",
                            reason=revoked_post,
                        )

                    pcm_out = resample_pcm16_mono(
                        pcm_or_none,
                        src_rate_hz=int(rate_or_err),
                        dst_rate_hz=dst_rate,
                        src_channels=1,
                    )
                    segment = PlaybackSegment(
                        playback_id=ticket.playback_id,
                        stream_id=ticket.target_stream_id,
                        playback_epoch=ticket.playback_epoch,
                        sample_rate_hz=dst_rate,
                        pcm16=pcm_out,
                        sequence_num=idx,
                        delivery_id=ticket.delivery_id,
                        is_final_chunk=(idx == len(sentences) - 1),
                    )
                    enqueued_ok, enq_err = await self._enqueue_with_backpressure(segment, ticket)
                    if not enqueued_ok:
                        is_revoked = enq_err.startswith("revoked:")
                        if enqueued_any:
                            self._output_coordinator.invalidate_playback_epoch(
                                ticket.target_stream_id,
                                target_epoch=ticket.playback_epoch,
                                reason=enq_err,
                            )
                        return PlaybackAck(
                            playback_id=ticket.playback_id,
                            target_stream_id=ticket.target_stream_id,
                            delivery_id=ticket.delivery_id,
                            playback_epoch=ticket.playback_epoch,
                            status="interrupted" if is_revoked else "failed",
                            reason=enq_err.removeprefix("revoked:"),
                        )
                    enqueued_any = True
                    enqueued_sentences.append(sentence)

            # Check if device completion/interruption already occurred while enqueueing.
            self.poll_playback_events()
            if not completion_fut.done() and ticket.playback_id in self._buffered_events:
                completion_fut.set_result(self._buffered_events.pop(ticket.playback_id))

            # Stage 5: Await exact device-level completion for this `playback_id` (P8).
            try:
                evt = await asyncio.wait_for(completion_fut, timeout=self._playback_timeout_sec)
            except TimeoutError:
                self._output_coordinator.invalidate_playback_epoch(
                    ticket.target_stream_id,
                    target_epoch=ticket.playback_epoch,
                    reason="playback_timeout",
                )
                return PlaybackAck(
                    playback_id=ticket.playback_id,
                    target_stream_id=ticket.target_stream_id,
                    delivery_id=ticket.delivery_id,
                    playback_epoch=ticket.playback_epoch,
                    status="failed",
                    reason="playback_timeout",
                )

            # Record reply_latency_ms keyed strictly by `action.trace_id` (#5).
            first_audible = self._seam.playback_ring.pop_first_audible_mono(ticket.playback_id)
            endpoint_mono = self._reply_endpoints_by_trace.pop(action.trace_id, None)
            if first_audible is not None and endpoint_mono is not None:
                reply_ms = max(0.0, (first_audible - endpoint_mono) * 1000.0)
                self._seam.metrics.record_reply_latency(reply_ms)

            post_violation = self._output_coordinator.revalidate_playback_ticket(ticket)
            if (
                evt.status == "completed"
                and evt.playback_epoch == ticket.playback_epoch
                and post_violation is None
            ):
                delivered_str = " ".join(enqueued_sentences)
                self._delivered_history.append((ticket.playback_id, delivered_str))
                if len(self._delivered_history) > 256:
                    del self._delivered_history[: len(self._delivered_history) - 256]
                return PlaybackAck(
                    playback_id=ticket.playback_id,
                    target_stream_id=ticket.target_stream_id,
                    delivery_id=ticket.delivery_id,
                    playback_epoch=ticket.playback_epoch,
                    status="completed",
                    delivered_text=delivered_str,
                    reason=evt.reason,
                )

            final_status = (
                "interrupted"
                if (evt.status == "interrupted" or post_violation is not None)
                else "failed"
            )
            return PlaybackAck(
                playback_id=ticket.playback_id,
                target_stream_id=ticket.target_stream_id,
                delivery_id=ticket.delivery_id,
                playback_epoch=ticket.playback_epoch,
                status=final_status,
                delivered_text=None,
                reason=post_violation or evt.reason or "playback_not_completed",
            )
        finally:
            self._pending.pop(ticket.playback_id, None)
            self._buffered_events.pop(ticket.playback_id, None)
            self._reply_endpoints_by_trace.pop(action.trace_id, None)
            self._seam.playback_ring.pop_first_audible_mono(ticket.playback_id)

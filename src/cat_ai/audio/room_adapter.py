"""
Phase 3.3 Milestone A2 — End-to-end CPU/mock `AudioRoomAdapter` wiring `RealtimeAudioSeam` to
`CognitiveEngine`.

Core Guarantees (A-C1..A-C4, A-H1..A-H4):
- Configures the target room stream fail-closed (`physical_audience_unverified=True`,
  `CapturePolicy.NO_STORE`) on startup.
- Binds parallel STT and attribution-only speaker verification to the SAME immutable
  `UtteranceSession` (`utterance_id`, `device_generation`, `listening_generation`,
  `captured_at_wall`, `endpoint_at_mono`).
- Discards stale utterances immediately if mute, device reset, or session revocation occurs
  before or during STT/speaker verification.
- Speaker verification timeouts or errors fail closed to unknown speaker WITHOUT starving STT.
- Mints one-shot process-local `AudioSpeakerAttestation`s bound to `(percept_id, utterance_id,
  adapter_session_id)` ONLY when speaker match passes all biometric & continuity gates.
- Preserves original `captured_at_wall` timestamp and original transcript text on the canonical
  `Percept(modality=Modality.AUDIO)` (never aging queued speech as newly spoken).
- Filters Whisper silence/hallucination artifacts via multi-signal evidence and rate-limits
  unaddressed ambient speech so continuous room conversation does not flood Stage 1/2/LLM.
- Zero raw PCM ever enters SQLite, WAL, traces, or diagnostic logs.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections import deque
from typing import Self
from uuid import uuid4

from cat_ai.audio.allocator import StaleAudioJobError
from cat_ai.audio.devices import AudioClock, SystemAudioClock
from cat_ai.audio.engines import (
    SpeakerMatchResult,
    SpeakerVerifier,
    SttEngine,
    SttTranscript,
)
from cat_ai.audio.enrollment import VoiceTemplateStore
from cat_ai.audio.output_sink import AudioOutputSink
from cat_ai.audio.realtime_seam import RealtimeAudioSeam
from cat_ai.audio.types import ListeningMode, UtteranceSession
from cat_ai.perception.identity import (
    AUDIO_CHANNEL,
    VOICEPRINT_MAX_CONFIDENCE,
    AudioSpeakerAttestation,
)
from cat_ai.perception.pre_gate import evaluate_pre_gate
from cat_ai.runtime.engine import CognitiveEngine
from cat_ai.schemas.common import CapturePolicy, Modality
from cat_ai.schemas.executive import OutgoingAction
from cat_ai.schemas.perception import AttentionSignals, Percept, SourceHint

logger = logging.getLogger(__name__)


class AudioRoomAdapter:
    """
    End-to-end physical room audio adapter connecting real-time capture/playback to `CognitiveEngine`.
    """

    def __init__(
        self,
        *,
        engine: CognitiveEngine,
        seam: RealtimeAudioSeam,
        stt: SttEngine,
        output_sink: AudioOutputSink,
        speaker_verifier: SpeakerVerifier | None = None,
        template_store: VoiceTemplateStore | None = None,
        clock: AudioClock | None = None,
        ambient_rate_limit_max: int = 6,
        ambient_rate_limit_window_sec: float = 30.0,
    ) -> None:
        self._engine = engine
        self._seam = seam
        self._stt = stt
        self._output_sink = output_sink
        self._speaker_verifier = speaker_verifier
        self._template_store = template_store
        self._clock: AudioClock = clock or SystemAudioClock()

        self._ambient_max = max(1, int(ambient_rate_limit_max))
        self._ambient_window_sec = max(1.0, float(ambient_rate_limit_window_sec))
        self._ambient_timestamps: deque[float] = deque()

        self._running = False
        self._ingress_session_id = seam.adapter_session_id
        self._utterance_task: asyncio.Task[None] | None = None

        # Counters for observability and acceptance verification
        self._processed_percepts: int = 0
        self._discarded_stale_utterances: int = 0
        self._dropped_silence_artifacts: int = 0
        self._rate_limited_ambient: int = 0
        self._stt_errors: int = 0
        self._speaker_id_timeouts: int = 0

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def ingress_session_id(self) -> str:
        return self._ingress_session_id

    @property
    def processed_percepts(self) -> int:
        return self._processed_percepts

    @property
    def discarded_stale_utterances(self) -> int:
        return self._discarded_stale_utterances

    @property
    def dropped_silence_artifacts(self) -> int:
        return self._dropped_silence_artifacts

    @property
    def rate_limited_ambient(self) -> int:
        return self._rate_limited_ambient

    @property
    def stt_errors(self) -> int:
        return self._stt_errors

    @property
    def speaker_id_timeouts(self) -> int:
        return self._speaker_id_timeouts

    async def start(
        self,
        *,
        run_consumer_loop: bool = True,
        run_utterance_loop: bool = True,
    ) -> None:
        """
        Configure the physical room stream fail-closed, register audio ingress session &
        finalized-only output sink, and start the capture/utterance loops.
        """
        if self._running:
            return
        # A-C2 (#4): Physical room audio adapters unconditionally enforce fail-closed
        # `physical_audience_unverified=True` and `CapturePolicy.NO_STORE` in v1 (cannot be
        # silently downgraded by misconfigured YAML).
        await self._engine.update_stream_config(
            self._seam.stream_id,
            audience_mode="partial_unknown",
            capture_policy=CapturePolicy.NO_STORE,
            physical_audience_unverified=True,
        )

        # Register process-local audio ingress session, output sink, and seam atomically:
        # clean up partial startup state if any step raises (Low).
        self._ingress_session_id = self._seam.adapter_session_id
        self._engine.identity.audio_ingress.register_session(self._ingress_session_id)
        sink_started = False
        sink_registered = False
        try:
            await self._output_sink.start()
            sink_started = True
            self._engine.output.register_audio_sink(self._output_sink)
            sink_registered = True
            await self._seam.start(run_consumer_loop=run_consumer_loop)
        except Exception:
            if sink_registered:
                self._engine.output.unregister_audio_sink(self._output_sink)
            if sink_started:
                await self._output_sink.stop()
            self._engine.identity.audio_ingress.revoke_session(self._ingress_session_id)
            raise

        self._running = True

        if run_utterance_loop:
            self._utterance_task = asyncio.create_task(
                self._utterance_loop(),
                name=f"audio-room-utterances:{self._seam.route_id}",
            )

    async def stop(self) -> None:
        """Stop all loops, unregister audio sink, revoke ingress session, and zero buffers."""
        self._running = False
        if self._utterance_task is not None:
            self._utterance_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._utterance_task
            self._utterance_task = None

        await self._seam.stop()
        self._engine.output.unregister_audio_sink(self._output_sink)
        await self._output_sink.stop()
        self._engine.identity.audio_ingress.revoke_session(self._ingress_session_id)
        self._ambient_timestamps.clear()

    async def __aenter__(self) -> Self:
        await self.start()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.stop()

    # --- Listening / Mute / Reset Controls with Ingress Attestation Revocation ---

    def set_listening_mode(self, mode: ListeningMode) -> int:
        gen = self._seam.set_listening_mode(mode)
        if mode == "muted":
            # Synchronously revoke any pending unconsumed attestations for this session (A-C2).
            self._engine.identity.audio_ingress.revoke_session(self._ingress_session_id)
        elif self._running:
            self._engine.identity.audio_ingress.register_session(self._ingress_session_id)
        return gen

    def mute(self) -> int:
        return self.set_listening_mode("muted")

    def unmute(self) -> int:
        gen = self._seam.unmute()
        if self._running:
            self._engine.identity.audio_ingress.register_session(self._ingress_session_id)
        return gen

    def on_device_reset(self, *, reason: str = "device_hotplug") -> int:
        """Handle device hotplug/reset: fail AEC closed and revoke pending attestations."""
        self._engine.identity.audio_ingress.revoke_session(self._ingress_session_id)
        gen = self._seam.on_device_reset(reason=reason)
        if self._running and self._seam.listening_mode != "muted":
            self._engine.identity.audio_ingress.register_session(self._ingress_session_id)
        return gen

    # --- Utterance Processing Pipeline (STT + Parallel Attribution -> Canonical Percept) ---

    def is_utterance_stale(self, session: UtteranceSession) -> bool:
        """Public staleness predicate usable as an A3 allocator `session_validator`."""
        return self._is_utterance_stale(session)

    def _is_utterance_stale(self, session: UtteranceSession) -> bool:
        if not self._running:
            return True
        if self._seam.listening_mode == "muted":
            return True
        if session.adapter_session_id != self._ingress_session_id:
            return True
        if session.listening_generation != self._seam.listening_generation:
            return True
        if session.device_generation != self._seam.device_generation:
            return True
        return not self._engine.identity.audio_ingress.is_session_active(self._ingress_session_id)

    async def _run_stt(self, session: UtteranceSession) -> tuple[SttTranscript | None, bool]:
        """Run STT for `session`, returning `(transcript_or_none, discarded_as_stale)`."""
        timeout = self._engine.config.audio.stt.timeout_sec
        try:
            return await asyncio.wait_for(self._stt.transcribe(session), timeout=timeout), False
        except StaleAudioJobError:
            return None, True
        except Exception as exc:  # noqa: BLE001 - fail closed without crashing room loop
            self._stt_errors += 1
            logger.warning(
                "Audio STT failed for utterance %s on %s: %s",
                session.utterance_id,
                session.stream_id,
                exc,
            )
            return None, False

    async def _run_speaker_id(self, session: UtteranceSession) -> SpeakerMatchResult:
        spk_cfg = self._engine.config.audio.speaker_id
        if not spk_cfg.enabled or self._speaker_verifier is None or self._template_store is None:
            return SpeakerMatchResult(
                utterance_id=session.utterance_id,
                voiced_duration_ms=session.voiced_duration_ms,
                discontinuous=session.discontinuous,
                rejected_reason="speaker_id_disabled_or_unconfigured",
            )
        if session.discontinuous or session.truncated:
            return SpeakerMatchResult(
                utterance_id=session.utterance_id,
                voiced_duration_ms=session.voiced_duration_ms,
                discontinuous=True,
                rejected_reason="discontinuous_or_truncated",
            )
        actual_pcm_ms = int((len(session.pcm16) / 2.0) * 1000.0 / max(1, session.sample_rate_hz))
        effective_voiced_ms = min(session.voiced_duration_ms, actual_pcm_ms)
        if effective_voiced_ms < spk_cfg.min_audio_ms:
            return SpeakerMatchResult(
                utterance_id=session.utterance_id,
                voiced_duration_ms=effective_voiced_ms,
                rejected_reason="below_min_audio_ms",
            )
        if not self._template_store.is_open:
            return SpeakerMatchResult(
                utterance_id=session.utterance_id,
                voiced_duration_ms=session.voiced_duration_ms,
                rejected_reason="template_store_closed",
            )
        try:
            templates = await self._template_store.list_active_templates(
                embedding_model=self._speaker_verifier.embedding_model
            )
            if not templates:
                return SpeakerMatchResult(
                    utterance_id=session.utterance_id,
                    voiced_duration_ms=session.voiced_duration_ms,
                    rejected_reason="no_active_templates",
                )
            res = await asyncio.wait_for(
                self._speaker_verifier.verify(session, templates),
                timeout=spk_cfg.timeout_sec,
            )
            if res.rejected_reason == "speaker_id_timeout":
                self._speaker_id_timeouts += 1
            return res
        except StaleAudioJobError:
            return SpeakerMatchResult(
                utterance_id=session.utterance_id,
                voiced_duration_ms=session.voiced_duration_ms,
                rejected_reason="stale_utterance",
            )
        except Exception as exc:  # noqa: BLE001 - timeout/error fails closed to unknown
            self._speaker_id_timeouts += 1
            logger.warning(
                "Speaker verification failed/timed out for utterance %s: %s",
                session.utterance_id,
                exc,
            )
            return SpeakerMatchResult(
                utterance_id=session.utterance_id,
                voiced_duration_ms=session.voiced_duration_ms,
                rejected_reason="speaker_id_timeout_or_error",
            )

    def _allow_ambient_unaddressed(self) -> bool:
        """Sliding-window rate limit for unaddressed ambient chatter (A-H4)."""
        now_mono = self._clock.now_mono()
        cutoff = now_mono - self._ambient_window_sec
        while self._ambient_timestamps and self._ambient_timestamps[0] < cutoff:
            self._ambient_timestamps.popleft()
        if len(self._ambient_timestamps) >= self._ambient_max:
            self._rate_limited_ambient += 1
            return False
        self._ambient_timestamps.append(now_mono)
        return True

    async def process_utterance(self, session: UtteranceSession) -> OutgoingAction | None:
        """
        Process one immutable `UtteranceSession` end-to-end:
        staleness gate -> parallel STT + attribution -> artifact/rate-limit filter ->
        process-local attestation -> canonical `Percept` -> `CognitiveEngine.handle_percept()`.
        """
        if self._is_utterance_stale(session):
            self._discarded_stale_utterances += 1
            return None

        # A-H4: Run STT and speaker attribution concurrently on the SAME immutable session.
        (transcript, stt_stale), spk_match = await asyncio.gather(
            self._run_stt(session),
            self._run_speaker_id(session),
        )

        # Re-check staleness AFTER async STT/speaker verification (count strictly once!).
        if stt_stale or self._is_utterance_stale(session):
            self._discarded_stale_utterances += 1
            return None

        if transcript is None:
            return None
        if transcript.is_silence_artifact or not transcript.text.strip():
            self._dropped_silence_artifacts += 1
            return None

        percept_id = uuid4()
        spk_cfg = self._engine.config.audio.speaker_id
        att_token: str | None = None
        source_conf = 0.30

        if (
            spk_match.voiceprint_id is not None
            and not spk_match.discontinuous
            and not spk_match.overlapping_speech
            and spk_match.voiced_duration_ms >= spk_cfg.min_audio_ms
            and spk_match.similarity_score >= spk_cfg.match_threshold
            and spk_match.top2_margin >= spk_cfg.min_margin
        ):
            att_token = self._engine.identity.audio_ingress.issue_attestation(
                AudioSpeakerAttestation(
                    percept_id=percept_id,
                    utterance_id=str(session.utterance_id),
                    adapter_session_id=self._ingress_session_id,
                    voiceprint_id=spk_match.voiceprint_id,
                    similarity_score=spk_match.similarity_score,
                    top2_margin=spk_match.top2_margin,
                    voiced_duration_ms=spk_match.voiced_duration_ms,
                    discontinuous=False,
                    overlapping_speech=False,
                )
            )
            source_conf = round(
                min(
                    VOICEPRINT_MAX_CONFIDENCE,
                    spk_cfg.max_confidence_cap,
                    spk_match.similarity_score,
                ),
                4,
            )

        # Preserve original capture wall time & original transcript text (A-H4).
        percept = Percept(
            percept_id=percept_id,
            timestamp=session.captured_at_wall,
            stream_id=session.stream_id,
            modality=Modality.AUDIO,
            source=SourceHint(
                channel=AUDIO_CHANNEL,
                biometric_ref=att_token,
                confidence=source_conf,
            ),
            content=transcript.text,
            signals=AttentionSignals(),
        )

        # Rate-limit unaddressed ambient chatter without throttling wake-addressed speech (A-H4).
        sit = self._engine.world_state.get_situation(session.stream_id)
        pre = evaluate_pre_gate(
            percept=percept,
            situation=sit,
            config=self._engine.config.salience,
            speaker_person_id=None,
            speaker_is_owner=False,
            active_goals_in_stream=(),
            pending_confirmations_in_stream=(),
            output_active_in_stream=self._seam.playback_ring.is_playing,
        )
        if not pre.addressed_to_ai and not self._allow_ambient_unaddressed():
            # Consume any unused one-shot attestation token so it does not linger in pending map.
            if att_token is not None:
                self._engine.identity.audio_ingress.consume_attestation(
                    att_token, percept_id=percept_id
                )
            return None

        self._output_sink.note_utterance_endpoint(percept.trace_id, session.endpoint_at_mono)
        self._processed_percepts += 1
        return await self._engine.handle_percept(percept)

    async def process_pending_utterances(self) -> list[OutgoingAction | None]:
        """Deterministically drain and process all utterances currently queued on the seam."""
        results: list[OutgoingAction | None] = []
        for session in self._seam.drain_utterances():
            results.append(await self.process_utterance(session))
        return results

    async def _utterance_loop(self) -> None:
        while self._running:
            session = await self._seam.next_utterance(timeout=0.1)
            if session is None or not self._running:
                continue
            await self.process_utterance(session)

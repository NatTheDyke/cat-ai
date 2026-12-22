"""
Phase 3.3 Milestone A2 — Pluggable CPU/mock STT, speaker verification, and TTS engine protocols.

Design invariants (A-C1, A-C4, A-H4):
- Multi-signal silence/hallucination filtering combines speech ratio, voiced duration,
  `no_speech_prob`, `avg_logprob`, and `compression_ratio` (no fragile literal phrase blacklists).
- Speaker verification runs strictly on CPU by default, fails closed on discontinuous/truncated/
  short/overlapping utterances, groups templates by `person_id` for top-2 margin calculation,
  and NEVER inherits the prior speaker.
- TTS splits finalized validated text into bounded sentences (merging any overflow tail into the
  last sentence so validated text is never silently lost), defaulting to CPU Kokoro + Piper fallback.
"""

from __future__ import annotations

import asyncio
import re
import threading
from collections import deque
from collections.abc import Awaitable, Callable, Sequence
from typing import Any, Protocol, runtime_checkable
from uuid import UUID

import numpy as np
from pydantic import Field

from cat_ai.audio.devices import make_sine_pcm16
from cat_ai.audio.enrollment import VoiceTemplate, normalize_embedding
from cat_ai.audio.types import UtteranceSession
from cat_ai.config import AudioSpeakerIdConfig, AudioSttConfig, AudioTtsConfig
from cat_ai.schemas.common import FrozenModel

_PUNCT_ONLY_RE = re.compile(r"^[\s\.,!?;:\-—–'\"()\[\]…]+$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


# ---------------------------------------------------------------------------
# 1. STT Schemas, Multi-Signal Artifact Filter & Engines (A-H4)
# ---------------------------------------------------------------------------


class SttSegment(FrozenModel):
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(ge=0.0)
    text: str
    avg_logprob: float = -0.2
    no_speech_prob: float = Field(default=0.05, ge=0.0, le=1.0)
    compression_ratio: float = Field(default=1.0, ge=0.0)


class SttTranscript(FrozenModel):
    """Immutable STT result bound to one `UtteranceSession.utterance_id`."""

    utterance_id: UUID
    text: str
    language: str | None = "en"
    avg_logprob: float = -0.2
    no_speech_prob: float = Field(default=0.05, ge=0.0, le=1.0)
    compression_ratio: float = Field(default=1.0, ge=0.0)
    speech_ratio: float = Field(default=1.0, ge=0.0, le=1.0)
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)
    segments: tuple[SttSegment, ...] = ()
    is_silence_artifact: bool = False
    artifact_reason: str = ""


def evaluate_silence_artifact(
    *,
    text: str,
    avg_logprob: float,
    no_speech_prob: float,
    compression_ratio: float,
    speech_ratio: float,
    voiced_duration_ms: int,
) -> tuple[bool, str]:
    """
    Multi-signal Whisper silence/hallucination filter (A-H4).

    Combines text content, acoustic speech ratio, voiced duration, `no_speech_prob`,
    `avg_logprob`, and `compression_ratio` rather than literal phrase blacklists.
    """
    cleaned = text.strip()
    if not cleaned or _PUNCT_ONLY_RE.match(cleaned):
        return True, "empty_or_punctuation_only"
    if voiced_duration_ms < 120 or speech_ratio < 0.08:
        return True, "insufficient_voiced_speech"
    if no_speech_prob >= 0.92:
        return True, "very_high_no_speech_prob"
    if no_speech_prob >= 0.80 and avg_logprob <= -0.80:
        return True, "high_no_speech_and_low_logprob"
    if compression_ratio >= 2.6 and avg_logprob <= -0.70:
        return True, "repetitive_low_logprob"
    if avg_logprob <= -1.50:
        return True, "very_low_logprob"
    return False, ""


@runtime_checkable
class SttEngine(Protocol):
    """Pluggable speech-to-text engine consuming an immutable `UtteranceSession`."""

    async def transcribe(self, session: UtteranceSession) -> SttTranscript: ...


class MockSttEngine:
    """Deterministic STT engine for offline CPU/mock end-to-end tests."""

    def __init__(
        self,
        responses: Sequence[str | SttTranscript | Exception] = (),
        *,
        resolver: Callable[[UtteranceSession], str | SttTranscript | Awaitable[SttTranscript]]
        | None = None,
        delay_sec: float = 0.0,
        default_text: str = "",
        on_start: Callable[[UtteranceSession], Awaitable[None] | None] | None = None,
    ) -> None:
        self._queue: deque[str | SttTranscript | Exception] = deque(responses)
        self._resolver = resolver
        self._delay_sec = max(0.0, float(delay_sec))
        self._default_text = default_text
        self._on_start = on_start
        self.calls: list[UUID] = []

    def enqueue(self, item: str | SttTranscript | Exception) -> None:
        self._queue.append(item)

    async def transcribe(self, session: UtteranceSession) -> SttTranscript:
        self.calls.append(session.utterance_id)
        if self._on_start is not None:
            res = self._on_start(session)
            if asyncio.iscoroutine(res):
                await res
        if self._delay_sec > 0:
            await asyncio.sleep(self._delay_sec)

        speech_ratio = (
            min(1.0, session.voiced_duration_ms / max(1, session.duration_ms))
            if session.duration_ms > 0
            else 0.0
        )

        if self._resolver is not None:
            resolved = self._resolver(session)
            if asyncio.iscoroutine(resolved):
                resolved = await resolved
            if isinstance(resolved, SttTranscript):
                return resolved
            text = str(resolved)
            is_art, reason = evaluate_silence_artifact(
                text=text,
                avg_logprob=-0.15,
                no_speech_prob=0.05,
                compression_ratio=1.0,
                speech_ratio=speech_ratio,
                voiced_duration_ms=session.voiced_duration_ms,
            )
            return SttTranscript(
                utterance_id=session.utterance_id,
                text=text,
                speech_ratio=speech_ratio,
                is_silence_artifact=is_art,
                artifact_reason=reason,
            )

        if self._queue:
            item = self._queue.popleft()
            if isinstance(item, Exception):
                raise item
            if isinstance(item, SttTranscript):
                is_art, reason = (
                    (item.is_silence_artifact, item.artifact_reason)
                    if item.is_silence_artifact
                    else evaluate_silence_artifact(
                        text=item.text,
                        avg_logprob=item.avg_logprob,
                        no_speech_prob=item.no_speech_prob,
                        compression_ratio=item.compression_ratio,
                        speech_ratio=item.speech_ratio,
                        voiced_duration_ms=session.voiced_duration_ms,
                    )
                )
                return item.model_copy(
                    update={
                        "utterance_id": session.utterance_id,
                        "is_silence_artifact": is_art,
                        "artifact_reason": reason,
                    }
                )
            text = str(item)
        else:
            text = self._default_text

        is_art, reason = evaluate_silence_artifact(
            text=text,
            avg_logprob=-0.15,
            no_speech_prob=0.05,
            compression_ratio=1.0,
            speech_ratio=speech_ratio,
            voiced_duration_ms=session.voiced_duration_ms,
        )
        return SttTranscript(
            utterance_id=session.utterance_id,
            text=text,
            speech_ratio=speech_ratio,
            is_silence_artifact=is_art,
            artifact_reason=reason,
        )


class FasterWhisperSttEngine:
    """Optional CPU-first wrapper around `faster_whisper.WhisperModel` (lazy imported)."""

    def __init__(self, config: AudioSttConfig) -> None:
        self._config = config
        self._model: Any = None
        self._lock = threading.Lock()

    def _ensure_model(self) -> Any:
        if self._model is None:
            from faster_whisper import WhisperModel

            self._model = WhisperModel(
                self._config.model,
                device=self._config.device,
                device_index=self._config.device_index,
                compute_type=self._config.compute_type,
            )
        return self._model

    def _transcribe_sync(self, session: UtteranceSession) -> SttTranscript:
        with self._lock:
            model = self._ensure_model()
            audio_f32 = np.frombuffer(session.pcm16, dtype="<i2").astype(np.float32) / 32768.0
            seg_iter, info = model.transcribe(
                audio_f32,
                language=self._config.language,
                vad_filter=False,
            )
            segments_raw = list(seg_iter)
        segments: list[SttSegment] = []
        texts: list[str] = []
        for s in segments_raw:
            txt = str(getattr(s, "text", "")).strip()
            if txt:
                texts.append(txt)
            segments.append(
                SttSegment(
                    start_sec=max(0.0, float(getattr(s, "start", 0.0))),
                    end_sec=max(0.0, float(getattr(s, "end", 0.0))),
                    text=txt,
                    avg_logprob=float(getattr(s, "avg_logprob", -0.5)),
                    no_speech_prob=max(0.0, min(1.0, float(getattr(s, "no_speech_prob", 0.0)))),
                    compression_ratio=max(0.0, float(getattr(s, "compression_ratio", 1.0))),
                )
            )
        full_text = " ".join(texts).strip()
        speech_ratio = (
            min(1.0, session.voiced_duration_ms / max(1, session.duration_ms))
            if session.duration_ms > 0
            else 0.0
        )
        if segments:
            avg_lp = float(np.mean([s.avg_logprob for s in segments]))
            avg_ns = float(np.mean([s.no_speech_prob for s in segments]))
            max_cr = max(s.compression_ratio for s in segments)
        else:
            avg_lp = -2.0
            avg_ns = 1.0
            max_cr = 0.0
        is_art, reason = evaluate_silence_artifact(
            text=full_text,
            avg_logprob=avg_lp,
            no_speech_prob=avg_ns,
            compression_ratio=max_cr,
            speech_ratio=speech_ratio,
            voiced_duration_ms=session.voiced_duration_ms,
        )
        conf = max(0.0, min(1.0, 1.0 - avg_ns))
        return SttTranscript(
            utterance_id=session.utterance_id,
            text=full_text,
            language=getattr(info, "language", self._config.language),
            avg_logprob=avg_lp,
            no_speech_prob=avg_ns,
            compression_ratio=max_cr,
            speech_ratio=speech_ratio,
            confidence=conf,
            segments=tuple(segments),
            is_silence_artifact=is_art,
            artifact_reason=reason,
        )

    def transcribe_sync(self, session: UtteranceSession) -> SttTranscript:
        """Synchronous native transcription entry point for bounded A3 worker executors."""
        return self._transcribe_sync(session)

    async def transcribe(self, session: UtteranceSession) -> SttTranscript:
        return await asyncio.to_thread(self._transcribe_sync, session)


# ---------------------------------------------------------------------------
# 2. Speaker Verification Schemas & Engines (A-C1, A-H4)
# ---------------------------------------------------------------------------


class SpeakerMatchResult(FrozenModel):
    """Attribution-only speaker verification result for one `UtteranceSession`."""

    utterance_id: UUID
    voiceprint_id: str | None = None
    person_id: str | None = None
    similarity_score: float = Field(default=0.0, ge=0.0, le=1.0)
    top2_margin: float = Field(default=0.0, ge=0.0, le=1.0)
    voiced_duration_ms: int = Field(default=0, ge=0)
    discontinuous: bool = False
    overlapping_speech: bool = False
    rejected_reason: str = ""


@runtime_checkable
class SpeakerVerifier(Protocol):
    """Pluggable attribution-only speaker verifier."""

    @property
    def embedding_model(self) -> str: ...

    def extract_embedding(
        self, pcm16: bytes, *, sample_rate_hz: int = 16000
    ) -> tuple[float, ...]: ...

    async def verify(
        self,
        session: UtteranceSession,
        templates: Sequence[VoiceTemplate],
    ) -> SpeakerMatchResult: ...


class SpectralSpeakerVerifier:
    """
    Deterministic pure-NumPy CPU spectral-band speaker verifier (zero network / GPU deps).

    Extracts a 32-band Hann-windowed log-magnitude FFT embedding over voiced frames, detects
    mixed/overlapping two-speaker segments via half-split consistency checks, and computes
    per-person cosine similarity + top-2 margin cleanly (A-C1, A-H4).
    """

    def __init__(
        self,
        config: AudioSpeakerIdConfig | None = None,
        *,
        n_bands: int = 32,
        embedding_model: str = "spectral-v1",
        half_consistency_threshold: float = 0.60,
    ) -> None:
        self._config = config or AudioSpeakerIdConfig()
        self._n_bands = max(8, int(n_bands))
        self._embedding_model = embedding_model
        self._half_consistency_threshold = float(half_consistency_threshold)

    @property
    def embedding_model(self) -> str:
        return self._embedding_model

    def _compute_raw_spectral_embedding(self, samples: np.ndarray) -> tuple[float, ...] | None:
        if samples.size < 256:
            return None
        win_len = 512
        hop = 256
        if samples.size < win_len:
            padded = np.zeros(win_len, dtype=np.float64)
            padded[: samples.size] = samples
            frames = padded[None, :]
        else:
            starts = range(0, samples.size - win_len + 1, hop)
            frames = np.stack([samples[s : s + win_len] for s in starts], axis=0)

        # Keep frames with non-trivial energy so trailing silence doesn't wash out speaker profile.
        rms = np.sqrt(np.mean(frames * frames, axis=1))
        peak_rms = float(np.max(rms))
        if peak_rms < 1e-4:
            return None
        voiced = frames[rms >= max(1e-4, peak_rms * 0.25)]
        if voiced.shape[0] == 0:
            return None

        window = np.hanning(win_len)
        spec = np.abs(np.fft.rfft(voiced * window[None, :], axis=1))
        # Drop DC bin (index 0) and average across logarithmically spaced frequency bands.
        mag = np.mean(spec[:, 1:], axis=0)
        edges = np.unique(
            np.round(np.geomspace(1, mag.shape[0], num=self._n_bands + 1)).astype(int)
        )
        # Ensure exact `self._n_bands` output dimensionality even for small FFT sizes.
        if edges.size < self._n_bands + 1:
            edges = np.linspace(0, mag.shape[0], num=self._n_bands + 1, dtype=int)
        band_vals: list[float] = []
        for idx in range(self._n_bands):
            lo = int(edges[min(idx, edges.size - 2)])
            hi = max(lo + 1, int(edges[min(idx + 1, edges.size - 1)]))
            band_energy = float(np.mean(mag[lo:hi]))
            band_vals.append(float(np.log1p(band_energy)))
        return normalize_embedding(band_vals)

    def extract_embedding(self, pcm16: bytes, *, sample_rate_hz: int = 16000) -> tuple[float, ...]:
        if sample_rate_hz <= 0:
            raise ValueError("sample_rate_hz must be positive")
        if len(pcm16) < 512 or len(pcm16) % 2 != 0:
            raise ValueError("PCM16 payload must be aligned and contain at least 256 samples")
        samples = np.frombuffer(pcm16, dtype="<i2").astype(np.float64) / 32768.0
        emb = self._compute_raw_spectral_embedding(samples)
        if emb is None:
            raise ValueError("Audio contains insufficient voiced energy for speaker embedding")
        return emb

    @staticmethod
    def _best_per_person(
        emb: np.ndarray, templates: Sequence[VoiceTemplate]
    ) -> list[tuple[float, str, str]]:
        """Return sorted list of `(best_cosine, person_id, voiceprint_id)` grouped by person."""
        best_by_person: dict[str, tuple[float, str]] = {}
        for tpl in templates:
            if not tpl.active or tpl.revoked_at is not None:
                continue
            if tpl.embedding_dim != emb.size:
                continue
            t_vec = np.asarray(tpl.normalized_embedding, dtype=np.float64)
            cos = max(0.0, min(1.0, float(np.dot(emb, t_vec))))
            prev = best_by_person.get(tpl.person_id)
            if prev is None or cos > prev[0]:
                best_by_person[tpl.person_id] = (cos, tpl.voiceprint_id)
        ranked = [(score, pid, vp_id) for pid, (score, vp_id) in best_by_person.items()]
        ranked.sort(key=lambda item: item[0], reverse=True)
        return ranked

    def _verify_sync(
        self,
        session: UtteranceSession,
        templates: Sequence[VoiceTemplate],
    ) -> SpeakerMatchResult:
        if session.discontinuous or session.truncated:
            return SpeakerMatchResult(
                utterance_id=session.utterance_id,
                voiced_duration_ms=session.voiced_duration_ms,
                discontinuous=True,
                rejected_reason="discontinuous_or_truncated",
            )
        # Gate on BOTH declared voiced_duration_ms AND actual PCM payload length (#6).
        actual_pcm_ms = int((len(session.pcm16) / 2.0) * 1000.0 / max(1, session.sample_rate_hz))
        effective_voiced_ms = min(session.voiced_duration_ms, actual_pcm_ms)
        if effective_voiced_ms < self._config.min_audio_ms:
            return SpeakerMatchResult(
                utterance_id=session.utterance_id,
                voiced_duration_ms=effective_voiced_ms,
                rejected_reason="below_min_audio_ms",
            )
        matching_tpls = [
            t
            for t in templates
            if t.active and t.revoked_at is None and t.embedding_model == self._embedding_model
        ]
        if not matching_tpls:
            return SpeakerMatchResult(
                utterance_id=session.utterance_id,
                voiced_duration_ms=effective_voiced_ms,
                rejected_reason="no_active_templates",
            )

        samples = np.frombuffer(session.pcm16, dtype="<i2").astype(np.float64) / 32768.0
        # Trim leading/trailing silence before half-split consistency check so pre-roll doesn't skew.
        abs_s = np.abs(samples)
        peak = float(np.max(abs_s)) if abs_s.size else 0.0
        if peak < 1e-4:
            return SpeakerMatchResult(
                utterance_id=session.utterance_id,
                voiced_duration_ms=effective_voiced_ms,
                rejected_reason="silent_audio",
            )
        voiced_idx = np.flatnonzero(abs_s >= peak * 0.15)
        voiced_slice = (
            samples[int(voiced_idx[0]) : int(voiced_idx[-1]) + 1] if voiced_idx.size else samples
        )
        trimmed_voiced_ms = int((voiced_slice.size * 1000.0) / max(1, session.sample_rate_hz))
        effective_voiced_ms = min(effective_voiced_ms, trimmed_voiced_ms)
        if effective_voiced_ms < self._config.min_audio_ms:
            return SpeakerMatchResult(
                utterance_id=session.utterance_id,
                voiced_duration_ms=effective_voiced_ms,
                rejected_reason="below_min_audio_ms",
            )

        full_emb_t = self._compute_raw_spectral_embedding(voiced_slice)
        if full_emb_t is None:
            return SpeakerMatchResult(
                utterance_id=session.utterance_id,
                voiced_duration_ms=session.voiced_duration_ms,
                rejected_reason="embedding_extraction_failed",
            )
        full_emb = np.asarray(full_emb_t, dtype=np.float64)

        # Mixed/overlapping speaker check (A-H4): split voiced region into two halves and verify
        # spectral consistency + consistent top-person match when multiple speakers are enrolled.
        if voiced_slice.size >= 2048:
            mid = voiced_slice.size // 2
            h1 = self._compute_raw_spectral_embedding(voiced_slice[:mid])
            h2 = self._compute_raw_spectral_embedding(voiced_slice[mid:])
            if h1 is not None and h2 is not None:
                h1_arr = np.asarray(h1, dtype=np.float64)
                h2_arr = np.asarray(h2, dtype=np.float64)
                half_sim = float(np.dot(h1_arr, h2_arr))
                r1 = self._best_per_person(h1_arr, matching_tpls)
                r2 = self._best_per_person(h2_arr, matching_tpls)
                disagreeing_speakers = (
                    len(r1) >= 2
                    and len(r2) >= 2
                    and r1[0][1] != r2[0][1]
                    and r1[0][0] >= self._config.match_threshold
                    and r2[0][0] >= self._config.match_threshold
                )
                if half_sim < self._half_consistency_threshold or disagreeing_speakers:
                    return SpeakerMatchResult(
                        utterance_id=session.utterance_id,
                        voiced_duration_ms=session.voiced_duration_ms,
                        overlapping_speech=True,
                        rejected_reason="mixed_or_overlapping_speakers",
                    )

        ranked = self._best_per_person(full_emb, matching_tpls)
        if not ranked:
            return SpeakerMatchResult(
                utterance_id=session.utterance_id,
                voiced_duration_ms=session.voiced_duration_ms,
                rejected_reason="no_compatible_templates",
            )

        best_score, best_person, best_vp = ranked[0]
        second_score = ranked[1][0] if len(ranked) >= 2 else 0.0
        margin = max(0.0, best_score - second_score)

        if best_score < self._config.match_threshold:
            return SpeakerMatchResult(
                utterance_id=session.utterance_id,
                similarity_score=round(best_score, 4),
                top2_margin=round(margin, 4),
                voiced_duration_ms=session.voiced_duration_ms,
                rejected_reason="below_match_threshold",
            )
        if margin < self._config.min_margin:
            return SpeakerMatchResult(
                utterance_id=session.utterance_id,
                similarity_score=round(best_score, 4),
                top2_margin=round(margin, 4),
                voiced_duration_ms=session.voiced_duration_ms,
                rejected_reason="ambiguous_margin",
            )

        return SpeakerMatchResult(
            utterance_id=session.utterance_id,
            voiceprint_id=best_vp,
            person_id=best_person,
            similarity_score=round(best_score, 4),
            top2_margin=round(margin, 4),
            voiced_duration_ms=session.voiced_duration_ms,
        )

    def verify_sync(
        self,
        session: UtteranceSession,
        templates: Sequence[VoiceTemplate],
    ) -> SpeakerMatchResult:
        """Synchronous native speaker verification entry point for bounded A3 worker executors."""
        return self._verify_sync(session, templates)

    async def verify(
        self,
        session: UtteranceSession,
        templates: Sequence[VoiceTemplate],
    ) -> SpeakerMatchResult:
        return await asyncio.to_thread(self._verify_sync, session, templates)


class MockSpeakerVerifier:
    """Deterministic speaker verifier for timeout, overlap, and attribution tests."""

    def __init__(
        self,
        results: Sequence[SpeakerMatchResult | Exception] = (),
        *,
        delay_sec: float = 0.0,
        embedding_model: str = "spectral-v1",
    ) -> None:
        self._queue: deque[SpeakerMatchResult | Exception] = deque(results)
        self._delay_sec = max(0.0, float(delay_sec))
        self._embedding_model = embedding_model
        self.calls: list[UUID] = []

    @property
    def embedding_model(self) -> str:
        return self._embedding_model

    def extract_embedding(self, pcm16: bytes, *, sample_rate_hz: int = 16000) -> tuple[float, ...]:
        return SpectralSpeakerVerifier().extract_embedding(pcm16, sample_rate_hz=sample_rate_hz)

    async def verify(
        self,
        session: UtteranceSession,
        templates: Sequence[VoiceTemplate],
    ) -> SpeakerMatchResult:
        self.calls.append(session.utterance_id)
        if self._delay_sec > 0:
            await asyncio.sleep(self._delay_sec)
        if self._queue:
            item = self._queue.popleft()
            if isinstance(item, Exception):
                raise item
            return item.model_copy(update={"utterance_id": session.utterance_id})
        return SpeakerMatchResult(
            utterance_id=session.utterance_id,
            voiced_duration_ms=session.voiced_duration_ms,
            rejected_reason="mock_unknown",
        )


# ---------------------------------------------------------------------------
# 3. TTS Sentence Splitter & Pluggable CPU/Mock Engines (A-C3, A-C4)
# ---------------------------------------------------------------------------


def split_sentences(text: str, *, max_sentences: int = 16) -> list[str]:
    """
    Split finalized validated reply text into bounded speakable sentences (A-C4).

    Never silently drops text: if splitting yields more than `max_sentences`, trailing sentences
    are merged into the final sentence chunk.
    """
    cleaned = text.strip()
    if not cleaned:
        return []
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(cleaned) if p.strip()]
    if not parts:
        return []
    cap = max(1, int(max_sentences))
    if len(parts) <= cap:
        return parts
    head = parts[: cap - 1]
    tail = " ".join(parts[cap - 1 :])
    head.append(tail)
    return head


@runtime_checkable
class TtsEngine(Protocol):
    """Pluggable CPU-first TTS engine synthesizing one validated sentence to mono PCM16."""

    @property
    def sample_rate_hz(self) -> int: ...

    async def synthesize_sentence(self, text: str, *, voice: str) -> bytes: ...


class MockTtsEngine:
    """Deterministic mock TTS engine with injectable delay, hook, and failure modes."""

    def __init__(
        self,
        *,
        sample_rate_hz: int = 24000,
        ms_per_sentence: int = 64,
        delay_sec: float = 0.0,
        always_fail: bool = False,
        fail_texts: set[str] | None = None,
        on_synthesize: Callable[[str, int], Awaitable[None] | None] | None = None,
    ) -> None:
        self._sample_rate_hz = int(sample_rate_hz)
        self._ms_per_sentence = max(16, int(ms_per_sentence))
        self._delay_sec = max(0.0, float(delay_sec))
        self._always_fail = always_fail
        self._fail_texts = set(fail_texts or ())
        self._on_synthesize = on_synthesize
        self.synthesized_texts: list[str] = []

    @property
    def sample_rate_hz(self) -> int:
        return self._sample_rate_hz

    async def synthesize_sentence(self, text: str, *, voice: str) -> bytes:
        idx = len(self.synthesized_texts)
        self.synthesized_texts.append(text)
        if self._on_synthesize is not None:
            res = self._on_synthesize(text, idx)
            if asyncio.iscoroutine(res):
                await res
        if self._delay_sec > 0:
            await asyncio.sleep(self._delay_sec)
        if self._always_fail or text in self._fail_texts:
            raise RuntimeError(f"MockTtsEngine simulated synthesis failure for {text!r}")
        n_samples = round((self._sample_rate_hz * self._ms_per_sentence) / 1000.0)
        freq = 320.0 + (abs(hash(text)) % 400)
        return make_sine_pcm16(
            n_samples,
            sample_rate_hz=self._sample_rate_hz,
            freq_hz=freq,
            amplitude=9000,
        )


class KokoroTtsEngine:
    """Optional CPU-first Kokoro ONNX TTS wrapper (`providers=['CPUExecutionProvider']`)."""

    def __init__(self, config: AudioTtsConfig, *, model_path: str, voices_path: str) -> None:
        self._config = config
        self._model_path = model_path
        self._voices_path = voices_path
        self._engine: Any = None
        self._lock = threading.Lock()

    @property
    def sample_rate_hz(self) -> int:
        return self._config.sample_rate_hz

    def _synthesize_sync(self, text: str, voice: str) -> bytes:
        with self._lock:
            if self._engine is None:
                from kokoro_onnx import Kokoro

                self._engine = Kokoro(self._model_path, self._voices_path)
            samples, _sr = self._engine.create(text, voice=voice, speed=1.0, lang="en-us")
        arr = np.clip(np.asarray(samples, dtype=np.float32) * 32767.0, -32768.0, 32767.0)
        return arr.astype("<i2").tobytes()

    def synthesize_sentence_sync(self, text: str, *, voice: str) -> bytes:
        """Synchronous native Kokoro synthesis entry point for bounded A3 worker executors."""
        return self._synthesize_sync(text, voice)

    async def synthesize_sentence(self, text: str, *, voice: str) -> bytes:
        return await asyncio.to_thread(self._synthesize_sync, text, voice)


class PiperTtsEngine:
    """Optional CPU-first Piper ONNX fallback TTS wrapper."""

    def __init__(self, config: AudioTtsConfig, *, model_path: str) -> None:
        self._config = config
        self._model_path = model_path
        self._voice: Any = None
        self._lock = threading.Lock()

    @property
    def sample_rate_hz(self) -> int:
        return self._config.sample_rate_hz

    def _synthesize_sync(self, text: str) -> bytes:
        with self._lock:
            if self._voice is None:
                from piper.voice import PiperVoice

                self._voice = PiperVoice.load(self._model_path)
            chunks = [bytes(raw) for raw in self._voice.synthesize_stream_raw(text)]
        return b"".join(chunks)

    def synthesize_sentence_sync(self, text: str, *, voice: str) -> bytes:
        """Synchronous native Piper synthesis entry point for bounded A3 worker executors."""
        _ = voice
        return self._synthesize_sync(text)

    async def synthesize_sentence(self, text: str, *, voice: str) -> bytes:
        _ = voice
        return await asyncio.to_thread(self._synthesize_sync, text)

"""
Phase 3.3 Milestone A1 — CPU-only VAD engines, bounded pre-roll endpointing, and two-stage barge-in.

Design invariants (A-H1, A-H2, A-H4, A-C2):
- VAD runs strictly on CPU (`CPUExecutionProvider` for Silero ONNX; zero CUDA allocations).
- Pre-roll is strictly bounded and contiguous; dropped-frame discontinuities NEVER stitch audio
  across a gap and NEVER pretend missing samples are normal silence.
- Utterances exceeding `max_utterance_sec` (default 30 s) terminate cleanly with
  `truncated=True, discontinuous=True` so downstream speaker attribution fails closed to unknown.
- Two-stage barge-in optionally ducks playback on early plausible speech onset and emits a hard
  `"interrupt"` only after sustained speech meets `barge_in_threshold` for `barge_in_min_speech_ms`.
- Active PCM buffers are stored as mutable `bytearray` frames internally and zeroed on reset/emit
  for best-effort RAM clearing.
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol, runtime_checkable
from uuid import uuid4

import numpy as np

from cat_ai.audio.types import (
    AudioLatencyMetrics,
    BargeInAction,
    DuplexMode,
    ListeningMode,
    UtteranceSession,
)
from cat_ai.config import AudioVadConfig
from cat_ai.schemas.common import CapturePolicy


@runtime_checkable
class VadEngine(Protocol):
    """Pluggable CPU-only voice activity detector operating on fixed mono PCM16 frames."""

    @property
    def sample_rate_hz(self) -> int: ...

    @property
    def frame_samples(self) -> int: ...

    def speech_probability(self, pcm16_frame: bytes) -> float: ...

    def reset_state(self) -> None: ...


class EnergyVadEngine:
    """
    Deterministic, zero-model-dependency RMS energy VAD for tests and offline fallback.

    Maps int16 frame RMS smoothly to `[0.0, 1.0]` via a logistic curve centered on `rms_threshold`.
    """

    def __init__(
        self,
        *,
        sample_rate_hz: int = 16000,
        frame_samples: int = 512,
        rms_threshold: float = 500.0,
        slope: float = 0.015,
    ) -> None:
        if sample_rate_hz <= 0 or frame_samples <= 0:
            raise ValueError("sample_rate_hz and frame_samples must be positive")
        self._sample_rate_hz = int(sample_rate_hz)
        self._frame_samples = int(frame_samples)
        self._rms_threshold = float(rms_threshold)
        self._slope = float(slope)

    @property
    def sample_rate_hz(self) -> int:
        return self._sample_rate_hz

    @property
    def frame_samples(self) -> int:
        return self._frame_samples

    def speech_probability(self, pcm16_frame: bytes) -> float:
        expected_bytes = self._frame_samples * 2
        if len(pcm16_frame) != expected_bytes:
            raise ValueError(
                f"Expected {expected_bytes} bytes ({self._frame_samples} samples), "
                f"got {len(pcm16_frame)}"
            )
        samples = np.frombuffer(pcm16_frame, dtype="<i2").astype(np.float32)
        rms = float(np.sqrt(np.mean(samples * samples)))
        z = max(-40.0, min(40.0, (rms - self._rms_threshold) * self._slope))
        return 1.0 / (1.0 + math.exp(-z))

    def reset_state(self) -> None:
        return None


class SileroOnnxVadEngine:
    """
    CPU-only Silero VAD v5 ONNX wrapper (`providers=["CPUExecutionProvider"]`, zero CUDA).

    Expects a locally provisioned Silero VAD v5 `.onnx` file (never downloads over network).
    Supports 16 kHz / 512-sample (32 ms) frames with 64-sample context carry-over.
    """

    def __init__(
        self,
        model_path: Path | str,
        *,
        sample_rate_hz: int = 16000,
        threads: int = 1,
    ) -> None:
        if sample_rate_hz != 16000:
            raise ValueError("SileroOnnxVadEngine requires 16000 Hz mono PCM16 input")
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"Silero VAD ONNX model not found: {path}")

        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, int(threads))
        opts.inter_op_num_threads = 1
        self._session: Any = ort.InferenceSession(
            str(path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._sample_rate_hz = 16000
        self._frame_samples = 512
        self._context_samples = 64
        self._sr = np.array(self._sample_rate_hz, dtype=np.int64)
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, self._context_samples), dtype=np.float32)

    @property
    def sample_rate_hz(self) -> int:
        return self._sample_rate_hz

    @property
    def frame_samples(self) -> int:
        return self._frame_samples

    def reset_state(self) -> None:
        self._state.fill(0.0)
        self._context.fill(0.0)

    def speech_probability(self, pcm16_frame: bytes) -> float:
        expected_bytes = self._frame_samples * 2
        if len(pcm16_frame) != expected_bytes:
            raise ValueError(f"Expected {expected_bytes} bytes, got {len(pcm16_frame)}")
        x = (np.frombuffer(pcm16_frame, dtype="<i2").astype(np.float32) / 32768.0).reshape(
            1, self._frame_samples
        )
        inp = np.concatenate([self._context, x], axis=1)
        out, next_state = self._session.run(
            None,
            {"input": inp, "state": self._state, "sr": self._sr},
        )
        self._state = next_state
        self._context = inp[:, -self._context_samples :].copy()
        prob = float(np.asarray(out).reshape(-1)[0])
        return max(0.0, min(1.0, prob))


@dataclass(frozen=True)
class _BufferedFrame:
    frame_index: int
    buf: bytearray
    wall_time: datetime
    mono_time: float


@dataclass(frozen=True)
class EndpointerStepResult:
    """Outcome of processing one fixed-length VAD frame."""

    frame_index: int
    speech_probability: float
    is_speech: bool
    barge_in_action: BargeInAction = "none"
    utterance: UtteranceSession | None = None
    vad_compute_ms: float = 0.0
    barge_in_detection_ms: float | None = None
    endpoint_delay_ms: float | None = None


class UtteranceEndpointer:
    """
    Bounded pre-roll VAD endpointer and two-stage barge-in detector (A-H1, A-H2, A-H4).

    Produces immutable `UtteranceSession`s with explicit wall + monotonic timestamps,
    discontinuity propagation, 30-second truncation, and best-effort PCM buffer zeroing.
    """

    def __init__(
        self,
        *,
        vad: VadEngine,
        config: AudioVadConfig,
        stream_id: str,
        route_id: str,
        adapter_session_id: str,
        frame_ms: int = 32,
        metrics: AudioLatencyMetrics | None = None,
    ) -> None:
        self._vad = vad
        self._config = config
        self._stream_id = stream_id
        self._route_id = route_id
        self._adapter_session_id = adapter_session_id
        self._frame_ms = max(1, int(frame_ms))
        self._metrics = metrics

        self._pre_roll_frames = max(0, math.ceil(config.pre_roll_ms / self._frame_ms))
        self._silence_frames_needed = max(
            1, math.ceil(config.end_of_speech_silence_ms / self._frame_ms)
        )
        self._max_utterance_frames = max(
            1, math.floor((config.max_utterance_sec * 1000.0) / self._frame_ms)
        )
        self._barge_in_min_ms = max(self._frame_ms, int(config.barge_in_min_speech_ms))

        # Bounded pre-roll ring + active utterance frame list (mutable bytearrays for zeroing).
        self._pre_roll: deque[_BufferedFrame] = deque(maxlen=max(1, self._pre_roll_frames))
        self._in_speech: bool = False
        self._active_frames: list[_BufferedFrame] = []
        self._voiced_frames: int = 0
        self._trailing_silence_frames: int = 0
        self._last_voiced_wall: datetime | None = None
        self._last_voiced_mono: float | None = None
        self._utterance_discontinuous: bool = False
        self._utterance_dropped_frames: int = 0
        self._utterance_device_gen: int = 0
        self._utterance_listening_gen: int = 0
        self._utterance_capture_policy: CapturePolicy = CapturePolicy.NO_STORE

        # Two-stage barge-in state (A-H2)
        self._barge_in_onset_mono: float | None = None
        self._barge_in_sustained_ms: int = 0
        self._barge_in_ducked: bool = False
        self._barge_in_triggered: bool = False

    @property
    def in_speech(self) -> bool:
        return self._in_speech

    @property
    def is_ducked(self) -> bool:
        return self._barge_in_ducked

    @staticmethod
    def _zero_frames(frames: deque[_BufferedFrame] | list[_BufferedFrame]) -> None:
        for item in frames:
            if item.buf:
                item.buf[:] = bytes(len(item.buf))
        frames.clear()

    def reset(self) -> None:
        """Reset all segmentation and barge-in state, zeroing any buffered PCM in RAM."""
        self._zero_frames(self._pre_roll)
        self._zero_frames(self._active_frames)
        self._in_speech = False
        self._voiced_frames = 0
        self._trailing_silence_frames = 0
        self._last_voiced_wall = None
        self._last_voiced_mono = None
        self._utterance_discontinuous = False
        self._utterance_dropped_frames = 0
        self._reset_barge_in()
        self._vad.reset_state()

    def _reset_barge_in(self) -> None:
        self._barge_in_onset_mono = None
        self._barge_in_sustained_ms = 0
        self._barge_in_ducked = False
        self._barge_in_triggered = False

    def _emit_utterance(
        self,
        *,
        truncated: bool,
        endpoint_wall: datetime,
        endpoint_mono: float,
    ) -> tuple[UtteranceSession, float]:
        first = self._active_frames[0]
        last = self._active_frames[-1]
        pcm_bytes = b"".join(bytes(f.buf) for f in self._active_frames)
        frame_count = len(self._active_frames)
        duration_ms = frame_count * self._frame_ms
        voiced_ms = self._voiced_frames * self._frame_ms
        ref_end_mono = (
            self._last_voiced_mono if self._last_voiced_mono is not None else last.mono_time
        )
        endpoint_delay_ms = max(0.0, (endpoint_mono - ref_end_mono) * 1000.0)

        session = UtteranceSession(
            utterance_id=uuid4(),
            adapter_session_id=self._adapter_session_id,
            stream_id=self._stream_id,
            route_id=self._route_id,
            device_generation=self._utterance_device_gen,
            listening_generation=self._utterance_listening_gen,
            start_frame_index=first.frame_index,
            end_frame_index=last.frame_index,
            sample_rate_hz=self._vad.sample_rate_hz,
            pcm16=pcm_bytes,
            captured_at_wall=first.wall_time,
            captured_at_mono=first.mono_time,
            endpoint_at_wall=endpoint_wall,
            endpoint_at_mono=endpoint_mono,
            duration_ms=duration_ms,
            voiced_duration_ms=voiced_ms,
            capture_policy=self._utterance_capture_policy,
            discontinuous=(self._utterance_discontinuous or truncated),
            truncated=truncated,
            dropped_frames=self._utterance_dropped_frames,
        )

        # Clear and zero internal frame buffers immediately after assembling the immutable session.
        self._zero_frames(self._active_frames)
        self._in_speech = False
        self._voiced_frames = 0
        self._trailing_silence_frames = 0
        self._last_voiced_wall = None
        self._last_voiced_mono = None
        self._utterance_discontinuous = False
        self._utterance_dropped_frames = 0
        if self._metrics is not None:
            self._metrics.record_endpoint_delay(endpoint_delay_ms)
        return session, endpoint_delay_ms

    def process_frame(
        self,
        *,
        pcm16_frame: bytes,
        frame_index: int,
        wall_time: datetime,
        mono_time: float,
        playback_active: bool,
        duplex_mode: DuplexMode,
        listening_mode: ListeningMode,
        capture_policy: CapturePolicy,
        device_generation: int,
        listening_generation: int,
        discontinuous: bool = False,
        dropped_frames: int = 0,
    ) -> EndpointerStepResult:
        """Process one fixed-length mono PCM16 frame through CPU VAD, barge-in, and endpointing."""
        if listening_mode == "muted":
            if self._in_speech or self._pre_roll or self._barge_in_ducked:
                self.reset()
            return EndpointerStepResult(
                frame_index=frame_index, speech_probability=0.0, is_speech=False
            )

        effective_capture = (
            CapturePolicy.NO_STORE if listening_mode == "guest_privacy_mode" else capture_policy
        )

        t0 = time.perf_counter()
        prob = self._vad.speech_probability(pcm16_frame)
        vad_ms = (time.perf_counter() - t0) * 1000.0
        if self._metrics is not None:
            self._metrics.record_vad_compute(vad_ms)

        is_speech = prob >= self._config.speech_threshold

        # --- Discontinuity handling (A-H1): dropped frames are NEVER ordinary silence ---
        if discontinuous:
            # Never stitch pre-drop pre-roll into post-drop speech.
            self._zero_frames(self._pre_roll)
            if self._in_speech:
                self._utterance_discontinuous = True
                self._utterance_dropped_frames += max(1, int(dropped_frames))
                self._trailing_silence_frames = 0

        # --- Two-stage barge-in detection during active playback (A-H2) ---
        barge_in_action: BargeInAction = "none"
        barge_in_detection_ms: float | None = None
        if playback_active and duplex_mode == "full_duplex":
            if not self._barge_in_triggered:
                if prob >= self._config.barge_in_threshold:
                    if self._barge_in_onset_mono is None:
                        self._barge_in_onset_mono = mono_time
                    self._barge_in_sustained_ms += self._frame_ms
                    if self._barge_in_sustained_ms >= self._barge_in_min_ms:
                        self._barge_in_triggered = True
                        self._barge_in_ducked = False
                        barge_in_action = "interrupt"
                        barge_in_detection_ms = max(
                            float(self._barge_in_sustained_ms),
                            (mono_time - self._barge_in_onset_mono) * 1000.0 + self._frame_ms,
                        )
                        if self._metrics is not None:
                            self._metrics.record_barge_in_detection(barge_in_detection_ms)
                    elif not self._barge_in_ducked:
                        self._barge_in_ducked = True
                        barge_in_action = "duck"
                elif is_speech:
                    # Early plausible speech onset ([speech_threshold, barge_in_threshold)):
                    # duck playback while preserving sustained progress, but require energy >=
                    # barge_in_threshold to accumulate toward hard interrupt so steady low-level
                    # residual echo cannot commit a false barge-in.
                    if self._barge_in_onset_mono is None:
                        self._barge_in_onset_mono = mono_time
                    if not self._barge_in_ducked:
                        self._barge_in_ducked = True
                        barge_in_action = "duck"
                else:
                    # Transient noise ended before barge-in confirmation -> restore playback gain.
                    if self._barge_in_ducked:
                        barge_in_action = "unduck"
                    self._reset_barge_in()
        else:
            if self._barge_in_ducked:
                barge_in_action = "unduck"
            self._reset_barge_in()

        # --- Utterance segmentation & bounded pre-roll (A-H1 / A-H4) ---
        frame_item = _BufferedFrame(
            frame_index=frame_index,
            buf=bytearray(pcm16_frame),
            wall_time=wall_time,
            mono_time=mono_time,
        )
        emitted: UtteranceSession | None = None
        endpoint_delay_ms: float | None = None

        if not self._in_speech:
            if is_speech:
                self._in_speech = True
                self._utterance_device_gen = device_generation
                self._utterance_listening_gen = listening_generation
                self._utterance_capture_policy = effective_capture
                self._utterance_discontinuous = bool(discontinuous)
                self._utterance_dropped_frames = max(1, int(dropped_frames)) if discontinuous else 0

                # Prepend ONLY contiguous pre-roll frames directly preceding `frame_index`.
                contiguous_pre: list[_BufferedFrame] = []
                expected_idx = frame_index - 1
                for prev in reversed(self._pre_roll):
                    if prev.frame_index == expected_idx:
                        contiguous_pre.append(prev)
                        expected_idx -= 1
                    else:
                        break
                contiguous_pre.reverse()
                # Zero any non-contiguous older pre-roll entries before clearing.
                used_ids = {id(f) for f in contiguous_pre}
                for prev in self._pre_roll:
                    if id(prev) not in used_ids and prev.buf:
                        prev.buf[:] = bytes(len(prev.buf))
                self._pre_roll.clear()

                self._active_frames.extend(contiguous_pre)
                self._active_frames.append(frame_item)
                self._voiced_frames = 1
                self._trailing_silence_frames = 0
                self._last_voiced_wall = wall_time
                self._last_voiced_mono = mono_time

                if len(self._active_frames) >= self._max_utterance_frames:
                    emitted, endpoint_delay_ms = self._emit_utterance(
                        truncated=True,
                        endpoint_wall=wall_time,
                        endpoint_mono=mono_time + (self._frame_ms / 1000.0),
                    )
            else:
                if self._pre_roll_frames > 0:
                    if len(self._pre_roll) == self._pre_roll.maxlen:
                        evicted = self._pre_roll.popleft()
                        if evicted.buf:
                            evicted.buf[:] = bytes(len(evicted.buf))
                    self._pre_roll.append(frame_item)
                else:
                    frame_item.buf[:] = bytes(len(frame_item.buf))
        else:
            # Capture policy narrows monotonically if guest_privacy_mode activates mid-utterance.
            if effective_capture == CapturePolicy.NO_STORE:
                self._utterance_capture_policy = CapturePolicy.NO_STORE
            self._active_frames.append(frame_item)
            if is_speech:
                self._voiced_frames += 1
                self._trailing_silence_frames = 0
                self._last_voiced_wall = wall_time
                self._last_voiced_mono = mono_time
            else:
                self._trailing_silence_frames += 1

            if len(self._active_frames) >= self._max_utterance_frames:
                emitted, endpoint_delay_ms = self._emit_utterance(
                    truncated=True,
                    endpoint_wall=wall_time,
                    endpoint_mono=mono_time + (self._frame_ms / 1000.0),
                )
            elif self._trailing_silence_frames >= self._silence_frames_needed:
                emitted, endpoint_delay_ms = self._emit_utterance(
                    truncated=False,
                    endpoint_wall=wall_time,
                    endpoint_mono=mono_time + (self._frame_ms / 1000.0),
                )

        return EndpointerStepResult(
            frame_index=frame_index,
            speech_probability=prob,
            is_speech=is_speech,
            barge_in_action=barge_in_action,
            utterance=emitted,
            vad_compute_ms=vad_ms,
            barge_in_detection_ms=barge_in_detection_ms,
            endpoint_delay_ms=endpoint_delay_ms,
        )

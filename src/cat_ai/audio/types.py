"""
Phase 3.3 Milestone A1 — Immutable real-time audio types, latency metrics, and AEC probe records.

Privacy invariant (A-C2):
- Raw PCM buffers are NEVER included in `__repr__`, diagnostic logs, traces, or exceptions.
- RAM-only semantics are documented honestly as *no intentional persistence + bounded best-effort
  buffer clearing* (not OS-swap/driver/crash-dump secure erasure).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal
from uuid import UUID, uuid4

from pydantic import AwareDatetime, Field

from cat_ai.schemas.common import CapturePolicy, FrozenModel

ListeningMode = Literal["listening", "muted", "guest_privacy_mode", "push_to_talk"]
DuplexMode = Literal["full_duplex", "half_duplex", "push_to_talk"]
BargeInAction = Literal["none", "duck", "unduck", "interrupt"]


@dataclass(frozen=True)
class UtteranceSession:
    """
    Immutable audio utterance bound across VAD endpointing, STT, and speaker attribution (A-H4).

    `captured_at_wall` / `endpoint_at_wall` carry timezone-aware UTC wall times for persisted
    temporal semantics, while `captured_at_mono` / `endpoint_at_mono` carry monotonic timestamps
    for deadline and latency accounting so queued utterances are never treated as newly spoken.
    """

    utterance_id: UUID
    adapter_session_id: str
    stream_id: str
    route_id: str
    device_generation: int
    listening_generation: int
    start_frame_index: int
    end_frame_index: int
    sample_rate_hz: int
    pcm16: bytes
    captured_at_wall: datetime
    captured_at_mono: float
    endpoint_at_wall: datetime
    endpoint_at_mono: float
    duration_ms: int
    voiced_duration_ms: int
    capture_policy: CapturePolicy
    discontinuous: bool = False
    truncated: bool = False
    dropped_frames: int = 0

    def __repr__(self) -> str:
        return (
            f"UtteranceSession(utterance_id={self.utterance_id!r}, "
            f"stream_id={self.stream_id!r}, route_id={self.route_id!r}, "
            f"device_generation={self.device_generation}, "
            f"listening_generation={self.listening_generation}, "
            f"frames={self.start_frame_index}..{self.end_frame_index}, "
            f"sample_rate_hz={self.sample_rate_hz}, "
            f"pcm16=<redacted {len(self.pcm16)} bytes>, "
            f"duration_ms={self.duration_ms}, voiced_duration_ms={self.voiced_duration_ms}, "
            f"capture_policy={self.capture_policy.value!r}, "
            f"discontinuous={self.discontinuous}, truncated={self.truncated}, "
            f"dropped_frames={self.dropped_frames})"
        )


@dataclass(frozen=True)
class PlaybackSegment:
    """
    Labeled PCM16 chunk queued for revocable acoustic playback (A-C3).

    Ordered by `(playback_id, sequence_num)` — never deduplicated by text equality or `stream_id`.
    Each `playback_id` emits at most one terminal `PlaybackCompletionEvent`.
    """

    playback_id: UUID
    stream_id: str
    playback_epoch: int
    sample_rate_hz: int
    pcm16: bytes
    sequence_num: int = 0
    delivery_id: str | None = None
    is_final_chunk: bool = False

    def __repr__(self) -> str:
        return (
            f"PlaybackSegment(playback_id={self.playback_id!r}, "
            f"stream_id={self.stream_id!r}, playback_epoch={self.playback_epoch}, "
            f"sequence_num={self.sequence_num}, delivery_id={self.delivery_id!r}, "
            f"sample_rate_hz={self.sample_rate_hz}, "
            f"pcm16=<redacted {len(self.pcm16)} bytes>, "
            f"is_final_chunk={self.is_final_chunk})"
        )


@dataclass(frozen=True)
class PlaybackCompletionEvent:
    """Device-level outcome reported for one exact `playback_id`."""

    playback_id: UUID
    stream_id: str
    delivery_id: str | None
    playback_epoch: int
    status: Literal["completed", "interrupted", "failed"]
    completed_at_mono: float
    emitted_samples: int = 0
    reason: str = ""


class AecProbeResult(FrozenModel):
    """Result of a live or synthetic acoustic echo cancellation verification probe (A-H3)."""

    probe_id: UUID = Field(default_factory=uuid4)
    route_id: str
    mic_device: str
    speaker_device: str
    device_generation: int = Field(ge=0)
    echo_reference_present: bool
    measured_echo_rejection_db: float | None = None
    double_talk_stable: bool
    sample_rate_matched: bool
    verified_at_mono: float
    verified_at_wall: AwareDatetime
    reason: str = ""

    def is_verified(
        self,
        *,
        min_echo_rejection_db: float,
        expected_device_generation: int | None = None,
    ) -> bool:
        """Return True iff every AEC verification gate passes for the current route generation."""
        if (
            expected_device_generation is not None
            and self.device_generation != expected_device_generation
        ):
            return False
        if not (
            self.echo_reference_present and self.double_talk_stable and self.sample_rate_matched
        ):
            return False
        if self.measured_echo_rejection_db is None:
            return False
        return self.measured_echo_rejection_db >= min_echo_rejection_db


@dataclass
class AudioLatencyMetrics:
    """
    Six separately tracked audio pipeline latency metrics (A-H2).

    Metrics are strictly isolated — VAD compute time is never conflated with barge-in
    confirmation delay or physical acoustic stop tail.
    """

    max_samples: int = 256
    vad_compute_ms: deque[float] = field(init=False)
    barge_in_detection_ms: deque[float] = field(init=False)
    control_dispatch_ms: deque[float] = field(init=False)
    acoustic_stop_ms: deque[float] = field(init=False)
    endpoint_delay_ms: deque[float] = field(init=False)
    reply_latency_ms: deque[float] = field(init=False)

    def __post_init__(self) -> None:
        cap = max(1, int(self.max_samples))
        self.vad_compute_ms = deque(maxlen=cap)
        self.barge_in_detection_ms = deque(maxlen=cap)
        self.control_dispatch_ms = deque(maxlen=cap)
        self.acoustic_stop_ms = deque(maxlen=cap)
        self.endpoint_delay_ms = deque(maxlen=cap)
        self.reply_latency_ms = deque(maxlen=cap)

    def record_vad_compute(self, ms: float) -> None:
        self.vad_compute_ms.append(max(0.0, float(ms)))

    def record_barge_in_detection(self, ms: float) -> None:
        self.barge_in_detection_ms.append(max(0.0, float(ms)))

    def record_control_dispatch(self, ms: float) -> None:
        self.control_dispatch_ms.append(max(0.0, float(ms)))

    def record_acoustic_stop(self, ms: float) -> None:
        self.acoustic_stop_ms.append(max(0.0, float(ms)))

    def record_endpoint_delay(self, ms: float) -> None:
        self.endpoint_delay_ms.append(max(0.0, float(ms)))

    def record_reply_latency(self, ms: float) -> None:
        self.reply_latency_ms.append(max(0.0, float(ms)))

    def snapshot(self) -> dict[str, dict[str, float | int | None]]:
        """Return count/last/max summary for all six independent latency metrics."""

        def _stats(vals: deque[float]) -> dict[str, float | int | None]:
            if not vals:
                return {"count": 0, "last_ms": None, "max_ms": None}
            return {
                "count": len(vals),
                "last_ms": round(vals[-1], 3),
                "max_ms": round(max(vals), 3),
            }

        return {
            "vad_compute_ms": _stats(self.vad_compute_ms),
            "barge_in_detection_ms": _stats(self.barge_in_detection_ms),
            "control_dispatch_ms": _stats(self.control_dispatch_ms),
            "acoustic_stop_ms": _stats(self.acoustic_stop_ms),
            "endpoint_delay_ms": _stats(self.endpoint_delay_ms),
            "reply_latency_ms": _stats(self.reply_latency_ms),
        }

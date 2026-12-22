"""
Phase 3.3 Milestone A1 — Host framing and sample-rate conversion isolated from audio callbacks (A-H1).

Converts arbitrary host device sample rates (e.g. 48 kHz, 44.1 kHz, 24 kHz, 16 kHz),
channel counts (mono/stereo), and arbitrary host block sizes into fixed-size mono PCM16
frames (e.g. 32 ms / 512 samples @ 16 kHz) for CPU Silero VAD and utterance segmentation.
Runs strictly outside the PortAudio / device callback thread.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FramedPcmChunk:
    """One exact fixed-length mono PCM16 frame ready for VAD/segmentation."""

    frame_index: int
    pcm16: bytes
    discontinuous: bool
    dropped_frames: int


def resample_pcm16_mono(
    pcm16: bytes,
    *,
    src_rate_hz: int,
    dst_rate_hz: int,
    src_channels: int = 1,
) -> bytes:
    """
    Convert raw int16 little-endian PCM from `(src_rate_hz, src_channels)` to mono `dst_rate_hz`.

    Uses deterministic NumPy downmix + linear interpolation (zero SciPy dependency in core).
    """
    if src_rate_hz <= 0 or dst_rate_hz <= 0:
        raise ValueError("Sample rates must be positive")
    if src_channels <= 0:
        raise ValueError("src_channels must be positive")
    if not pcm16:
        return b""
    bytes_per_frame = 2 * src_channels
    if len(pcm16) % bytes_per_frame != 0:
        raise ValueError(
            f"PCM16 payload length ({len(pcm16)}) is not aligned to {src_channels} int16 channels"
        )

    samples = np.frombuffer(pcm16, dtype="<i2")
    if src_channels > 1:
        mono_f = samples.reshape(-1, src_channels).astype(np.float32).mean(axis=1)
    else:
        if src_rate_hz == dst_rate_hz:
            return bytes(pcm16)
        mono_f = samples.astype(np.float32)

    n_in = mono_f.shape[0]
    if n_in == 0:
        return b""
    if src_rate_hz == dst_rate_hz:
        np.clip(mono_f, -32768.0, 32767.0, out=mono_f)
        return mono_f.astype("<i2").tobytes()

    n_out = max(1, round(n_in * (dst_rate_hz / src_rate_hz)))
    if n_in == 1:
        out_f = np.full(n_out, mono_f[0], dtype=np.float32)
    else:
        src_x = np.linspace(0.0, float(n_in - 1), num=n_in, dtype=np.float64)
        dst_x = np.linspace(0.0, float(n_in - 1), num=n_out, dtype=np.float64)
        out_f = np.interp(dst_x, src_x, mono_f.astype(np.float64))
    np.clip(out_f, -32768.0, 32767.0, out=out_f)
    return out_f.astype("<i2").tobytes()


class PcmFrameNormalizer:
    """
    Stateful consumer-side framer + resampler producing exact fixed-size mono PCM16 VAD frames.

    Handles arbitrary device block sizes (e.g. 128, 480, 1024 samples) and channel counts
    outside the real-time device callback, propagating ring overruns/discontinuities cleanly
    without stitching samples across a dropped-frame gap (A-H1).
    """

    def __init__(
        self,
        *,
        src_rate_hz: int,
        dst_rate_hz: int = 16000,
        src_channels: int = 1,
        frame_samples: int = 512,
    ) -> None:
        if frame_samples <= 0:
            raise ValueError("frame_samples must be positive")
        self._src_rate_hz = int(src_rate_hz)
        self._dst_rate_hz = int(dst_rate_hz)
        self._src_channels = int(src_channels)
        self._frame_samples = int(frame_samples)
        self._frame_bytes = self._frame_samples * 2
        self._residual = bytearray()
        self._frame_index: int = 0
        self._pending_discontinuous: bool = False
        self._pending_dropped_frames: int = 0

    @property
    def frame_samples(self) -> int:
        return self._frame_samples

    @property
    def next_frame_index(self) -> int:
        return self._frame_index

    def reset(self) -> None:
        """Clear and zero any partial buffered residual (e.g. on mute or device reset)."""
        if self._residual:
            self._residual[:] = bytes(len(self._residual))
            self._residual.clear()
        self._pending_discontinuous = False
        self._pending_dropped_frames = 0

    def push(
        self,
        pcm16: bytes,
        *,
        discontinuous: bool = False,
        dropped_src_samples: int = 0,
    ) -> list[FramedPcmChunk]:
        """
        Feed an arbitrary host-sized PCM16 chunk and return zero or more exact VAD frames.

        If `discontinuous=True`, any partial residual from before the gap is dropped & zeroed
        (never stitched across missing audio!), and the next emitted frame carries
        `discontinuous=True` with the estimated dropped frame count.
        """
        if discontinuous:
            if self._residual:
                self._residual[:] = bytes(len(self._residual))
                self._residual.clear()
            self._pending_discontinuous = True
            est_dst_dropped = round(
                max(0, dropped_src_samples)
                * (self._dst_rate_hz / max(1, self._src_rate_hz * self._src_channels))
            )
            est_frames = max(1, (est_dst_dropped + self._frame_samples - 1) // self._frame_samples)
            self._pending_dropped_frames += est_frames

        if not pcm16:
            return []

        converted = resample_pcm16_mono(
            pcm16,
            src_rate_hz=self._src_rate_hz,
            dst_rate_hz=self._dst_rate_hz,
            src_channels=self._src_channels,
        )
        self._residual.extend(converted)

        frames: list[FramedPcmChunk] = []
        while len(self._residual) >= self._frame_bytes:
            frame_bytes = bytes(self._residual[: self._frame_bytes])
            # Zero consumed slice before removing (best-effort RAM clearing, A-C2).
            self._residual[: self._frame_bytes] = bytes(self._frame_bytes)
            del self._residual[: self._frame_bytes]

            frames.append(
                FramedPcmChunk(
                    frame_index=self._frame_index,
                    pcm16=frame_bytes,
                    discontinuous=self._pending_discontinuous,
                    dropped_frames=self._pending_dropped_frames,
                )
            )
            self._frame_index += 1
            self._pending_discontinuous = False
            self._pending_dropped_frames = 0

        return frames

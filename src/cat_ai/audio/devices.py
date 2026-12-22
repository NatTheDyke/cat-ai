"""
Phase 3.3 Milestone A1 — Audio device protocols and deterministic fake-clock capture/output devices.

Enables exhaustive testing of:
- Arbitrary host sample rates (48 kHz / 44.1 kHz / 16 kHz), stereo/mono, arbitrary block sizes
- Real multi-threaded producer/consumer callback stress without PortAudio hardware
- Deterministic fake-clock timing for all six A-H2 latency metrics (including simulated hardware tail)
- Hotplug resets, sleep/resume, and device faults
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Protocol, runtime_checkable

import numpy as np

from cat_ai.schemas.common import utc_now

CaptureCallback = Callable[[bytes], None]
OutputCallback = Callable[[int], tuple[bytes, bool]]


def make_silence_pcm16(n_samples: int, *, channels: int = 1) -> bytes:
    """Return `n_samples * channels` zero int16 little-endian PCM bytes."""
    if n_samples <= 0 or channels <= 0:
        return b""
    return bytes(n_samples * channels * 2)


def make_sine_pcm16(
    n_samples: int,
    *,
    sample_rate_hz: int = 16000,
    freq_hz: float = 440.0,
    amplitude: int = 8000,
    channels: int = 1,
) -> bytes:
    """Generate a deterministic int16 mono/multi-channel sine tone for synthetic tests."""
    if n_samples <= 0:
        return b""
    amp = max(0, min(32767, int(amplitude)))
    t = np.arange(n_samples, dtype=np.float64) / float(sample_rate_hz)
    wave = np.round(amp * np.sin(2.0 * math.pi * freq_hz * t)).astype("<i2")
    if channels == 1:
        return wave.tobytes()
    return np.repeat(wave[:, None], channels, axis=1).reshape(-1).tobytes()


@runtime_checkable
class AudioClock(Protocol):
    """Wall + monotonic clock seam for deterministic timing and latency metrics."""

    def now_wall(self) -> datetime: ...

    def now_mono(self) -> float: ...


class SystemAudioClock:
    """Live wall/monotonic clock backed by `utc_now()` and `time.monotonic()`."""

    def now_wall(self) -> datetime:
        return utc_now()

    def now_mono(self) -> float:
        return time.monotonic()


class FakeAudioClock:
    """Deterministic controllable wall + monotonic clock for zero-flake audio tests."""

    def __init__(
        self,
        *,
        start_wall: datetime | None = None,
        start_mono: float = 100.0,
    ) -> None:
        self._wall = start_wall or utc_now()
        self._mono = float(start_mono)
        self._lock = threading.Lock()

    def now_wall(self) -> datetime:
        with self._lock:
            return self._wall

    def now_mono(self) -> float:
        with self._lock:
            return self._mono

    def advance(self, seconds: float) -> float:
        if seconds < 0:
            raise ValueError("FakeAudioClock cannot move backward")
        with self._lock:
            self._mono += float(seconds)
            self._wall = self._wall + timedelta(seconds=float(seconds))
            return self._mono

    def advance_ms(self, ms: float) -> float:
        return self.advance(ms / 1000.0)


@runtime_checkable
class AudioCaptureDevice(Protocol):
    """Hardware-agnostic capture device contract (PortAudio/sounddevice seam)."""

    @property
    def device_name(self) -> str: ...

    @property
    def sample_rate_hz(self) -> int: ...

    @property
    def channels(self) -> int: ...

    @property
    def block_samples(self) -> int: ...

    @property
    def is_running(self) -> bool: ...

    def start(self, callback: CaptureCallback) -> None: ...

    def stop(self) -> None: ...


@runtime_checkable
class AudioOutputDevice(Protocol):
    """Hardware-agnostic playback device contract (PortAudio/sounddevice seam)."""

    @property
    def device_name(self) -> str: ...

    @property
    def sample_rate_hz(self) -> int: ...

    @property
    def block_samples(self) -> int: ...

    @property
    def hardware_tail_ms(self) -> float: ...

    @property
    def is_running(self) -> bool: ...

    def start(self, callback: OutputCallback) -> None: ...

    def stop(self) -> None: ...


class FakeAudioCaptureDevice:
    """
    Deterministic fake-clock PCM capture device supporting both manual stepping and real
    background callback-thread stress testing.
    """

    def __init__(
        self,
        *,
        device_name: str = "fake_mic_0",
        sample_rate_hz: int = 16000,
        channels: int = 1,
        block_samples: int = 512,
        clock: FakeAudioClock | None = None,
    ) -> None:
        self._device_name = device_name
        self._sample_rate_hz = int(sample_rate_hz)
        self._channels = int(channels)
        self._block_samples = int(block_samples)
        self._clock = clock
        self._callback: CaptureCallback | None = None
        self._running = False
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._thread_error: BaseException | None = None
        self._chunks_delivered: int = 0

    @property
    def device_name(self) -> str:
        return self._device_name

    @property
    def sample_rate_hz(self) -> int:
        return self._sample_rate_hz

    @property
    def channels(self) -> int:
        return self._channels

    @property
    def block_samples(self) -> int:
        return self._block_samples

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def chunks_delivered(self) -> int:
        return self._chunks_delivered

    @property
    def thread_error(self) -> BaseException | None:
        return self._thread_error

    def start(self, callback: CaptureCallback) -> None:
        self._callback = callback
        self._running = True
        self._stop_event.clear()
        self._thread_error = None

    def stop(self) -> None:
        self._running = False
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self._callback = None

    def push_chunk(self, pcm16: bytes, *, advance_clock: bool = True) -> None:
        """Deliver one PCM16 block to the registered callback and optionally advance fake clock."""
        if not self._running or self._callback is None:
            raise RuntimeError("FakeAudioCaptureDevice is not running")
        self._chunks_delivered += 1
        self._callback(pcm16)
        if advance_clock and self._clock is not None and pcm16:
            frames = len(pcm16) // (2 * self._channels)
            self._clock.advance(frames / float(self._sample_rate_hz))

    def push_silence(self, duration_ms: float, *, advance_clock: bool = True) -> int:
        """Push `duration_ms` of silence in `block_samples`-sized chunks."""
        total_frames = round((self._sample_rate_hz * duration_ms) / 1000.0)
        pushed = 0
        while pushed < total_frames:
            step = min(self._block_samples, total_frames - pushed)
            self.push_chunk(
                make_silence_pcm16(step, channels=self._channels),
                advance_clock=advance_clock,
            )
            pushed += step
        return pushed

    def push_tone(
        self,
        duration_ms: float,
        *,
        freq_hz: float = 440.0,
        amplitude: int = 8000,
        advance_clock: bool = True,
    ) -> int:
        """Push `duration_ms` of synthetic voiced tone in `block_samples`-sized chunks."""
        total_frames = round((self._sample_rate_hz * duration_ms) / 1000.0)
        pushed = 0
        while pushed < total_frames:
            step = min(self._block_samples, total_frames - pushed)
            self.push_chunk(
                make_sine_pcm16(
                    step,
                    sample_rate_hz=self._sample_rate_hz,
                    freq_hz=freq_hz,
                    amplitude=amplitude,
                    channels=self._channels,
                ),
                advance_clock=advance_clock,
            )
            pushed += step
        return pushed

    def start_background_stream(
        self,
        chunks: Sequence[bytes],
        *,
        inter_chunk_sleep_sec: float = 0.0,
    ) -> threading.Thread:
        """
        Launch a real OS producer thread invoking the capture callback (thread-safety stress test).
        """
        if not self._running or self._callback is None:
            raise RuntimeError("FakeAudioCaptureDevice must be started first")
        cb = self._callback
        self._stop_event.clear()
        self._thread_error = None

        def _worker() -> None:
            try:
                for chunk in chunks:
                    if self._stop_event.is_set() or not self._running:
                        break
                    cb(chunk)
                    self._chunks_delivered += 1
                    if inter_chunk_sleep_sec > 0:
                        time.sleep(inter_chunk_sleep_sec)
            except BaseException as exc:  # noqa: BLE001
                self._thread_error = exc

        t = threading.Thread(target=_worker, name="fake-audio-capture", daemon=True)
        self._thread = t
        t.start()
        return t

    def rename_on_hotplug(self, new_device_name: str) -> None:
        self._device_name = new_device_name


@dataclass(frozen=True)
class EmittedOutputBlock:
    """One output block pulled by `FakeAudioOutputDevice`."""

    started_at_mono: float
    ended_at_mono: float
    pcm16: bytes
    has_audible_audio: bool

    def __repr__(self) -> str:
        return (
            f"EmittedOutputBlock(t={self.started_at_mono:.4f}..{self.ended_at_mono:.4f}, "
            f"pcm16=<redacted {len(self.pcm16)} bytes>, audible={self.has_audible_audio})"
        )


class FakeAudioOutputDevice:
    """
    Deterministic fake-clock PCM output device with configurable residual hardware tail (A-C3, A-H2).
    """

    def __init__(
        self,
        *,
        device_name: str = "fake_speaker_0",
        sample_rate_hz: int = 16000,
        block_samples: int = 512,
        hardware_tail_ms: float = 10.0,
        clock: FakeAudioClock | None = None,
    ) -> None:
        self._device_name = device_name
        self._sample_rate_hz = int(sample_rate_hz)
        self._block_samples = int(block_samples)
        self._hardware_tail_ms = max(0.0, float(hardware_tail_ms))
        self._clock = clock
        self._callback: OutputCallback | None = None
        self._running = False
        self._emitted: list[EmittedOutputBlock] = []
        self._last_audible_end_mono: float | None = None
        self._faulted = False

    @property
    def device_name(self) -> str:
        return self._device_name

    @property
    def sample_rate_hz(self) -> int:
        return self._sample_rate_hz

    @property
    def block_samples(self) -> int:
        return self._block_samples

    @property
    def hardware_tail_ms(self) -> float:
        return self._hardware_tail_ms

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def faulted(self) -> bool:
        return self._faulted

    @property
    def emitted_blocks(self) -> tuple[EmittedOutputBlock, ...]:
        return tuple(self._emitted)

    @property
    def last_audible_end_mono(self) -> float | None:
        return self._last_audible_end_mono

    def start(self, callback: OutputCallback) -> None:
        self._callback = callback
        self._running = True
        self._faulted = False

    def stop(self) -> None:
        self._running = False
        self._callback = None

    def simulate_fault(self) -> None:
        """Simulate a speaker device disconnect/fault."""
        self._faulted = True
        self._running = False

    def step(self, n_blocks: int = 1, *, advance_clock: bool = True) -> list[EmittedOutputBlock]:
        """Pull `n_blocks` output frames from the registered callback."""
        if not self._running or self._callback is None:
            raise RuntimeError("FakeAudioOutputDevice is not running")
        out: list[EmittedOutputBlock] = []
        block_sec = self._block_samples / float(self._sample_rate_hz)
        for _ in range(max(0, int(n_blocks))):
            start_mono = self._clock.now_mono() if self._clock is not None else time.monotonic()
            pcm, audible = self._callback(self._block_samples)
            if advance_clock and self._clock is not None:
                end_mono = self._clock.advance(block_sec)
            else:
                end_mono = start_mono + block_sec
            block = EmittedOutputBlock(
                started_at_mono=start_mono,
                ended_at_mono=end_mono,
                pcm16=pcm,
                has_audible_audio=audible,
            )
            self._emitted.append(block)
            if audible:
                self._last_audible_end_mono = end_mono + (self._hardware_tail_ms / 1000.0)
            out.append(block)
        return out

    def clear_history(self) -> None:
        self._emitted.clear()
        self._last_audible_end_mono = None

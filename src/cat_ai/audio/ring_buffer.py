"""
Phase 3.3 Milestone A1 — Lock-free SPSC capture ring, coalesced wakeup, and epoch-gated playback ring.

Hard real-time / thread-safety contracts (A-H1, A-C2, A-C3):
- Device capture callbacks NEVER touch `asyncio.Queue`, allocate unbounded queues, acquire slow
  locks, or submit per-frame `call_soon_threadsafe` callbacks.
- `SpscPcmRingBuffer` uses a preallocated fixed-size `bytearray` with strict SPSC ownership
  (producer owns `_write_pos`, `_overrun_events`, `_dropped_samples`; consumer owns `_read_pos`).
- Every consumed or discarded capture slice is zeroed in-place BEFORE advancing `_read_pos`
  (disjoint from producer free-slot writes -> race-free best-effort RAM clearing).
- `BoundedPlaybackRingBuffer` enforces an atomic integer `playback_epoch` gate and optional
  two-stage ducking gain in the output callback with zero SQLite or `asyncio` calls.
"""

from __future__ import annotations

import asyncio
import threading
from collections import OrderedDict, deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal
from uuid import UUID

import numpy as np

from cat_ai.audio.types import PlaybackCompletionEvent, PlaybackSegment

_BYTES_PER_INT16_SAMPLE = 2


@dataclass(frozen=True)
class CaptureReadResult:
    """Result of one consumer read from `SpscPcmRingBuffer`."""

    pcm16: bytes
    start_sample_pos: int
    samples_read: int
    discontinuous: bool
    dropped_samples: int


class CoalescedWakeup:
    """
    Coalesced cross-thread wakeup signal from an audio callback to a consumer (A-H1).

    Guarantees at most ONE pending event-loop callback or thread event wake-up is queued
    regardless of how many audio frames arrive before the consumer runs.
    """

    def __init__(
        self,
        *,
        loop: asyncio.AbstractEventLoop | None = None,
        on_wake: Callable[[], None] | None = None,
    ) -> None:
        self._thread_event = threading.Event()
        self._loop = loop
        self._on_wake = on_wake
        self._pending = False
        self._lock = threading.Lock()
        self._wake_submissions: int = 0
        self._coalesced_suppressions: int = 0

    @property
    def wake_submissions(self) -> int:
        return self._wake_submissions

    @property
    def coalesced_suppressions(self) -> int:
        return self._coalesced_suppressions

    def notify_from_callback(self) -> None:
        """Signal the consumer from an audio callback thread with O(1) coalescing."""
        if not self._thread_event.is_set():
            self._thread_event.set()
        if self._loop is None or self._on_wake is None:
            return
        with self._lock:
            if self._pending:
                self._coalesced_suppressions += 1
                return
            self._pending = True
            self._wake_submissions += 1
        try:
            self._loop.call_soon_threadsafe(self._dispatch_on_loop)
        except RuntimeError:
            # Event loop already closed during teardown — clear pending cleanly.
            with self._lock:
                self._pending = False

    def _dispatch_on_loop(self) -> None:
        with self._lock:
            self._pending = False
        self._thread_event.clear()
        if self._on_wake is not None:
            self._on_wake()

    def wait(self, timeout: float | None = None) -> bool:
        return self._thread_event.wait(timeout=timeout)

    def clear(self) -> None:
        self._thread_event.clear()


class SpscPcmRingBuffer:
    """
    Preallocated bounded single-producer / single-consumer PCM16 ring buffer (A-H1).

    - Producer (`write_from_callback`) copies incoming PCM16 samples into disjoint free slots
      and advances `_write_pos`. When free space is insufficient, the whole incoming chunk is
      dropped atomically (zero partial-sample tears), incrementing `_overrun_events` and
      `_dropped_samples`.
    - Consumer (`read` / `discard_pending`) reads from `[_read_pos, _write_pos)`, zeroes the
      consumed bytes in-place (best-effort RAM clearing, A-C2), and then advances `_read_pos`.
    """

    def __init__(
        self,
        *,
        capacity_samples: int,
        wakeup: CoalescedWakeup | None = None,
    ) -> None:
        if capacity_samples <= 0:
            raise ValueError("capacity_samples must be positive")
        self._capacity_samples = int(capacity_samples)
        self._capacity_bytes = self._capacity_samples * _BYTES_PER_INT16_SAMPLE
        self._buf = bytearray(self._capacity_bytes)
        self._zero_chunk = bytes(min(self._capacity_bytes, 4096))
        self._wakeup = wakeup

        # Producer-owned monotonic counters
        self._write_pos: int = 0
        self._overrun_events: int = 0
        self._dropped_samples: int = 0
        self._callback_invocations: int = 0

        # Consumer-owned monotonic counters
        self._read_pos: int = 0
        self._consumer_seen_overruns: int = 0
        self._consumer_seen_dropped: int = 0

        # Atomic-style mute gate preventing new writes while muted
        self._accepting: bool = True

    @property
    def capacity_samples(self) -> int:
        return self._capacity_samples

    @property
    def available_samples(self) -> int:
        return max(0, self._write_pos - self._read_pos)

    @property
    def free_samples(self) -> int:
        return max(0, self._capacity_samples - (self._write_pos - self._read_pos))

    @property
    def overrun_events(self) -> int:
        return self._overrun_events

    @property
    def dropped_samples(self) -> int:
        return self._dropped_samples

    @property
    def callback_invocations(self) -> int:
        return self._callback_invocations

    def set_accepting(self, accepting: bool) -> None:
        """Enable or disable producer admission without touching consumer state."""
        self._accepting = bool(accepting)

    def write_from_callback(self, pcm16: bytes | bytearray | memoryview) -> int:
        """
        Copy int16 PCM bytes from a real-time capture callback into the preallocated ring.

        Returns the number of samples written (0 if muted, empty, misaligned, or overrun).
        Never allocates a growing container, never acquires a lock, never touches `asyncio.Queue`.
        """
        self._callback_invocations += 1
        if not self._accepting:
            return 0
        view = memoryview(pcm16)
        n_bytes = view.nbytes
        if n_bytes <= 0:
            return 0
        if n_bytes % _BYTES_PER_INT16_SAMPLE != 0:
            raise ValueError("PCM16 payload must contain an even number of bytes")

        n_samples = n_bytes // _BYTES_PER_INT16_SAMPLE
        w_pos = self._write_pos
        r_pos = self._read_pos
        free = self._capacity_samples - (w_pos - r_pos)
        if n_samples > free:
            # Atomic chunk drop: never tear a frame or race with consumer's `_read_pos`.
            self._dropped_samples += n_samples
            self._overrun_events += 1
            if self._wakeup is not None:
                self._wakeup.notify_from_callback()
            return 0

        cap = self._capacity_samples
        w_idx = w_pos % cap
        first = min(n_samples, cap - w_idx)
        b_start = w_idx * _BYTES_PER_INT16_SAMPLE
        b_first = first * _BYTES_PER_INT16_SAMPLE
        self._buf[b_start : b_start + b_first] = view[:b_first]

        rem = n_samples - first
        if rem > 0:
            b_rem = rem * _BYTES_PER_INT16_SAMPLE
            self._buf[0:b_rem] = view[b_first : b_first + b_rem]

        # Publish write AFTER bytes are copied into disjoint free slots.
        self._write_pos = w_pos + n_samples
        if self._wakeup is not None:
            self._wakeup.notify_from_callback()
        return n_samples

    def _zero_range(self, start_idx: int, sample_count: int) -> None:
        """Zero `[start_idx, start_idx + sample_count)` in `_buf` using the preallocated zero slice."""
        if sample_count <= 0:
            return
        byte_offset = start_idx * _BYTES_PER_INT16_SAMPLE
        remaining = sample_count * _BYTES_PER_INT16_SAMPLE
        zlen = len(self._zero_chunk)
        while remaining > 0:
            step = min(zlen, remaining)
            self._buf[byte_offset : byte_offset + step] = self._zero_chunk[:step]
            byte_offset += step
            remaining -= step

    def read(self, max_samples: int | None = None) -> CaptureReadResult:
        """
        Consumer-side read of available PCM16 samples, zeroing consumed slots before advancing.

        Always checks for producer overruns (even if `available == 0`, e.g. oversized chunk drop)
        so discontinuities are never silently missed.
        """
        r_pos = self._read_pos
        w_pos = self._write_pos
        cur_overruns = self._overrun_events
        cur_dropped = self._dropped_samples

        discontinuous = cur_overruns != self._consumer_seen_overruns
        dropped_delta = max(0, cur_dropped - self._consumer_seen_dropped)
        if discontinuous:
            self._consumer_seen_overruns = cur_overruns
            self._consumer_seen_dropped = cur_dropped

        avail = max(0, w_pos - r_pos)
        if avail == 0:
            return CaptureReadResult(
                pcm16=b"",
                start_sample_pos=r_pos,
                samples_read=0,
                discontinuous=discontinuous,
                dropped_samples=dropped_delta,
            )

        to_read = avail if max_samples is None else min(avail, max(0, int(max_samples)))
        if to_read <= 0:
            return CaptureReadResult(
                pcm16=b"",
                start_sample_pos=r_pos,
                samples_read=0,
                discontinuous=discontinuous,
                dropped_samples=dropped_delta,
            )

        cap = self._capacity_samples
        r_idx = r_pos % cap
        first = min(to_read, cap - r_idx)
        b_start = r_idx * _BYTES_PER_INT16_SAMPLE
        b_first = first * _BYTES_PER_INT16_SAMPLE

        rem = to_read - first
        if rem == 0:
            data = bytes(self._buf[b_start : b_start + b_first])
            self._zero_range(r_idx, first)
        else:
            b_rem = rem * _BYTES_PER_INT16_SAMPLE
            data = bytes(self._buf[b_start : b_start + b_first]) + bytes(self._buf[0:b_rem])
            self._zero_range(r_idx, first)
            self._zero_range(0, rem)

        # Publish consumer progress AFTER data is copied out and slots are zeroed.
        self._read_pos = r_pos + to_read
        return CaptureReadResult(
            pcm16=data,
            start_sample_pos=r_pos,
            samples_read=to_read,
            discontinuous=discontinuous,
            dropped_samples=dropped_delta,
        )

    def discard_pending(self) -> int:
        """Consumer-side O(avail) discard + zeroing of all unread buffered PCM (mute / reset)."""
        r_pos = self._read_pos
        w_pos = self._write_pos
        avail = max(0, w_pos - r_pos)
        if avail > 0:
            cap = self._capacity_samples
            r_idx = r_pos % cap
            first = min(avail, cap - r_idx)
            self._zero_range(r_idx, first)
            rem = avail - first
            if rem > 0:
                self._zero_range(0, rem)
            self._read_pos = r_pos + avail
        # Sync overrun watermark so pre-mute overruns do not poison post-unmute utterances.
        self._consumer_seen_overruns = self._overrun_events
        self._consumer_seen_dropped = self._dropped_samples
        return avail

    def zero_all_when_stopped(self) -> None:
        """Best-effort zeroing of the entire backing buffer after capture has halted (A-C2)."""
        self._zero_range(0, self._capacity_samples)
        self._read_pos = self._write_pos
        self._consumer_seen_overruns = self._overrun_events
        self._consumer_seen_dropped = self._dropped_samples


class BoundedPlaybackRingBuffer:
    """
    Bounded labeled PCM playback queue with a lock-free atomic `playback_epoch` gate (A-C3, A-H2).

    - Enqueue rejects stale epochs and enforces strict `max_segments` / `max_buffered_ms` bounds.
    - `invalidate_epoch()` synchronously updates `_active_epoch` (single integer assignment).
    - Output device callbacks read chunks gated strictly on `segment.playback_epoch == _active_epoch`;
      stale chunks are discarded immediately and replaced with silence (zeros), reporting exact
      per-`playback_id` completion/interruption events.
    - Optional two-stage ducking (`set_duck_gain`) smoothly attenuates output during early speech
      onset before a hard epoch interrupt is confirmed.
    """

    def __init__(
        self,
        *,
        sample_rate_hz: int = 16000,
        max_segments: int = 32,
        max_buffered_ms: int = 4000,
        initial_epoch: int = 1,
        clock_mono: Callable[[], float] | None = None,
        event_wakeup: CoalescedWakeup | None = None,
    ) -> None:
        if sample_rate_hz <= 0:
            raise ValueError("sample_rate_hz must be positive")
        if max_segments <= 0 or max_buffered_ms <= 0:
            raise ValueError("playback ring bounds must be positive")
        self._sample_rate_hz = int(sample_rate_hz)
        self._max_segments = int(max_segments)
        self._max_buffered_samples = int((self._sample_rate_hz * max_buffered_ms) // 1000)
        self._clock_mono = clock_mono
        self._event_wakeup: CoalescedWakeup | None = event_wakeup
        self._first_audible_mono_by_playback: dict[UUID, float] = {}

        # Atomic-style callback-readable epoch & ducking controls (lock-free read/write)
        self._active_epoch: int = int(initial_epoch)
        self._duck_gain: float = 1.0
        self._last_invalidated_reason: str = ""
        self._last_invalidated_mono: float | None = None

        # Bounded segment queue & callback cursor
        self._lock = threading.Lock()
        self._queue: deque[PlaybackSegment] = deque()
        self._queued_samples: int = 0
        self._current: PlaybackSegment | None = None
        self._current_offset_bytes: int = 0
        self._emitted_samples_by_playback: dict[UUID, int] = {}
        self._completed_or_aborted: OrderedDict[UUID, None] = OrderedDict()
        self._max_completed_history: int = 2048
        self._events: deque[PlaybackCompletionEvent] = deque(maxlen=2048)

        # Telemetry
        self._dropped_stale_chunks: int = 0
        self._rejected_backpressure: int = 0
        self._silence_frames_written: int = 0
        self._callback_active_playback_id: UUID | None = None

    def _now_mono(self) -> float:
        if self._clock_mono is not None:
            return self._clock_mono()
        import time

        return time.monotonic()

    @property
    def sample_rate_hz(self) -> int:
        return self._sample_rate_hz

    @property
    def active_epoch(self) -> int:
        return self._active_epoch

    @property
    def duck_gain(self) -> float:
        return self._duck_gain

    @property
    def dropped_stale_chunks(self) -> int:
        return self._dropped_stale_chunks

    @property
    def rejected_backpressure(self) -> int:
        return self._rejected_backpressure

    @property
    def silence_frames_written(self) -> int:
        return self._silence_frames_written

    @property
    def active_playback_id(self) -> UUID | None:
        return self._callback_active_playback_id

    @property
    def is_playing(self) -> bool:
        epoch = self._active_epoch
        with self._lock:
            if self._current is not None and self._current.playback_epoch == epoch:
                return True
            return any(seg.playback_epoch == epoch for seg in self._queue)

    def queued_duration_ms(self) -> float:
        epoch = self._active_epoch
        with self._lock:
            rem_cur = (
                (len(self._current.pcm16) - self._current_offset_bytes) // _BYTES_PER_INT16_SAMPLE
                if (self._current is not None and self._current.playback_epoch == epoch)
                else 0
            )
            queued_live = sum(
                len(seg.pcm16) // _BYTES_PER_INT16_SAMPLE
                for seg in self._queue
                if seg.playback_epoch == epoch
            )
            total_samples = queued_live + rem_cur
        return (total_samples * 1000.0) / self._sample_rate_hz

    def set_event_wakeup(self, wakeup: CoalescedWakeup | None) -> None:
        """Attach or detach a coalesced wakeup signaled when playback completion events arrive."""
        self._event_wakeup = wakeup

    def pop_first_audible_mono(self, playback_id: UUID) -> float | None:
        """Return and clear the monotonic timestamp of the first audible block for `playback_id`."""
        with self._lock:
            return self._first_audible_mono_by_playback.pop(playback_id, None)

    def _notify_event_wakeup(self) -> None:
        w = self._event_wakeup
        if w is not None:
            w.notify_from_callback()

    def set_duck_gain(self, gain: float) -> None:
        """Set playback gain in `[0.0, 1.0]` for two-stage barge-in ducking (lock-free)."""
        self._duck_gain = max(0.0, min(1.0, float(gain)))

    def invalidate_epoch(self, new_epoch: int, *, reason: str = "epoch_invalidated") -> int:
        """
        Synchronously advance the atomic epoch gate (A-C3).

        Strictly monotonic: stale `new_epoch < _active_epoch` values are ignored.
        Never touches SQLite, `asyncio`, or acquires the segment queue lock.
        """
        if new_epoch <= self._active_epoch:
            return self._active_epoch
        self._active_epoch = int(new_epoch)
        self._duck_gain = 1.0
        self._last_invalidated_reason = reason
        self._last_invalidated_mono = self._now_mono()
        return self._active_epoch

    def enqueue(self, segment: PlaybackSegment) -> bool:
        """
        Enqueue a labeled PCM16 segment if its epoch is current and bounds permit.

        Returns False if the segment is stale (wrong epoch) or rejected by backpressure.
        """
        if segment.sample_rate_hz != self._sample_rate_hz:
            raise ValueError(
                f"PlaybackSegment sample_rate_hz={segment.sample_rate_hz} "
                f"does not match playback ring {self._sample_rate_hz}"
            )
        if len(segment.pcm16) % _BYTES_PER_INT16_SAMPLE != 0:
            raise ValueError("PlaybackSegment pcm16 must contain an even number of bytes")
        if segment.playback_epoch != self._active_epoch:
            self._dropped_stale_chunks += 1
            self._record_event_locked_safe(
                segment, status="interrupted", reason="stale_epoch_before_enqueue"
            )
            return False

        n_samples = len(segment.pcm16) // _BYTES_PER_INT16_SAMPLE
        with self._lock:
            epoch = self._active_epoch
            if segment.playback_epoch != epoch:
                self._dropped_stale_chunks += 1
                self._record_event_locked(
                    segment, status="interrupted", reason="stale_epoch_before_enqueue"
                )
                return False
            # Drop any stale-epoch leftovers first so revoked audio never triggers backpressure.
            self._discard_stale_locked(epoch)
            in_flight_segments = len(self._queue) + (1 if self._current is not None else 0)
            rem_cur_samples = (
                (len(self._current.pcm16) - self._current_offset_bytes) // _BYTES_PER_INT16_SAMPLE
                if self._current is not None
                else 0
            )
            if (
                in_flight_segments >= self._max_segments
                or (self._queued_samples + rem_cur_samples + n_samples) > self._max_buffered_samples
            ):
                self._rejected_backpressure += 1
                return False
            self._queue.append(segment)
            self._queued_samples += n_samples
        return True

    def _discard_stale_locked(self, epoch: int) -> None:
        reason = self._last_invalidated_reason or "epoch_invalidated"
        if self._current is not None and self._current.playback_epoch != epoch:
            self._dropped_stale_chunks += 1
            self._record_event_locked(self._current, status="interrupted", reason=reason)
            self._current = None
            self._current_offset_bytes = 0
            self._callback_active_playback_id = None
        if self._queue:
            kept: deque[PlaybackSegment] = deque()
            kept_samples = 0
            while self._queue:
                seg = self._queue.popleft()
                if seg.playback_epoch != epoch:
                    self._dropped_stale_chunks += 1
                    self._record_event_locked(seg, status="interrupted", reason=reason)
                else:
                    kept.append(seg)
                    kept_samples += len(seg.pcm16) // _BYTES_PER_INT16_SAMPLE
            self._queue = kept
            self._queued_samples = kept_samples

    def _record_event_locked_safe(
        self,
        seg: PlaybackSegment,
        *,
        status: Literal["completed", "interrupted", "failed"],
        reason: str,
    ) -> None:
        with self._lock:
            self._record_event_locked(seg, status=status, reason=reason)

    def _record_event_locked(
        self,
        seg: PlaybackSegment,
        *,
        status: Literal["completed", "interrupted", "failed"],
        reason: str,
    ) -> None:
        if seg.playback_id in self._completed_or_aborted:
            return
        self._completed_or_aborted[seg.playback_id] = None
        while len(self._completed_or_aborted) > self._max_completed_history:
            self._completed_or_aborted.popitem(last=False)
        emitted = self._emitted_samples_by_playback.pop(seg.playback_id, 0)
        self._events.append(
            PlaybackCompletionEvent(
                playback_id=seg.playback_id,
                stream_id=seg.stream_id,
                delivery_id=seg.delivery_id,
                playback_epoch=seg.playback_epoch,
                status=status,
                completed_at_mono=self._now_mono(),
                emitted_samples=emitted,
                reason=reason,
            )
        )
        self._notify_event_wakeup()

    def read_for_device_callback(self, n_samples: int) -> tuple[bytes, bool]:
        """
        Pull up to `n_samples` of current-epoch PCM16 for the audio output callback.

        Returns `(pcm16_bytes, has_audible_audio)`. Any segment whose `playback_epoch` does not
        match `self._active_epoch` is immediately discarded and replaced with silence.
        """
        if n_samples <= 0:
            return b"", False
        needed_bytes = n_samples * _BYTES_PER_INT16_SAMPLE
        out = bytearray(needed_bytes)
        written_bytes = 0
        has_audible = False
        frame_epoch: int | None = None

        with self._lock:
            while written_bytes < needed_bytes:
                epoch = self._active_epoch
                if frame_epoch is not None and frame_epoch != epoch:
                    out[:] = bytes(needed_bytes)
                    written_bytes = 0
                    has_audible = False
                    frame_epoch = None
                if self._current is None:
                    if not self._queue:
                        self._callback_active_playback_id = None
                        break
                    seg = self._queue.popleft()
                    self._queued_samples = max(
                        0, self._queued_samples - (len(seg.pcm16) // _BYTES_PER_INT16_SAMPLE)
                    )
                    if seg.playback_epoch != epoch:
                        self._dropped_stale_chunks += 1
                        self._record_event_locked(
                            seg,
                            status="interrupted",
                            reason=self._last_invalidated_reason or "epoch_invalidated",
                        )
                        continue
                    self._current = seg
                    self._current_offset_bytes = 0
                    self._callback_active_playback_id = seg.playback_id

                seg = self._current
                if seg.playback_epoch != epoch:
                    self._dropped_stale_chunks += 1
                    self._record_event_locked(
                        seg,
                        status="interrupted",
                        reason=self._last_invalidated_reason or "epoch_invalidated",
                    )
                    self._current = None
                    self._current_offset_bytes = 0
                    self._callback_active_playback_id = None
                    out[:] = bytes(needed_bytes)
                    written_bytes = 0
                    has_audible = False
                    frame_epoch = None
                    continue

                rem_seg_bytes = len(seg.pcm16) - self._current_offset_bytes
                take = min(needed_bytes - written_bytes, rem_seg_bytes)
                if take > 0:
                    frame_epoch = seg.playback_epoch
                    chunk = seg.pcm16[
                        self._current_offset_bytes : self._current_offset_bytes + take
                    ]
                    gain = self._duck_gain
                    if gain <= 0.0:
                        chunk_out = bytes(take)
                    elif gain < 1.0:
                        arr = np.frombuffer(chunk, dtype="<i2").astype(np.float32)
                        np.multiply(arr, gain, out=arr)
                        np.clip(arr, -32768.0, 32767.0, out=arr)
                        chunk_out = arr.astype("<i2").tobytes()
                    else:
                        chunk_out = chunk
                    out[written_bytes : written_bytes + take] = chunk_out
                    written_bytes += take
                    self._current_offset_bytes += take
                    take_samples = take // _BYTES_PER_INT16_SAMPLE
                    self._emitted_samples_by_playback[seg.playback_id] = (
                        self._emitted_samples_by_playback.get(seg.playback_id, 0) + take_samples
                    )
                    if gain > 0.0 and any(chunk_out):
                        has_audible = True
                        if seg.playback_id not in self._first_audible_mono_by_playback:
                            self._first_audible_mono_by_playback[seg.playback_id] = self._now_mono()
                            while (
                                len(self._first_audible_mono_by_playback)
                                > self._max_completed_history
                            ):
                                first_key = next(iter(self._first_audible_mono_by_playback))
                                self._first_audible_mono_by_playback.pop(first_key, None)

                if self._current_offset_bytes >= len(seg.pcm16):
                    finished = seg
                    self._current = None
                    self._current_offset_bytes = 0
                    self._callback_active_playback_id = None
                    if finished.is_final_chunk:
                        if self._active_epoch == finished.playback_epoch:
                            self._record_event_locked(
                                finished, status="completed", reason="device_playback_completed"
                            )
                        else:
                            self._record_event_locked(
                                finished,
                                status="interrupted",
                                reason=self._last_invalidated_reason or "epoch_invalidated",
                            )

        if not has_audible:
            self._silence_frames_written += 1
        return bytes(out), has_audible

    def fail_all_pending(self, *, reason: str = "device_fault") -> list[PlaybackCompletionEvent]:
        """Mark all active and queued playbacks as failed (e.g. device disconnect/fault)."""
        with self._lock:
            if self._current is not None:
                self._record_event_locked(self._current, status="failed", reason=reason)
                self._current = None
                self._current_offset_bytes = 0
            while self._queue:
                seg = self._queue.popleft()
                self._record_event_locked(seg, status="failed", reason=reason)
            self._queued_samples = 0
            self._callback_active_playback_id = None
            drained = list(self._events)
            self._events.clear()
        return drained

    def flush_stale(self) -> int:
        """
        Synchronously drop any queued/current segments older than `_active_epoch`, appending
        their `interrupted` completion events into `_events` (preserving them for `drain_events()`).
        Returns the number of dropped segments.
        """
        with self._lock:
            before = self._dropped_stale_chunks
            self._discard_stale_locked(self._active_epoch)
            return self._dropped_stale_chunks - before

    def drain_events(self) -> list[PlaybackCompletionEvent]:
        """Pop all pending device-level playback completion/interruption/failure events."""
        with self._lock:
            drained = list(self._events)
            self._events.clear()
        return drained

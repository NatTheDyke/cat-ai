"""
Phase 3.3 Milestone A1 — Real-Time Audio Seam coordinating capture, VAD, AEC, and local playback.

Hard Plane Boundary (audio_pipeline_plan.md §1, A-H1..A-H3, A-C2..A-C3):
- Never waits on STT, LLM inference, allocator leases, SQLite writes, or TTS synthesis.
- Capture callback writes strictly into a preallocated `SpscPcmRingBuffer` with coalesced wakeup
  (zero `asyncio.Queue` in callbacks).
- Local playback interruption (`LocalPlaybackInterruptSignal`) synchronously bumps the local
  playback epoch gate and signals `OutputCoordinator.handle_local_playback_interrupt()` via
  `EventBus` WITHOUT aborting unrelated turns, cancelling goals, or marking reminders delivered.
- Full-duplex barge-in requires a verified `AecProbeResult` bound to the current `device_generation`;
  otherwise capture fails closed to half-duplex (or PTT) while playback is active.
- Explicit listening controls (`listening`, `muted`, `guest_privacy_mode`, `push_to_talk`)
  synchronously revoke in-flight utterances and queued capture/playback with best-effort RAM zeroing.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
from collections import deque
from collections.abc import Callable
from datetime import timedelta
from typing import Self
from uuid import uuid4

from cat_ai.audio.aec_gate import AecController
from cat_ai.audio.devices import (
    AudioCaptureDevice,
    AudioClock,
    AudioOutputDevice,
    SystemAudioClock,
)
from cat_ai.audio.resampler import PcmFrameNormalizer
from cat_ai.audio.ring_buffer import (
    BoundedPlaybackRingBuffer,
    CoalescedWakeup,
    SpscPcmRingBuffer,
)
from cat_ai.audio.types import (
    AecProbeResult,
    AudioLatencyMetrics,
    DuplexMode,
    ListeningMode,
    PlaybackCompletionEvent,
    PlaybackSegment,
    UtteranceSession,
)
from cat_ai.audio.vad import EndpointerStepResult, EnergyVadEngine, UtteranceEndpointer, VadEngine
from cat_ai.bus.event_bus import EventBus, LocalPlaybackInterruptSignal
from cat_ai.config import AudioConfig
from cat_ai.output.coordinator import OutputCoordinator
from cat_ai.schemas.common import CapturePolicy

logger = logging.getLogger(__name__)


class RealtimeAudioSeam:
    """
    Real-time audio plane seam connecting capture/output devices to `EventBus` & `OutputCoordinator`.
    """

    def __init__(
        self,
        *,
        config: AudioConfig,
        capture_device: AudioCaptureDevice,
        output_device: AudioOutputDevice,
        bus: EventBus,
        output_coordinator: OutputCoordinator,
        vad: VadEngine | None = None,
        clock: AudioClock | None = None,
        adapter_session_id: str | None = None,
        capture_ring_ms: int = 1500,
        max_queued_utterances: int = 8,
        max_playback_segments: int = 32,
        max_playback_buffered_ms: int = 4000,
        duck_gain: float = 0.15,
        on_utterance: Callable[[UtteranceSession], None] | None = None,
    ) -> None:
        self._config = config
        self._capture_device = capture_device
        self._output_device = output_device
        self._bus = bus
        self._output_coordinator = output_coordinator
        self._clock: AudioClock = clock or SystemAudioClock()
        self._adapter_session_id = adapter_session_id or f"audio-{uuid4().hex[:12]}"
        self._duck_gain = max(0.0, min(1.0, float(duck_gain)))
        self._on_utterance = on_utterance

        self._stream_id = config.stream_id
        self._route_id = config.route_id
        self._vad_sample_rate_hz = config.sample_rate_hz
        self._frame_ms = config.frame_ms
        self._frame_samples = round((self._vad_sample_rate_hz * self._frame_ms) / 1000.0)

        self._vad: VadEngine = vad or EnergyVadEngine(
            sample_rate_hz=self._vad_sample_rate_hz,
            frame_samples=self._frame_samples,
        )
        self._metrics = AudioLatencyMetrics()
        self._aec = AecController(config.aec)

        # Preallocated SPSC capture ring sized in host interleaved samples (channels * frames).
        cap_frames = max(
            capture_device.block_samples * 2,
            math.ceil((capture_device.sample_rate_hz * capture_ring_ms) / 1000.0),
        )
        self._capture_ring_capacity_samples = cap_frames * capture_device.channels
        self._wakeup: CoalescedWakeup | None = None
        self._capture_ring = SpscPcmRingBuffer(capacity_samples=self._capture_ring_capacity_samples)
        self._normalizer = PcmFrameNormalizer(
            src_rate_hz=capture_device.sample_rate_hz,
            dst_rate_hz=self._vad_sample_rate_hz,
            src_channels=capture_device.channels,
            frame_samples=self._frame_samples,
        )
        self._endpointer = UtteranceEndpointer(
            vad=self._vad,
            config=config.vad,
            stream_id=self._stream_id,
            route_id=self._route_id,
            adapter_session_id=self._adapter_session_id,
            frame_ms=self._frame_ms,
            metrics=self._metrics,
        )

        initial_epoch = output_coordinator.current_playback_epoch(self._stream_id)
        self._playback_ring = BoundedPlaybackRingBuffer(
            sample_rate_hz=output_device.sample_rate_hz,
            max_segments=max_playback_segments,
            max_buffered_ms=max_playback_buffered_ms,
            initial_epoch=initial_epoch,
            clock_mono=self._clock.now_mono,
        )

        # Explicit listening / mute / guest-privacy controls (A-C2)
        self._listening_mode: ListeningMode = (
            "push_to_talk" if config.aec.mode == "push_to_talk" else "listening"
        )
        self._listening_generation: int = 1

        # Bounded accepted-utterance queue (drop-oldest backpressure; zero unbounded buffers)
        self._max_queued_utterances = max(1, int(max_queued_utterances))
        self._utterances: deque[UtteranceSession] = deque()
        self._dropped_queued_utterances: int = 0
        self._utterance_event: asyncio.Event | None = None

        # Background async consumer task & tracked interrupt dispatch tasks
        self._running = False
        self._wake_async_event: asyncio.Event | None = None
        self._consumer_task: asyncio.Task[None] | None = None
        self._control_tasks: set[asyncio.Task[None]] = set()
        self._last_interrupt_confirmed_mono: float | None = None

    # --- Public read-only inspection properties ---

    @property
    def adapter_session_id(self) -> str:
        return self._adapter_session_id

    @property
    def stream_id(self) -> str:
        return self._stream_id

    @property
    def route_id(self) -> str:
        return self._route_id

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def listening_mode(self) -> ListeningMode:
        return self._listening_mode

    @property
    def listening_generation(self) -> int:
        return self._listening_generation

    @property
    def device_generation(self) -> int:
        return self._aec.device_generation

    @property
    def effective_duplex_mode(self) -> DuplexMode:
        if self._listening_mode == "push_to_talk":
            return "push_to_talk"
        return self._aec.effective_duplex_mode

    @property
    def aec(self) -> AecController:
        return self._aec

    @property
    def capture_ring(self) -> SpscPcmRingBuffer:
        return self._capture_ring

    @property
    def playback_ring(self) -> BoundedPlaybackRingBuffer:
        return self._playback_ring

    @property
    def endpointer(self) -> UtteranceEndpointer:
        return self._endpointer

    @property
    def metrics(self) -> AudioLatencyMetrics:
        return self._metrics

    @property
    def wakeup(self) -> CoalescedWakeup | None:
        return self._wakeup

    @property
    def dropped_queued_utterances(self) -> int:
        return self._dropped_queued_utterances

    @property
    def queued_utterance_count(self) -> int:
        return len(self._utterances)

    @property
    def active_control_task_count(self) -> int:
        return len(self._control_tasks)

    # --- Lifecycle management ---

    async def start(self, *, run_consumer_loop: bool = True) -> None:
        """
        Start capture/output devices, register synchronous epoch listener, and optionally launch
        the coalesced async capture consumer loop.
        """
        if self._running:
            return
        loop = asyncio.get_running_loop()
        self._wake_async_event = asyncio.Event()
        self._utterance_event = asyncio.Event()
        self._wakeup = CoalescedWakeup(loop=loop, on_wake=self._wake_async_event.set)
        self._capture_ring._wakeup = self._wakeup
        self._capture_ring.set_accepting(self._listening_mode != "muted")

        # Sync local playback epoch with OutputCoordinator and subscribe synchronously (A-C3).
        cur_epoch = self._output_coordinator.current_playback_epoch(self._stream_id)
        if cur_epoch > self._playback_ring.active_epoch:
            self._playback_ring.invalidate_epoch(cur_epoch, reason="sync_on_start")
        self._output_coordinator.register_playback_epoch_listener(self._on_coordinator_epoch)

        self._output_device.start(self._output_device_callback)
        self._capture_device.start(self._capture_device_callback)
        self._running = True

        if run_consumer_loop:
            self._consumer_task = asyncio.create_task(
                self._consumer_loop(), name=f"audio-capture-consumer:{self._route_id}"
            )

    async def stop(self) -> None:
        """Cleanly stop devices, cancel/await all tasks, unregister listeners, and zero buffers."""
        self._running = False
        self._capture_ring.set_accepting(False)

        with contextlib.suppress(Exception):
            self._capture_device.stop()
        with contextlib.suppress(Exception):
            self._output_device.stop()

        self._output_coordinator.unregister_playback_epoch_listener(self._on_coordinator_epoch)

        if self._consumer_task is not None:
            self._consumer_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._consumer_task
            self._consumer_task = None

        pending_ctrl = list(self._control_tasks)
        for task in pending_ctrl:
            task.cancel()
        if pending_ctrl:
            await asyncio.gather(*pending_ctrl, return_exceptions=True)
        self._control_tasks.clear()

        # Best-effort RAM buffer clearing (A-C2)
        self._capture_ring.zero_all_when_stopped()
        self._normalizer.reset()
        self._endpointer.reset()
        self._utterances.clear()
        self._playback_ring.fail_all_pending(reason="seam_stopped")
        self._capture_ring._wakeup = None
        self._wakeup = None

    async def __aenter__(self) -> Self:
        await self.start()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.stop()

    # --- Device callbacks (ZERO asyncio / ZERO SQLite / ZERO unbounded allocations) ---

    def _capture_device_callback(self, pcm16: bytes) -> None:
        """Real-time capture callback: copy into preallocated SPSC ring + coalesced wakeup."""
        self._capture_ring.write_from_callback(pcm16)

    def _output_device_callback(self, n_samples: int) -> tuple[bytes, bool]:
        """Real-time output callback: atomic epoch-gated read (silence on stale epoch)."""
        return self._playback_ring.read_for_device_callback(n_samples)

    # --- Synchronous OutputCoordinator epoch hook (A-C3) ---

    def _on_coordinator_epoch(self, stream_id: str, new_epoch: int, reason: str) -> None:
        if stream_id != self._stream_id:
            return
        self._playback_ring.invalidate_epoch(new_epoch, reason=reason)
        self._playback_ring.flush_stale()

    # --- AEC & Device health controls (A-H3) ---

    def record_aec_probe(self, result: AecProbeResult) -> DuplexMode:
        """Record a verified/failed AEC probe result and return the active duplex mode."""
        return self._aec.record_probe_result(result)

    def on_device_reset(self, *, reason: str = "device_hotplug") -> int:
        """
        Handle hotplug or sleep/resume: bump device generation, revoke AEC verification
        (failing closed to half-duplex), clear/zero capture buffers, and invalidate playback epoch.
        """
        gen = self._aec.on_device_reset(reason=reason)
        self._listening_generation += 1
        self._capture_ring.discard_pending()
        self._normalizer.reset()
        self._endpointer.reset()
        self._utterances.clear()
        self.interrupt_local_playback(reason=reason)
        return gen

    def on_aec_degraded(self, *, reason: str = "aec_degraded") -> DuplexMode:
        """Drop immediately from full-duplex back to half-duplex on AEC degradation."""
        return self._aec.on_aec_degraded(reason=reason)

    def on_output_device_fault(
        self, *, reason: str = "device_fault"
    ) -> list[PlaybackCompletionEvent]:
        """Handle speaker fault/disconnect: mark all pending playbacks failed and bump epoch."""
        events = self._playback_ring.fail_all_pending(reason=reason)
        self._output_coordinator.handle_local_playback_interrupt(
            self._stream_id,
            route_id=self._route_id,
            reason=reason,
        )
        return events

    # --- Listening / Mute / Guest-Privacy / PTT Controls (A-C2, A-H2) ---

    def set_listening_mode(self, mode: ListeningMode) -> int:
        """
        Switch explicit listening state (`listening`, `muted`, `guest_privacy_mode`, `push_to_talk`).

        Transitioning to `muted` synchronously revokes in-flight utterances, clears & zeroes
        capture buffers, bumps `listening_generation`, and interrupts local playback without
        cancelling unrelated goals.
        """
        prev = self._listening_mode
        self._listening_mode = mode
        if mode != prev:
            self._listening_generation += 1

        if mode == "muted":
            self._capture_ring.set_accepting(False)
            self._capture_ring.discard_pending()
            self._normalizer.reset()
            self._endpointer.reset()
            self._utterances.clear()
            if prev != "muted" or self._playback_ring.is_playing:
                self.interrupt_local_playback(reason="muted")
        else:
            if mode == "guest_privacy_mode":
                # Drop any queued pre-guest utterances that were not marked NO_STORE.
                self._utterances = deque(
                    u for u in self._utterances if u.capture_policy == CapturePolicy.NO_STORE
                )
            self._capture_ring.set_accepting(True)
        return self._listening_generation

    def mute(self) -> int:
        return self.set_listening_mode("muted")

    def unmute(self) -> int:
        target: ListeningMode = (
            "push_to_talk" if self._config.aec.mode == "push_to_talk" else "listening"
        )
        return self.set_listening_mode(target)

    def set_ptt(self, active: bool) -> None:
        """Toggle push-to-talk; pressing PTT during playback triggers scoped playback interrupt."""
        was_active = self._aec.ptt_active
        self._aec.set_ptt_active(active)
        if active and not was_active and self._playback_ring.is_playing:
            self.interrupt_local_playback(reason="ptt_pressed")
        if not active and was_active:
            # Flush pending residual when user releases PTT without leaving dangling audio.
            self._capture_ring.discard_pending()
            self._normalizer.reset()

    # --- Playback enqueue & scoped local interruption (A-C3, A-H2) ---

    def enqueue_playback_segment(self, segment: PlaybackSegment) -> bool:
        """Queue a labeled PCM16 segment into the epoch-gated bounded playback ring."""
        if segment.stream_id != self._stream_id:
            return False
        if self._listening_mode == "muted":
            return False
        return self._playback_ring.enqueue(segment)

    def interrupt_local_playback(
        self,
        *,
        reason: str = "vad_barge_in",
        confirmed_at_mono: float | None = None,
    ) -> int:
        """
        Synchronously invalidate local acoustic playback and publish `LocalPlaybackInterruptSignal`.

        Never cancels unrelated goals, in-flight tool executions, or other streams (A-H2).
        """
        t_confirm = confirmed_at_mono if confirmed_at_mono is not None else self._clock.now_mono()
        cur_epoch = self._playback_ring.active_epoch
        # Synchronously mute local playback ring immediately (zero await!).
        next_local_epoch = self._playback_ring.invalidate_epoch(cur_epoch + 1, reason=reason)
        self._playback_ring.flush_stale()
        dispatch_ms = max(0.0, (self._clock.now_mono() - t_confirm) * 1000.0)
        self._metrics.record_control_dispatch(dispatch_ms)
        self._last_interrupt_confirmed_mono = t_confirm

        # Notify OutputCoordinator synchronously & publish scoped signal on EventBus.
        coord_epoch = self._output_coordinator.handle_local_playback_interrupt(
            self._stream_id,
            route_id=self._route_id,
            target_epoch=cur_epoch,
            reason=reason,
        )
        if coord_epoch > next_local_epoch:
            self._playback_ring.invalidate_epoch(coord_epoch, reason=reason)
            self._playback_ring.flush_stale()

        signal = LocalPlaybackInterruptSignal(
            stream_id=self._stream_id,
            route_id=self._route_id,
            playback_epoch=cur_epoch,
            reason=reason,
        )
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop is not None and not loop.is_closed():
            task = loop.create_task(self._bus.publish_control(signal))
            self._control_tasks.add(task)
            task.add_done_callback(self._control_tasks.discard)
        return max(next_local_epoch, coord_epoch)

    def record_observed_acoustic_stop(self, last_audible_mono: float) -> float | None:
        """Record measured acoustic stop tail after the most recent local interrupt (A-H2)."""
        if self._last_interrupt_confirmed_mono is None:
            return None
        tail_ms = max(0.0, (last_audible_mono - self._last_interrupt_confirmed_mono) * 1000.0)
        self._metrics.record_acoustic_stop(tail_ms)
        return tail_ms

    # --- Capture consumer processing (runs outside device callbacks) ---

    def _effective_capture_policy(self) -> CapturePolicy:
        if self._listening_mode == "guest_privacy_mode":
            return CapturePolicy.NO_STORE
        if not self._config.room_policy.allow_ambient_persistence:
            return CapturePolicy.NO_STORE
        return self._config.room_policy.default_capture_policy

    def _enqueue_utterance(self, session: UtteranceSession) -> None:
        if len(self._utterances) >= self._max_queued_utterances:
            self._utterances.popleft()
            self._dropped_queued_utterances += 1
        self._utterances.append(session)
        if self._utterance_event is not None:
            self._utterance_event.set()
        if self._on_utterance is not None:
            try:
                self._on_utterance(session)
            except Exception as exc:  # noqa: BLE001 - isolate downstream observer errors
                logger.warning("Utterance callback failed for %s: %s", self._route_id, exc)

    def process_capture_once(self) -> list[EndpointerStepResult]:
        """
        Drain available samples from `SpscPcmRingBuffer` outside the callback, resample/frame,
        enforce AEC/half-duplex/PTT & listening gates, and run CPU VAD + endpointing.
        """
        if self._listening_mode == "muted":
            self._capture_ring.discard_pending()
            return []

        read_res = self._capture_ring.read()
        if read_res.samples_read == 0 and not read_res.discontinuous:
            return []

        playback_active = self._playback_ring.is_playing
        duplex_mode = self.effective_duplex_mode

        # A-H3: Half-duplex / PTT gate — discard capture while playback is active (or PTT released)
        # so TTS output cannot loop back into VAD/STT!
        accept_capture = (
            self._aec.ptt_active
            if duplex_mode == "push_to_talk"
            else self._aec.should_accept_capture(playback_active=playback_active)
        )
        if not accept_capture:
            self._normalizer.reset()
            if self._endpointer.in_speech:
                self._endpointer.reset()
            return []

        frames = self._normalizer.push(
            read_res.pcm16,
            discontinuous=read_res.discontinuous,
            dropped_src_samples=read_res.dropped_samples,
        )
        if not frames:
            return []

        results: list[EndpointerStepResult] = []
        frame_sec = self._frame_ms / 1000.0
        now_wall = self._clock.now_wall()
        now_mono = self._clock.now_mono()
        n_frames = len(frames)
        cap_policy = self._effective_capture_policy()

        for idx, frame in enumerate(frames):
            # Back-date earlier frames in a multi-frame drain batch so timestamps stay <= now_mono:
            # `now_mono` is the end of the latest frame (`idx == n_frames - 1`), so each frame
            # starts at `f_end_mono - frame_sec` and finishes at `f_end_mono`.
            end_offset_sec = (n_frames - 1 - idx) * frame_sec
            f_end_wall = now_wall - timedelta(seconds=end_offset_sec)
            f_end_mono = now_mono - end_offset_sec
            f_start_wall = f_end_wall - timedelta(seconds=frame_sec)
            f_start_mono = f_end_mono - frame_sec
            step = self._endpointer.process_frame(
                pcm16_frame=frame.pcm16,
                frame_index=frame.frame_index,
                wall_time=f_start_wall,
                mono_time=f_start_mono,
                playback_active=self._playback_ring.is_playing,
                duplex_mode=duplex_mode,
                listening_mode=self._listening_mode,
                capture_policy=cap_policy,
                device_generation=self._aec.device_generation,
                listening_generation=self._listening_generation,
                discontinuous=frame.discontinuous,
                dropped_frames=frame.dropped_frames,
            )
            results.append(step)

            if step.barge_in_action == "duck":
                self._playback_ring.set_duck_gain(self._duck_gain)
            elif step.barge_in_action == "unduck":
                self._playback_ring.set_duck_gain(1.0)
            elif step.barge_in_action == "interrupt":
                self.interrupt_local_playback(
                    reason="vad_barge_in",
                    confirmed_at_mono=f_end_mono,
                )

            if step.utterance is not None:
                self._enqueue_utterance(step.utterance)

        return results

    async def _consumer_loop(self) -> None:
        assert self._wake_async_event is not None
        while self._running:
            await self._wake_async_event.wait()
            self._wake_async_event.clear()
            if not self._running:
                break
            self.process_capture_once()

    def drain_utterances(self) -> list[UtteranceSession]:
        """Pop all accepted utterances currently queued."""
        out = list(self._utterances)
        self._utterances.clear()
        if self._utterance_event is not None:
            self._utterance_event.clear()
        return out

    async def next_utterance(self, *, timeout: float | None = None) -> UtteranceSession | None:
        """Await the next accepted `UtteranceSession` (or return None on timeout)."""
        if self._utterances:
            return self._utterances.popleft()
        if self._utterance_event is None:
            return None
        try:
            await asyncio.wait_for(self._utterance_event.wait(), timeout=timeout)
        except TimeoutError:
            return None
        if not self._utterances:
            self._utterance_event.clear()
            return None
        item = self._utterances.popleft()
        if not self._utterances:
            self._utterance_event.clear()
        return item

"""
Phase 3.3 Milestone A1 — Real-Time Device Seam, SPSC Ring, VAD, AEC Gate & Local Interruption Tests.

Verifies every A1 exit gate from `audio_pipeline_plan.md` & `audio_pipeline_architecture_review.md`
using deterministic fake clocks, real OS thread stress, and zero audio hardware:
- A-H1: Zero `asyncio.Queue` in capture/output callbacks; preallocated SPSC PCM ring buffer with
  coalesced cross-thread wakeup, wrap-around fidelity, atomic chunk drop on overrun, discontinuity
  propagation, arbitrary host sample-rate/channel/block resampling outside callbacks, and bounded
  pre-roll / 30s truncation / bounded utterance & playback queues.
- A-H2: Two-stage barge-in (early duck + transient unduck + sustained interrupt), scoped
  `LocalPlaybackInterruptSignal` interrupting ONLY local playback without aborting unrelated turns,
  cancelling goals, or marking reminders delivered, and independent measurement of all 6 latency
  metrics (including simulated residual hardware tail).
- A-H3: Verified AEC gate failing closed to half-duplex until loopback rejection passes for the
  current `device_generation`, preventing self-TTS feedback loops, revoking on hotplug / sleep-resume
  / degradation, and push-to-talk gating.
- A-C2 / A-C3: Listening / mute / guest-privacy controls with best-effort RAM zeroing, redacted
  PCM `__repr__`, synchronous `OutputCoordinator` epoch propagation to device callback silence,
  device fault handling, CPU-only `SileroOnnxVadEngine` provider check, and zero task/listener leaks.
"""

from __future__ import annotations

import ast
import asyncio
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch
from uuid import uuid4

import numpy as np
import pytest

from cat_ai.audio import (
    AecController,
    AecProbeResult,
    CoalescedWakeup,
    EnergyVadEngine,
    FakeAudioCaptureDevice,
    FakeAudioClock,
    FakeAudioOutputDevice,
    PcmFrameNormalizer,
    PlaybackSegment,
    RealtimeAudioSeam,
    SileroOnnxVadEngine,
    SpscPcmRingBuffer,
    UtteranceEndpointer,
    build_synthetic_probe_result,
    make_silence_pcm16,
    make_sine_pcm16,
    measure_echo_rejection_db,
)
from cat_ai.bus.event_bus import EventBus, LocalPlaybackInterruptSignal
from cat_ai.config import AudioAecConfig, AudioConfig, AudioRoomPolicyConfig, AudioVadConfig
from cat_ai.memory.privacy import PrivacyManager
from cat_ai.memory.sqlite_store import SqliteCognitiveStore
from cat_ai.output.coordinator import OutputCoordinator
from cat_ai.runtime.engine import CognitiveEngine
from cat_ai.schemas.common import CapturePolicy, InformationLabel, ReminderDeliveryState, utc_now
from cat_ai.state.world_state import WorldStateManager
from test_phase2_acceptance import _SlotRoutedMockHarness

AUDIO_ROOM = "room:living_room"


def _make_audio_cfg(
    *,
    aec_mode: str = "auto",
    require_verified_aec: bool = True,
    max_utterance_sec: float = 30.0,
    allow_ambient_persistence: bool = False,
    default_capture: CapturePolicy = CapturePolicy.NO_STORE,
) -> AudioConfig:
    return AudioConfig(
        enabled=True,
        stream_id=AUDIO_ROOM,
        route_id="local_room_audio",
        sample_rate_hz=16000,
        frame_ms=32,
        vad=AudioVadConfig(
            speech_threshold=0.50,
            barge_in_threshold=0.72,
            barge_in_min_speech_ms=250,
            end_of_speech_silence_ms=650,
            pre_roll_ms=320,
            max_utterance_sec=max_utterance_sec,
        ),
        aec=AudioAecConfig(
            mode=aec_mode,  # type: ignore[arg-type]
            require_verified_aec_for_duplex=require_verified_aec,
            min_echo_rejection_db=12.0,
        ),
        room_policy=AudioRoomPolicyConfig(
            physical_audience_unverified=True,
            default_capture_policy=default_capture,
            allow_ambient_persistence=allow_ambient_persistence,
            finalized_speech_only=True,
        ),
    )


async def _make_coordinator(
    tmp_path: Path,
) -> tuple[SqliteCognitiveStore, WorldStateManager, PrivacyManager, OutputCoordinator]:
    store = SqliteCognitiveStore(tmp_path / "a1.db")
    await store.open()
    ws = WorldStateManager(store=store)
    ws.configure_stream(
        AUDIO_ROOM,
        audience_mode="partial_unknown",
        physical_audience_unverified=True,
    )
    privacy = PrivacyManager(store=store)
    coord = OutputCoordinator(store=store, world_state=ws, privacy=privacy)
    return store, ws, privacy, coord


# ---------------------------------------------------------------------------
# 1. Structural Invariant: Zero asyncio.Queue in Real-Time Audio Modules (A-H1)
# ---------------------------------------------------------------------------


def test_ah1_zero_asyncio_queue_in_audio_package() -> None:
    """Real-time audio modules must never use `asyncio.Queue` anywhere in callbacks or rings."""
    audio_dir = Path("src/cat_ai/audio")
    for py_file in sorted(audio_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "Queue":
                pytest.fail(f"Forbidden asyncio.Queue reference in {py_file}:{node.lineno}")
            if isinstance(node, ast.Name) and node.id == "Queue":
                pytest.fail(f"Forbidden Queue import/name in {py_file}:{node.lineno}")


# ---------------------------------------------------------------------------
# 2. SPSC Capture Ring: Wrap-Around, Zeroing, Overrun, & Thread Stress (A-H1/A-C2)
# ---------------------------------------------------------------------------


def test_ah1_spsc_ring_wraparound_zeroing_and_overrun_discontinuity() -> None:
    ring = SpscPcmRingBuffer(capacity_samples=1024)

    # Write 700 samples, read 700 samples, then write 600 samples across wrap boundary.
    chunk1 = make_sine_pcm16(700, amplitude=9000)
    assert ring.write_from_callback(chunk1) == 700
    r1 = ring.read()
    assert r1.pcm16 == chunk1
    assert r1.samples_read == 700
    assert r1.discontinuous is False
    assert r1.dropped_samples == 0
    # Consumed slots MUST be zeroed in-place immediately (best-effort RAM clearing, A-C2).
    assert all(b == 0 for b in ring._buf)

    chunk2 = make_sine_pcm16(600, freq_hz=660.0, amplitude=7000)
    assert ring.write_from_callback(chunk2) == 600  # wraps around index 1024 -> 276

    # Fill past remaining 424 free samples -> atomic chunk drop (0 samples written), overrun recorded.
    chunk_drop = make_sine_pcm16(512, amplitude=5000)
    assert ring.write_from_callback(chunk_drop) == 0
    assert ring.overrun_events == 1
    assert ring.dropped_samples == 512

    r2 = ring.read()
    assert r2.pcm16 == chunk2
    assert r2.samples_read == 600
    assert r2.discontinuous is True
    assert r2.dropped_samples == 512
    assert all(b == 0 for b in ring._buf)

    # Oversized single chunk (> entire capacity) on an empty ring still reports discontinuity!
    huge = make_sine_pcm16(2048, amplitude=4000)
    assert ring.write_from_callback(huge) == 0
    r3 = ring.read()
    assert r3.samples_read == 0
    assert r3.discontinuous is True
    assert r3.dropped_samples == 2048


async def test_ah1_multithreaded_callback_stress_and_coalesced_wakeup() -> None:
    """Real OS producer thread pushing 400 blocks with coalesced event-loop wakeups."""
    loop = asyncio.get_running_loop()
    wake_event = asyncio.Event()
    wakeup = CoalescedWakeup(loop=loop, on_wake=wake_event.set)
    ring = SpscPcmRingBuffer(capacity_samples=4096, wakeup=wakeup)
    cap = FakeAudioCaptureDevice(sample_rate_hz=16000, channels=1, block_samples=256)
    cap.start(ring.write_from_callback)

    chunks = [make_sine_pcm16(256, freq_hz=300.0 + (i % 50), amplitude=6000) for i in range(400)]
    t = cap.start_background_stream(chunks, inter_chunk_sleep_sec=0.0002)

    received_samples = 0
    dropped_seen = 0
    while t.is_alive() or ring.available_samples > 0:
        try:
            await asyncio.wait_for(wake_event.wait(), timeout=0.05)
        except TimeoutError:
            pass
        wake_event.clear()
        res = ring.read()
        received_samples += res.samples_read
        dropped_seen += res.dropped_samples

    t.join(timeout=2.0)
    cap.stop()
    assert cap.thread_error is None
    assert cap.chunks_delivered == 400
    # Every sample was either read intact or explicitly accounted for in dropped_samples!
    assert received_samples + dropped_seen == 400 * 256
    assert dropped_seen == ring.dropped_samples
    # Coalescing prevents 1:1 per-frame call_soon_threadsafe floods.
    assert wakeup.wake_submissions <= 400
    assert wakeup.wake_submissions + wakeup.coalesced_suppressions == 400
    assert all(b == 0 for b in ring._buf)


# ---------------------------------------------------------------------------
# 3. Host Framing & Resampling Outside Callbacks (A-H1)
# ---------------------------------------------------------------------------


def test_ah1_resampler_handles_48k_stereo_and_44k1_and_discontinuity() -> None:
    # 48 kHz stereo with 480-sample host blocks (10 ms) -> 512-sample (32 ms) 16 kHz mono frames.
    norm48 = PcmFrameNormalizer(
        src_rate_hz=48000, dst_rate_hz=16000, src_channels=2, frame_samples=512
    )
    frames_out = []
    for _ in range(10):  # 100 ms -> 1600 mono samples -> 3 full 512-sample frames + 64 residual
        blk = make_sine_pcm16(480, sample_rate_hz=48000, freq_hz=440.0, amplitude=10000, channels=2)
        frames_out.extend(norm48.push(blk))
    assert len(frames_out) == 3
    assert [f.frame_index for f in frames_out] == [0, 1, 2]
    assert all(len(f.pcm16) == 512 * 2 for f in frames_out)
    assert all(not f.discontinuous for f in frames_out)

    # Discontinuity clears the 64-sample pre-gap residual and tags the next full frame!
    # 3072 interleaved samples @ 48 kHz stereo = 1536 stereo frames -> 512 dst mono samples @ 16 kHz = 1 frame.
    post_frames = norm48.push(
        make_sine_pcm16(1536, sample_rate_hz=48000, freq_hz=880.0, amplitude=10000, channels=2),
        discontinuous=True,
        dropped_src_samples=3072,
    )
    assert len(post_frames) == 1
    assert post_frames[0].frame_index == 3
    assert post_frames[0].discontinuous is True
    assert post_frames[0].dropped_frames == 1

    # 44.1 kHz mono with 1024-sample blocks -> exact 512-sample 16 kHz frames.
    norm44 = PcmFrameNormalizer(
        src_rate_hz=44100, dst_rate_hz=16000, src_channels=1, frame_samples=512
    )
    out44 = []
    for _ in range(8):
        out44.extend(norm44.push(make_sine_pcm16(1024, sample_rate_hz=44100, amplitude=8000)))
    assert len(out44) >= 5
    assert all(len(f.pcm16) == 1024 for f in out44)


# ---------------------------------------------------------------------------
# 4. VAD Endpointing: Pre-Roll, 30s Cap, Discontinuity, & Redacted Repr (A-H1/A-H4)
# ---------------------------------------------------------------------------


def test_ah4_endpointer_preroll_truncation_discontinuity_and_redacted_repr() -> None:
    vad = EnergyVadEngine(sample_rate_hz=16000, frame_samples=512, rms_threshold=500.0)
    cfg = AudioVadConfig(
        speech_threshold=0.50,
        end_of_speech_silence_ms=640,  # exactly 20 frames @ 32 ms
        pre_roll_ms=160,  # 5 frames @ 32 ms
        max_utterance_sec=2.0,  # 62 frames for fast deterministic cap test
    )
    clock = FakeAudioClock(start_mono=500.0)
    ep = UtteranceEndpointer(
        vad=vad,
        config=cfg,
        stream_id=AUDIO_ROOM,
        route_id="local_room_audio",
        adapter_session_id="sess-ep",
        frame_ms=32,
    )
    silence = make_silence_pcm16(512)
    speech = make_sine_pcm16(512, sample_rate_hz=16000, amplitude=8000)

    idx = 0
    # Feed 8 silent frames (only last 5 fit in pre-roll: indices 3..7).
    for _ in range(8):
        r = ep.process_frame(
            pcm16_frame=silence,
            frame_index=idx,
            wall_time=clock.now_wall(),
            mono_time=clock.now_mono(),
            playback_active=False,
            duplex_mode="half_duplex",
            listening_mode="listening",
            capture_policy=CapturePolicy.NO_STORE,
            device_generation=1,
            listening_generation=1,
        )
        assert r.utterance is None
        clock.advance_ms(32)
        idx += 1

    # Feed 10 voiced frames (indices 8..17).
    for _ in range(10):
        r = ep.process_frame(
            pcm16_frame=speech,
            frame_index=idx,
            wall_time=clock.now_wall(),
            mono_time=clock.now_mono(),
            playback_active=False,
            duplex_mode="half_duplex",
            listening_mode="listening",
            capture_policy=CapturePolicy.NO_STORE,
            device_generation=1,
            listening_generation=1,
        )
        assert r.is_speech is True
        assert r.utterance is None
        clock.advance_ms(32)
        idx += 1

    # Feed 20 silent frames (640 ms) -> utterance endpoints cleanly on frame 37!
    emitted = None
    for _ in range(20):
        r = ep.process_frame(
            pcm16_frame=silence,
            frame_index=idx,
            wall_time=clock.now_wall(),
            mono_time=clock.now_mono(),
            playback_active=False,
            duplex_mode="half_duplex",
            listening_mode="listening",
            capture_policy=CapturePolicy.NO_STORE,
            device_generation=1,
            listening_generation=1,
        )
        if r.utterance is not None:
            emitted = r.utterance
        clock.advance_ms(32)
        idx += 1

    assert emitted is not None
    assert emitted.start_frame_index == 3  # 5 contiguous pre-roll frames included!
    assert emitted.end_frame_index == 37
    assert emitted.voiced_duration_ms == 10 * 32
    assert emitted.discontinuous is False
    assert emitted.truncated is False
    assert emitted.captured_at_wall.tzinfo is not None
    assert emitted.endpoint_at_wall.tzinfo is not None
    assert emitted.endpoint_at_mono > emitted.captured_at_mono
    # Raw PCM must NEVER appear in repr() (A-C2).
    rep = repr(emitted)
    assert "<redacted " in rep
    assert str(speech[:16]) not in rep

    # Continuous speech past max_utterance_sec (2.0 s = 62 frames) -> truncated + discontinuous!
    trunc_utt = None
    for _ in range(65):
        r = ep.process_frame(
            pcm16_frame=speech,
            frame_index=idx,
            wall_time=clock.now_wall(),
            mono_time=clock.now_mono(),
            playback_active=False,
            duplex_mode="half_duplex",
            listening_mode="listening",
            capture_policy=CapturePolicy.NO_STORE,
            device_generation=1,
            listening_generation=1,
        )
        if r.utterance is not None:
            trunc_utt = r.utterance
            break
        clock.advance_ms(32)
        idx += 1

    assert trunc_utt is not None
    assert trunc_utt.truncated is True
    assert trunc_utt.discontinuous is True

    # Discontinuity mid-utterance must NOT act as silence and MUST mark discontinuous=True!
    ep.reset()
    for _ in range(5):
        ep.process_frame(
            pcm16_frame=speech,
            frame_index=idx,
            wall_time=clock.now_wall(),
            mono_time=clock.now_mono(),
            playback_active=False,
            duplex_mode="half_duplex",
            listening_mode="listening",
            capture_policy=CapturePolicy.NO_STORE,
            device_generation=1,
            listening_generation=1,
        )
        clock.advance_ms(32)
        idx += 1
    # Gap of 3 frames arrives on a silent frame -> still marks active utterance discontinuous!
    idx += 3
    ep.process_frame(
        pcm16_frame=silence,
        frame_index=idx,
        wall_time=clock.now_wall(),
        mono_time=clock.now_mono(),
        playback_active=False,
        duplex_mode="half_duplex",
        listening_mode="listening",
        capture_policy=CapturePolicy.NO_STORE,
        device_generation=1,
        listening_generation=1,
        discontinuous=True,
        dropped_frames=3,
    )
    clock.advance_ms(32)
    idx += 1
    disc_utt = None
    for _ in range(25):
        r = ep.process_frame(
            pcm16_frame=silence,
            frame_index=idx,
            wall_time=clock.now_wall(),
            mono_time=clock.now_mono(),
            playback_active=False,
            duplex_mode="half_duplex",
            listening_mode="listening",
            capture_policy=CapturePolicy.NO_STORE,
            device_generation=1,
            listening_generation=1,
        )
        if r.utterance is not None:
            disc_utt = r.utterance
            break
        clock.advance_ms(32)
        idx += 1
    assert disc_utt is not None
    assert disc_utt.discontinuous is True
    assert disc_utt.dropped_frames == 3


# ---------------------------------------------------------------------------
# 5. AEC Gate, Half-Duplex Feedback Prevention, Hotplug Revocation & PTT (A-H3)
# ---------------------------------------------------------------------------


def test_ah3_aec_echo_rejection_math_and_hotplug_fail_closed() -> None:
    ref = make_sine_pcm16(1600, sample_rate_hz=16000, freq_hz=520.0, amplitude=12000)
    # Strong delayed echo (lag=37 samples, 50% amplitude -> ~6 dB rejection -> FAILS 12 dB gate).
    ref_arr = np.frombuffer(ref, dtype="<i2").astype(np.float64)
    delayed_echo = np.zeros_like(ref_arr)
    delayed_echo[37:] = ref_arr[:-37] * 0.5
    bad_cap = delayed_echo.astype("<i2").tobytes()
    bad_db = measure_echo_rejection_db(ref, bad_cap)
    assert bad_db < 10.0

    # Well-cancelled echo (5% amplitude -> ~26 dB rejection -> PASSES 12 dB gate).
    good_cap = (delayed_echo * 0.1).astype("<i2").tobytes()
    good_db = measure_echo_rejection_db(ref, good_cap)
    assert good_db >= 20.0

    aec = AecController(
        AudioAecConfig(
            mode="auto", require_verified_aec_for_duplex=True, min_echo_rejection_db=12.0
        )
    )
    # Unverified starts fail-closed in half_duplex!
    assert aec.effective_duplex_mode == "half_duplex"
    assert aec.should_accept_capture(playback_active=True) is False
    assert aec.should_accept_capture(playback_active=False) is True

    # Failed probe keeps half_duplex.
    bad_probe = build_synthetic_probe_result(
        route_id="local_room_audio",
        mic_device="mic0",
        speaker_device="spk0",
        device_generation=aec.device_generation,
        reference_pcm16=ref,
        captured_pcm16=bad_cap,
    )
    assert aec.record_probe_result(bad_probe) == "half_duplex"

    # Verified probe unlocks full_duplex.
    good_probe = build_synthetic_probe_result(
        route_id="local_room_audio",
        mic_device="mic0",
        speaker_device="spk0",
        device_generation=aec.device_generation,
        reference_pcm16=ref,
        captured_pcm16=good_cap,
    )
    assert aec.record_probe_result(good_probe) == "full_duplex"
    assert aec.should_accept_capture(playback_active=True) is True

    # Hotplug / sleep-resume bumps device_generation and immediately revokes full_duplex!
    new_gen = aec.on_device_reset(reason="usb_hotplug")
    assert new_gen == 2
    assert aec.effective_duplex_mode == "half_duplex"
    # Replaying old generation's probe result MUST fail closed!
    assert aec.record_probe_result(good_probe) == "half_duplex"


async def test_ah3_half_duplex_blocks_self_tts_feedback_and_ptt_gates_capture(
    tmp_path: Path,
) -> None:
    store, _ws, _priv, coord = await _make_coordinator(tmp_path)
    try:
        bus = EventBus()
        clock = FakeAudioClock(start_mono=10.0)
        cap = FakeAudioCaptureDevice(sample_rate_hz=16000, block_samples=512, clock=clock)
        out = FakeAudioOutputDevice(sample_rate_hz=16000, block_samples=512, clock=clock)
        seam = RealtimeAudioSeam(
            config=_make_audio_cfg(aec_mode="auto", require_verified_aec=True),
            capture_device=cap,
            output_device=out,
            bus=bus,
            output_coordinator=coord,
            clock=clock,
        )
        await seam.start(run_consumer_loop=False)
        try:
            assert seam.effective_duplex_mode == "half_duplex"
            # Queue active TTS playback segment on current epoch.
            epoch = coord.current_playback_epoch(AUDIO_ROOM)
            assert seam.enqueue_playback_segment(
                PlaybackSegment(
                    playback_id=uuid4(),
                    stream_id=AUDIO_ROOM,
                    playback_epoch=epoch,
                    sample_rate_hz=16000,
                    pcm16=make_sine_pcm16(512 * 20, amplitude=10000),
                    is_final_chunk=True,
                )
            )
            # Loud mic audio (simulating Cat-AI's own TTS) during active playback MUST be gated!
            cap.push_tone(400, amplitude=12000)
            cap.push_silence(700)
            steps = seam.process_capture_once()
            assert steps == []
            assert seam.drain_utterances() == []
            # Playback epoch was NOT interrupted by its own TTS.
            assert coord.current_playback_epoch(AUDIO_ROOM) == epoch

            # Switch to PTT mode: capture ignored while PTT released, accepted while held,
            # and pressing PTT interrupts active playback.
            seam.set_listening_mode("push_to_talk")
            cap.push_tone(400, amplitude=12000)
            assert seam.process_capture_once() == []

            seam.set_ptt(True)
            assert coord.current_playback_epoch(AUDIO_ROOM) == epoch + 1
            cap.push_tone(320, amplitude=10000)
            cap.push_silence(700)
            seam.process_capture_once()
            utts = seam.drain_utterances()
            assert len(utts) == 1
            seam.set_ptt(False)
        finally:
            await seam.stop()
    finally:
        await store.close()


# ---------------------------------------------------------------------------
# 6. Two-Stage Barge-In, Scoped LocalPlaybackInterruptSignal & 6 Metrics (A-H2/A-C3)
# ---------------------------------------------------------------------------


async def test_ah2_two_stage_barge_in_does_not_cancel_goals_or_unrelated_turns(
    tmp_path: Path,
) -> None:
    """
    Full integration with CognitiveEngine + ControlLane + OutputCoordinator:
    - Transient speech ducks then unducks without interrupting playback.
    - Sustained speech >= 250 ms triggers `LocalPlaybackInterruptSignal` -> device outputs pure
      silence on the very next callback, mic capture continues into an accepted `UtteranceSession`,
      and an active goal, unrelated turn abort event, and DUE reminder are ALL untouched!
    """
    harness = _SlotRoutedMockHarness()
    clock = FakeAudioClock(start_mono=200.0)
    async with CognitiveEngine(
        db_path=tmp_path / "a1_bargein.db",
        config_dir="config",
        llama_client=harness.client,
    ) as engine:
        sit = engine.configure_stream(
            AUDIO_ROOM,
            audience_mode="partial_unknown",
            physical_audience_unverified=True,
        )
        # Seed an active goal, an active unrelated turn abort handle, and a DUE reminder.
        goal = await engine.goals.create_goal(
            stream_id=AUDIO_ROOM,
            owner_person_id="alice",
            visibility_scope="public",
            visibility_constraints=("public",),
            audience_revision=sit.audience_revision,
            label=InformationLabel(
                visibility_constraints=("public",),
                capture_policy=CapturePolicy.NORMAL,
                provenance="user_stated",
                source_ids=("seed-a1-goal",),
            ),
            summary="Background active goal",
            source_event_id="seed-a1-goal",
        )
        unrelated_turn_abort = asyncio.Event()
        engine._turns.register_turn_abort(AUDIO_ROOM, unrelated_turn_abort)
        rem_res = await engine.personal_mcp.invoke(
            "personal.create_reminder",
            {"text": "Take vitamins", "delay_sec": 300},
            caller_person_id="alice",
            stream_id=AUDIO_ROOM,
            visibility_scope="public",
            goal_id=goal.goal_id,
            source_event_id="seed-a1-goal",
            label=InformationLabel(
                visibility_constraints=("public",),
                capture_policy=CapturePolicy.NORMAL,
                provenance="user_stated",
                source_ids=("seed-a1-goal",),
            ),
            now=utc_now(),
        )
        rem_id = str(rem_res["reminder_id"])
        await engine.store.update_reminder_status(rem_id, ReminderDeliveryState.DUE.value)

        seen_signals: list[object] = []

        async def _capture_sig(sig: object) -> None:
            seen_signals.append(sig)

        engine.bus.subscribe_control(_capture_sig)

        cap = FakeAudioCaptureDevice(sample_rate_hz=16000, block_samples=512, clock=clock)
        out = FakeAudioOutputDevice(
            sample_rate_hz=16000, block_samples=512, hardware_tail_ms=12.0, clock=clock
        )
        seam = RealtimeAudioSeam(
            config=_make_audio_cfg(aec_mode="auto", require_verified_aec=True),
            capture_device=cap,
            output_device=out,
            bus=engine.bus,
            output_coordinator=engine.output,
            clock=clock,
        )
        await seam.start(run_consumer_loop=False)
        try:
            # Pass AEC verification probe so full-duplex barge-in is enabled.
            seam.record_aec_probe(
                AecProbeResult(
                    route_id="local_room_audio",
                    mic_device=cap.device_name,
                    speaker_device=out.device_name,
                    device_generation=seam.device_generation,
                    echo_reference_present=True,
                    measured_echo_rejection_db=22.0,
                    double_talk_stable=True,
                    sample_rate_matched=True,
                    verified_at_mono=clock.now_mono(),
                    verified_at_wall=clock.now_wall(),
                )
            )
            assert seam.effective_duplex_mode == "full_duplex"

            # Enqueue multi-block playback on current epoch.
            epoch0 = engine.output.current_playback_epoch(AUDIO_ROOM)
            pb_id = uuid4()
            assert seam.enqueue_playback_segment(
                PlaybackSegment(
                    playback_id=pb_id,
                    stream_id=AUDIO_ROOM,
                    playback_epoch=epoch0,
                    sample_rate_hz=16000,
                    pcm16=make_sine_pcm16(512 * 30, amplitude=10000),
                    delivery_id="del-rem-a1",
                    is_final_chunk=True,
                )
            )
            # Emit 2 audible blocks before any speech.
            pre_blocks = out.step(2)
            assert all(b.has_audible_audio for b in pre_blocks)

            # Stage 1 (transient 64 ms noise -> duck, then silence -> unduck, NO interrupt!).
            cap.push_tone(64, amplitude=8000)
            seam.process_capture_once()
            assert seam.playback_ring.duck_gain == pytest.approx(0.15)
            ducked_blk = out.step(1)[0]
            assert ducked_blk.has_audible_audio is True
            # Verify ducked peak amplitude is significantly lower than original 10000.
            ducked_peak = int(np.max(np.abs(np.frombuffer(ducked_blk.pcm16, dtype="<i2"))))
            assert 0 < ducked_peak < 2500

            cap.push_silence(64)
            seam.process_capture_once()
            assert seam.playback_ring.duck_gain == pytest.approx(1.0)
            assert engine.output.current_playback_epoch(AUDIO_ROOM) == epoch0

            # Stage 2 (sustained 320 ms speech >= 250 ms threshold -> confirmed barge-in interrupt!).
            cap.push_tone(320, amplitude=10000)
            steps = seam.process_capture_once()
            assert any(s.barge_in_action == "interrupt" for s in steps)
            assert engine.output.current_playback_epoch(AUDIO_ROOM) == epoch0 + 1

            # Next output callback immediately writes pure silence (zeros) and reports interrupted!
            post_blk = out.step(1)[0]
            assert post_blk.has_audible_audio is False
            assert all(b == 0 for b in post_blk.pcm16)
            assert out.last_audible_end_mono is not None
            seam.record_observed_acoustic_stop(out.last_audible_end_mono)

            # Let async EventBus control dispatch finish.
            await asyncio.sleep(0.02)
            assert any(isinstance(s, LocalPlaybackInterruptSignal) for s in seen_signals)

            # Finish speaking -> silence endpoint -> barge-in utterance preserved intact!
            cap.push_silence(700)
            seam.process_capture_once()
            utts = seam.drain_utterances()
            assert len(utts) == 1
            assert utts[0].voiced_duration_ms >= 256

            # CRITICAL A-H2 INVARIANT: active goal, unrelated turn, and DUE reminder UNTOUCHED!
            live_goal = engine.goals.get_goal(goal.goal_id)
            assert live_goal is not None and live_goal.status == "active"
            assert unrelated_turn_abort.is_set() is False
            rem_after = await engine.store.get_reminder(rem_id)
            assert rem_after is not None
            assert rem_after.status == ReminderDeliveryState.DUE.value

            # Metrics tracked separately (A-H2).
            snap = seam.metrics.snapshot()
            assert snap["vad_compute_ms"]["count"] >= 10
            assert snap["barge_in_detection_ms"]["count"] == 1
            assert snap["barge_in_detection_ms"]["last_ms"] >= 250.0
            assert snap["control_dispatch_ms"]["count"] == 1
            assert snap["acoustic_stop_ms"]["count"] == 1
            assert snap["endpoint_delay_ms"]["count"] == 1
        finally:
            await seam.stop()
            engine._turns.unregister_turn_abort(AUDIO_ROOM, unrelated_turn_abort)


# ---------------------------------------------------------------------------
# 7. OutputCoordinator Epoch Revocation, Backpressure & Device Fault (A-C3)
# ---------------------------------------------------------------------------


async def test_ac3_coordinator_epoch_revocation_backpressure_and_device_fault(
    tmp_path: Path,
) -> None:
    store, _ws, _priv, coord = await _make_coordinator(tmp_path)
    try:
        bus = EventBus()
        clock = FakeAudioClock(start_mono=50.0)
        cap = FakeAudioCaptureDevice(sample_rate_hz=16000, block_samples=512, clock=clock)
        out = FakeAudioOutputDevice(sample_rate_hz=16000, block_samples=512, clock=clock)
        seam = RealtimeAudioSeam(
            config=_make_audio_cfg(),
            capture_device=cap,
            output_device=out,
            bus=bus,
            output_coordinator=coord,
            clock=clock,
            max_playback_segments=2,
            max_playback_buffered_ms=500,
        )
        await seam.start(run_consumer_loop=False)
        try:
            ep1 = coord.current_playback_epoch(AUDIO_ROOM)
            p1 = uuid4()
            seg_pcm = make_sine_pcm16(512 * 4, amplitude=9000)  # 128 ms
            assert seam.enqueue_playback_segment(
                PlaybackSegment(
                    playback_id=p1,
                    stream_id=AUDIO_ROOM,
                    playback_epoch=ep1,
                    sample_rate_hz=16000,
                    pcm16=seg_pcm,
                    sequence_num=0,
                    is_final_chunk=False,
                )
            )
            assert seam.enqueue_playback_segment(
                PlaybackSegment(
                    playback_id=p1,
                    stream_id=AUDIO_ROOM,
                    playback_epoch=ep1,
                    sample_rate_hz=16000,
                    pcm16=seg_pcm,
                    sequence_num=1,
                    is_final_chunk=True,
                )
            )
            # 3rd segment exceeds max_playback_segments=2 -> rejected cleanly by backpressure!
            assert (
                seam.enqueue_playback_segment(
                    PlaybackSegment(
                        playback_id=uuid4(),
                        stream_id=AUDIO_ROOM,
                        playback_epoch=ep1,
                        sample_rate_hz=16000,
                        pcm16=seg_pcm,
                        is_final_chunk=True,
                    )
                )
                is False
            )
            assert seam.playback_ring.rejected_backpressure == 1

            # Step 1 audible block, then invalidate epoch from OutputCoordinator (e.g. purge fence).
            assert out.step(1)[0].has_audible_audio is True
            coord.invalidate_playback_epoch(AUDIO_ROOM, reason="purge_fence")
            assert seam.playback_ring.active_epoch == ep1 + 1

            # Next device callback discards stale audio immediately and writes silence!
            blk_after = out.step(1)[0]
            assert blk_after.has_audible_audio is False
            assert all(b == 0 for b in blk_after.pcm16)
            events = seam.playback_ring.drain_events()
            assert len(events) == 1
            assert events[0].playback_id == p1
            assert events[0].status == "interrupted"

            # Enqueueing a fresh epoch segment, then simulating output device fault -> status=failed!
            ep2 = coord.current_playback_epoch(AUDIO_ROOM)
            p2 = uuid4()
            assert seam.enqueue_playback_segment(
                PlaybackSegment(
                    playback_id=p2,
                    stream_id=AUDIO_ROOM,
                    playback_epoch=ep2,
                    sample_rate_hz=16000,
                    pcm16=seg_pcm,
                    delivery_id="del-fault-1",
                    is_final_chunk=True,
                )
            )
            out.simulate_fault()
            fault_events = seam.on_output_device_fault(reason="speaker_disconnected")
            assert len(fault_events) == 1
            assert fault_events[0].playback_id == p2
            assert fault_events[0].delivery_id == "del-fault-1"
            assert fault_events[0].status == "failed"
            assert coord.current_playback_epoch(AUDIO_ROOM) == ep2 + 1
        finally:
            await seam.stop()
    finally:
        await store.close()


# ---------------------------------------------------------------------------
# 8. Listening / Mute / Guest-Privacy Controls & Zero Task/Listener Leaks (A-C2)
# ---------------------------------------------------------------------------


async def test_ac2_mute_guest_privacy_and_zero_task_or_listener_leaks(tmp_path: Path) -> None:
    store, _ws, _priv, coord = await _make_coordinator(tmp_path)
    try:
        bus = EventBus()
        clock = FakeAudioClock(start_mono=300.0)
        cap = FakeAudioCaptureDevice(sample_rate_hz=16000, block_samples=512, clock=clock)
        out = FakeAudioOutputDevice(sample_rate_hz=16000, block_samples=512, clock=clock)
        cfg = _make_audio_cfg(
            allow_ambient_persistence=True,
            default_capture=CapturePolicy.NORMAL,
        )
        seam = RealtimeAudioSeam(
            config=cfg,
            capture_device=cap,
            output_device=out,
            bus=bus,
            output_coordinator=coord,
            clock=clock,
            max_queued_utterances=2,
        )

        # Start with live async consumer loop, exercise mute + guest_privacy_mode + restart.
        await seam.start(run_consumer_loop=True)
        assert len(coord._playback_epoch_listeners) == 1

        # Start speaking mid-utterance, then mute -> revokes in-flight utterance & bumps gen!
        gen0 = seam.listening_generation
        cap.push_tone(256, amplitude=10000)
        await asyncio.sleep(0.02)
        assert seam.endpointer.in_speech is True

        gen1 = seam.mute()
        assert gen1 == gen0 + 1
        assert seam.listening_mode == "muted"
        assert seam.endpointer.in_speech is False
        assert seam.queued_utterance_count == 0
        assert all(b == 0 for b in seam.capture_ring._buf)

        # Speech while muted is dropped at the callback gate (0 samples admitted).
        cap.push_tone(320, amplitude=10000)
        cap.push_silence(700)
        await asyncio.sleep(0.02)
        assert seam.drain_utterances() == []

        # Guest privacy mode forces CapturePolicy.NO_STORE even though config allowed NORMAL!
        seam.set_listening_mode("guest_privacy_mode")
        cap.push_tone(256, amplitude=10000)
        cap.push_silence(700)
        utt = await seam.next_utterance(timeout=1.0)
        assert utt is not None
        assert utt.capture_policy == CapturePolicy.NO_STORE
        assert utt.listening_generation == seam.listening_generation

        # Bounded utterance queue (max=2) drops oldest without unbounded RAM growth.
        for _ in range(3):
            cap.push_tone(160, amplitude=10000)
            cap.push_silence(700)
            await asyncio.sleep(0.02)
        assert seam.queued_utterance_count == 2
        assert seam.dropped_queued_utterances >= 1

        # Clean shutdown: zero leaked tasks, zero leaked listeners, zero non-zero PCM in ring!
        await seam.stop()
        assert seam.is_running is False
        assert seam._consumer_task is None
        assert seam.active_control_task_count == 0
        assert len(coord._playback_epoch_listeners) == 0
        assert all(b == 0 for b in seam.capture_ring._buf)
        assert seam.queued_utterance_count == 0
    finally:
        await store.close()


# ---------------------------------------------------------------------------
# 9. SileroOnnxVadEngine CPU-Only Execution Provider Verification
# ---------------------------------------------------------------------------


def test_silero_onnx_vad_enforces_cpu_only_provider(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        SileroOnnxVadEngine(tmp_path / "missing_silero.onnx")
    with pytest.raises(ValueError):
        SileroOnnxVadEngine(tmp_path / "missing_silero.onnx", sample_rate_hz=8000)

    dummy_model = tmp_path / "silero_vad_v5.onnx"
    dummy_model.write_bytes(b"fake-onnx")

    mock_session = MagicMock()
    mock_session.run.return_value = (
        np.array([[0.87]], dtype=np.float32),
        np.ones((2, 1, 128), dtype=np.float32),
    )

    with patch("onnxruntime.InferenceSession", return_value=mock_session) as mock_ctor:
        vad = SileroOnnxVadEngine(dummy_model, sample_rate_hz=16000, threads=1)
        # Strictly CPUExecutionProvider — never CUDA!
        assert mock_ctor.call_args.kwargs["providers"] == ["CPUExecutionProvider"]

        prob = vad.speech_probability(make_sine_pcm16(512, amplitude=5000))
        assert prob == pytest.approx(0.87, abs=1e-4)
        inputs: dict[str, Any] = mock_session.run.call_args.args[1]
        assert inputs["input"].shape == (1, 512 + 64)
        assert inputs["state"].shape == (2, 1, 128)
        assert int(inputs["sr"]) == 16000

        vad.reset_state()
        assert float(np.sum(np.abs(vad._state))) == 0.0
        assert float(np.sum(np.abs(vad._context))) == 0.0


# ---------------------------------------------------------------------------
# 10. Regression Tests for Glimmer A1 Review Findings (#1-#3, #5, #7, Low)
# ---------------------------------------------------------------------------


async def test_a1_review_regressions_config_ptt_full_duplex_verified_stale_flush_and_tail(
    tmp_path: Path,
) -> None:
    """Covers Glimmer A1 review findings:
    - #1: AudioAecConfig(mode='push_to_talk') initializes seam & AecController in push_to_talk
          and preserves push_to_talk after mute()/unmute().
    - #2: AudioAecConfig(mode='full_duplex_verified', require_verified_aec_for_duplex=False)
          still requires a verified AEC probe before enabling full_duplex.
    - #3: OutputCoordinator.invalidate_playback_epoch() immediately clears is_playing &
          queued_duration_ms and preserves interrupted events for drain_events().
    - #5: max_segments backpressure counts the in-flight `_current` segment.
    - #7: confirmed_at_mono is never in the future, so acoustic_stop_ms accurately reflects
          residual hardware_tail_ms > 0.
    - Low: Repeated mute() is idempotent (no spurious extra epoch bump); final chunk emits
           status='completed' cleanly.
    """
    # #2: full_duplex_verified MUST fail closed even if require_verified_aec_for_duplex=False.
    aec_verified_mode = AecController(
        AudioAecConfig(
            mode="full_duplex_verified",
            require_verified_aec_for_duplex=False,
            min_echo_rejection_db=12.0,
        )
    )
    assert aec_verified_mode.effective_duplex_mode == "half_duplex"
    assert aec_verified_mode.should_accept_capture(playback_active=True) is False

    # #1: Config-driven mode="push_to_talk" works straight out of AudioConfig (including unmute!).
    store, _ws, _priv, coord = await _make_coordinator(tmp_path)
    try:
        bus = EventBus()
        clock = FakeAudioClock(start_mono=400.0)
        cap = FakeAudioCaptureDevice(sample_rate_hz=16000, block_samples=512, clock=clock)
        out = FakeAudioOutputDevice(
            sample_rate_hz=16000, block_samples=512, hardware_tail_ms=15.0, clock=clock
        )
        ptt_cfg = _make_audio_cfg(aec_mode="push_to_talk")
        ptt_seam = RealtimeAudioSeam(
            config=ptt_cfg,
            capture_device=cap,
            output_device=out,
            bus=bus,
            output_coordinator=coord,
            clock=clock,
        )
        await ptt_seam.start(run_consumer_loop=False)
        try:
            assert ptt_seam.listening_mode == "push_to_talk"
            assert ptt_seam.effective_duplex_mode == "push_to_talk"
            assert ptt_seam.aec.effective_duplex_mode == "push_to_talk"
            # Capture rejected while PTT not held.
            cap.push_tone(320, amplitude=10000)
            cap.push_silence(700)
            assert ptt_seam.process_capture_once() == []

            # Repeated mute() is idempotent (only 1 epoch bump), and unmute() restores push_to_talk!
            ep_before_mute = coord.current_playback_epoch(AUDIO_ROOM)
            ptt_seam.mute()
            ep_after_first_mute = coord.current_playback_epoch(AUDIO_ROOM)
            assert ep_after_first_mute == ep_before_mute + 1
            ptt_seam.mute()
            assert coord.current_playback_epoch(AUDIO_ROOM) == ep_after_first_mute
            ptt_seam.unmute()
            assert ptt_seam.listening_mode == "push_to_talk"
        finally:
            await ptt_seam.stop()

        # #3, #5, #7 & final-chunk completion check.
        seam = RealtimeAudioSeam(
            config=_make_audio_cfg(aec_mode="full_duplex_verified", require_verified_aec=True),
            capture_device=cap,
            output_device=out,
            bus=bus,
            output_coordinator=coord,
            clock=clock,
            max_playback_segments=2,
            max_playback_buffered_ms=1000,
        )
        await seam.start(run_consumer_loop=False)
        try:
            # Verify AEC so full_duplex activates.
            seam.record_aec_probe(
                AecProbeResult(
                    route_id="local_room_audio",
                    mic_device=cap.device_name,
                    speaker_device=out.device_name,
                    device_generation=seam.device_generation,
                    echo_reference_present=True,
                    measured_echo_rejection_db=24.0,
                    double_talk_stable=True,
                    sample_rate_matched=True,
                    verified_at_mono=clock.now_mono(),
                    verified_at_wall=clock.now_wall(),
                )
            )
            assert seam.effective_duplex_mode == "full_duplex"

            # #5: max_segments=2 must count `_current` (1 playing + 1 queued -> 3rd rejected!).
            ep = coord.current_playback_epoch(AUDIO_ROOM)
            seg_pcm = make_sine_pcm16(512 * 4, amplitude=9000)  # 128 ms
            p_a = uuid4()
            assert seam.enqueue_playback_segment(
                PlaybackSegment(
                    playback_id=p_a,
                    stream_id=AUDIO_ROOM,
                    playback_epoch=ep,
                    sample_rate_hz=16000,
                    pcm16=seg_pcm,
                    is_final_chunk=True,
                )
            )
            # Pull 1 block so p_a moves into `_current` (still 3 blocks remaining!).
            assert out.step(1)[0].has_audible_audio is True
            assert seam.playback_ring.active_playback_id == p_a
            # Second segment fits (1 in `_current` + 1 in `_queue` == 2 == max_segments).
            p_b = uuid4()
            assert seam.enqueue_playback_segment(
                PlaybackSegment(
                    playback_id=p_b,
                    stream_id=AUDIO_ROOM,
                    playback_epoch=ep,
                    sample_rate_hz=16000,
                    pcm16=seg_pcm,
                    is_final_chunk=True,
                )
            )
            # Third segment MUST be rejected because `_current` + `_queue` == 2!
            assert (
                seam.enqueue_playback_segment(
                    PlaybackSegment(
                        playback_id=uuid4(),
                        stream_id=AUDIO_ROOM,
                        playback_epoch=ep,
                        sample_rate_hz=16000,
                        pcm16=seg_pcm,
                        is_final_chunk=True,
                    )
                )
                is False
            )

            # #3: Coordinator-side invalidation IMMEDIATELY clears is_playing & queued_duration_ms
            # BEFORE any subsequent output callback pull, and keeps interrupted events for drain!
            coord.invalidate_playback_epoch(AUDIO_ROOM, reason="audience_changed")
            assert seam.playback_ring.is_playing is False
            assert seam.playback_ring.queued_duration_ms() == 0.0
            evts = seam.playback_ring.drain_events()
            assert {e.playback_id for e in evts} == {p_a, p_b}
            assert all(e.status == "interrupted" for e in evts)

            # Fresh epoch playback completes cleanly -> status="completed".
            ep2 = coord.current_playback_epoch(AUDIO_ROOM)
            p_done = uuid4()
            assert seam.enqueue_playback_segment(
                PlaybackSegment(
                    playback_id=p_done,
                    stream_id=AUDIO_ROOM,
                    playback_epoch=ep2,
                    sample_rate_hz=16000,
                    pcm16=make_sine_pcm16(512 * 2, amplitude=9000),
                    is_final_chunk=True,
                )
            )
            out.step(2)
            done_evts = seam.playback_ring.drain_events()
            assert len(done_evts) == 1
            assert done_evts[0].playback_id == p_done
            assert done_evts[0].status == "completed"

            # #7: Acoustic stop tail with hardware_tail_ms=15.0 is accurately measured (> 0 ms),
            # not clamped to 0 by a future confirmation timestamp!
            p_tail = uuid4()
            assert seam.enqueue_playback_segment(
                PlaybackSegment(
                    playback_id=p_tail,
                    stream_id=AUDIO_ROOM,
                    playback_epoch=ep2,
                    sample_rate_hz=16000,
                    pcm16=make_sine_pcm16(512 * 20, amplitude=9000),
                    is_final_chunk=True,
                )
            )
            # Advance capture & output together so last audible block ends right at interrupt time.
            for _ in range(9):  # 288 ms >= 250 ms barge-in threshold
                out.step(1, advance_clock=False)
                cap.push_tone(32, amplitude=10000, advance_clock=True)
                steps = seam.process_capture_once()
                if any(s.barge_in_action == "interrupt" for s in steps):
                    break
            assert coord.current_playback_epoch(AUDIO_ROOM) == ep2 + 1
            assert out.last_audible_end_mono is not None
            tail_ms = seam.record_observed_acoustic_stop(out.last_audible_end_mono)
            assert tail_ms is not None
            assert tail_ms == pytest.approx(15.0, abs=1.0)
        finally:
            await seam.stop()
    finally:
        await store.close()

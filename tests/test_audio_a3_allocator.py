"""
Phase 3.3 Milestone A3 — Allocator Integration Tests for Local Audio Workloads (`A-H5`).

Verifies every A3 exit gate with zero changes to `PriorityResourceAllocator` core:
- Dedicated audio `(unit_pool, coupled_scalar_pool)` pair(s) on the shared
  `PriorityResourceAllocator` remain 100% isolated from LLM `(slot, kv_tokens)` pools
  (perception & executive LLM headroom unaffected even when audio pool is saturated).
- Cancelling an `asyncio.Task` waiting on a native call retains its allocator unit and scalar
  charge in `"releasing"` until the native worker thread genuinely exits, blocking competing
  waiters until completion and discarding the late result.
- Hung native threads exceeding `release_timeout_sec` quarantine ONLY the stuck unit (preserving
  scalar charge); `probe_quarantined_unit` / `reconcile_quarantined_units` recovers the unit
  ONLY after the native thread actually exits.
- Speaker verification (`WORKER`, priority 30) bursts and timeouts fail closed to unknown speaker
  without starving STT (`PERCEPTION`, priority 10) or TTS (`EXECUTIVE`, priority 18).
- Stale STT and TTS jobs/results are discarded across pre-admission, queued, and post-native
  checkpoints by session/listening/device/playback generation.
- Static resident model footprints (`ResidentModelAllocation`) are tracked separately from
  transient scratch/compute leases and enforced against device memory envelopes without
  double-charging.
- Explicit per-process device mapping validation (`CPU` and `CUDA_VISIBLE_DEVICES` / PCI bus IDs)
  fails closed on unmapped, masked, duplicate, or out-of-range devices.
- Full end-to-end integration with `CognitiveEngine`, `AudioRoomAdapter`, `AudioOutputSink`,
  bounded `ThreadPoolExecutor(max_workers=1)` workers, and clean teardown.
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from uuid import uuid4

import pytest

from cat_ai.audio import (
    AUDIO_PRIORITY_STT,
    AUDIO_PRIORITY_TTS,
    AudioDeviceMappingError,
    AudioDevicePoolConfig,
    AudioOutputSink,
    AudioResourceManager,
    AudioRoomAdapter,
    AudioWorkloadDemand,
    EnergyVadEngine,
    FakeAudioCaptureDevice,
    FakeAudioClock,
    FakeAudioOutputDevice,
    FasterWhisperSttEngine,
    KokoroTtsEngine,
    MockSttEngine,
    MockTtsEngine,
    PiperTtsEngine,
    RealtimeAudioSeam,
    ResidentModelAllocation,
    SpeakerMatchResult,
    SpectralSpeakerVerifier,
    StaleAudioJobError,
    SttTranscript,
    UtteranceSession,
    VoiceTemplate,
    VoiceTemplateStore,
    make_sine_pcm16,
    validate_audio_device_mapping,
)
from cat_ai.config import (
    AudioAecConfig,
    AudioAllocatorConfig,
    AudioConfig,
    AudioRoomPolicyConfig,
    AudioSpeakerIdConfig,
    AudioSttConfig,
    AudioTtsConfig,
    AudioVadConfig,
    load_config,
)
from cat_ai.runtime.engine import CognitiveEngine
from cat_ai.runtime.inference_queue import (
    PRIORITY_EXECUTIVE,
    PRIORITY_PERCEPTION,
    InferenceQueue,
)
from cat_ai.runtime.resource_allocator import (
    PriorityResourceAllocator,
    SchedulingClass,
)
from cat_ai.schemas.common import CapturePolicy, Modality, utc_now
from test_phase2_acceptance import _SlotRoutedMockHarness, _stage2

AUDIO_ROOM = "room:living_room"


def _make_utterance(
    *,
    stream_id: str = AUDIO_ROOM,
    adapter_session_id: str = "sess-1",
    device_generation: int = 1,
    listening_generation: int = 1,
    duration_ms: int = 1000,
    freq_hz: float = 440.0,
) -> UtteranceSession:
    n_samples = int(16000 * duration_ms / 1000)
    pcm = make_sine_pcm16(n_samples, sample_rate_hz=16000, freq_hz=freq_hz, amplitude=12000)
    now_wall = utc_now()
    now_mono = time.monotonic()
    return UtteranceSession(
        utterance_id=uuid4(),
        stream_id=stream_id,
        route_id="local_room_audio",
        adapter_session_id=adapter_session_id,
        device_generation=device_generation,
        listening_generation=listening_generation,
        start_frame_index=0,
        end_frame_index=max(1, duration_ms // 32),
        captured_at_wall=now_wall,
        captured_at_mono=now_mono - (duration_ms / 1000.0),
        endpoint_at_wall=now_wall,
        endpoint_at_mono=now_mono,
        duration_ms=duration_ms,
        voiced_duration_ms=duration_ms,
        sample_rate_hz=16000,
        pcm16=pcm,
        capture_policy=CapturePolicy.NO_STORE,
    )


class _BlockingNativeStt:
    """Synchronous native-style STT stub executing on `AudioDevicePool`'s worker thread."""

    def __init__(
        self,
        *,
        text: str = "Hey Cat, what time is it?",
        started_event: threading.Event | None = None,
        release_event: threading.Event | None = None,
    ) -> None:
        self._text = text
        self._started = started_event
        self._release = release_event
        self.thread_names: list[str] = []
        self.calls: int = 0
        self._lock = threading.Lock()

    def transcribe_sync(self, session: UtteranceSession) -> SttTranscript:
        with self._lock:
            self.calls += 1
            self.thread_names.append(threading.current_thread().name)
        if self._started is not None:
            self._started.set()
        if self._release is not None:
            self._release.wait(timeout=10.0)
        return SttTranscript(
            utterance_id=session.utterance_id,
            text=self._text,
            speech_ratio=1.0,
            confidence=0.95,
            is_silence_artifact=False,
        )

    async def transcribe(self, session: UtteranceSession) -> SttTranscript:
        raise AssertionError(
            "AllocatedSttEngine must dispatch transcribe_sync, not async transcribe"
        )


class _BlockingNativeSpeakerVerifier:
    """Synchronous native-style speaker verifier stub gated on threading.Event."""

    def __init__(
        self,
        *,
        started_event: threading.Event | None = None,
        release_event: threading.Event | None = None,
        voiceprint_id: str | None = "vp_owner",
        person_id: str | None = "owner",
    ) -> None:
        self._started = started_event
        self._release = release_event
        self._voiceprint_id = voiceprint_id
        self._person_id = person_id
        self.calls: int = 0
        self.thread_names: list[str] = []
        self._lock = threading.Lock()

    @property
    def embedding_model(self) -> str:
        return "spectral-v1"

    def extract_embedding(self, pcm16: bytes, *, sample_rate_hz: int = 16000) -> tuple[float, ...]:
        return SpectralSpeakerVerifier().extract_embedding(pcm16, sample_rate_hz=sample_rate_hz)

    def verify_sync(
        self,
        session: UtteranceSession,
        templates: Sequence[VoiceTemplate],
    ) -> SpeakerMatchResult:
        _ = templates
        with self._lock:
            self.calls += 1
            self.thread_names.append(threading.current_thread().name)
        if self._started is not None:
            self._started.set()
        if self._release is not None:
            self._release.wait(timeout=10.0)
        return SpeakerMatchResult(
            utterance_id=session.utterance_id,
            voiceprint_id=self._voiceprint_id,
            person_id=self._person_id,
            similarity_score=0.91 if self._voiceprint_id else 0.0,
            top2_margin=0.25 if self._voiceprint_id else 0.0,
            voiced_duration_ms=session.voiced_duration_ms,
        )

    async def verify(
        self,
        session: UtteranceSession,
        templates: Sequence[VoiceTemplate],
    ) -> SpeakerMatchResult:
        raise AssertionError("AllocatedSpeakerVerifier must dispatch verify_sync, not async verify")


class _BlockingNativeTts:
    """Synchronous native-style TTS stub executing on `AudioDevicePool`'s worker thread."""

    def __init__(
        self,
        *,
        sample_rate_hz: int = 24000,
        started_event: threading.Event | None = None,
        release_event: threading.Event | None = None,
    ) -> None:
        self._sample_rate_hz = sample_rate_hz
        self._started = started_event
        self._release = release_event
        self.calls: list[str] = []
        self.thread_names: list[str] = []
        self._lock = threading.Lock()

    @property
    def sample_rate_hz(self) -> int:
        return self._sample_rate_hz

    def synthesize_sentence_sync(self, text: str, *, voice: str) -> bytes:
        _ = voice
        with self._lock:
            self.calls.append(text)
            self.thread_names.append(threading.current_thread().name)
        if self._started is not None:
            self._started.set()
        if self._release is not None:
            self._release.wait(timeout=10.0)
        n_samples = int(self._sample_rate_hz * 0.064)
        return make_sine_pcm16(
            n_samples, sample_rate_hz=self._sample_rate_hz, freq_hz=420.0, amplitude=8000
        )

    async def synthesize_sentence(self, text: str, *, voice: str) -> bytes:
        raise AssertionError("AllocatedTtsEngine must dispatch synthesize_sentence_sync")


# ---------------------------------------------------------------------------
# 1. LLM Pool Isolation on Shared PriorityResourceAllocator (A-H5)
# ---------------------------------------------------------------------------


async def test_a3_audio_pool_saturation_leaves_llm_perception_and_executive_unaffected() -> None:
    """Saturating every audio worker on the shared allocator must never impact LLM headroom."""
    allocator = PriorityResourceAllocator(max_queue_depth=64)
    iq = InferenceQueue(
        endpoint="http://127.0.0.1:8080",
        parallel_slots=3,
        ctx_size=16384,
        per_slot_limit=16384,
        allocator=allocator,
        scheduler_mode="dynamic_pooled",
    )
    cpu = validate_audio_device_mapping("cpu", 0)
    mgr = AudioResourceManager(
        allocator=allocator,
        pool_configs=(
            AudioDevicePoolConfig(
                device=cpu,
                total_memory_mib=4096,
                transient_pool_capacity=1024,
                worker_count=3,
                perception_reserved_units=1,
                executive_reserved_units=1,
                perception_reserved_scalar=384,
                executive_reserved_scalar=256,
            ),
        ),
    )

    started_events = [threading.Event() for _ in range(3)]
    release_gate = threading.Event()
    stt_tasks: list[asyncio.Task[SttTranscript]] = []
    try:
        # Saturate ALL 3 audio workers with blocking native STT calls (PERCEPTION can use all 3).
        for idx in range(3):
            stt = mgr.wrap_stt(
                _BlockingNativeStt(
                    text=f"audio-job-{idx}",
                    started_event=started_events[idx],
                    release_event=release_gate,
                )
            )
            stt_tasks.append(asyncio.create_task(stt.transcribe(_make_utterance())))

        for ev in started_events:
            assert await asyncio.to_thread(ev.wait, 2.0)

        audio_pool = mgr.pool_for_device(cpu)
        assert audio_pool.active_native_jobs == 3
        acct = mgr.snapshot_accounting()
        assert acct.transient_pools["cpu:0"].transient_charged == 3 * 256

        # Even with audio pool 100% saturated (and an extra queued audio waiter), LLM perception
        # and executive leases on the SAME PriorityResourceAllocator must grant immediately with
        # full KV headroom untouched!
        queued_stt = mgr.wrap_stt(_BlockingNativeStt(text="queued-audio"))
        queued_task = asyncio.create_task(queued_stt.transcribe(_make_utterance()))
        await asyncio.sleep(0.02)
        assert allocator.queue_depth >= 1

        t0 = time.perf_counter()
        llm_hold = asyncio.Event()
        llm_both_held = asyncio.Event()
        held_info: dict[str, tuple[int, int, int]] = {}

        async def _hold_llm(label: str, priority: int, prompt_toks: int, out_toks: int) -> None:
            async with iq.slot_session(
                priority=priority,
                prompt_tokens=prompt_toks,
                output_tokens=out_toks,
                timeout_sec=0.5,
            ) as res:
                held_info[label] = (res.id_slot, res.reserved_tokens, res.charged_tokens)
                if len(held_info) == 2:
                    llm_both_held.set()
                await llm_hold.wait()

        perc_task = asyncio.create_task(_hold_llm("perc", PRIORITY_PERCEPTION, 1024, 256))
        exec_task = asyncio.create_task(_hold_llm("exec", PRIORITY_EXECUTIVE, 4096, 1024))
        try:
            await asyncio.wait_for(llm_both_held.wait(), timeout=0.5)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            assert elapsed_ms < 200.0
            p_slot, p_res, p_charged = held_info["perc"]
            e_slot, e_res, e_charged = held_info["exec"]
            assert p_slot != e_slot
            assert p_res >= 1280
            assert e_res >= 5120
            # LLM KV accounting must not include audio transient MiB.
            assert iq.total_reserved_tokens() == p_charged + e_charged
        finally:
            llm_hold.set()
            await asyncio.gather(perc_task, exec_task)

        release_gate.set()
        results = await asyncio.gather(*stt_tasks, queued_task)
        assert len(results) == 4
        assert mgr.snapshot_accounting().transient_pools["cpu:0"].transient_charged == 0
    finally:
        release_gate.set()
        for t in stt_tasks:
            if not t.done():
                t.cancel()
        await mgr.aclose()
        await iq.aclose()
        await allocator.aclose()


# ---------------------------------------------------------------------------
# 2. Cancelled asyncio.Task Retains Lease Until Native Thread Exits (A-H5)
# ---------------------------------------------------------------------------


async def test_a3_cancelled_asyncio_task_keeps_lease_until_native_thread_exits() -> None:
    """
    Cancelling an asyncio task awaiting native execution must:
    1. Return CancelledError promptly without hanging the caller.
    2. Keep the allocator unit in `releasing` with its scalar charge intact while the native
       thread is still running, blocking competing waiters.
    3. Release cleanly to `available` once the native thread genuinely exits, discarding the late
       native result and unblocking waiting jobs.
    """
    allocator = PriorityResourceAllocator(max_queue_depth=16)
    cpu = validate_audio_device_mapping("cpu", 0)
    mgr = AudioResourceManager(
        allocator=allocator,
        pool_configs=(
            AudioDevicePoolConfig(
                device=cpu,
                total_memory_mib=2048,
                transient_pool_capacity=512,
                worker_count=1,
                perception_reserved_units=0,
                executive_reserved_units=0,
                perception_reserved_scalar=0,
                executive_reserved_scalar=0,
                release_timeout_sec=5.0,
            ),
        ),
    )
    pool = mgr.pool_for_device(cpu)
    started = threading.Event()
    release_gate = threading.Event()
    demand = AudioWorkloadDemand(
        role="stt",
        scheduling_class=SchedulingClass.PERCEPTION,
        base_priority=AUDIO_PRIORITY_STT,
        min_scalar_units=256,
        desired_scalar_units=256,
        default_timeout_sec=5.0,
    )

    try:
        stt1 = mgr.wrap_stt(
            _BlockingNativeStt(
                text="abandoned-result", started_event=started, release_event=release_gate
            ),
            demand=demand,
        )
        t1 = asyncio.create_task(stt1.transcribe(_make_utterance()))
        assert await asyncio.to_thread(started.wait, 2.0)

        # Cancel asyncio task while native thread is still blocked!
        t_cancel = time.perf_counter()
        t1.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t1
        assert (time.perf_counter() - t_cancel) < 0.2

        # Allow the background release task to enter `allocator.release` -> `confirm_unit_released`.
        await asyncio.sleep(0.02)
        snap = allocator.snapshot_state()
        uid = pool.unit_ids[0]
        assert snap["unit_pools"][pool.unit_pool_id]["units"][uid]["state"] == "releasing"
        assert snap["scalar_pools"][pool.scalar_pool_id]["total_charged"] == 256
        assert pool.active_native_jobs == 1
        assert pool.cancelled_jobs == 1

        # A competing waiter on the same 1-unit pool MUST stay blocked while native thread runs!
        stt2 = mgr.wrap_stt(_BlockingNativeStt(text="fresh-after-exit"), demand=demand)
        t2 = asyncio.create_task(stt2.transcribe(_make_utterance()))
        await asyncio.sleep(0.05)
        assert not t2.done()
        assert allocator.queue_depth == 1

        # Now let the native thread genuinely exit.
        release_gate.set()
        transcript2 = await asyncio.wait_for(t2, timeout=2.0)
        assert transcript2.text == "fresh-after-exit"
        assert await pool.wait_pending_releases(timeout_sec=2.0)

        # Late result from cancelled native thread was discarded; pool is completely clean.
        assert pool.late_results_discarded == 1
        assert pool.completed_jobs == 1
        final_snap = allocator.snapshot_state()
        assert final_snap["unit_pools"][pool.unit_pool_id]["units"][uid]["state"] == "available"
        assert final_snap["scalar_pools"][pool.scalar_pool_id]["total_charged"] == 0
    finally:
        release_gate.set()
        await mgr.aclose()
        await allocator.aclose()


# ---------------------------------------------------------------------------
# 3. Hung Native Thread -> Quarantine -> Recovery Only After Exit (A-H5)
# ---------------------------------------------------------------------------


async def test_a3_hung_native_thread_quarantines_unit_and_recovers_after_exit() -> None:
    """
    A native thread hung beyond `release_timeout_sec` must quarantine ONLY that unit (retaining
    its scalar charge), leave healthy sibling units operational, and recover via
    `probe_quarantined_unit` ONLY once the native thread truly exits.
    """
    allocator = PriorityResourceAllocator(max_queue_depth=16)
    cpu = validate_audio_device_mapping("cpu", 0)
    mgr = AudioResourceManager(
        allocator=allocator,
        pool_configs=(
            AudioDevicePoolConfig(
                device=cpu,
                total_memory_mib=2048,
                transient_pool_capacity=512,
                worker_count=2,
                perception_reserved_units=1,
                executive_reserved_units=0,
                perception_reserved_scalar=256,
                executive_reserved_scalar=0,
                release_timeout_sec=0.06,
            ),
        ),
    )
    pool = mgr.pool_for_device(cpu)
    started = threading.Event()
    hung_gate = threading.Event()
    demand = AudioWorkloadDemand(
        role="stt",
        scheduling_class=SchedulingClass.PERCEPTION,
        base_priority=AUDIO_PRIORITY_STT,
        min_scalar_units=256,
        desired_scalar_units=256,
        default_timeout_sec=5.0,
    )

    try:
        stt_hung = mgr.wrap_stt(
            _BlockingNativeStt(text="hung-late", started_event=started, release_event=hung_gate),
            demand=demand,
        )
        t_hung = asyncio.create_task(stt_hung.transcribe(_make_utterance()))
        assert await asyncio.to_thread(started.wait, 2.0)

        t_hung.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t_hung

        # Wait past release_timeout_sec (0.06s) for release confirmation to time out & quarantine.
        assert await pool.wait_pending_releases(timeout_sec=2.0)
        acct = pool.snapshot_accounting()
        assert len(acct.quarantined_units) == 1
        stuck_uid = acct.quarantined_units[0]
        assert acct.transient_charged == 256  # Conservative charge preserved while quarantined!

        # Sibling healthy unit STILL serves STT traffic with zero disruption!
        stt_ok = mgr.wrap_stt(_BlockingNativeStt(text="healthy-sibling"), demand=demand)
        res_ok = await asyncio.wait_for(stt_ok.transcribe(_make_utterance()), timeout=2.0)
        assert res_ok.text == "healthy-sibling"

        # Probing quarantined unit WHILE native thread is still hung MUST keep it quarantined!
        probe_while_hung = await mgr.reconcile_quarantined_units(timeout_sec=0.01)
        assert probe_while_hung == {"cpu:0": {stuck_uid: False}}
        assert pool.snapshot_accounting().unit_states[stuck_uid] == "quarantined"

        # Now unblock the hung native thread so it exits cleanly.
        hung_gate.set()
        # Wait briefly for worker thread to clear current_job & fire loop callback.
        deadline = time.monotonic() + 2.0
        while pool.active_native_jobs > 0 and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        assert pool.active_native_jobs == 0
        assert pool.late_results_discarded == 1

        # Reconciling now confirms idle and recovers `quarantined -> available`!
        probe_after_exit = await mgr.reconcile_quarantined_units(timeout_sec=0.05)
        assert probe_after_exit == {"cpu:0": {stuck_uid: True}}
        final_acct = pool.snapshot_accounting()
        assert final_acct.quarantined_units == ()
        assert final_acct.unit_states[stuck_uid] == "available"
        assert final_acct.transient_charged == 0
    finally:
        hung_gate.set()
        await mgr.aclose()
        await allocator.aclose()


# ---------------------------------------------------------------------------
# 4. Priority, Reserve Protection & Speaker-ID Timeout Fail-Closed (A-H5)
# ---------------------------------------------------------------------------


async def test_a3_speaker_id_burst_and_timeout_fail_closed_without_starving_stt_or_tts() -> None:
    """
    Flooding the audio pool with slow speaker-ID (`WORKER`) jobs must NEVER starve STT
    (`PERCEPTION`) or TTS (`EXECUTIVE`); timed-out speaker-ID fails closed to unknown speaker.
    """
    allocator = PriorityResourceAllocator(max_queue_depth=32)
    cfg = AudioConfig(
        enabled=True,
        speaker_id=AudioSpeakerIdConfig(timeout_sec=0.08),
    )
    mgr = AudioResourceManager.from_audio_config(allocator=allocator, audio_config=cfg)
    pool = mgr.pool_for_role("stt")

    spk_started = threading.Event()
    spk_gate = threading.Event()
    blocking_spk = _BlockingNativeSpeakerVerifier(started_event=spk_started, release_event=spk_gate)

    try:
        alloc_spk = mgr.wrap_speaker_verifier(blocking_spk)
        alloc_stt = mgr.wrap_stt(_BlockingNativeStt(text="priority-stt"))
        alloc_tts = mgr.wrap_tts(_BlockingNativeTts())

        # Launch 5 concurrent speaker-ID (WORKER) jobs; disjoint PERCEPTION+EXECUTIVE reserves
        # cap WORKER to 1 unit so 2 units remain immediately available for STT and TTS!
        spk_tasks = [asyncio.create_task(alloc_spk.verify(_make_utterance(), ())) for _ in range(5)]
        assert await asyncio.to_thread(spk_started.wait, 2.0)
        await asyncio.sleep(0.01)

        # Only 1 speaker-ID native call may occupy the pool (2 units withheld for STT + TTS).
        assert blocking_spk.calls == 1
        assert pool.active_native_jobs == 1

        # Run STT (PERCEPTION) and TTS (EXECUTIVE) concurrently RIGHT NOW -> zero starvation!
        t0 = time.perf_counter()
        stt_res, tts_pcm = await asyncio.gather(
            alloc_stt.transcribe(_make_utterance()),
            alloc_tts.synthesize_sentence("Hello room.", voice="af_heart"),
        )
        assert (time.perf_counter() - t0) < 0.5
        assert stt_res.text == "priority-stt"
        assert len(tts_pcm) > 0

        # All 5 blocked/queued speaker-ID jobs fail closed to unknown speaker promptly on timeout!
        spk_results = await asyncio.gather(*spk_tasks)
        assert len(spk_results) == 5
        for r in spk_results:
            assert r.voiceprint_id is None
            assert r.person_id is None
            assert r.rejected_reason == "speaker_id_timeout"

        # Unblock the single native speaker-ID thread and confirm late result discarded cleanly.
        spk_gate.set()
        assert await pool.wait_pending_releases(timeout_sec=2.0)
        assert pool.late_results_discarded == 1
        assert pool.snapshot_accounting().transient_charged == 0
    finally:
        spk_gate.set()
        await mgr.aclose()
        await allocator.aclose()


# ---------------------------------------------------------------------------
# 5. Stale Generation Discard Across Pre-Admission, Queued, and Mid-Native (A-H5)
# ---------------------------------------------------------------------------


async def test_a3_stale_stt_and_tts_results_discarded_by_generation() -> None:
    """Stale STT sessions and bumped TTS playback epochs must discard jobs/results cleanly."""
    allocator = PriorityResourceAllocator(max_queue_depth=16)
    cpu = validate_audio_device_mapping("cpu", 0)
    mgr = AudioResourceManager(
        allocator=allocator,
        pool_configs=(
            AudioDevicePoolConfig(
                device=cpu,
                total_memory_mib=2048,
                transient_pool_capacity=512,
                worker_count=1,
                perception_reserved_units=0,
                executive_reserved_units=0,
                perception_reserved_scalar=0,
                executive_reserved_scalar=0,
            ),
        ),
    )
    pool = mgr.pool_for_device(cpu)
    demand_stt = AudioWorkloadDemand(
        role="stt",
        scheduling_class=SchedulingClass.PERCEPTION,
        base_priority=AUDIO_PRIORITY_STT,
        min_scalar_units=128,
        desired_scalar_units=128,
        default_timeout_sec=5.0,
    )
    demand_tts = AudioWorkloadDemand(
        role="tts",
        scheduling_class=SchedulingClass.EXECUTIVE,
        base_priority=AUDIO_PRIORITY_TTS,
        min_scalar_units=128,
        desired_scalar_units=128,
        default_timeout_sec=5.0,
    )

    gate1 = threading.Event()
    gate_tts = threading.Event()
    try:
        # (a) Pre-admission stale STT rejected without ever invoking native engine.
        current_gen = {"listening": 2, "epoch": 1}
        raw_pre = _BlockingNativeStt(text="should-not-run")
        stt_pre = mgr.wrap_stt(
            raw_pre,
            demand=demand_stt,
            session_validator=lambda s: s.listening_generation == current_gen["listening"],
        )
        with pytest.raises(StaleAudioJobError):
            await stt_pre.transcribe(_make_utterance(listening_generation=1))
        assert raw_pre.calls == 0
        assert pool.stale_rejected_jobs == 1

        # (b) Queued STT becomes stale while waiting behind an active job -> aborted pre-dispatch!
        started1 = threading.Event()
        raw_blocker = _BlockingNativeStt(
            text="blocker", started_event=started1, release_event=gate1
        )
        stt_blocker = mgr.wrap_stt(raw_blocker, demand=demand_stt)
        t_block = asyncio.create_task(
            stt_blocker.transcribe(_make_utterance(listening_generation=2))
        )
        assert await asyncio.to_thread(started1.wait, 2.0)

        raw_queued = _BlockingNativeStt(text="stale-while-queued")
        stt_queued = mgr.wrap_stt(
            raw_queued,
            demand=demand_stt,
            session_validator=lambda s: s.listening_generation == current_gen["listening"],
        )
        t_queued = asyncio.create_task(
            stt_queued.transcribe(_make_utterance(listening_generation=2))
        )
        await asyncio.sleep(0.02)
        assert allocator.queue_depth == 1

        # Advance listening_generation while t_queued is waiting, then release blocker!
        current_gen["listening"] = 3
        gate1.set()
        res_block = await t_block
        assert res_block.text == "blocker"
        with pytest.raises(StaleAudioJobError):
            await t_queued
        assert raw_queued.calls == 0
        assert pool.stale_rejected_jobs == 2

        # (c) Mid-native TTS playback_epoch bump -> late PCM discarded after native thread finishes!
        tts_started = threading.Event()
        raw_tts = _BlockingNativeTts(started_event=tts_started, release_event=gate_tts)
        alloc_tts = mgr.wrap_tts(
            raw_tts,
            demand=demand_tts,
            generation_provider=lambda: current_gen["epoch"],
        )
        t_tts = asyncio.create_task(alloc_tts.synthesize_sentence("Stale reply.", voice="af_heart"))
        assert await asyncio.to_thread(tts_started.wait, 2.0)

        # Bump playback_epoch mid-synthesis, then allow native TTS thread to finish!
        current_gen["epoch"] = 2
        gate_tts.set()
        with pytest.raises(StaleAudioJobError):
            await t_tts
        assert len(raw_tts.calls) == 1
        assert pool.late_results_discarded == 1
        assert pool.snapshot_accounting().transient_charged == 0
    finally:
        gate1.set()
        gate_tts.set()
        await mgr.aclose()
        await allocator.aclose()


# ---------------------------------------------------------------------------
# 6. Resident vs Transient Accounting Separation & Budget Enforcement (A-H5)
# ---------------------------------------------------------------------------


async def test_a3_resident_vs_transient_accounting_separated_and_no_double_charge() -> None:
    """
    Static resident model footprints must be tracked separately from transient pool leases,
    validated against device memory envelopes without double-charging resident weights as
    transient scratch or LLM KV.
    """
    allocator = PriorityResourceAllocator(max_queue_depth=16)
    cpu = validate_audio_device_mapping("cpu", 0)
    gpu1 = validate_audio_device_mapping(
        "cuda",
        0,
        env={"CUDA_VISIBLE_DEVICES": "GPU-5070-12g"},
        available_cuda_devices={"GPU-5070-12g": "0000:02:00.0"},
    )
    mgr = AudioResourceManager(
        allocator=allocator,
        pool_configs=(
            AudioDevicePoolConfig(
                device=cpu,
                total_memory_mib=4096,
                transient_pool_capacity=1024,
                worker_count=2,
                perception_reserved_units=1,
                executive_reserved_units=0,
                perception_reserved_scalar=256,
                executive_reserved_scalar=0,
            ),
            AudioDevicePoolConfig(
                device=gpu1,
                total_memory_mib=12288,
                transient_pool_capacity=2048,
                worker_count=2,
                perception_reserved_units=1,
                executive_reserved_units=0,
                perception_reserved_scalar=512,
                executive_reserved_scalar=0,
            ),
        ),
        role_devices={"stt": gpu1, "tts": cpu, "speaker_id": cpu, "tts_fallback": cpu},
    )

    started = threading.Event()
    gate = threading.Event()
    try:
        # CPU model cannot declare VRAM.
        with pytest.raises(ValueError, match="resident_vram_mib"):
            ResidentModelAllocation(
                role="tts",
                model_name="kokoro",
                device=cpu,
                resident_ram_mib=400,
                resident_vram_mib=256,
            )

        mgr.register_resident_model(
            ResidentModelAllocation(
                role="stt",
                model_name="faster-whisper-large-v3-turbo",
                device=gpu1,
                resident_ram_mib=128,
                resident_vram_mib=3200,
            )
        )
        mgr.register_resident_model(
            ResidentModelAllocation(
                role="tts",
                model_name="kokoro-v1",
                device=cpu,
                resident_ram_mib=450,
                resident_vram_mib=0,
            )
        )
        mgr.register_resident_model(
            ResidentModelAllocation(
                role="speaker_id",
                model_name="spectral-v1",
                device=cpu,
                resident_ram_mib=32,
                resident_vram_mib=0,
            )
        )

        # Overflowing resident + transient > total_memory_mib fails closed and rolls back cleanly!
        with pytest.raises(ValueError, match="exceeds device budget"):
            mgr.register_resident_model(
                ResidentModelAllocation(
                    role="tts_fallback",
                    model_name="huge-model",
                    device=gpu1,
                    resident_vram_mib=8000,  # 3200 + 8000 + 2048 = 13248 > 12288
                )
            )
        assert len(mgr.snapshot_accounting().resident_models) == 3

        # Start an active transient STT job on GPU1 (512 MiB transient scratch).
        stt_gpu = mgr.wrap_stt(
            _BlockingNativeStt(text="gpu-stt", started_event=started, release_event=gate),
            demand=AudioWorkloadDemand(
                role="stt",
                scheduling_class=SchedulingClass.PERCEPTION,
                base_priority=AUDIO_PRIORITY_STT,
                min_scalar_units=512,
                desired_scalar_units=512,
                default_timeout_sec=5.0,
            ),
        )
        t_stt = asyncio.create_task(stt_gpu.transcribe(_make_utterance()))
        assert await asyncio.to_thread(started.wait, 2.0)

        acct = mgr.snapshot_accounting()
        gpu_snap = acct.transient_pools[gpu1.stable_device_id]
        cpu_snap = acct.transient_pools[cpu.stable_device_id]

        # Resident weights (3200 MiB VRAM) and transient scratch (512 / 2048 MiB) are strictly
        # separated and NEVER double-charged!
        assert acct.resident_vram_mib_by_device[gpu1.stable_device_id] == 3200
        assert gpu_snap.resident_memory_mib == 3200
        assert gpu_snap.transient_capacity == 2048
        assert gpu_snap.transient_charged == 512
        assert gpu_snap.free_device_headroom_mib == 12288 - 3200 - 2048

        assert acct.resident_ram_mib_by_device[cpu.stable_device_id] == 482
        assert cpu_snap.transient_charged == 0
        assert cpu_snap.free_device_headroom_mib == 4096 - 482 - 1024

        gate.set()
        res = await t_stt
        assert res.text == "gpu-stt"
        assert (
            mgr.snapshot_accounting().transient_pools[gpu1.stable_device_id].transient_charged == 0
        )
    finally:
        gate.set()
        await mgr.aclose()
        await allocator.aclose()


# ---------------------------------------------------------------------------
# 7. Explicit Per-Process Device Mapping Validation & Multi-Device Config
# ---------------------------------------------------------------------------


async def test_a3_device_mapping_validation_and_split_config() -> None:
    """Device mapping must validate explicit CUDA_VISIBLE_DEVICES / PCI bus IDs and fail closed."""
    # Valid CPU
    cpu = validate_audio_device_mapping("cpu", 0)
    assert cpu.stable_device_id == "cpu:0"
    assert cpu.visible_device_id == "cpu:0"

    # Invalid CPU cases
    with pytest.raises(AudioDeviceMappingError):
        validate_audio_device_mapping("cpu", 1)
    with pytest.raises(AudioDeviceMappingError):
        validate_audio_device_mapping("cpu", 0, expected_pci_bus_id="0000:01:00.0")
    with pytest.raises(AudioDeviceMappingError):
        validate_audio_device_mapping("cpu", True)  # type: ignore[arg-type]

    # Fail closed on missing, empty, masked, duplicate, malformed, or out-of-range CUDA mappings.
    for bad_env, idx in (
        ({}, 0),
        ({}, 1),
        ({"CUDA_VISIBLE_DEVICES": ""}, 0),
        ({"CUDA_VISIBLE_DEVICES": "   "}, 0),
        ({"CUDA_VISIBLE_DEVICES": "-1"}, 0),
        ({"CUDA_VISIBLE_DEVICES": "NoDevFiles"}, 0),
        ({"CUDA_VISIBLE_DEVICES": "none"}, 0),
        ({"CUDA_VISIBLE_DEVICES": "0,,1"}, 0),
        ({"CUDA_VISIBLE_DEVICES": "0,0"}, 0),
        ({"CUDA_VISIBLE_DEVICES": "0,1"}, 2),
    ):
        with pytest.raises(AudioDeviceMappingError):
            validate_audio_device_mapping("cuda", idx, env=bad_env)

    # Valid explicit CUDA mapping with UUID + PCI bus ID pinning.
    gpu = validate_audio_device_mapping(
        "cuda",
        1,
        env={"CUDA_VISIBLE_DEVICES": "GPU-4090-aaa,GPU-5070-bbb"},
        expected_visible_id="GPU-5070-bbb",
        expected_pci_bus_id="0000:02:00.0",
        available_cuda_devices={
            "GPU-4090-aaa": "0000:01:00.0",
            "GPU-5070-bbb": "0000:02:00.0",
        },
    )
    assert gpu.device_type == "cuda"
    assert gpu.device_index == 1
    assert gpu.visible_device_id == "GPU-5070-bbb"
    assert gpu.pci_bus_id == "0000:02:00.0"
    assert gpu.stable_device_id == "cuda:0000:02:00.0"

    # Mismatched expected visible_id or PCI bus ID fails closed!
    with pytest.raises(AudioDeviceMappingError):
        validate_audio_device_mapping(
            "cuda",
            0,
            env={"CUDA_VISIBLE_DEVICES": "GPU-4090-aaa"},
            expected_visible_id="GPU-5070-bbb",
        )
    with pytest.raises(AudioDeviceMappingError):
        validate_audio_device_mapping(
            "cuda",
            0,
            env={"CUDA_VISIBLE_DEVICES": "GPU-4090-aaa"},
            expected_pci_bus_id="0000:02:00.0",
            available_cuda_devices={"GPU-4090-aaa": "0000:01:00.0"},
        )

    # Split topology from AudioConfig (STT on CUDA, speaker-ID & TTS on CPU) registers 2 pool pairs.
    allocator = PriorityResourceAllocator(max_queue_depth=32)
    split_cfg = AudioConfig(
        enabled=True,
        stt=AudioSttConfig(device="cuda", device_index=0),
        speaker_id=AudioSpeakerIdConfig(device="cpu", device_index=0),
        tts=AudioTtsConfig(device="cpu", device_index=0),
    )
    mgr = AudioResourceManager.from_audio_config(
        allocator=allocator,
        audio_config=split_cfg,
        env={"CUDA_VISIBLE_DEVICES": "GPU-5070-bbb"},
        available_cuda_devices={"GPU-5070-bbb": "0000:02:00.0"},
    )
    try:
        assert set(mgr.pools.keys()) == {"cuda:0000:02:00.0", "cpu:0"}
        assert mgr.pool_for_role("stt").device.stable_device_id == "cuda:0000:02:00.0"
        assert mgr.pool_for_role("speaker_id").device.stable_device_id == "cpu:0"
        assert mgr.pool_for_role("tts").device.stable_device_id == "cpu:0"
    finally:
        await mgr.aclose()
        await allocator.aclose()


# ---------------------------------------------------------------------------
# 8. Bounded Single-Worker Threads, Sync Wrappers & Wedged Shutdown Safety
# ---------------------------------------------------------------------------


async def test_a3_bounded_worker_threads_sync_methods_and_nonblocking_wedged_shutdown() -> None:
    """
    Verify:
    - Real native engine classes expose sync entry points (`transcribe_sync`, `verify_sync`,
      `synthesize_sentence_sync`).
    - Under 12 concurrent jobs on a 2-worker pool, native work executes strictly on <= 2 dedicated
      `cat-audio-...` worker threads (zero unbounded `asyncio.to_thread` fan-out).
    - `aclose(drain_timeout_sec=...)` returns cleanly without hanging even if a native thread is
      wedged past `drain_timeout_sec`.
    """
    assert callable(getattr(FasterWhisperSttEngine, "transcribe_sync", None))
    assert callable(getattr(SpectralSpeakerVerifier, "verify_sync", None))
    assert callable(getattr(KokoroTtsEngine, "synthesize_sentence_sync", None))
    assert callable(getattr(PiperTtsEngine, "synthesize_sentence_sync", None))

    allocator = PriorityResourceAllocator(max_queue_depth=32)
    cpu = validate_audio_device_mapping("cpu", 0)
    mgr = AudioResourceManager(
        allocator=allocator,
        pool_configs=(
            AudioDevicePoolConfig(
                device=cpu,
                total_memory_mib=2048,
                transient_pool_capacity=512,
                worker_count=2,
                perception_reserved_units=1,
                executive_reserved_units=0,
                perception_reserved_scalar=256,
                executive_reserved_scalar=0,
            ),
        ),
    )
    raw_stt = _BlockingNativeStt(text="bounded-thread-check")
    alloc_stt = mgr.wrap_stt(
        raw_stt,
        demand=AudioWorkloadDemand(
            role="stt",
            scheduling_class=SchedulingClass.PERCEPTION,
            base_priority=AUDIO_PRIORITY_STT,
            min_scalar_units=128,
            desired_scalar_units=128,
            default_timeout_sec=5.0,
        ),
    )
    results = await asyncio.gather(*(alloc_stt.transcribe(_make_utterance()) for _ in range(12)))
    assert len(results) == 12
    unique_threads = set(raw_stt.thread_names)
    assert 1 <= len(unique_threads) <= 2
    assert all(name.startswith("cat-audio-") for name in unique_threads)
    await mgr.aclose()
    await allocator.aclose()

    # Wedged native thread during aclose(drain_timeout_sec=0.05) must not hang shutdown.
    allocator2 = PriorityResourceAllocator(max_queue_depth=16)
    mgr2 = AudioResourceManager(
        allocator=allocator2,
        pool_configs=(
            AudioDevicePoolConfig(
                device=cpu,
                total_memory_mib=2048,
                transient_pool_capacity=512,
                worker_count=1,
                perception_reserved_units=0,
                executive_reserved_units=0,
                perception_reserved_scalar=0,
                executive_reserved_scalar=0,
                release_timeout_sec=0.05,
            ),
        ),
    )
    wedged_started = threading.Event()
    wedged_gate = threading.Event()
    try:
        stt_wedged = mgr2.wrap_stt(
            _BlockingNativeStt(
                text="wedged", started_event=wedged_started, release_event=wedged_gate
            ),
            demand=AudioWorkloadDemand(
                role="stt",
                scheduling_class=SchedulingClass.PERCEPTION,
                base_priority=AUDIO_PRIORITY_STT,
                min_scalar_units=128,
                desired_scalar_units=128,
                default_timeout_sec=5.0,
            ),
        )
        task_w = asyncio.create_task(stt_wedged.transcribe(_make_utterance()))
        assert await asyncio.to_thread(wedged_started.wait, 2.0)
        task_w.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task_w

        t0 = time.perf_counter()
        await mgr2.aclose(drain_timeout_sec=0.05)
        assert (time.perf_counter() - t0) < 0.5
    finally:
        wedged_gate.set()
        await allocator2.aclose()


# ---------------------------------------------------------------------------
# 9. End-to-End CognitiveEngine + AudioRoomAdapter + AudioOutputSink on A3
# ---------------------------------------------------------------------------


def _make_full_audio_cfg(
    *,
    speaker_timeout_sec: float = 0.5,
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
        ),
        stt=AudioSttConfig(device="cpu", device_index=0, timeout_sec=5.0),
        speaker_id=AudioSpeakerIdConfig(
            enabled=True,
            device="cpu",
            device_index=0,
            match_threshold=0.72,
            min_margin=0.08,
            min_audio_ms=800,
            max_confidence_cap=0.85,
            timeout_sec=speaker_timeout_sec,
        ),
        tts=AudioTtsConfig(
            engine="kokoro",
            fallback_engine="piper",
            voice="af_heart",
            device="cpu",
            device_index=0,
            sample_rate_hz=24000,
            max_queued_sentences=16,
            timeout_sec=5.0,
        ),
        aec=AudioAecConfig(
            mode="auto",
            require_verified_aec_for_duplex=True,
            min_echo_rejection_db=12.0,
        ),
        room_policy=AudioRoomPolicyConfig(
            physical_audience_unverified=True,
            default_capture_policy=CapturePolicy.NO_STORE,
            allow_ambient_persistence=False,
            finalized_speech_only=True,
        ),
        allocator=AudioAllocatorConfig(),
    )


async def test_a3_end_to_end_room_adapter_and_output_sink_on_engine_allocator(
    tmp_path: Path,
) -> None:
    """
    Full integration over `CognitiveEngine.inference_queue.allocator`:
    1. Speech -> allocator-admitted native STT (`PERCEPTION`) + `SpectralSpeakerVerifier` (`WORKER`)
       -> CognitiveEngine LLM turn -> allocator-admitted finalized TTS (`EXECUTIVE`) -> audible PCM.
    2. Speaker-ID native hang exceeding `timeout_sec` fails closed to unknown speaker while STT,
       LLM reply, and TTS succeed cleanly, then late native speaker-ID result is discarded.
    3. Mid-TTS playback epoch invalidation discards stale PCM cleanly with `primary_failures == 0`.
    """
    base_cfg = load_config("config")
    audio_cfg = _make_full_audio_cfg(speaker_timeout_sec=0.08)
    app_cfg = base_cfg.model_copy(update={"audio": audio_cfg})

    harness = _SlotRoutedMockHarness(
        slot0=[
            {"json": _stage2(topic_summary="Room greeting", intent="question")},
            {"json": _stage2(topic_summary="Room follow-up", intent="question")},
        ],
        slot1=[
            {
                "json": {
                    "stance": "respond",
                    "streamable_reply": "Hello living room!",
                }
            },
            {
                "json": {
                    "stance": "respond",
                    "streamable_reply": "Still here to help.",
                }
            },
        ],
    )
    client = harness.client

    async with (
        CognitiveEngine(
            db_path=tmp_path / "a3_e2e.db",
            config=app_cfg,
            llama_client=client,
            enable_background_consolidation=False,
        ) as engine,
        VoiceTemplateStore(tmp_path / "a3_voices.db") as tpl_store,
    ):
        # Attach A3 AudioResourceManager directly onto CognitiveEngine's shared allocator!
        mgr = AudioResourceManager.from_audio_config(
            allocator=engine.inference_queue.allocator,
            audio_config=audio_cfg,
        )
        try:
            clock = FakeAudioClock(start_mono=100.0)
            cap_dev = FakeAudioCaptureDevice(sample_rate_hz=16000, block_samples=512, clock=clock)
            out_dev = FakeAudioOutputDevice(sample_rate_hz=16000, block_samples=512, clock=clock)
            seam = RealtimeAudioSeam(
                config=audio_cfg,
                capture_device=cap_dev,
                output_device=out_dev,
                bus=engine.bus,
                output_coordinator=engine.output,
                vad=EnergyVadEngine(),
                clock=clock,
            )

            # Enroll owner spectral voiceprint so normal turn matches via real `SpectralSpeakerVerifier`.
            owner_pcm = make_sine_pcm16(16000, sample_rate_hz=16000, freq_hz=440.0, amplitude=12000)
            raw_spectral = SpectralSpeakerVerifier(audio_cfg.speaker_id)
            emb = raw_spectral.extract_embedding(owner_pcm, sample_rate_hz=16000)
            await tpl_store.enroll(
                person_id="alice",
                embedding=emb,
                embedding_model=raw_spectral.embedding_model,
                enrolled_by="alice",
                cognitive_store=engine.store,
            )

            alloc_stt = mgr.wrap_stt(
                _BlockingNativeStt(text="Hey Cat, say hello!"),
                session_validator=lambda s: (
                    s.listening_generation == seam.listening_generation
                    and s.device_generation == seam.device_generation
                    and seam.listening_mode != "muted"
                ),
            )
            alloc_spk = mgr.wrap_speaker_verifier(raw_spectral)
            raw_tts = _BlockingNativeTts(sample_rate_hz=24000)
            alloc_tts = mgr.wrap_tts(
                raw_tts,
                generation_provider=lambda: seam.playback_ring.active_epoch,
                is_valid=lambda: seam.listening_mode != "muted",
                stream_id=AUDIO_ROOM,
            )

            sink = AudioOutputSink(
                seam=seam,
                output_coordinator=engine.output,
                tts_config=audio_cfg.tts,
                primary_tts=alloc_tts,
                fallback_tts=mgr.wrap_tts(MockTtsEngine(), role="tts_fallback"),
            )
            adapter = AudioRoomAdapter(
                engine=engine,
                seam=seam,
                stt=alloc_stt,
                output_sink=sink,
                speaker_verifier=alloc_spk,
                template_store=tpl_store,
                clock=clock,
            )

            # Background pump that drains FakeAudioOutputDevice blocks while playback is active.
            stop_pump = asyncio.Event()

            async def _output_pump() -> None:
                while not stop_pump.is_set():
                    if seam.playback_ring.is_playing:
                        out_dev.step(1)
                        sink.poll_playback_events()
                    await asyncio.sleep(0.002)

            pump_task = asyncio.create_task(_output_pump())
            try:
                await adapter.start(run_consumer_loop=False, run_utterance_loop=False)

                # Scenario 1: Normal end-to-end turn over shared allocator (STT + Spectral + LLM + TTS).
                u1 = _make_utterance(
                    adapter_session_id=seam.adapter_session_id,
                    device_generation=seam.device_generation,
                    listening_generation=seam.listening_generation,
                    duration_ms=1000,
                    freq_hz=440.0,
                )
                action1 = await adapter.process_utterance(u1)
                assert action1 is not None
                assert action1.target_modality == Modality.AUDIO
                assert "Hello living room!" in (action1.text or "")
                assert len(sink.delivered_history) == 1
                assert raw_tts.calls == ["Hello living room!"]
                assert adapter.processed_percepts == 1
                assert adapter.speaker_id_timeouts == 0

                pool = mgr.pool_for_role("stt")
                assert pool.completed_jobs >= 3  # STT + speaker_id + TTS
                assert pool.snapshot_accounting().transient_charged == 0

                # Scenario 2: Swap in a hanging native speaker verifier; verify timeout fails closed
                # to unknown speaker while STT + LLM + TTS STILL complete cleanly!
                spk_started = threading.Event()
                spk_gate = threading.Event()
                adapter._speaker_verifier = mgr.wrap_speaker_verifier(
                    _BlockingNativeSpeakerVerifier(
                        started_event=spk_started, release_event=spk_gate
                    )
                )
                u2 = _make_utterance(
                    adapter_session_id=seam.adapter_session_id,
                    device_generation=seam.device_generation,
                    listening_generation=seam.listening_generation,
                    duration_ms=1000,
                    freq_hz=440.0,
                )
                try:
                    action2 = await adapter.process_utterance(u2)
                    assert action2 is not None
                    assert "Still here to help." in (action2.text or "")
                    assert adapter.speaker_id_timeouts == 1
                    assert len(sink.delivered_history) == 2
                finally:
                    spk_gate.set()
                assert await pool.wait_pending_releases(timeout_sec=2.0)
                assert pool.late_results_discarded >= 1

                # Scenario 3: Mid-synthesis playback epoch invalidation -> AllocatedTtsEngine discards
                # late PCM & raises StaleAudioJobError, AudioOutputSink reports interrupted with 0
                # primary failures and zero audio emitted for the revoked ticket!
                tts_started = threading.Event()
                tts_gate = threading.Event()
                revoked_tts = mgr.wrap_tts(
                    _BlockingNativeTts(
                        sample_rate_hz=24000, started_event=tts_started, release_event=tts_gate
                    ),
                    generation_provider=lambda: seam.playback_ring.active_epoch,
                    is_valid=lambda: seam.listening_mode != "muted",
                    stream_id=AUDIO_ROOM,
                )
                sink._primary_tts = revoked_tts
                sink._fallback_tts = None
                emitted_before = len(out_dev.emitted_blocks)
                try:
                    from cat_ai.schemas.common import InformationLabel

                    emit_task = asyncio.create_task(
                        engine.output.emit(
                            trace_id=uuid4(),
                            goal_id=uuid4(),
                            target_stream_id=AUDIO_ROOM,
                            text="This revoked speech must never play.",
                            modality=Modality.AUDIO,
                            label=InformationLabel(
                                visibility_constraints=("public",),
                                capture_policy=CapturePolicy.NO_STORE,
                                provenance="self_output",
                            ),
                            allowed_scopes=(f"stream:{AUDIO_ROOM}", "public"),
                        )
                    )
                    assert await asyncio.to_thread(tts_started.wait, 2.0)
                    # Bump playback epoch mid-synthesis!
                    engine.output.invalidate_playback_epoch(AUDIO_ROOM, reason="barge_in")
                    tts_gate.set()
                    emitted_action = await emit_task
                    assert emitted_action is None
                    assert sink.primary_failures == 0
                    assert len(out_dev.emitted_blocks) == emitted_before
                finally:
                    tts_gate.set()

                assert pool.snapshot_accounting().transient_charged == 0
            finally:
                stop_pump.set()
                await pump_task
                await adapter.stop()
        finally:
            await mgr.aclose()


async def test_a3_async_mock_engine_wrapper_and_pre_start_cancellation() -> None:
    """Async mock engines also run through PriorityResourceAllocator with timeout & staleness."""
    allocator = PriorityResourceAllocator(max_queue_depth=16)
    cpu = validate_audio_device_mapping("cpu", 0)
    mgr = AudioResourceManager(
        allocator=allocator,
        pool_configs=(
            AudioDevicePoolConfig(
                device=cpu,
                total_memory_mib=2048,
                transient_pool_capacity=512,
                worker_count=2,
                perception_reserved_units=1,
                executive_reserved_units=0,
                perception_reserved_scalar=256,
                executive_reserved_scalar=0,
            ),
        ),
    )
    pool = mgr.pool_for_device(cpu)
    try:
        valid_flag = {"ok": True}
        mock_stt = MockSttEngine(responses=["Hey Cat, check async wrap."], delay_sec=0.02)
        alloc_stt = mgr.wrap_stt(mock_stt, session_validator=lambda _s: valid_flag["ok"])
        res = await alloc_stt.transcribe(_make_utterance())
        assert res.text == "Hey Cat, check async wrap."
        assert pool.completed_jobs == 1
        assert pool.snapshot_accounting().transient_charged == 0

        # Async engine becomes stale mid-execution -> late result discarded!
        slow_stt = MockSttEngine(responses=["late-async"], delay_sec=0.05)
        alloc_slow = mgr.wrap_stt(slow_stt, session_validator=lambda _s: valid_flag["ok"])
        t = asyncio.create_task(alloc_slow.transcribe(_make_utterance()))
        await asyncio.sleep(0.01)
        valid_flag["ok"] = False
        with pytest.raises(StaleAudioJobError):
            await t
        assert pool.late_results_discarded == 1
        assert pool.snapshot_accounting().transient_charged == 0
    finally:
        await mgr.aclose()
        await allocator.aclose()


def test_a3_config_yaml_loads_allocator_defaults() -> None:
    """config/audio.yaml loads cleanly with A3 allocator invariants validated."""
    cfg = load_config("config")
    assert cfg.audio.allocator.worker_count == 3
    assert cfg.audio.allocator.total_memory_mib == 4096
    assert cfg.audio.allocator.transient_pool_capacity == 1024
    assert cfg.audio.allocator.perception_reserved_units == 1
    assert cfg.audio.allocator.executive_reserved_units == 1

    # Invalid reserve/capacity configs fail closed via Pydantic validation.
    with pytest.raises(ValueError, match="transient_pool_capacity"):
        AudioAllocatorConfig(total_memory_mib=512, transient_pool_capacity=1024)
    with pytest.raises(ValueError, match="worker_count"):
        AudioAllocatorConfig(
            worker_count=1, perception_reserved_units=1, executive_reserved_units=1
        )
    with pytest.raises(ValueError, match="transient_pool_capacity"):
        AudioAllocatorConfig(
            transient_pool_capacity=256,
            perception_reserved_scalar=200,
            executive_reserved_scalar=100,
        )


# ---------------------------------------------------------------------------
# 10. Pre-Commit Review Regression Tests (#1–#8)
# ---------------------------------------------------------------------------


async def test_a3_review_aclose_zero_drain_never_orphans_active_lease() -> None:
    """
    #1: Calling `aclose(drain_timeout_sec=0.0)` immediately after cancelling a wedged native job
    must transition the lease out of `active_leases` into `quarantined` (never orphaned `active`).
    """
    allocator = PriorityResourceAllocator(max_queue_depth=16)
    cpu = validate_audio_device_mapping("cpu", 0)
    mgr = AudioResourceManager(
        allocator=allocator,
        pool_configs=(
            AudioDevicePoolConfig(
                device=cpu,
                total_memory_mib=2048,
                transient_pool_capacity=512,
                worker_count=1,
                perception_reserved_units=0,
                executive_reserved_units=0,
                perception_reserved_scalar=0,
                executive_reserved_scalar=0,
                release_timeout_sec=5.0,
            ),
        ),
    )
    pool = mgr.pool_for_device(cpu)
    started = threading.Event()
    wedged_gate = threading.Event()
    demand = AudioWorkloadDemand(
        role="stt",
        scheduling_class=SchedulingClass.PERCEPTION,
        base_priority=AUDIO_PRIORITY_STT,
        min_scalar_units=128,
        desired_scalar_units=128,
        default_timeout_sec=5.0,
    )
    try:
        stt = mgr.wrap_stt(
            _BlockingNativeStt(text="wedged-0", started_event=started, release_event=wedged_gate),
            demand=demand,
        )
        t = asyncio.create_task(stt.transcribe(_make_utterance()))
        assert await asyncio.to_thread(started.wait, 2.0)

        t.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t

        # Immediately invoke aclose(drain_timeout_sec=0.0) with zero prior sleep!
        t0 = time.perf_counter()
        await mgr.aclose(drain_timeout_sec=0.0)
        assert (time.perf_counter() - t0) < 0.5

        # Lease MUST NOT be orphaned in active_leases; wedged unit MUST be quarantined with charge!
        assert allocator.active_leases == {}
        acct = pool.snapshot_accounting()
        assert acct.quarantined_units == (pool.unit_ids[0],)
        assert acct.unit_states[pool.unit_ids[0]] == "quarantined"
        assert acct.transient_charged == 128
    finally:
        wedged_gate.set()
        await allocator.aclose()


async def test_a3_review_reserve_feasibility_and_scalar_unit_enforcement() -> None:
    """
    #2 & #5: Shared-pool reserve infeasibility (`worker_count == perception + executive` or zero
    remaining scalar for enabled speaker_id/TTS) and non-`mib` scalar unit names fail fast.
    """
    # Non-"mib" scalar_unit_name rejected in both config and pool spec (#5).
    with pytest.raises(ValueError):
        AudioAllocatorConfig(scalar_unit_name="MiB")  # type: ignore[arg-type]
    cpu = validate_audio_device_mapping("cpu", 0)
    with pytest.raises(ValueError):
        AudioDevicePoolConfig(device=cpu, scalar_unit_name="budget_units")  # type: ignore[arg-type]

    # worker_count == perception + executive fails fast when speaker_id is enabled (#2).
    with pytest.raises(ValueError, match="Speaker verification"):
        AudioConfig(
            enabled=True,
            speaker_id=AudioSpeakerIdConfig(enabled=True),
            allocator=AudioAllocatorConfig(
                worker_count=2,
                perception_reserved_units=1,
                executive_reserved_units=1,
            ),
        )
    # Scalar reserves exhausting transient capacity fails fast when speaker_id is enabled (#2).
    with pytest.raises(ValueError, match="Speaker verification demand"):
        AudioConfig(
            enabled=True,
            speaker_id=AudioSpeakerIdConfig(enabled=True),
            allocator=AudioAllocatorConfig(
                worker_count=3,
                transient_pool_capacity=640,
                perception_reserved_scalar=384,
                executive_reserved_scalar=256,
            ),
        )
    # Allowed when speaker_id is disabled!
    cfg_no_spk = AudioConfig(
        enabled=True,
        speaker_id=AudioSpeakerIdConfig(enabled=False),
        allocator=AudioAllocatorConfig(
            worker_count=2,
            perception_reserved_units=1,
            executive_reserved_units=1,
        ),
    )
    assert cfg_no_spk.speaker_id.enabled is False

    # Single-role STT-only GPU pool with worker_count=1, perception_reserved_units=1 is valid!
    allocator = PriorityResourceAllocator(max_queue_depth=16)
    gpu = validate_audio_device_mapping("cuda", 0, env={"CUDA_VISIBLE_DEVICES": "GPU-5070-single"})
    mgr_ok = AudioResourceManager(
        allocator=allocator,
        pool_configs=(
            AudioDevicePoolConfig(
                device=gpu,
                total_memory_mib=12288,
                transient_pool_capacity=1024,
                worker_count=1,
                perception_reserved_units=1,
                executive_reserved_units=0,
                perception_reserved_scalar=512,
                executive_reserved_scalar=0,
            ),
        ),
        role_devices={"stt": gpu},
    )
    await mgr_ok.aclose()
    await allocator.aclose()

    # Infeasible speaker_id mapped onto a 2-worker (1+1) pool fails fast in AudioResourceManager!
    allocator2 = PriorityResourceAllocator(max_queue_depth=16)
    with pytest.raises(ValueError, match="0 feasible units"):
        AudioResourceManager(
            allocator=allocator2,
            pool_configs=(
                AudioDevicePoolConfig(
                    device=cpu,
                    total_memory_mib=4096,
                    transient_pool_capacity=1024,
                    worker_count=2,
                    perception_reserved_units=1,
                    executive_reserved_units=1,
                    perception_reserved_scalar=256,
                    executive_reserved_scalar=256,
                ),
            ),
            role_devices={"stt": cpu, "tts": cpu, "speaker_id": cpu},
        )
    await allocator2.aclose()


async def test_a3_review_run_async_holds_unit_during_cleanup_and_require_native_sync() -> None:
    """
    #3: `run_async` tracks `work_task` completion per unit so a cancelled coroutine still executing
    cleanup keeps the unit in `releasing` until it exits; `require_native_sync=True` rejects mocks.
    """
    allocator = PriorityResourceAllocator(max_queue_depth=16)
    cpu = validate_audio_device_mapping("cpu", 0)
    mgr = AudioResourceManager(
        allocator=allocator,
        pool_configs=(
            AudioDevicePoolConfig(
                device=cpu,
                total_memory_mib=2048,
                transient_pool_capacity=512,
                worker_count=1,
                perception_reserved_units=0,
                executive_reserved_units=0,
                perception_reserved_scalar=0,
                executive_reserved_scalar=0,
                release_timeout_sec=5.0,
            ),
        ),
    )
    pool = mgr.pool_for_device(cpu)
    demand = AudioWorkloadDemand(
        role="stt",
        scheduling_class=SchedulingClass.PERCEPTION,
        base_priority=AUDIO_PRIORITY_STT,
        min_scalar_units=128,
        desired_scalar_units=128,
        default_timeout_sec=5.0,
    )
    cleanup_started = asyncio.Event()
    cleanup_release = asyncio.Event()

    class _SlowCleanupAsyncStt:
        async def transcribe(self, session: UtteranceSession) -> SttTranscript:
            try:
                await asyncio.sleep(10.0)
            finally:
                cleanup_started.set()
                await cleanup_release.wait()
            return SttTranscript(utterance_id=session.utterance_id, text="never")

    try:
        # require_native_sync=True fails closed for async-only engines.
        with pytest.raises(TypeError, match="transcribe_sync"):
            mgr.wrap_stt(MockSttEngine(), require_native_sync=True)
        assert mgr.wrap_stt(_BlockingNativeStt(), require_native_sync=True) is not None

        alloc_async = mgr.wrap_stt(_SlowCleanupAsyncStt(), demand=demand)
        t1 = asyncio.create_task(alloc_async.transcribe(_make_utterance()))
        await asyncio.sleep(0.02)

        t1.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t1
        await asyncio.wait_for(cleanup_started.wait(), timeout=1.0)
        await asyncio.sleep(0.02)

        # Unit MUST remain in `releasing` with scalar charged while async finally cleanup runs!
        uid = pool.unit_ids[0]
        snap = allocator.snapshot_state()
        assert snap["unit_pools"][pool.unit_pool_id]["units"][uid]["state"] == "releasing"
        assert snap["scalar_pools"][pool.scalar_pool_id]["total_charged"] == 128

        # Competing job stays queued until cleanup finishes!
        t2 = asyncio.create_task(
            mgr.wrap_stt(_BlockingNativeStt(text="after-cleanup"), demand=demand).transcribe(
                _make_utterance()
            )
        )
        await asyncio.sleep(0.03)
        assert not t2.done()

        cleanup_release.set()
        res2 = await asyncio.wait_for(t2, timeout=2.0)
        assert res2.text == "after-cleanup"
        assert await pool.wait_pending_releases(timeout_sec=2.0)
        assert pool.snapshot_accounting().transient_charged == 0
    finally:
        cleanup_release.set()
        await mgr.aclose()
        await allocator.aclose()


async def test_a3_review_mapping_fallback_resident_overwrite_disabled_role_and_native_timeout() -> (
    None
):
    """
    #4, #6, #7, #8:
    - Multi-GPU Mapping probe without CUDA_VISIBLE_DEVICES fails closed (#6); single-GPU Mapping
      and ordered Sequence probes work deterministically.
    - Re-registering a resident role on a second device fails until unregistered (#7), and
      `total_resident_ram_mib` / `total_resident_vram_mib` include CUDA host RAM.
    - `speaker_id.enabled=False` fails closed with KeyError on `pool_for_role('speaker_id')` (#8).
    - An internal `TimeoutError` raised inside native `fn()` does not double-count `timed_out_jobs`
      or `late_results_discarded`.
    """
    # #6: Multi-GPU Mapping probe without CUDA_VISIBLE_DEVICES fails closed!
    with pytest.raises(AudioDeviceMappingError, match="Multi-GPU Mapping probe"):
        validate_audio_device_mapping(
            "cuda",
            0,
            env={},
            require_explicit_cuda_mapping=False,
            available_cuda_devices={"GPU-0": "0000:01:00.0", "GPU-1": "0000:02:00.0"},
        )
    # Single-GPU Mapping probe is unambiguous.
    single_gpu = validate_audio_device_mapping(
        "cuda",
        0,
        env={},
        require_explicit_cuda_mapping=False,
        available_cuda_devices={"GPU-5070": "0000:02:00.0"},
    )
    assert single_gpu.stable_device_id == "cuda:0000:02:00.0"
    # Ordered Sequence probe honors device_index cleanly.
    seq_gpu = validate_audio_device_mapping(
        "cuda",
        1,
        env={},
        require_explicit_cuda_mapping=False,
        available_cuda_devices=("GPU-4090", "GPU-5070"),
    )
    assert seq_gpu.visible_device_id == "GPU-5070"

    # #7 & #8: split config with speaker_id disabled + cross-device resident overwrite rejection.
    allocator = PriorityResourceAllocator(max_queue_depth=16)
    cfg = AudioConfig(
        enabled=True,
        stt=AudioSttConfig(device="cuda", device_index=0),
        speaker_id=AudioSpeakerIdConfig(enabled=False, device="cpu", device_index=0),
        tts=AudioTtsConfig(device="cpu", device_index=0),
    )
    mgr = AudioResourceManager.from_audio_config(
        allocator=allocator,
        audio_config=cfg,
        env={"CUDA_VISIBLE_DEVICES": "GPU-5070"},
        available_cuda_devices={"GPU-5070": "0000:02:00.0"},
    )
    try:
        # #8: Disabled role raises KeyError rather than silently returning the first (CUDA) pool!
        with pytest.raises(KeyError, match="speaker_id"):
            mgr.pool_for_role("speaker_id")

        cpu = mgr.pool_for_role("tts").device
        gpu = mgr.pool_for_role("stt").device
        mgr.register_resident_model(
            ResidentModelAllocation(
                role="stt",
                model_name="whisper-gpu",
                device=gpu,
                resident_ram_mib=150,
                resident_vram_mib=2500,
            )
        )
        # #7: Re-registering "stt" on cpu without unregistering gpu raises ValueError!
        with pytest.raises(ValueError, match="unregister_resident_model"):
            mgr.register_resident_model(
                ResidentModelAllocation(
                    role="stt",
                    model_name="whisper-cpu",
                    device=cpu,
                    resident_ram_mib=600,
                )
            )
        acct = mgr.snapshot_accounting()
        assert acct.total_resident_ram_mib == 150
        assert acct.total_resident_vram_mib == 2500

        # Explicit unregister allows device migration cleanly.
        mgr.unregister_resident_model("stt")
        mgr.register_resident_model(
            ResidentModelAllocation(
                role="stt",
                model_name="whisper-cpu",
                device=cpu,
                resident_ram_mib=600,
            )
        )
        acct2 = mgr.snapshot_accounting()
        assert acct2.total_resident_ram_mib == 600
        assert acct2.total_resident_vram_mib == 0

        # Internal TimeoutError raised by native fn() must not miscount timeout/discard counters.
        class _RaisingNativeStt:
            def transcribe_sync(self, session: UtteranceSession) -> SttTranscript:
                _ = session
                raise TimeoutError("internal backend socket timeout")

            async def transcribe(self, session: UtteranceSession) -> SttTranscript:
                raise AssertionError("should call transcribe_sync")

        pool = mgr.pool_for_role("stt")
        alloc_raising = mgr.wrap_stt(_RaisingNativeStt())
        with pytest.raises(TimeoutError, match="internal backend socket timeout"):
            await alloc_raising.transcribe(_make_utterance())
        assert pool.timed_out_jobs == 0
        assert pool.late_results_discarded == 0
        assert pool.snapshot_accounting().transient_charged == 0
    finally:
        await mgr.aclose()
        await allocator.aclose()

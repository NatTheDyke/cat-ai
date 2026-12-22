"""
Phase 3.3 Milestone A2 — End-to-End CPU/Mock Audio Loop Integration & Security Tests.

Verifies every A2 exit gate from `audio_pipeline_plan.md` & `audio_pipeline_architecture_review.md`:
- `VoiceTemplateStore` & `cat-ai-voice-enroll` CLI: admin-only OWNER enrollment/revocation,
  `0o600` file permissions, redacted repr/metadata, zero raw WAV/PCM stored, secure wipe on revoke.
- `SpectralSpeakerVerifier`: deterministic speaker matching, per-person top-2 margin grouping,
  and fail-closed rejection on short (<800 ms), discontinuous, truncated, or mixed/overlapping audio.
- Full end-to-end loop: synthetic PCM -> `FakeAudioCaptureDevice` -> `RealtimeAudioSeam` ->
  `AudioRoomAdapter` (parallel STT + speaker attribution) -> `CognitiveEngine` -> finalized-only
  `AudioOutputSink` (sentence-streamed post-validation) -> `FakeAudioOutputDevice`, with zero
  raw PCM in SQLite/WAL/traces and silent-bystander protection (`physical_audience_unverified=True`).
- `A-C4`: Early ungrounded tool claim replaced by validated fallback is NEVER synthesized or spoken.
- `A-C3` & `P8`: Purge fence / audience-revision change / mute mid-synthesis produces zero audible
  leak; duplicate identical text & overlapping turns preserve distinct `playback_id`s without
  sentence interleaving; primary -> fallback TTS failover; device fault leaves reminders `DUE`
  (or triggers text fallback when registered); reminder is marked `DELIVERED` only after final
  device block completes.
- `A-H4`: Multi-signal Whisper silence-artifact filtering, speaker-ID timeout failing closed
  without starving STT, original `captured_at_wall` timestamp preservation, and ambient chatter
  rate limiting while wake-addressed speech still flows.
"""

from __future__ import annotations

import asyncio
import json
import os
import stat
import wave
from pathlib import Path
from uuid import uuid4

import numpy as np
import pytest

from cat_ai.audio import (
    AudioOutputSink,
    AudioRoomAdapter,
    FakeAudioCaptureDevice,
    FakeAudioClock,
    FakeAudioOutputDevice,
    MockSpeakerVerifier,
    MockSttEngine,
    MockTtsEngine,
    RealtimeAudioSeam,
    SpectralSpeakerVerifier,
    SttTranscript,
    VoiceTemplateStore,
)
from cat_ai.audio.enrollment import cli_main as enroll_cli_main
from cat_ai.audio.types import UtteranceSession
from cat_ai.config import AudioSpeakerIdConfig, load_config
from cat_ai.memory.sqlite_store import SqliteCognitiveStore
from cat_ai.perception.identity import AUDIO_CHANNEL
from cat_ai.runtime.engine import CognitiveEngine
from cat_ai.schemas.common import (
    CapturePolicy,
    InformationLabel,
    PermissionTier,
    ReminderDeliveryState,
    utc_now,
)
from cat_ai.schemas.executive import OutgoingAction
from test_phase2_acceptance import _SlotRoutedMockHarness, _stage2

AUDIO_ROOM = "room:living_room"


def _make_voice_pcm16(
    duration_ms: int,
    *,
    fundamental_hz: float,
    sample_rate_hz: int = 16000,
    amplitude: int = 9000,
) -> bytes:
    """Create a rich harmonic synthetic voice waveform distinct across fundamental frequencies."""
    n_samples = round((sample_rate_hz * duration_ms) / 1000.0)
    t = np.arange(n_samples, dtype=np.float64) / float(sample_rate_hz)
    sig = (
        0.55 * np.sin(2.0 * np.pi * fundamental_hz * t)
        + 0.30 * np.sin(2.0 * np.pi * (2.0 * fundamental_hz) * t)
        + 0.15 * np.sin(2.0 * np.pi * (3.0 * fundamental_hz) * t)
    )
    arr = np.round(amplitude * sig).astype("<i2")
    return arr.tobytes()


def _write_wav(path: Path, pcm16: bytes, *, sample_rate_hz: int = 16000) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate_hz)
        wf.writeframes(pcm16)


def _make_engine(
    tmp_path: Path,
    harness: _SlotRoutedMockHarness,
    *,
    db_name: str = "a2.db",
    speaker_timeout_sec: float = 5.0,
) -> CognitiveEngine:
    cfg = load_config("config")
    cfg = cfg.model_copy(
        update={
            "audio": cfg.audio.model_copy(
                update={
                    "enabled": True,
                    "stream_id": AUDIO_ROOM,
                    "speaker_id": cfg.audio.speaker_id.model_copy(
                        update={"timeout_sec": speaker_timeout_sec}
                    ),
                }
            )
        }
    )
    return CognitiveEngine(
        db_path=tmp_path / db_name,
        config=cfg,
        llama_client=harness.client,
    )


async def _drive_output_until_done(
    out_dev: FakeAudioOutputDevice,
    task: asyncio.Task[object],
    *,
    max_blocks: int = 80,
) -> object:
    """Step `FakeAudioOutputDevice` deterministically until `task` resolves."""
    for _ in range(max_blocks):
        if task.done():
            break
        out_dev.step(1)
        await asyncio.sleep(0.002)
    return await asyncio.wait_for(task, timeout=2.0)


# ---------------------------------------------------------------------------
# 1. Admin Voiceprint Enrollment Store & `cat-ai-voice-enroll` CLI (A-C1)
# ---------------------------------------------------------------------------


async def test_a2_voice_template_store_admin_controls_permissions_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cog_db = tmp_path / "cog.db"
    tpl_db = tmp_path / "voice_templates.db"
    alice_pcm = _make_voice_pcm16(1200, fundamental_hz=260.0)
    wav_path = tmp_path / "alice_enroll.wav"
    _write_wav(wav_path, alice_pcm)

    async with SqliteCognitiveStore(cog_db) as cog_store:
        await cog_store.upsert_person(
            person_id="alice", display_name="Alice", permission_tier=PermissionTier.OWNER
        )
        await cog_store.upsert_person(
            person_id="bob", display_name="Bob", permission_tier=PermissionTier.HOUSEHOLD
        )
        verifier = SpectralSpeakerVerifier()
        emb = verifier.extract_embedding(alice_pcm)

        async with VoiceTemplateStore(tpl_db) as vstore:
            # Non-OWNER actor (Bob = HOUSEHOLD) MUST be refused enrollment!
            with pytest.raises(PermissionError):
                await vstore.enroll(
                    person_id="alice",
                    embedding=emb,
                    enrolled_by="bob",
                    cognitive_store=cog_store,
                )

            # OWNER actor (Alice) enrolls cleanly -> 0o600 permissions, redacted repr, local_audio binding.
            tpl = await vstore.enroll(
                person_id="alice",
                embedding=emb,
                enrolled_by="alice",
                cognitive_store=cog_store,
            )
            assert tpl.template_version == 1
            assert tpl.active is True
            assert "<redacted 32-d>" in repr(tpl)
            assert str(tpl.normalized_embedding[0]) not in repr(tpl)

            mode = stat.S_IMODE(os.stat(tpl_db).st_mode)
            assert mode == 0o600

            bound = await cog_store.find_person_by_channel_external_id(
                AUDIO_CHANNEL, tpl.voiceprint_id
            )
            assert bound is not None and bound[0].person_id == "alice"

            # Raw PCM bytes must NEVER appear in voice_templates.db!
            raw_db_bytes = tpl_db.read_bytes()
            assert alice_pcm[:64] not in raw_db_bytes

            # Non-OWNER cannot revoke; OWNER revokes, wipes blob, and removes local_audio binding.
            with pytest.raises(PermissionError):
                await vstore.revoke(
                    revoked_by="bob",
                    voiceprint_id=tpl.voiceprint_id,
                    cognitive_store=cog_store,
                )
            revoked = await vstore.revoke(
                revoked_by="alice",
                voiceprint_id=tpl.voiceprint_id,
                cognitive_store=cog_store,
            )
            assert revoked == 1
            assert await vstore.list_active_templates() == []
            assert (
                await cog_store.find_person_by_channel_external_id(AUDIO_CHANNEL, tpl.voiceprint_id)
                is None
            )

    # Exercise `cat-ai-voice-enroll` CLI subcommands (enroll -> list -> revoke).
    rc_enroll = await asyncio.to_thread(
        enroll_cli_main,
        [
            "enroll",
            "--templates-db",
            str(tpl_db),
            "--db",
            str(cog_db),
            "--person-id",
            "alice",
            "--enrolled-by",
            "alice",
            "--wav",
            str(wav_path),
        ],
    )
    assert rc_enroll == 0
    out_enroll = json.loads(capsys.readouterr().out)
    assert out_enroll["status"] == "enrolled"
    assert out_enroll["raw_audio_persisted"] is False
    vp_id = out_enroll["voiceprint_id"]

    rc_list = await asyncio.to_thread(enroll_cli_main, ["list", "--templates-db", str(tpl_db)])
    assert rc_list == 0
    listed = json.loads(capsys.readouterr().out)
    assert len(listed) == 1
    assert listed[0]["voiceprint_id"] == vp_id
    assert "normalized_embedding" not in listed[0]

    rc_rev = await asyncio.to_thread(
        enroll_cli_main,
        [
            "revoke",
            "--templates-db",
            str(tpl_db),
            "--db",
            str(cog_db),
            "--revoked-by",
            "alice",
            "--voiceprint-id",
            vp_id,
        ],
    )
    assert rc_rev == 0
    out_rev = json.loads(capsys.readouterr().out)
    assert out_rev["revoked_count"] == 1


# ---------------------------------------------------------------------------
# 2. SpectralSpeakerVerifier: Margin, Short, Discontinuous & Overlap Rejection
# ---------------------------------------------------------------------------


async def test_a2_spectral_verifier_rejects_short_discontinuous_and_mixed_speakers(
    tmp_path: Path,
) -> None:
    alice_pcm = _make_voice_pcm16(1200, fundamental_hz=240.0)
    bob_pcm = _make_voice_pcm16(1200, fundamental_hz=1150.0)
    mixed_pcm = _make_voice_pcm16(600, fundamental_hz=240.0) + _make_voice_pcm16(
        600, fundamental_hz=1150.0
    )

    verifier = SpectralSpeakerVerifier(AudioSpeakerIdConfig())
    async with VoiceTemplateStore(tmp_path / "spk.db") as vstore:
        # Enroll TWO templates for Alice + ONE for Bob to verify per-person top-2 margin grouping!
        await vstore.enroll(
            person_id="alice",
            embedding=verifier.extract_embedding(alice_pcm),
            enrolled_by="alice",
            allow_unverified_actor=True,
        )
        await vstore.enroll(
            person_id="alice",
            embedding=verifier.extract_embedding(_make_voice_pcm16(1200, fundamental_hz=245.0)),
            enrolled_by="alice",
            allow_unverified_actor=True,
        )
        await vstore.enroll(
            person_id="bob",
            embedding=verifier.extract_embedding(bob_pcm),
            enrolled_by="alice",
            allow_unverified_actor=True,
        )
        templates = await vstore.list_active_templates()

    now = utc_now()

    def _sess(
        pcm: bytes,
        *,
        voiced_ms: int = 1200,
        discontinuous: bool = False,
        truncated: bool = False,
    ) -> UtteranceSession:
        return UtteranceSession(
            utterance_id=uuid4(),
            adapter_session_id="sess-spk",
            stream_id=AUDIO_ROOM,
            route_id="local_room_audio",
            device_generation=1,
            listening_generation=1,
            start_frame_index=0,
            end_frame_index=37,
            sample_rate_hz=16000,
            pcm16=pcm,
            captured_at_wall=now,
            captured_at_mono=10.0,
            endpoint_at_wall=now,
            endpoint_at_mono=11.2,
            duration_ms=voiced_ms,
            voiced_duration_ms=voiced_ms,
            capture_policy=CapturePolicy.NO_STORE,
            discontinuous=discontinuous,
            truncated=truncated,
        )

    # Clean Alice utterance matches Alice despite Alice having 2 templates (margin vs Bob is high!).
    m_alice = await verifier.verify(_sess(alice_pcm), templates)
    assert m_alice.person_id == "alice"
    assert m_alice.voiceprint_id is not None
    assert m_alice.similarity_score >= 0.90
    assert m_alice.top2_margin >= 0.08

    # Short utterance (< 800 ms) fails closed to unknown (never inherits prior Alice!).
    m_short = await verifier.verify(_sess(alice_pcm[:16000], voiced_ms=500), templates)
    assert m_short.voiceprint_id is None
    assert m_short.rejected_reason == "below_min_audio_ms"

    # Discontinuous / truncated utterance fails closed to unknown.
    m_disc = await verifier.verify(_sess(alice_pcm, discontinuous=True), templates)
    assert m_disc.voiceprint_id is None
    assert m_disc.discontinuous is True

    # Mixed / two-speaker utterance (Alice first half, Bob second half) rejected as overlapping!
    m_mixed = await verifier.verify(_sess(mixed_pcm), templates)
    assert m_mixed.voiceprint_id is None
    assert m_mixed.overlapping_speech is True


# ---------------------------------------------------------------------------
# 3. Full End-to-End Loop: Speech -> STT/Attribution -> Engine -> Finalized TTS
# ---------------------------------------------------------------------------


async def test_a2_full_loop_speech_to_finalized_tts_zero_pcm_in_db_and_silent_bystander(
    tmp_path: Path,
) -> None:
    harness = _SlotRoutedMockHarness(
        slot0=[{"json": _stage2(topic_summary="Math question", intent="question")}],
        slot1=[
            {
                "json": {
                    "stance": "respond",
                    "streamable_reply": "Two plus two is four. Have a great day!",
                }
            }
        ],
    )
    clock = FakeAudioClock(start_mono=100.0)
    alice_voice = _make_voice_pcm16(1024, fundamental_hz=260.0)

    async with _make_engine(tmp_path, harness, db_name="full_loop.db") as engine:
        # Seed a household secret in STM that MUST NEVER leak into the physical room prompt!
        await engine.store.append_short_term_event(
            event_id="sec-hh-a2",
            trace_id=str(uuid4()),
            goal_id=None,
            stream_id="dm:alice",
            visibility_scope="household",
            visibility_constraints=("household",),
            speaker_person_id="alice",
            raw_content="HOUSEHOLD_ALARM_PIN_994422 is our front door code",
            provenance="user_stated",
            context_tainted=False,
            retention_class="raw",
            retention_expires_at=None,
            event_timestamp=utc_now(),
            is_efference_copy=False,
            capture_policy=CapturePolicy.NORMAL,
        )

        verifier = SpectralSpeakerVerifier(engine.config.audio.speaker_id)
        async with VoiceTemplateStore(tmp_path / "full_vp.db") as vstore:
            await vstore.enroll(
                person_id="alice",
                embedding=verifier.extract_embedding(alice_voice),
                enrolled_by="alice",
                cognitive_store=engine.store,
            )

            cap = FakeAudioCaptureDevice(sample_rate_hz=16000, block_samples=512, clock=clock)
            out = FakeAudioOutputDevice(sample_rate_hz=16000, block_samples=512, clock=clock)
            seam = RealtimeAudioSeam(
                config=engine.config.audio,
                capture_device=cap,
                output_device=out,
                bus=engine.bus,
                output_coordinator=engine.output,
                clock=clock,
            )
            stt = MockSttEngine(["Hey Cat, what is two plus two?"])
            tts = MockTtsEngine(sample_rate_hz=24000, ms_per_sentence=64)
            sink = AudioOutputSink(
                seam=seam,
                output_coordinator=engine.output,
                tts_config=engine.config.audio.tts,
                primary_tts=tts,
            )
            adapter = AudioRoomAdapter(
                engine=engine,
                seam=seam,
                stt=stt,
                output_sink=sink,
                speaker_verifier=verifier,
                template_store=vstore,
                clock=clock,
            )

            await adapter.start(run_consumer_loop=False, run_utterance_loop=False)
            try:
                # Confirm fail-closed A-C2 room config was applied by adapter.start().
                sit = engine.world_state.get_situation(AUDIO_ROOM)
                assert sit.physical_audience_unverified is True
                assert sit.capture_policy == CapturePolicy.NO_STORE

                # Feed synthetic speech + silence through capture seam (draining between segments
                # so the 1.5 s SPSC capture ring does not overflow in single-step manual mode).
                capture_start_wall = clock.now_wall()
                for off in range(0, len(alice_voice), 1024):
                    cap.push_chunk(alice_voice[off : off + 1024])
                seam.process_capture_once()
                cap.push_silence(700)
                seam.process_capture_once()
                utts = seam.drain_utterances()
                assert len(utts) == 1
                utt = utts[0]

                # Advance clock to simulate queueing delay -> percept must keep original capture time!
                clock.advance(4.0)
                proc_task = asyncio.create_task(adapter.process_utterance(utt))
                out_action = await _drive_output_until_done(out, proc_task)

                assert isinstance(out_action, OutgoingAction)
                assert out_action.text == "Two plus two is four. Have a great day!"
                # Sentence-streamed post-validation: 2 sentences synthesized & spoken!
                assert tts.synthesized_texts == ["Two plus two is four.", "Have a great day!"]
                assert any(b.has_audible_audio for b in out.emitted_blocks)
                assert sink.delivered_history[-1][1] == "Two plus two is four. Have a great day!"
                # Reply latency metric recorded (A-H2).
                assert seam.metrics.snapshot()["reply_latency_ms"]["count"] == 1

                # Original capture wall time preserved on RAM WindowTurn (not delayed +4s time!).
                turns = engine.world_state.get_recent_turns(AUDIO_ROOM, limit=8)
                user_turn = next(t for t in turns if not t.is_efference_copy)
                assert user_turn.speaker_person_id == "alice"
                assert user_turn.identity_basis == "voice_attribution"
                assert abs((user_turn.timestamp - capture_start_wall).total_seconds()) < 0.5

                # Silent bystander (A-C2): household secret NEVER entered Slot 1 Executive prompt!
                slot1_prompt_blob = json.dumps(harness.recorded_prompts[1])
                assert "HOUSEHOLD_ALARM_PIN_994422" not in slot1_prompt_blob

                # Zero raw PCM in SQLite DB or WAL files!
                for suffix in ("", "-wal"):
                    p = Path(f"{tmp_path / 'full_loop.db'}{suffix}")
                    if p.exists():
                        assert alice_voice[:64] not in p.read_bytes()
            finally:
                await adapter.stop()

            # Zero leaks after stop().
            assert adapter.is_running is False
            assert sink.pending_playback_count == 0
            assert engine.output.has_audio_sinks is False
            assert (
                engine.identity.audio_ingress.is_session_active(adapter.ingress_session_id) is False
            )


# ---------------------------------------------------------------------------
# 4. A-C4: Early Ungrounded Claim Replaced by Fallback Is NEVER Spoken
# ---------------------------------------------------------------------------


async def test_a2_ungrounded_early_claim_never_synthesized_or_spoken(tmp_path: Path) -> None:
    harness = _SlotRoutedMockHarness(
        slot0=[{"json": _stage2(topic_summary="Door check", intent="direct_request")}],
        slot1=[
            {
                "json": {
                    "stance": "respond",
                    "streamable_reply": "I unlocked the front door for you right now.",
                }
            }
        ],
    )
    clock = FakeAudioClock(start_mono=200.0)
    async with _make_engine(tmp_path, harness, db_name="ac4.db") as engine:
        cap = FakeAudioCaptureDevice(sample_rate_hz=16000, block_samples=512, clock=clock)
        out = FakeAudioOutputDevice(sample_rate_hz=16000, block_samples=512, clock=clock)
        seam = RealtimeAudioSeam(
            config=engine.config.audio,
            capture_device=cap,
            output_device=out,
            bus=engine.bus,
            output_coordinator=engine.output,
            clock=clock,
        )
        stt = MockSttEngine(["Hey Cat, unlock the front door"])
        tts = MockTtsEngine(sample_rate_hz=24000, ms_per_sentence=64)
        sink = AudioOutputSink(
            seam=seam,
            output_coordinator=engine.output,
            tts_config=engine.config.audio.tts,
            primary_tts=tts,
        )
        adapter = AudioRoomAdapter(engine=engine, seam=seam, stt=stt, output_sink=sink, clock=clock)
        await adapter.start(run_consumer_loop=False, run_utterance_loop=False)
        try:
            cap.push_tone(400, amplitude=9000)
            cap.push_silence(700)
            seam.process_capture_once()
            utt = seam.drain_utterances()[0]

            task = asyncio.create_task(adapter.process_utterance(utt))
            action = await _drive_output_until_done(out, task)
            assert isinstance(action, OutgoingAction)
            joined_tts = " ".join(tts.synthesized_texts)
            assert "unlocked the front door" not in joined_tts.lower()
            assert "haven't executed" in joined_tts.lower()
        finally:
            await adapter.stop()


# ---------------------------------------------------------------------------
# 5. A-C3: Purge Fence / Audience Change Mid-Synthesis & Mute Mid-STT
# ---------------------------------------------------------------------------


async def test_a2_purge_audience_change_mid_synthesis_and_mute_mid_stt(tmp_path: Path) -> None:
    harness = _SlotRoutedMockHarness()
    clock = FakeAudioClock(start_mono=300.0)
    async with _make_engine(tmp_path, harness, db_name="revocation.db") as engine:
        cap = FakeAudioCaptureDevice(sample_rate_hz=16000, block_samples=512, clock=clock)
        out = FakeAudioOutputDevice(sample_rate_hz=16000, block_samples=512, clock=clock)
        seam = RealtimeAudioSeam(
            config=engine.config.audio,
            capture_device=cap,
            output_device=out,
            bus=engine.bus,
            output_coordinator=engine.output,
            clock=clock,
        )

        # (a) Purge fence fires mid-synthesis of sentence 0 -> ZERO audible audio emitted!
        async def _purge_on_first(_text: str, idx: int) -> None:
            if idx == 0:
                engine.privacy.add_to_purge_fence(["src-purge-mid"])

        tts_purge = MockTtsEngine(on_synthesize=_purge_on_first)
        sink_purge = AudioOutputSink(
            seam=seam,
            output_coordinator=engine.output,
            tts_config=engine.config.audio.tts,
            primary_tts=tts_purge,
        )
        await seam.start(run_consumer_loop=False)
        await sink_purge.start()
        engine.output.register_audio_sink(sink_purge)
        try:
            sit = engine.configure_stream(
                AUDIO_ROOM, audience_mode="partial_unknown", physical_audience_unverified=True
            )
            lbl = InformationLabel(
                visibility_constraints=("public",),
                capture_policy=CapturePolicy.NO_STORE,
                source_ids=("src-purge-mid",),
            )
            res = await engine.output.emit(
                trace_id=uuid4(),
                goal_id=uuid4(),
                target_stream_id=AUDIO_ROOM,
                text="Secret first sentence. Secret second sentence.",
                source_event_ids=["src-purge-mid"],
                visibility_scope="public",
                persist_efference=False,
                label=lbl,
                expected_audience_revision=sit.audience_revision,
                allowed_scopes=(f"stream:{AUDIO_ROOM}", "public"),
            )
            assert res is None
            # Second sentence was NEVER even synthesized, and zero audio ever reached the speaker!
            assert len(tts_purge.synthesized_texts) == 1
            out.step(4)
            assert not any(b.has_audible_audio for b in out.emitted_blocks)
        finally:
            engine.output.unregister_audio_sink(sink_purge)
            await sink_purge.stop()
            await seam.stop()

        # (b) Audience revision changes mid-synthesis of sentence 1 (after sentence 0 enqueued!) ->
        # sentence 0 is immediately silenced on epoch bump & sentence 1 is never enqueued!
        out.clear_history()

        async def _audience_bump_on_second(_text: str, idx: int) -> None:
            if idx == 1:
                await engine.update_stream_config(
                    AUDIO_ROOM,
                    audience_mode="complete_member_list",
                    known_audience_ids=("alice",),
                    physical_audience_unverified=True,
                )

        tts_aud = MockTtsEngine(on_synthesize=_audience_bump_on_second)
        sink_aud = AudioOutputSink(
            seam=seam,
            output_coordinator=engine.output,
            tts_config=engine.config.audio.tts,
            primary_tts=tts_aud,
        )
        await seam.start(run_consumer_loop=False)
        await sink_aud.start()
        engine.output.register_audio_sink(sink_aud)
        try:
            sit2 = engine.world_state.get_situation(AUDIO_ROOM)
            lbl2 = InformationLabel(
                visibility_constraints=("public",),
                capture_policy=CapturePolicy.NO_STORE,
                source_ids=("src-aud-mid",),
            )
            res2 = await engine.output.emit(
                trace_id=uuid4(),
                goal_id=uuid4(),
                target_stream_id=AUDIO_ROOM,
                text="First sentence. Second sentence.",
                source_event_ids=["src-aud-mid"],
                visibility_scope="public",
                persist_efference=False,
                label=lbl2,
                expected_audience_revision=sit2.audience_revision,
                allowed_scopes=(f"stream:{AUDIO_ROOM}", "public"),
            )
            assert res2 is None
            # After epoch invalidation, stepping output device emits pure silence (0 audible).
            out.step(4)
            assert not any(b.has_audible_audio for b in out.emitted_blocks)
        finally:
            engine.output.unregister_audio_sink(sink_aud)
            await sink_aud.stop()
            await seam.stop()

        # (c) Mute mid-STT discards utterance on post-STT staleness check -> ZERO percept submitted!
        mute_triggered = asyncio.Event()
        adapter_holder: list[AudioRoomAdapter] = []

        async def _mute_during_stt(_sess: UtteranceSession) -> None:
            adapter_holder[0].mute()
            mute_triggered.set()

        stt_mute = MockSttEngine(["Hey Cat, hello"], on_start=_mute_during_stt)
        tts_noop = MockTtsEngine()
        sink_mute = AudioOutputSink(
            seam=seam,
            output_coordinator=engine.output,
            tts_config=engine.config.audio.tts,
            primary_tts=tts_noop,
        )
        adapter = AudioRoomAdapter(
            engine=engine, seam=seam, stt=stt_mute, output_sink=sink_mute, clock=clock
        )
        adapter_holder.append(adapter)
        await adapter.start(run_consumer_loop=False, run_utterance_loop=False)
        try:
            cap.push_tone(400, amplitude=9000)
            cap.push_silence(700)
            seam.process_capture_once()
            utt = seam.drain_utterances()[0]

            out_muted = await adapter.process_utterance(utt)
            assert mute_triggered.is_set()
            assert out_muted is None
            assert adapter.processed_percepts == 0
            assert adapter.discarded_stale_utterances == 1
        finally:
            await adapter.stop()


# ---------------------------------------------------------------------------
# 6. Duplicate Text, Overlapping Turns & Primary -> Fallback TTS Failover (A-C3)
# ---------------------------------------------------------------------------


async def test_a2_duplicate_text_overlapping_turns_and_tts_fallback(tmp_path: Path) -> None:
    harness = _SlotRoutedMockHarness()
    clock = FakeAudioClock(start_mono=400.0)
    async with _make_engine(tmp_path, harness, db_name="dup_overlap.db") as engine:
        sit = engine.configure_stream(
            AUDIO_ROOM, audience_mode="partial_unknown", physical_audience_unverified=True
        )
        cap = FakeAudioCaptureDevice(sample_rate_hz=16000, block_samples=512, clock=clock)
        out = FakeAudioOutputDevice(sample_rate_hz=16000, block_samples=512, clock=clock)
        seam = RealtimeAudioSeam(
            config=engine.config.audio,
            capture_device=cap,
            output_device=out,
            bus=engine.bus,
            output_coordinator=engine.output,
            clock=clock,
        )
        # Primary TTS always fails -> fallback CPU TTS handles every sentence!
        primary_tts = MockTtsEngine(always_fail=True)
        fallback_tts = MockTtsEngine(sample_rate_hz=16000, ms_per_sentence=64, delay_sec=0.005)
        sink = AudioOutputSink(
            seam=seam,
            output_coordinator=engine.output,
            tts_config=engine.config.audio.tts,
            primary_tts=primary_tts,
            fallback_tts=fallback_tts,
        )
        await seam.start(run_consumer_loop=False)
        await sink.start()
        engine.output.register_audio_sink(sink)
        try:
            lbl = InformationLabel(
                visibility_constraints=("public",),
                capture_policy=CapturePolicy.NO_STORE,
                source_ids=("src-dup",),
            )
            # Launch two concurrent overlapping emits with IDENTICAL multi-sentence text!
            t1 = asyncio.create_task(
                engine.output.emit(
                    trace_id=uuid4(),
                    goal_id=uuid4(),
                    target_stream_id=AUDIO_ROOM,
                    text="All set. Moving on.",
                    source_event_ids=["src-dup"],
                    visibility_scope="public",
                    persist_efference=False,
                    label=lbl,
                    expected_audience_revision=sit.audience_revision,
                    allowed_scopes=(f"stream:{AUDIO_ROOM}", "public"),
                )
            )
            t2 = asyncio.create_task(
                engine.output.emit(
                    trace_id=uuid4(),
                    goal_id=uuid4(),
                    target_stream_id=AUDIO_ROOM,
                    text="All set. Moving on.",
                    source_event_ids=["src-dup"],
                    visibility_scope="public",
                    persist_efference=False,
                    label=lbl,
                    expected_audience_revision=sit.audience_revision,
                    allowed_scopes=(f"stream:{AUDIO_ROOM}", "public"),
                )
            )
            for _ in range(80):
                if t1.done() and t2.done():
                    break
                out.step(1)
                await asyncio.sleep(0.003)

            r1 = await asyncio.wait_for(t1, timeout=2.0)
            r2 = await asyncio.wait_for(t2, timeout=2.0)
            assert r1 is not None and r2 is not None
            assert sink.primary_failures == 4
            assert sink.fallback_uses == 4
            # Non-interleaved sentence order across both overlapping replies:
            assert fallback_tts.synthesized_texts == [
                "All set.",
                "Moving on.",
                "All set.",
                "Moving on.",
            ]
            # Distinct playback_ids recorded for identical text!
            assert len(sink.delivered_history) == 2
            assert sink.delivered_history[0][0] != sink.delivered_history[1][0]
        finally:
            engine.output.unregister_audio_sink(sink)
            await sink.stop()
            await seam.stop()


# ---------------------------------------------------------------------------
# 7. P8 Reminder Lifecycle: Device Fault -> DUE, Text Fallback -> DELIVERED,
#    Audio Completion -> DELIVERED ONLY After Final Device Block
# ---------------------------------------------------------------------------


async def test_a2_p8_reminder_device_fault_text_fallback_and_final_block_ack(
    tmp_path: Path,
) -> None:
    harness = _SlotRoutedMockHarness()
    clock = FakeAudioClock(start_mono=500.0)
    async with _make_engine(tmp_path, harness, db_name="p8_audio.db") as engine:
        engine.configure_stream(
            AUDIO_ROOM, audience_mode="partial_unknown", physical_audience_unverified=True
        )
        cap = FakeAudioCaptureDevice(sample_rate_hz=16000, block_samples=512, clock=clock)
        out = FakeAudioOutputDevice(sample_rate_hz=16000, block_samples=512, clock=clock)
        seam = RealtimeAudioSeam(
            config=engine.config.audio,
            capture_device=cap,
            output_device=out,
            bus=engine.bus,
            output_coordinator=engine.output,
            clock=clock,
        )
        tts = MockTtsEngine(sample_rate_hz=16000, ms_per_sentence=128)  # 4 blocks @ 32 ms
        sink = AudioOutputSink(
            seam=seam,
            output_coordinator=engine.output,
            tts_config=engine.config.audio.tts,
            primary_tts=tts,
        )
        await seam.start(run_consumer_loop=False)
        await sink.start()
        engine.output.register_audio_sink(sink)
        try:
            # (a) Device fault mid-reminder with NO text fallback -> reminder remains DUE!
            rem1_res = await engine.personal_mcp.invoke(
                "personal.create_reminder",
                {"text": "Water the plants", "delay_sec": 0},
                caller_person_id="alice",
                stream_id=AUDIO_ROOM,
                visibility_scope="public",
                goal_id=uuid4(),
                source_event_id="rem-a2-1",
                label=InformationLabel(
                    visibility_constraints=("public",),
                    capture_policy=CapturePolicy.NORMAL,
                    provenance="user_stated",
                    source_ids=("rem-a2-1",),
                ),
                now=utc_now(),
            )
            rem1_id = str(rem1_res["reminder_id"])
            # Wait until reminder segment is enqueued in playback ring, then fault the speaker!
            for _ in range(50):
                if seam.playback_ring.is_playing:
                    break
                await asyncio.sleep(0.005)
            assert seam.playback_ring.is_playing is True
            # Enqueue alone MUST NOT have marked the reminder DELIVERED!
            row_mid = await engine.store.get_reminder(rem1_id)
            assert row_mid is not None and row_mid.status == ReminderDeliveryState.DUE.value

            out.simulate_fault()
            seam.on_output_device_fault(reason="usb_audio_unplugged")
            await asyncio.sleep(0.05)
            row_after_fault = await engine.store.get_reminder(rem1_id)
            assert (
                row_after_fault is not None
                and row_after_fault.status == ReminderDeliveryState.DUE.value
            )

            # (b) Restart output device, verify clean completion marks DELIVERED only after final block!
            out.start(seam._output_device_callback)
            rem2_res = await engine.personal_mcp.invoke(
                "personal.create_reminder",
                {"text": "Stretch break", "delay_sec": 0},
                caller_person_id="alice",
                stream_id=AUDIO_ROOM,
                visibility_scope="public",
                goal_id=uuid4(),
                source_event_id="rem-a2-2",
                label=InformationLabel(
                    visibility_constraints=("public",),
                    capture_policy=CapturePolicy.NORMAL,
                    provenance="user_stated",
                    source_ids=("rem-a2-2",),
                ),
                now=utc_now(),
            )
            rem2_id = str(rem2_res["reminder_id"])
            for _ in range(50):
                if seam.playback_ring.is_playing:
                    break
                await asyncio.sleep(0.005)
            # Step 2 of 4 blocks -> still mid-playback, MUST still be DUE!
            out.step(2)
            await asyncio.sleep(0.02)
            row2_mid = await engine.store.get_reminder(rem2_id)
            assert row2_mid is not None and row2_mid.status == ReminderDeliveryState.DUE.value

            # Finish final 2 blocks -> device completion event fires -> reminder transitions DELIVERED!
            out.step(4)
            for _ in range(50):
                row2_done = await engine.store.get_reminder(rem2_id)
                if (
                    row2_done is not None
                    and row2_done.status == ReminderDeliveryState.DELIVERED.value
                ):
                    break
                await asyncio.sleep(0.01)
            row2_final = await engine.store.get_reminder(rem2_id)
            assert (
                row2_final is not None
                and row2_final.status == ReminderDeliveryState.DELIVERED.value
            )

            # (c) Interrupted audio reminder WITH text fallback sink delivers via text -> DELIVERED!
            text_fallback_seen: list[OutgoingAction] = []

            async def _text_fb(act: OutgoingAction) -> None:
                text_fallback_seen.append(act)

            engine.register_text_sink(_text_fb)
            rem3_res = await engine.personal_mcp.invoke(
                "personal.create_reminder",
                {"text": "Call mom", "delay_sec": 0},
                caller_person_id="alice",
                stream_id=AUDIO_ROOM,
                visibility_scope="public",
                goal_id=uuid4(),
                source_event_id="rem-a2-3",
                label=InformationLabel(
                    visibility_constraints=("public",),
                    capture_policy=CapturePolicy.NORMAL,
                    provenance="user_stated",
                    source_ids=("rem-a2-3",),
                ),
                now=utc_now(),
            )
            rem3_id = str(rem3_res["reminder_id"])
            for _ in range(50):
                if seam.playback_ring.is_playing:
                    break
                await asyncio.sleep(0.005)
            seam.interrupt_local_playback(reason="vad_barge_in")
            for _ in range(50):
                row3 = await engine.store.get_reminder(rem3_id)
                if row3 is not None and row3.status == ReminderDeliveryState.DELIVERED.value:
                    break
                await asyncio.sleep(0.01)
            row3_final = await engine.store.get_reminder(rem3_id)
            assert (
                row3_final is not None
                and row3_final.status == ReminderDeliveryState.DELIVERED.value
            )
            assert len(text_fallback_seen) == 1
            assert "Call mom" in (text_fallback_seen[0].text or "")
        finally:
            engine.output.unregister_audio_sink(sink)
            await sink.stop()
            await seam.stop()


# ---------------------------------------------------------------------------
# 8. A-H4: Silence Artifact Filter, Speaker Timeout & Ambient Rate Limiting
# ---------------------------------------------------------------------------


async def test_a2_silence_artifact_speaker_timeout_and_ambient_rate_limit(
    tmp_path: Path,
) -> None:
    silent_gate = {
        "content": "S",
        "top_logprobs": [
            {"token": "S", "logprob": -0.05},
            {"token": "N", "logprob": -3.5},
            {"token": "E", "logprob": -4.0},
        ],
    }
    harness = _SlotRoutedMockHarness(
        slot0=[
            silent_gate,
            silent_gate,
            {"json": _stage2(topic_summary="Direct wake", intent="casual_chat")},
        ],
        slot1=[
            {
                "json": {
                    "stance": "respond",
                    "streamable_reply": "Hi there!",
                }
            }
        ],
    )
    clock = FakeAudioClock(start_mono=600.0)
    async with (
        _make_engine(
            tmp_path, harness, db_name="ah4_filters.db", speaker_timeout_sec=0.05
        ) as engine,
        VoiceTemplateStore(tmp_path / "ah4_vp.db") as vstore,
    ):
        alice_pcm = _make_voice_pcm16(1000, fundamental_hz=260.0)
        await vstore.enroll(
            person_id="alice",
            embedding=SpectralSpeakerVerifier().extract_embedding(alice_pcm),
            enrolled_by="alice",
            cognitive_store=engine.store,
        )

        cap = FakeAudioCaptureDevice(sample_rate_hz=16000, block_samples=512, clock=clock)
        out = FakeAudioOutputDevice(sample_rate_hz=16000, block_samples=512, clock=clock)
        seam = RealtimeAudioSeam(
            config=engine.config.audio,
            capture_device=cap,
            output_device=out,
            bus=engine.bus,
            output_coordinator=engine.output,
            clock=clock,
        )
        # 1. Whisper hallucination artifact (high no_speech_prob + low avg_logprob) -> dropped!
        # 2. Unaddressed ambient #1 (allowed, slow speaker ID times out -> unknown, STT still works!)
        # 3. Unaddressed ambient #2 (allowed)
        # 4. Unaddressed ambient #3 (rate-limited!)
        # 5. Explicitly wake-addressed "Hey Cat, hello!" (bypasses ambient rate limit!)
        stt = MockSttEngine(
            [
                SttTranscript(
                    utterance_id=uuid4(),
                    text="Thank you for watching.",
                    avg_logprob=-1.10,
                    no_speech_prob=0.90,
                    speech_ratio=0.50,
                ),
                "Nice weather we are having today.",
                "Yeah I might go for a walk.",
                "Maybe grab some coffee too.",
                "Hey Cat, hello!",
            ]
        )
        slow_verifier = MockSpeakerVerifier(delay_sec=0.30)
        tts = MockTtsEngine(sample_rate_hz=16000, ms_per_sentence=64)
        sink = AudioOutputSink(
            seam=seam,
            output_coordinator=engine.output,
            tts_config=engine.config.audio.tts,
            primary_tts=tts,
        )
        adapter = AudioRoomAdapter(
            engine=engine,
            seam=seam,
            stt=stt,
            output_sink=sink,
            speaker_verifier=slow_verifier,
            template_store=vstore,
            clock=clock,
            ambient_rate_limit_max=2,
            ambient_rate_limit_window_sec=30.0,
        )
        await adapter.start(run_consumer_loop=False, run_utterance_loop=False)
        try:

            def _capture_one() -> UtteranceSession:
                cap.push_tone(900, amplitude=9000)
                seam.process_capture_once()
                cap.push_silence(700)
                seam.process_capture_once()
                return seam.drain_utterances()[0]

            # 1. Silence artifact dropped cleanly.
            assert await adapter.process_utterance(_capture_one()) is None
            assert adapter.dropped_silence_artifacts == 1
            assert adapter.processed_percepts == 0

            # 2. Ambient #1: speaker ID times out -> fails closed to unknown, STT still succeeds!
            await adapter.process_utterance(_capture_one())
            assert adapter.speaker_id_timeouts >= 1
            assert adapter.processed_percepts == 1

            # 3. Ambient #2: allowed (hits limit=2).
            await adapter.process_utterance(_capture_one())
            assert adapter.processed_percepts == 2

            # 4. Ambient #3: dropped by ambient rate limit!
            assert await adapter.process_utterance(_capture_one()) is None
            assert adapter.rate_limited_ambient == 1
            assert adapter.processed_percepts == 2

            # 5. Explicitly wake-addressed utterance still flows through and speaks reply!
            wake_task = asyncio.create_task(adapter.process_utterance(_capture_one()))
            wake_out = await _drive_output_until_done(out, wake_task)
            assert isinstance(wake_out, OutgoingAction)
            assert wake_out.text == "Hi there!"
            assert adapter.processed_percepts == 3
        finally:
            await adapter.stop()


# ---------------------------------------------------------------------------
# 9. Regression Tests for Glimmer A2 Review Findings (#1-#8 & Low)
# ---------------------------------------------------------------------------


async def test_a2_review_regressions_p8_empty_text_nocase_collision_revoke_race_and_guards(
    tmp_path: Path,
) -> None:
    """Covers Glimmer A2 pre-commit review findings:
    - #1: Empty/whitespace text returns PlaybackAck(status='failed') so P8 reminders stay DUE.
    - #2: Case-insensitive voiceprint_id collision ('VP_Dup' vs 'vp_dup') rejected on enroll.
    - #3 & #8: Revoke purges in-flight attestation tokens, deletes binding first, wipes blob &
               checkpoints WAL so in-flight attribution fails closed to UNTRUSTED.
    - #4: AudioRoomAdapter.start() enforces physical_audience_unverified=True & NO_STORE even if
          YAML config tries to disable them.
    - #5: Trace-keyed reply_latency endpoints never leak across failed playbacks or reminders.
    - #6: Short PCM with inflated voiced_duration_ms metadata fails closed in speaker verification.
    - #7: enroll() without cognitive_store raises PermissionError by default; CLI requires --db.
    - Low: Partial AudioRoomAdapter.start() failure cleans up registered audio sink & session.
    """
    harness = _SlotRoutedMockHarness()
    clock = FakeAudioClock(start_mono=700.0)
    alice_pcm = _make_voice_pcm16(1200, fundamental_hz=260.0)
    verifier = SpectralSpeakerVerifier(AudioSpeakerIdConfig())
    alice_emb = verifier.extract_embedding(alice_pcm)

    # #7: enroll() without cognitive_store raises PermissionError by default; CLI requires --db.
    async with VoiceTemplateStore(tmp_path / "no_cog.db") as vstore_isolated:
        with pytest.raises(PermissionError):
            await vstore_isolated.enroll(
                person_id="alice",
                embedding=alice_emb,
                enrolled_by="mallory",
            )
    wav_path = tmp_path / "cli_nodb.wav"
    _write_wav(wav_path, alice_pcm)
    with pytest.raises(SystemExit) as exc_info:
        enroll_cli_main(
            [
                "enroll",
                "--templates-db",
                str(tmp_path / "no_cog.db"),
                "--person-id",
                "alice",
                "--enrolled-by",
                "mallory",
                "--wav",
                str(wav_path),
            ]
        )
    assert exc_info.value.code != 0

    # #6: Inflated voiced_duration_ms on short 100 ms PCM payload fails closed!
    async with VoiceTemplateStore(tmp_path / "short_pcm.db") as vstore_short:
        await vstore_short.enroll(
            person_id="alice",
            embedding=alice_emb,
            enrolled_by="alice",
            allow_unverified_actor=True,
        )
        short_tpls = await vstore_short.list_active_templates()
    short_pcm = _make_voice_pcm16(100, fundamental_hz=260.0)
    now = utc_now()
    forged_meta_sess = UtteranceSession(
        utterance_id=uuid4(),
        adapter_session_id="sess-short",
        stream_id=AUDIO_ROOM,
        route_id="local_room_audio",
        device_generation=1,
        listening_generation=1,
        start_frame_index=0,
        end_frame_index=4,
        sample_rate_hz=16000,
        pcm16=short_pcm,
        captured_at_wall=now,
        captured_at_mono=1.0,
        endpoint_at_wall=now,
        endpoint_at_mono=2.2,
        duration_ms=1200,
        voiced_duration_ms=1200,  # Inflated metadata!
        capture_policy=CapturePolicy.NO_STORE,
    )
    short_res = await verifier.verify(forged_meta_sess, short_tpls)
    assert short_res.voiceprint_id is None
    assert short_res.rejected_reason == "below_min_audio_ms"

    # #2, #3, #8: Case-insensitive collision + in-flight attestation revocation + WAL checkpoint.
    async with (
        _make_engine(tmp_path, harness, db_name="reg_a2.db") as engine,
        VoiceTemplateStore(tmp_path / "reg_vp.db") as vstore,
    ):
        tpl = await vstore.enroll(
            person_id="alice",
            embedding=alice_emb,
            enrolled_by="alice",
            voiceprint_id="VP_Alice_Case",
            cognitive_store=engine.store,
        )
        # Same voiceprint_id differing only in case MUST fail!
        with pytest.raises(ValueError, match="collides case-insensitively"):
            await vstore.enroll(
                person_id="bob",
                embedding=alice_emb,
                enrolled_by="alice",
                voiceprint_id="vp_alice_case",
                cognitive_store=engine.store,
            )

        # Issue an in-flight attestation for Alice's voiceprint, then revoke BEFORE resolve()!
        from cat_ai.perception.identity import AudioSpeakerAttestation
        from cat_ai.schemas.common import Modality
        from cat_ai.schemas.perception import SourceHint

        sess_id = engine.identity.audio_ingress.register_session("mic-revoke-race")
        pid = uuid4()
        tok = engine.identity.audio_ingress.issue_attestation(
            AudioSpeakerAttestation(
                percept_id=pid,
                utterance_id="utt-inflight",
                adapter_session_id=sess_id,
                voiceprint_id=tpl.voiceprint_id,
                similarity_score=0.95,
                top2_margin=0.25,
                voiced_duration_ms=1200,
            )
        )
        rev_count = await vstore.revoke(
            revoked_by="alice",
            voiceprint_id="vp_alice_case",  # case-insensitive revoke works too!
            cognitive_store=engine.store,
            audio_ingress=engine.identity.audio_ingress,
        )
        assert rev_count == 1
        ident_after_rev = await engine.identity.resolve(
            SourceHint(channel=AUDIO_CHANNEL, biometric_ref=tok, confidence=0.95),
            modality=Modality.AUDIO,
            percept_id=pid,
        )
        assert ident_after_rev.person_id is None
        assert ident_after_rev.identity_basis == "unverified"
        # WAL file is checkpoint-truncated after revoke!
        wal_path = Path(f"{tmp_path / 'reg_vp.db'}-wal")
        if wal_path.exists():
            assert wal_path.stat().st_size == 0

        # #1 & #5: Empty text fails P8 delivery (never fake completed) & clears trace endpoint.
        cap = FakeAudioCaptureDevice(sample_rate_hz=16000, block_samples=512, clock=clock)
        out = FakeAudioOutputDevice(sample_rate_hz=16000, block_samples=512, clock=clock)
        seam = RealtimeAudioSeam(
            config=engine.config.audio,
            capture_device=cap,
            output_device=out,
            bus=engine.bus,
            output_coordinator=engine.output,
            clock=clock,
        )
        tts = MockTtsEngine(sample_rate_hz=16000, ms_per_sentence=64)
        sink = AudioOutputSink(
            seam=seam,
            output_coordinator=engine.output,
            tts_config=engine.config.audio.tts,
            primary_tts=tts,
        )
        await seam.start(run_consumer_loop=False)
        await sink.start()
        engine.output.register_audio_sink(sink)
        try:
            sit = engine.configure_stream(
                AUDIO_ROOM, audience_mode="partial_unknown", physical_audience_unverified=True
            )
            lbl = InformationLabel(
                visibility_constraints=("public",),
                capture_policy=CapturePolicy.NO_STORE,
                source_ids=("src-empty",),
            )
            t_empty = uuid4()
            sink.note_utterance_endpoint(t_empty, clock.now_mono())
            empty_out = await engine.output.emit(
                trace_id=t_empty,
                goal_id=uuid4(),
                target_stream_id=AUDIO_ROOM,
                text="   ",
                delivery_kind="reminder",
                delivery_id="del-empty-1",
                source_event_ids=["src-empty"],
                visibility_scope="public",
                persist_efference=False,
                label=lbl,
                expected_audience_revision=sit.audience_revision,
                allowed_scopes=(f"stream:{AUDIO_ROOM}", "public"),
            )
            assert empty_out is None
            assert len(sink._reply_endpoints_by_trace) == 0

            # Unrelated reminder does NOT consume a pending user turn's reply endpoint!
            t_user = uuid4()
            sink.note_utterance_endpoint(t_user, clock.now_mono())
            rem_task = asyncio.create_task(
                engine.output.emit(
                    trace_id=uuid4(),  # different trace_id from t_user
                    goal_id=uuid4(),
                    target_stream_id=AUDIO_ROOM,
                    text="Reminder notice.",
                    delivery_kind="reminder",
                    delivery_id="del-rem-iso",
                    source_event_ids=["src-empty"],
                    visibility_scope="public",
                    persist_efference=False,
                    label=lbl,
                    expected_audience_revision=sit.audience_revision,
                    allowed_scopes=(f"stream:{AUDIO_ROOM}", "public"),
                )
            )
            rem_res = await _drive_output_until_done(out, rem_task)
            assert rem_res is not None
            assert seam.metrics.snapshot()["reply_latency_ms"]["count"] == 0
            assert t_user in sink._reply_endpoints_by_trace
        finally:
            engine.output.unregister_audio_sink(sink)
            await sink.stop()
            await seam.stop()

    # #4 & Low: Downgraded YAML config is STILL overridden to fail-closed by AudioRoomAdapter.start(),
    # and partial start() failure cleans up the registered sink & ingress session!
    cfg_downgraded = load_config("config")
    cfg_downgraded = cfg_downgraded.model_copy(
        update={
            "audio": cfg_downgraded.audio.model_copy(
                update={
                    "enabled": True,
                    "stream_id": AUDIO_ROOM,
                    "room_policy": cfg_downgraded.audio.room_policy.model_copy(
                        update={
                            "physical_audience_unverified": False,
                            "allow_ambient_persistence": True,
                            "default_capture_policy": CapturePolicy.NORMAL,
                        }
                    ),
                }
            )
        }
    )
    async with CognitiveEngine(
        db_path=tmp_path / "downgrade.db", config=cfg_downgraded, llama_client=harness.client
    ) as eng_dg:
        cap_dg = FakeAudioCaptureDevice(sample_rate_hz=16000, block_samples=512, clock=clock)
        out_dg = FakeAudioOutputDevice(sample_rate_hz=16000, block_samples=512, clock=clock)
        seam_dg = RealtimeAudioSeam(
            config=eng_dg.config.audio,
            capture_device=cap_dg,
            output_device=out_dg,
            bus=eng_dg.bus,
            output_coordinator=eng_dg.output,
            clock=clock,
        )
        sink_dg = AudioOutputSink(
            seam=seam_dg,
            output_coordinator=eng_dg.output,
            tts_config=eng_dg.config.audio.tts,
            primary_tts=MockTtsEngine(),
        )
        adapter_dg = AudioRoomAdapter(
            engine=eng_dg,
            seam=seam_dg,
            stt=MockSttEngine(),
            output_sink=sink_dg,
            clock=clock,
        )
        await adapter_dg.start(run_consumer_loop=False, run_utterance_loop=False)
        try:
            sit_dg = eng_dg.world_state.get_situation(AUDIO_ROOM)
            assert sit_dg.physical_audience_unverified is True
            assert sit_dg.capture_policy == CapturePolicy.NO_STORE
        finally:
            await adapter_dg.stop()

        # Low: Failing seam.start() cleans up output_sink & ingress session (zero leaks!).
        class _BrokenCapture(FakeAudioCaptureDevice):
            def start(self, callback):  # type: ignore[override]
                raise RuntimeError("mic_open_failed")

        seam_bad = RealtimeAudioSeam(
            config=eng_dg.config.audio,
            capture_device=_BrokenCapture(sample_rate_hz=16000, block_samples=512, clock=clock),
            output_device=out_dg,
            bus=eng_dg.bus,
            output_coordinator=eng_dg.output,
            clock=clock,
        )
        sink_bad = AudioOutputSink(
            seam=seam_bad,
            output_coordinator=eng_dg.output,
            tts_config=eng_dg.config.audio.tts,
            primary_tts=MockTtsEngine(),
        )
        adapter_bad = AudioRoomAdapter(
            engine=eng_dg,
            seam=seam_bad,
            stt=MockSttEngine(),
            output_sink=sink_bad,
            clock=clock,
        )
        with pytest.raises(RuntimeError, match="mic_open_failed"):
            await adapter_bad.start(run_consumer_loop=False, run_utterance_loop=False)
        assert eng_dg.output.has_audio_sinks is False
        assert sink_bad.is_running is False
        assert (
            eng_dg.identity.audio_ingress.is_session_active(adapter_bad.ingress_session_id) is False
        )

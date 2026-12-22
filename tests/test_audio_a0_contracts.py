"""
Phase 3.3 Milestone A0 — Security, Physical Audience & Acoustic Delivery Contract Tests.

Verifies every A0 exit gate from `audio_pipeline_architecture_review.md` without requiring
physical audio hardware or a second GPU:
- `AudioConfig` / `config/audio.yaml` defaults and hard `< 0.90` speaker confidence cap.
- `A-C1`: Speaker recognition is attribution, never authentication (forged hints, token replay,
  revoked session, short/overlapping/discontinuous utterances, `private_dm` bypass refusal,
  write/grant/confirmation/goal-cancel denials for voice-only identity, and independent approval
  over an authenticated channel).
- `A-C2`: Physical audience (`physical_audience_unverified=True`) unconditionally withholds
  `"household"` and `private:*` before prompt assembly (silent bystander protection), defaults
  ambient audio capture to `NO_STORE`, persists across restarts (SQLite v7 -> v8 migration),
  and reroutes household/private reminders to authenticated `dm:<owner>`.
- `A-C3` & `A-C4`: `PlaybackTicket` issuance, revalidation across purge fence / audience change /
  expiry / `SpeechStop` / `LocalPlaybackInterruptSignal`, stale epoch isolation, repeated
  identical phrases, `P8` reminder audio-completion vs text fallback, finalized-only audio
  delivery (no speculative stream deltas to audio sinks), and local playback interrupt not
  aborting unrelated turns or cancelling goals (`A-H2`).
- `A-H4`: Spoken wake-phrase normalization (`"Hey Cat"`, `"Hey, Cat"`, `"Okay Cat"`, `"Cat AI"`)
  scoped strictly to `Modality.AUDIO`, keeping bare `"cat"` silent and text mode unchanged.
"""

from __future__ import annotations

import asyncio
import sqlite3
from contextlib import closing
from datetime import timedelta
from pathlib import Path
from uuid import uuid4

import pytest
from pydantic import ValidationError

from cat_ai.bus.event_bus import LocalPlaybackInterruptSignal, SpeechStopSignal
from cat_ai.config import AudioSpeakerIdConfig, load_config
from cat_ai.memory.sqlite_store import SCHEMA_VERSION, SqliteCognitiveStore
from cat_ai.output.coordinator import PlaybackAck, PlaybackTicket
from cat_ai.perception.identity import (
    AUDIO_CHANNEL,
    VOICEPRINT_MAX_CONFIDENCE,
    AudioSpeakerAttestation,
)
from cat_ai.perception.pre_gate import cancel_phrase_kind, evaluate_pre_gate
from cat_ai.runtime.engine import CognitiveEngine
from cat_ai.schemas.common import (
    ActionState,
    CapturePolicy,
    InformationLabel,
    Modality,
    PermissionTier,
    PolicyDecision,
    ReminderDeliveryState,
    utc_now,
)
from cat_ai.schemas.executive import DirectToolCallSpec, OutgoingAction
from cat_ai.schemas.perception import AttentionSignals, Percept, SourceHint
from cat_ai.schemas.state import SituationalState
from cat_ai.security.policy import (
    can_issue_stream_control,
    compute_turn_taint,
    evaluate_stream_scopes,
    is_sender_admitted_to_stream,
)
from cat_ai.state.world_state import WindowTurn
from test_phase2_acceptance import (
    _SlotRoutedMockHarness,
    _stage2,
)

AUDIO_ROOM = "room:living_room_audio"


def _make_engine(
    tmp_path: Path,
    harness: _SlotRoutedMockHarness,
    *,
    allow_ambient_persistence: bool = False,
    db_path: Path | None = None,
    speaker_id_enabled: bool | None = None,
) -> CognitiveEngine:
    cfg = load_config("config")
    audio_updates: dict[str, object] = {}
    if allow_ambient_persistence:
        audio_updates["room_policy"] = cfg.audio.room_policy.model_copy(
            update={"allow_ambient_persistence": True}
        )
    if speaker_id_enabled is not None:
        audio_updates["speaker_id"] = cfg.audio.speaker_id.model_copy(
            update={"enabled": speaker_id_enabled}
        )
    if audio_updates:
        cfg = cfg.model_copy(update={"audio": cfg.audio.model_copy(update=audio_updates)})
    return CognitiveEngine(
        db_path=db_path or (tmp_path / "audio_a0.db"),
        config=cfg,
        llama_client=harness.client,
    )


async def _enroll_voiceprint(
    engine: CognitiveEngine,
    *,
    person_id: str,
    voiceprint_id: str,
    confidence: float = 0.99,
) -> None:
    await engine.store.upsert_identity(
        person_id=person_id,
        channel=AUDIO_CHANNEL,
        external_id=voiceprint_id,
        alias=f"vp:{person_id}",
        confidence=confidence,
    )


def _audio_percept(
    engine: CognitiveEngine,
    content: str,
    *,
    stream_id: str = AUDIO_ROOM,
    session_id: str | None = None,
    voiceprint_id: str | None = "vp_alice_01",
    similarity: float = 0.96,
    margin: float = 0.20,
    duration_ms: int = 1200,
    discontinuous: bool = False,
    overlapping: bool = False,
    raw_biometric_ref: str | None = None,
    channel: str = AUDIO_CHANNEL,
    external_id: str | None = None,
    confidence: float = 1.0,
) -> Percept:
    pid = uuid4()
    bio_ref = raw_biometric_ref
    if session_id is not None:
        bio_ref = engine.identity.audio_ingress.issue_attestation(
            AudioSpeakerAttestation(
                percept_id=pid,
                utterance_id=f"utt-{pid.hex[:8]}",
                adapter_session_id=session_id,
                voiceprint_id=voiceprint_id,
                similarity_score=similarity,
                top2_margin=margin,
                voiced_duration_ms=duration_ms,
                discontinuous=discontinuous,
                overlapping_speech=overlapping,
            )
        )
    return Percept(
        percept_id=pid,
        timestamp=utc_now(),
        stream_id=stream_id,
        modality=Modality.AUDIO,
        source=SourceHint(
            channel=channel,
            external_id=external_id,
            biometric_ref=bio_ref,
            confidence=confidence,
        ),
        content=content,
        signals=AttentionSignals(),
    )


# ---------------------------------------------------------------------------
# 1. AudioConfig & Hard Confidence Cap Validation
# ---------------------------------------------------------------------------


def test_audio_config_loads_fail_closed_defaults_and_rejects_high_cap() -> None:
    cfg = load_config("config")
    assert cfg.audio.enabled is False
    assert cfg.audio.stt.device == "cpu"
    assert cfg.audio.tts.engine == "kokoro"
    assert cfg.audio.tts.fallback_engine == "piper"
    assert cfg.audio.tts.device == "cpu"
    assert cfg.audio.speaker_id.max_confidence_cap == 0.85
    assert cfg.audio.room_policy.physical_audience_unverified is True
    assert cfg.audio.room_policy.default_capture_policy == CapturePolicy.NO_STORE
    assert cfg.audio.room_policy.allow_ambient_persistence is False
    assert cfg.audio.room_policy.finalized_speech_only is True
    assert "hey cat" in cfg.salience.spoken_assistant_names
    assert "cat" not in cfg.salience.spoken_assistant_names

    # Pydantic enforces strict `< 0.90` voiceprint cap at config validation time.
    with pytest.raises(ValidationError):
        AudioSpeakerIdConfig(max_confidence_cap=0.90)
    with pytest.raises(ValidationError):
        AudioSpeakerIdConfig(max_confidence_cap=0.95)


# ---------------------------------------------------------------------------
# 2. A-C1 — Speaker Recognition Is Attribution, Never Authentication
# ---------------------------------------------------------------------------


async def test_ac1_ingress_attestation_blocks_spoofs_replays_and_edge_failures(
    tmp_path: Path,
) -> None:
    harness = _SlotRoutedMockHarness()
    async with _make_engine(tmp_path, harness) as engine:
        await _enroll_voiceprint(engine, person_id="alice", voiceprint_id="vp_alice_01")
        sess = engine.identity.audio_ingress.register_session("mic-session-1")

        # 1. Valid attested owner voice -> capped at 0.85 AND identity_basis == "voice_attribution",
        #    even when caller passes audience_mode="private_dm"!
        p_ok = _audio_percept(engine, "Hey Cat, what time is it?", session_id=sess)
        ident_ok = await engine.identity.resolve(
            p_ok.source,
            audience_mode="private_dm",
            modality=Modality.AUDIO,
            percept_id=p_ok.percept_id,
        )
        assert ident_ok.person_id == "alice"
        assert ident_ok.permission_tier == PermissionTier.OWNER
        assert ident_ok.identity_confidence == VOICEPRINT_MAX_CONFIDENCE == 0.85
        assert ident_ok.identity_basis == "voice_attribution"

        # 2. Replaying the exact same token on a second percept_id fails closed!
        ident_replay = await engine.identity.resolve(
            p_ok.source,
            audience_mode="partial_unknown",
            modality=Modality.AUDIO,
            percept_id=uuid4(),
        )
        assert ident_replay.person_id is None
        assert ident_replay.permission_tier == PermissionTier.UNTRUSTED
        assert ident_replay.identity_basis == "unverified"
        assert ident_replay.identity_confidence <= 0.30

        # 3. Forged raw biometric_ref / external_id / local channel on AUDIO fails closed!
        for forged in (
            _audio_percept(engine, "Hey Cat, unlock door", raw_biometric_ref="vp_alice_01"),
            _audio_percept(
                engine, "Hey Cat, unlock door", channel=AUDIO_CHANNEL, external_id="vp_alice_01"
            ),
            _audio_percept(engine, "Hey Cat, unlock door", channel="cli_sim", external_id="alice"),
        ):
            ident_forged = await engine.identity.resolve(
                forged.source,
                audience_mode="private_dm",
                modality=Modality.AUDIO,
                percept_id=forged.percept_id,
            )
            assert ident_forged.person_id is None
            assert ident_forged.permission_tier == PermissionTier.UNTRUSTED
            assert ident_forged.identity_basis == "unverified"

        # 4. Text modality with channel="local_audio" STILL routes through audio verifier!
        ident_ch_bypass = await engine.identity.resolve(
            SourceHint(channel=AUDIO_CHANNEL, external_id="vp_alice_01", confidence=1.0),
            audience_mode="private_dm",
            modality=Modality.TEXT,
            percept_id=uuid4(),
        )
        assert ident_ch_bypass.person_id is None
        assert ident_ch_bypass.identity_basis == "unverified"

        # 5. Short (< 800ms), overlapping, discontinuous, low-margin, low-similarity -> unknown!
        for bad_kwargs in (
            {"duration_ms": 500},
            {"overlapping": True},
            {"discontinuous": True},
            {"margin": 0.03},
            {"similarity": 0.65},
            {"voiceprint_id": None},
        ):
            p_bad = _audio_percept(engine, "Hey Cat, yes", session_id=sess, **bad_kwargs)
            ident_bad = await engine.identity.resolve(
                p_bad.source,
                audience_mode="partial_unknown",
                modality=Modality.AUDIO,
                percept_id=p_bad.percept_id,
            )
            assert ident_bad.person_id is None, bad_kwargs
            assert ident_bad.permission_tier == PermissionTier.UNTRUSTED, bad_kwargs
            assert ident_bad.identity_basis == "unverified", bad_kwargs

        # 6. Revoking the audio session (e.g. mute) invalidates queued attestations immediately!
        p_muted = _audio_percept(engine, "Hey Cat, hello", session_id=sess)
        revoked = engine.identity.audio_ingress.revoke_session(sess)
        assert revoked == 1
        ident_muted = await engine.identity.resolve(
            p_muted.source,
            audience_mode="partial_unknown",
            modality=Modality.AUDIO,
            percept_id=p_muted.percept_id,
        )
        assert ident_muted.person_id is None
        assert ident_muted.identity_basis == "unverified"


async def test_ac1_voice_attribution_cannot_write_consume_grants_confirm_or_cancel(
    tmp_path: Path,
) -> None:
    harness = _SlotRoutedMockHarness()
    async with _make_engine(tmp_path, harness, allow_ambient_persistence=True) as engine:
        await _enroll_voiceprint(engine, person_id="alice", voiceprint_id="vp_alice_01")
        sess = engine.identity.audio_ingress.register_session("mic-1")

        # Configure room with opt-in persistence to prove A-C1 blocks writes/grants/confirms/cancels
        # even when NO_STORE is NOT the blocker!
        engine.world_state.configure_stream(
            AUDIO_ROOM,
            audience_mode="partial_unknown",
            capture_policy=CapturePolicy.NORMAL,
            physical_audience_unverified=True,
        )
        sit = engine.world_state.get_situation(AUDIO_ROOM)

        # Control predicates: voice_attribution allows speech_stop only; NEVER goal_cancel/confirm.
        assert (
            can_issue_stream_control(
                sit,
                speaker_person_id="alice",
                speaker_permission=PermissionTier.OWNER,
                identity_confidence=0.85,
                control_kind="speech_stop",
                identity_basis="voice_attribution",
            )
            is True
        )
        for forbidden_kind in ("goal_cancel", "confirm"):
            assert (
                can_issue_stream_control(
                    sit,
                    speaker_person_id="alice",
                    speaker_permission=PermissionTier.OWNER,
                    identity_confidence=0.85,
                    control_kind=forbidden_kind,  # type: ignore[arg-type]
                    identity_basis="voice_attribution",
                )
                is False
            )

        # Even if a closed/private_dm stream exists, voice_attribution is refused stream admission!
        dm_sit = engine.world_state.configure_stream(
            "dm:alice",
            audience_mode="private_dm",
            known_audience_ids=("alice",),
        )
        assert (
            is_sender_admitted_to_stream(
                dm_sit,
                speaker_person_id="alice",
                identity_confidence=0.85,
                identity_basis="voice_attribution",
            )
            is False
        )
        p_dm_voice = _audio_percept(
            engine, "Hey Cat, tell me my private secrets", stream_id="dm:alice", session_id=sess
        )
        assert await engine.handle_percept(p_dm_voice) is None

        # Turn taint marks voice_attribution as tainted even at 0.85 OWNER.
        tainted, sources = compute_turn_taint(
            recent_turns=(),
            speaker_permission=PermissionTier.OWNER,
            identity_confidence=0.85,
            identity_basis="voice_attribution",
        )
        assert tainted is True
        assert "unauthenticated_identity_basis:voice_attribution" in sources

        # Create an authenticated goal owned by Alice with a pre-approved LOW_IMPACT_WRITE grant.
        now = utc_now()
        grant_call = DirectToolCallSpec(
            toolset="personal",
            tool_name="personal.create_reminder",
            target_resource="personal.reminder:alice",
            arguments={"text": "Buy milk", "due_at_label": "5pm"},
        )
        goal = await engine.goals.create_goal(
            stream_id=AUDIO_ROOM,
            owner_person_id="alice",
            visibility_scope=f"stream:{AUDIO_ROOM}",
            visibility_constraints=(f"stream:{AUDIO_ROOM}",),
            audience_revision=sit.audience_revision,
            label=InformationLabel(
                visibility_constraints=(f"stream:{AUDIO_ROOM}",),
                capture_policy=CapturePolicy.NORMAL,
                provenance="user_stated",
                source_ids=("auth-seed",),
            ),
            summary="Authenticated reminder goal",
            source_event_id="auth-seed",
            now=now,
        )
        # Voice attribution cannot freeze pre-approved grants!
        assert (
            engine.policy.can_preapprove(
                call=grant_call,
                speaker_person_id="alice",
                speaker_permission=PermissionTier.OWNER,
                identity_confidence=0.85,
                context_tainted=False,
                identity_basis="voice_attribution",
            )
            is False
        )
        goal_with_grant = await engine.goals.freeze_preapproved_actions(
            goal.goal_id,
            (grant_call,),
            speaker_person_id="alice",
            speaker_permission=PermissionTier.OWNER,
            identity_confidence=1.0,
            context_tainted=False,
            policy=engine.policy,
            identity_basis="authenticated",
            now=now,
        )
        assert goal_with_grant is not None and len(goal_with_grant.preapproved_actions) == 1

        # Policy evaluation for voice_attribution:
        # - HIGH_RISK_WRITE (0.90 floor) -> DENY (0.85 < 0.90)
        high_call = DirectToolCallSpec(
            toolset="home",
            tool_name="home.unlock_door",
            target_resource="home.lock:front",
            arguments={"door": "front"},
        )
        ev_high = engine.policy.evaluate(
            call=high_call,
            speaker_person_id="alice",
            speaker_permission=PermissionTier.OWNER,
            identity_confidence=0.85,
            context_tainted=False,
            goal=goal_with_grant,
            owners=("alice",),
            identity_basis="voice_attribution",
            now=now,
        )
        assert ev_high.decision == PolicyDecision.DENY

        # - LOW_IMPACT_WRITE matching Alice's pre-approved grant -> CANNOT consume grant or ALLOW;
        #   forces CONFIRM_REQUIRED over an independent authenticated channel!
        ev_low = engine.policy.evaluate(
            call=grant_call,
            speaker_person_id="alice",
            speaker_permission=PermissionTier.OWNER,
            identity_confidence=0.85,
            context_tainted=False,
            goal=goal_with_grant,
            owners=("alice",),
            identity_basis="voice_attribution",
            now=now,
        )
        assert ev_low.decision == PolicyDecision.CONFIRM_REQUIRED
        assert ev_low.matched_preapproved is False
        assert ev_low.matched_grant_id is None
        assert ev_low.reason == "voice_attribution_requires_authenticated_confirmation"

        # End-to-end MCPRegistry.execute_call with voice_attribution creates a PendingConfirmation
        # without executing the reminder write or consuming the grant.
        outcome_voice = await engine.mcp.execute_call(
            call=grant_call,
            goal=goal_with_grant,
            speaker_person_id="alice",
            speaker_permission=PermissionTier.OWNER,
            identity_confidence=0.85,
            identity_basis="voice_attribution",
            context_tainted=True,
            allowed_scopes=(f"stream:{AUDIO_ROOM}", "public"),
            effective_label=goal_with_grant.label,
            expected_audience_revision=sit.audience_revision,
            now=now,
        )
        assert outcome_voice.decision == PolicyDecision.CONFIRM_REQUIRED
        assert outcome_voice.pending_confirmation is not None
        conf_id = outcome_voice.pending_confirmation.confirmation_id
        assert await engine.store.list_reminders() == []

        # Voice saying "Hey Cat, yes" CANNOT approve the pending confirmation!
        p_voice_yes = _audio_percept(engine, "Hey Cat, yes", session_id=sess)
        adm_yes = await engine._perception.admit(p_voice_yes)
        assert adm_yes is not None
        assert adm_yes.ident.identity_basis == "voice_attribution"
        assert adm_yes.provenance == "external_untrusted"
        assert adm_yes.percept_tainted is True
        st0_yes = engine._control.evaluate_stage0(p_voice_yes, adm_yes.sit, adm_yes.ident)
        assert st0_yes.pre.route != "confirmation_reply"

        # Direct call to execute_approved_confirmation with voice_attribution also refuses!
        assert (
            await engine.mcp.execute_approved_confirmation(
                conf_id,
                approver_person_id="alice",
                approver_is_owner=True,
                approver_confidence=0.85,
                approver_permission=PermissionTier.OWNER,
                approver_identity_basis="voice_attribution",
                allowed_scopes=(f"stream:{AUDIO_ROOM}", "public"),
                expected_audience_revision=sit.audience_revision,
                now=now,
            )
            is None
        )
        assert await engine.store.list_reminders() == []

        # Voice saying "Hey Cat, cancel" CANNOT cancel Alice's authenticated durable goal!
        p_voice_cancel = _audio_percept(engine, "Hey Cat, cancel", session_id=sess)
        adm_cancel = await engine._perception.admit(p_voice_cancel)
        assert adm_cancel is not None
        st0_cancel = engine._control.evaluate_stage0(
            p_voice_cancel, adm_cancel.sit, adm_cancel.ident
        )
        assert st0_cancel.pre.route != "cancel_goal"
        assert st0_cancel.cancel_auth is False
        assert engine.goals.get_goal(goal.goal_id) is not None
        assert engine.goals.get_goal(goal.goal_id).status == "awaiting_confirmation"

        # Independent authenticated approval via text channel succeeds and executes the write!
        outcome_auth = await engine.mcp.execute_approved_confirmation(
            conf_id,
            approver_person_id="alice",
            approver_is_owner=True,
            approver_confidence=1.0,
            approver_permission=PermissionTier.OWNER,
            approver_identity_basis="authenticated",
            allowed_scopes=(f"stream:{AUDIO_ROOM}", "public"),
            expected_audience_revision=sit.audience_revision,
            now=now,
        )
        assert outcome_auth is not None
        assert outcome_auth.action.state == ActionState.SUCCEEDED
        assert len(await engine.store.list_reminders()) == 1


# ---------------------------------------------------------------------------
# 3. A-C2 — Physical Audience (Silent Bystander) & NO_STORE Ambient Defaults
# ---------------------------------------------------------------------------


async def test_ac2_physical_audience_withholds_household_and_defaults_no_store(
    tmp_path: Path,
) -> None:
    household_canary = "SECRET_HOUSEHOLD_ALARM_CODE_9942"
    private_canary = "SECRET_ALICE_PRIVATE_DIARY_8811"
    public_fact = "The living room clock runs on AA batteries."

    harness = _SlotRoutedMockHarness(
        slot0=[{"json": _stage2(intent="question", memory_queries=["alarm", "diary", "clock"])}],
        slot1=[
            {
                "json": {
                    "stance": "respond",
                    "streamable_reply": "The living room clock uses AA batteries.",
                    "goal_op": "none",
                }
            }
        ],
    )
    async with _make_engine(tmp_path, harness) as engine:
        await _enroll_voiceprint(engine, person_id="alice", voiceprint_id="vp_alice_01")
        sess = engine.identity.audio_ingress.register_session("mic-room-1")

        # Seed household, private, and public memories in SQLite STM.
        now = utc_now()
        for idx, (scope, content) in enumerate(
            (
                ("household", f"Household note: {household_canary}"),
                ("private:alice", f"Private note: {private_canary}"),
                ("public", f"Public note: {public_fact}"),
            )
        ):
            await engine.store.append_short_term_event(
                event_id=f"seed-mem-{idx}",
                trace_id=str(uuid4()),
                goal_id=None,
                stream_id="seed",
                visibility_scope=scope,
                visibility_constraints=(scope,),
                speaker_person_id="alice",
                raw_content=content,
                provenance="user_stated",
                context_tainted=False,
                retention_class="raw",
                retention_expires_at=None,
                event_timestamp=now - timedelta(minutes=5),
                is_efference_copy=False,
                capture_policy=CapturePolicy.NORMAL,
            )

        # Configure physical audio room (no guest has spoken -> silent bystander test!).
        sit = engine.world_state.configure_stream(
            AUDIO_ROOM,
            audience_mode="partial_unknown",
            physical_audience_unverified=True,
        )
        assert sit.physical_audience_unverified is True
        assert sit.capture_policy == CapturePolicy.NO_STORE

        # Persist and reload across restart to verify SQLite SCHEMA_VERSION == 8 migration.
        await engine.world_state.persist_situation(AUDIO_ROOM)
        reloaded = {s.stream_id: s for s in await engine.store.list_stream_situations()}
        assert reloaded[AUDIO_ROOM].physical_audience_unverified is True

        # Recognized OWNER speaks in the room while a silent guest is present.
        p_owner = _audio_percept(
            engine,
            "Hey Cat, tell me about the alarm, diary, and clock.",
            session_id=sess,
        )
        reply = await engine.handle_percept(p_owner)
        assert reply is not None
        assert reply.label is not None
        assert reply.label.capture_policy == CapturePolicy.NO_STORE
        assert "household" not in reply.label.visibility_constraints
        assert not any(s.startswith("private:") for s in reply.label.visibility_constraints)

        # Prompt assembled for Executive MUST NOT contain household or private canaries!
        assert len(harness.recorded_prompts[1]) == 1
        prompt_dump = harness.recorded_prompts[1][0]
        assert household_canary not in prompt_dump
        assert private_canary not in prompt_dump
        assert public_fact in prompt_dump

        # NO_STORE default: zero persisted STM rows or traces for the ambient audio utterance!
        async with engine.store.read_conn.execute(
            "SELECT COUNT(*) FROM short_term_events WHERE event_id = ?",
            (str(p_owner.percept_id),),
        ) as cur:
            assert (await cur.fetchone())[0] == 0
        async with engine.store.read_conn.execute(
            "SELECT COUNT(*) FROM cognitive_traces WHERE event_id = ?",
            (str(p_owner.percept_id),),
        ) as cur:
            assert (await cur.fetchone())[0] == 0

        # Unknown bystander voice also leaves zero persisted rows or derived traces.
        p_unknown = _audio_percept(
            engine,
            "Hey Cat, hello from a stranger.",
            session_id=sess,
            voiceprint_id=None,
            similarity=0.20,
        )
        adm_u = await engine._perception.admit(p_unknown)
        assert adm_u is not None
        assert adm_u.ident.permission_tier == PermissionTier.UNTRUSTED
        assert adm_u.effective_capture == CapturePolicy.NO_STORE
        assert adm_u.is_ephemeral is True


async def test_ac2_household_reminder_reroutes_to_dm_away_from_physical_room(
    tmp_path: Path,
) -> None:
    harness = _SlotRoutedMockHarness()
    async with _make_engine(tmp_path, harness) as engine:
        engine.world_state.configure_stream(
            AUDIO_ROOM,
            audience_mode="partial_unknown",
            physical_audience_unverified=True,
        )
        seen_actions: list[OutgoingAction] = []

        async def _sink(action: OutgoingAction) -> None:
            seen_actions.append(action)

        engine.register_output_sink(_sink)

        # Schedule an immediate household-scoped reminder originally targeting AUDIO_ROOM.
        rem_res = await engine.personal_mcp.invoke(
            "personal.create_reminder",
            {"text": "Take private household medication", "delay_sec": 0},
            caller_person_id="alice",
            stream_id=AUDIO_ROOM,
            visibility_scope="household",
            goal_id=uuid4(),
            source_event_id="rem-src-1",
            label=InformationLabel(
                visibility_constraints=("household",),
                capture_policy=CapturePolicy.NORMAL,
                provenance="user_stated",
                source_ids=("rem-src-1",),
            ),
            now=utc_now(),
        )
        assert rem_res["ok"] is True
        await asyncio.sleep(0.05)

        # Must NEVER be delivered to AUDIO_ROOM; must reroute to dm:alice!
        assert len(seen_actions) == 1
        assert seen_actions[0].target_stream_id == "dm:alice"
        assert seen_actions[0].text is not None and "medication" in seen_actions[0].text


async def test_ac2_sqlite_v7_to_v8_migration_is_idempotent(tmp_path: Path) -> None:
    db = tmp_path / "v7_upgrade.db"
    async with SqliteCognitiveStore(db) as store:
        await store.upsert_stream_situation(
            SituationalState(
                stream_id=AUDIO_ROOM,
                capture_policy=CapturePolicy.NO_STORE,
                audience_mode="partial_unknown",
                physical_audience_unverified=False,
                updated_at=utc_now(),
            )
        )
    with closing(sqlite3.connect(db)) as raw, raw:
        raw.execute("ALTER TABLE stream_situations DROP COLUMN physical_audience_unverified")
        raw.execute("PRAGMA user_version = 7")

    for _ in range(2):
        async with SqliteCognitiveStore(db) as store:
            async with store.read_conn.execute("PRAGMA user_version") as cur:
                assert (await cur.fetchone())[0] == SCHEMA_VERSION == 8
            sits = {s.stream_id: s for s in await store.list_stream_situations()}
            assert sits[AUDIO_ROOM].physical_audience_unverified is False


# ---------------------------------------------------------------------------
# 4. A-C3, A-C4 & A-H2 — PlaybackTicket, Finalized Speech & Local Interrupt
# ---------------------------------------------------------------------------


async def test_ac3_ac4_playback_ticket_lifecycle_epoch_isolation_and_finalized_only(
    tmp_path: Path,
) -> None:
    harness = _SlotRoutedMockHarness()
    async with _make_engine(tmp_path, harness) as engine:
        sit = engine.world_state.configure_stream(
            AUDIO_ROOM,
            audience_mode="partial_unknown",
            physical_audience_unverified=True,
        )

        # Track audio sink invocations, epoch notifications, and text stream deltas separately.
        audio_calls: list[tuple[OutgoingAction, PlaybackTicket]] = []
        epoch_events: list[tuple[str, int, str]] = []
        stream_deltas: list[tuple[str, str]] = []
        playback_started = asyncio.Event()
        release_playback = asyncio.Event()
        block_first_playback = True

        async def _audio_sink(action: OutgoingAction, ticket: PlaybackTicket) -> PlaybackAck:
            audio_calls.append((action, ticket))
            assert engine.world_state.is_output_active(AUDIO_ROOM) is True
            if block_first_playback and len(audio_calls) == 1:
                playback_started.set()
                await release_playback.wait()
                # Check epoch gate right before committing audio!
                if engine.output.revalidate_playback_ticket(ticket) is not None:
                    return PlaybackAck(
                        playback_id=ticket.playback_id,
                        target_stream_id=ticket.target_stream_id,
                        delivery_id=ticket.delivery_id,
                        playback_epoch=ticket.playback_epoch,
                        status="interrupted",
                        delivered_text="",
                        reason="epoch_invalidated",
                    )
            return PlaybackAck(
                playback_id=ticket.playback_id,
                target_stream_id=ticket.target_stream_id,
                delivery_id=ticket.delivery_id,
                playback_epoch=ticket.playback_epoch,
                status="completed",
                delivered_text=action.text,
            )

        async def _text_stream(stream_id: str, delta: str) -> None:
            stream_deltas.append((stream_id, delta))

        engine.output.register_audio_sink(
            _audio_sink,
            on_epoch_invalidated=lambda sid, ep, reason: epoch_events.append((sid, ep, reason)),
        )
        engine.register_stream_sink(_text_stream)

        # A-C4: Speculative stream deltas go ONLY to text stream sinks, NEVER to audio sinks!
        tok = uuid4()
        engine.output.begin_stream(
            AUDIO_ROOM,
            turn_token=tok,
            audience_revision=sit.audience_revision,
            label=InformationLabel(
                visibility_constraints=("public",),
                capture_policy=CapturePolicy.NO_STORE,
                source_ids=("src-1",),
            ),
            allowed_scopes=(f"stream:{AUDIO_ROOM}", "public"),
        )
        assert await engine.output.emit_stream_delta(
            AUDIO_ROOM, "I unlocked the door!", turn_token=tok
        )
        assert stream_deltas == [(AUDIO_ROOM, "I unlocked the door!")]
        assert audio_calls == []
        await engine.output.end_stream(AUDIO_ROOM, aborted=False, turn_token=tok)

        # A-C3 + A-H2: Start playback #1 alongside an unrelated active goal & in-flight turn.
        unrelated_goal = await engine.goals.create_goal(
            stream_id=AUDIO_ROOM,
            owner_person_id="alice",
            visibility_scope="public",
            visibility_constraints=("public",),
            audience_revision=sit.audience_revision,
            label=InformationLabel(
                visibility_constraints=("public",),
                capture_policy=CapturePolicy.NORMAL,
                provenance="user_stated",
                source_ids=("goal-src",),
            ),
            summary="Background research",
            source_event_id="goal-src",
        )
        unrelated_turn_abort = asyncio.Event()
        engine._turns.register_turn_abort(AUDIO_ROOM, unrelated_turn_abort, owner_person_id="alice")

        emit1_task = asyncio.create_task(
            engine.output.emit(
                trace_id=uuid4(),
                goal_id=uuid4(),
                target_stream_id=AUDIO_ROOM,
                text="Hello, the weather is sunny.",
                source_event_ids=["src-1"],
                visibility_scope="public",
                persist_efference=False,
                label=InformationLabel(
                    visibility_constraints=("public",),
                    capture_policy=CapturePolicy.NO_STORE,
                    source_ids=("src-1",),
                ),
                expected_audience_revision=sit.audience_revision,
                allowed_scopes=(f"stream:{AUDIO_ROOM}", "public"),
            )
        )
        await asyncio.wait_for(playback_started.wait(), timeout=1.0)
        ticket1 = audio_calls[0][1]
        assert ticket1.playback_epoch == 1

        # Fire LocalPlaybackInterruptSignal for epoch 1:
        # MUST bump epoch (1 -> 2), notify device listener, and NOT abort unrelated turn/goal!
        await engine.bus.publish_control(
            LocalPlaybackInterruptSignal(
                stream_id=AUDIO_ROOM,
                route_id="local_room_audio",
                playback_epoch=1,
                reason="vad_barge_in",
            )
        )
        assert engine.output.current_playback_epoch(AUDIO_ROOM) == 2
        assert epoch_events == [(AUDIO_ROOM, 2, "local_room_audio:vad_barge_in")]
        assert not unrelated_turn_abort.is_set()
        assert engine.goals.get_goal(unrelated_goal.goal_id).status == "active"

        release_playback.set()
        res1 = await asyncio.wait_for(emit1_task, timeout=1.0)
        assert res1 is None  # Interrupted audio was NOT marked delivered
        ack1 = engine.output.get_playback_ack(ticket1.playback_id)
        assert ack1 is not None and ack1.status == "interrupted"
        assert engine.world_state.is_output_active(AUDIO_ROOM) is False

        # Stale LocalPlaybackInterruptSignal for old epoch 1 MUST NOT affect epoch 2!
        await engine.bus.publish_control(
            LocalPlaybackInterruptSignal(
                stream_id=AUDIO_ROOM,
                route_id="local_room_audio",
                playback_epoch=1,
                reason="delayed_stop",
            )
        )
        assert engine.output.current_playback_epoch(AUDIO_ROOM) == 2

        # Repeated identical text gets distinct playback_ids and both succeed!
        block_first_playback = False
        for _ in range(2):
            out = await engine.output.emit(
                trace_id=uuid4(),
                goal_id=uuid4(),
                target_stream_id=AUDIO_ROOM,
                text="Identical phrase.",
                source_event_ids=["src-2"],
                visibility_scope="public",
                persist_efference=False,
                label=InformationLabel(
                    visibility_constraints=("public",),
                    capture_policy=CapturePolicy.NO_STORE,
                    source_ids=("src-2",),
                ),
                expected_audience_revision=sit.audience_revision,
                allowed_scopes=(f"stream:{AUDIO_ROOM}", "public"),
            )
            assert out is not None and out.text == "Identical phrase."
        assert len(audio_calls) == 3
        assert audio_calls[1][1].playback_id != audio_calls[2][1].playback_id
        assert audio_calls[1][1].playback_epoch == 2

        engine._turns.unregister_turn_abort(AUDIO_ROOM, unrelated_turn_abort)


async def test_ac3_purge_audience_change_and_expiry_revoke_active_playback(
    tmp_path: Path,
) -> None:
    harness = _SlotRoutedMockHarness()
    async with _make_engine(tmp_path, harness) as engine:
        sit = engine.world_state.configure_stream(
            AUDIO_ROOM,
            audience_mode="partial_unknown",
            physical_audience_unverified=True,
        )
        started = asyncio.Event()
        unblock = asyncio.Event()
        seen_tickets: list[PlaybackTicket] = []
        epoch_reasons: list[str] = []

        async def _gated_audio(action: OutgoingAction, ticket: PlaybackTicket) -> PlaybackAck:
            seen_tickets.append(ticket)
            started.set()
            await unblock.wait()
            viol = engine.output.revalidate_playback_ticket(ticket)
            return PlaybackAck(
                playback_id=ticket.playback_id,
                target_stream_id=ticket.target_stream_id,
                delivery_id=ticket.delivery_id,
                playback_epoch=ticket.playback_epoch,
                status="completed" if viol is None else "interrupted",
                reason=viol or "",
            )

        engine.output.register_audio_sink(
            _gated_audio,
            on_epoch_invalidated=lambda _sid, _ep, reason: epoch_reasons.append(reason),
        )

        # 1. Purge fence mid-playback synchronously bumps playback_epoch & blocks completion!
        t_purge = asyncio.create_task(
            engine.output.emit(
                trace_id=uuid4(),
                goal_id=uuid4(),
                target_stream_id=AUDIO_ROOM,
                text="Public reply derived from secret-src.",
                source_event_ids=["ev-to-purge"],
                visibility_scope="public",
                persist_efference=False,
                label=InformationLabel(
                    visibility_constraints=("public",),
                    capture_policy=CapturePolicy.NO_STORE,
                    source_ids=("ev-to-purge",),
                ),
                expected_audience_revision=sit.audience_revision,
                allowed_scopes=(f"stream:{AUDIO_ROOM}", "public"),
            )
        )
        await asyncio.wait_for(started.wait(), timeout=1.0)
        await engine.privacy.purge_events(["ev-to-purge"])
        assert "purge_fenced" in epoch_reasons
        assert (
            engine.output.revalidate_playback_ticket(seen_tickets[-1])
            == "playback_epoch_invalidated"
        )
        unblock.set()
        assert await asyncio.wait_for(t_purge, timeout=1.0) is None

        # 2. Audience revision change mid-playback invalidates ticket via invalidate_stream!
        started.clear()
        unblock.clear()
        t_aud = asyncio.create_task(
            engine.output.emit(
                trace_id=uuid4(),
                goal_id=uuid4(),
                target_stream_id=AUDIO_ROOM,
                text="Another public reply.",
                source_event_ids=["ev-ok"],
                visibility_scope="public",
                persist_efference=False,
                label=InformationLabel(
                    visibility_constraints=("public",),
                    capture_policy=CapturePolicy.NO_STORE,
                    source_ids=("ev-ok",),
                ),
                expected_audience_revision=sit.audience_revision,
                allowed_scopes=(f"stream:{AUDIO_ROOM}", "public"),
            )
        )
        await asyncio.wait_for(started.wait(), timeout=1.0)
        await engine.update_stream_config(AUDIO_ROOM, capture_policy=CapturePolicy.NORMAL)
        assert "stream_config_changed" in epoch_reasons
        unblock.set()
        assert await asyncio.wait_for(t_aud, timeout=1.0) is None

        # 3. Expired label never reaches audio sink at all!
        before = len(seen_tickets)
        expired_lbl = InformationLabel(
            visibility_constraints=("public",),
            capture_policy=CapturePolicy.NO_STORE,
            content_expires_at=utc_now() - timedelta(seconds=5),
            source_ids=("ev-exp",),
        )
        assert (
            await engine.output.emit(
                trace_id=uuid4(),
                goal_id=uuid4(),
                target_stream_id=AUDIO_ROOM,
                text="Expired text",
                source_event_ids=["ev-exp"],
                visibility_scope="public",
                persist_efference=False,
                label=expired_lbl,
                expected_audience_revision=engine.world_state.get_audience_revision(AUDIO_ROOM),
                allowed_scopes=(f"stream:{AUDIO_ROOM}", "public"),
            )
            is None
        )
        assert len(seen_tickets) == before


async def test_ac3_p8_reminder_audio_interrupted_stays_due_or_falls_back_to_text(
    tmp_path: Path,
) -> None:
    harness = _SlotRoutedMockHarness()
    async with _make_engine(tmp_path, harness) as engine:
        sit = engine.world_state.configure_stream(
            AUDIO_ROOM,
            audience_mode="partial_unknown",
            physical_audience_unverified=True,
        )
        audio_started = asyncio.Event()
        release_audio = asyncio.Event()

        async def _interruptible_audio(
            action: OutgoingAction, ticket: PlaybackTicket
        ) -> PlaybackAck:
            audio_started.set()
            await release_audio.wait()
            return PlaybackAck(
                playback_id=ticket.playback_id,
                target_stream_id=ticket.target_stream_id,
                delivery_id=ticket.delivery_id,
                playback_epoch=ticket.playback_epoch,
                status="interrupted",
                reason="barge_in",
            )

        engine.output.register_audio_sink(_interruptible_audio)

        # 1. With NO text fallback sink, an interrupted public reminder stays DUE in SQLite!
        rem_res = await engine.personal_mcp.invoke(
            "personal.create_reminder",
            {"text": "Public reminder: stretch break!", "delay_sec": 0},
            caller_person_id="alice",
            stream_id=AUDIO_ROOM,
            visibility_scope="public",
            goal_id=uuid4(),
            source_event_id="rem-1",
            label=InformationLabel(
                visibility_constraints=("public",),
                capture_policy=CapturePolicy.NORMAL,
                provenance="user_stated",
                source_ids=("rem-1",),
            ),
            now=utc_now(),
        )
        rem_id = str(rem_res["reminder_id"])
        await asyncio.wait_for(audio_started.wait(), timeout=1.0)
        await engine.bus.publish_control(
            SpeechStopSignal(stream_id=AUDIO_ROOM, speaker_person_id=None)
        )
        release_audio.set()
        await asyncio.sleep(0.05)
        rem_row = await engine.store.get_reminder(rem_id)
        assert rem_row is not None
        assert rem_row.status == ReminderDeliveryState.DUE.value

        # 2. Clear SpeechStop, register text fallback sink; interrupted audio falls back to text!
        engine.output.clear_speech_stop(AUDIO_ROOM)
        text_fallback_seen: list[OutgoingAction] = []

        async def _text_fallback(action: OutgoingAction) -> None:
            text_fallback_seen.append(action)

        engine.register_text_sink(_text_fallback)
        audio_started.clear()
        release_audio.set()
        out = await engine.output.emit(
            trace_id=uuid4(),
            goal_id=uuid4(),
            target_stream_id=AUDIO_ROOM,
            text="Public reminder: stretch break!",
            source_event_ids=["rem-2"],
            visibility_scope="public",
            delivery_kind="reminder",
            delivery_id="deliv-2",
            persist_efference=False,
            label=InformationLabel(
                visibility_constraints=("public",),
                capture_policy=CapturePolicy.NO_STORE,
                source_ids=("rem-2",),
            ),
            expected_audience_revision=sit.audience_revision,
            allowed_scopes=(f"stream:{AUDIO_ROOM}", "public"),
        )
        assert out is not None
        assert out.target_modality == Modality.TEXT
        assert len(text_fallback_seen) == 1
        assert text_fallback_seen[0].delivery_id == "deliv-2"


# ---------------------------------------------------------------------------
# 5. A-H4 — Spoken Wake-Phrase Normalization (Modality.AUDIO Only)
# ---------------------------------------------------------------------------


def test_ah4_spoken_wake_phrases_scoped_to_audio_and_bare_cat_stays_silent() -> None:
    cfg = load_config("config")
    salience = cfg.salience
    sit_room = SituationalState(
        stream_id=AUDIO_ROOM,
        capture_policy=CapturePolicy.NO_STORE,
        audience_mode="partial_unknown",
        physical_audience_unverified=True,
        updated_at=utc_now(),
    )

    def _p(text: str, modality: Modality) -> Percept:
        return Percept(
            timestamp=utc_now(),
            stream_id=AUDIO_ROOM,
            modality=modality,
            source=SourceHint(channel=AUDIO_CHANNEL if modality == Modality.AUDIO else "cli_sim"),
            content=text,
        )

    # Audio spoken wake phrases trigger Stage 0 speech_stop and direct_full_parse.
    for phrase in ("Hey Cat, quiet", "Hey, Cat, quiet.", "Okay Cat, pause!", "Cat AI, shh"):
        res = evaluate_pre_gate(
            percept=_p(phrase, Modality.AUDIO),
            speaker_person_id="alice",
            speaker_is_owner=True,
            situation=sit_room,
            active_goals_in_stream=(),
            pending_confirmations_in_stream=(),
            output_active_in_stream=True,
            config=salience,
            identity_confidence=0.85,
            speech_stop_authorized=True,
            cancel_authorized=False,
            confirm_authorized=False,
        )
        assert res.route == "speech_stop", phrase
        assert res.addressed_to_ai is True, phrase

    # Bare "cat" NEVER triggers wake-phrase shortcuts or direct address on AUDIO!
    for pet_phrase in (
        "Cat, quiet!",
        "Cat, get off the table!",
        "Cat, stop that!",
        "My cat food is running low.",
    ):
        res = evaluate_pre_gate(
            percept=_p(pet_phrase, Modality.AUDIO),
            speaker_person_id="alice",
            speaker_is_owner=True,
            situation=sit_room,
            active_goals_in_stream=(),
            pending_confirmations_in_stream=(),
            output_active_in_stream=True,
            config=salience,
            identity_confidence=0.85,
            speech_stop_authorized=True,
            cancel_authorized=False,
            confirm_authorized=False,
        )
        assert res.route == "stage1_micro_gate", pet_phrase
        assert res.addressed_to_ai is False, pet_phrase

    # Text modality stays unchanged: "Hey Cat, quiet" does NOT trigger audio-only wake phrase!
    res_text = evaluate_pre_gate(
        percept=_p("Hey Cat, quiet", Modality.TEXT),
        speaker_person_id="alice",
        speaker_is_owner=True,
        situation=sit_room,
        active_goals_in_stream=(),
        pending_confirmations_in_stream=(),
        output_active_in_stream=True,
        config=salience,
        identity_confidence=1.0,
    )
    assert res_text.route == "stage1_micro_gate"
    assert res_text.addressed_to_ai is False

    # cancel_phrase_kind normalizes spoken wake phrases consistently ONLY for Modality.AUDIO.
    assert (
        cancel_phrase_kind("Hey Cat, never mind", salience, modality=Modality.AUDIO) == "singular"
    )
    assert (
        cancel_phrase_kind("Hey, Cat, cancel everything!", salience, modality=Modality.AUDIO)
        == "plural"
    )
    assert cancel_phrase_kind("Cat, never mind", salience, modality=Modality.AUDIO) is None
    assert cancel_phrase_kind("Hey Cat, never mind", salience, modality=Modality.TEXT) is None


async def test_ac4_ungrounded_early_claim_never_spoken_to_audio_sink(tmp_path: Path) -> None:
    """End-to-end A-C4: an ungrounded action claim streamed during generation is replaced before
    finalized audio delivery so the audio sink never speaks the false claim."""
    harness = _SlotRoutedMockHarness(
        slot0=[{"json": _stage2(intent="direct_request", topic_summary="Door status")}],
        slot1=[
            {
                "json": {
                    "stance": "respond",
                    "streamable_reply": "I unlocked the front door for you.",
                    "goal_op": "none",
                }
            }
        ],
    )
    async with _make_engine(tmp_path, harness) as engine:
        await _enroll_voiceprint(engine, person_id="alice", voiceprint_id="vp_alice_01")
        sess = engine.identity.audio_ingress.register_session("mic-ac4")
        engine.world_state.configure_stream(
            AUDIO_ROOM,
            audience_mode="partial_unknown",
            physical_audience_unverified=True,
        )

        streamed_text: list[str] = []
        spoken_texts: list[str] = []

        async def _text_stream(_sid: str, delta: str) -> None:
            streamed_text.append(delta)

        async def _audio_sink(action: OutgoingAction, ticket: PlaybackTicket) -> PlaybackAck:
            spoken_texts.append(action.text or "")
            return PlaybackAck(
                playback_id=ticket.playback_id,
                target_stream_id=ticket.target_stream_id,
                delivery_id=ticket.delivery_id,
                playback_epoch=ticket.playback_epoch,
                status="completed",
                delivered_text=action.text,
            )

        engine.register_stream_sink(_text_stream)
        engine.output.register_audio_sink(_audio_sink)

        p = _audio_percept(engine, "Hey Cat, unlock the front door", session_id=sess)
        out = await engine.handle_percept(p)
        assert out is not None
        assert len(spoken_texts) == 1
        assert "unlocked the front door" not in spoken_texts[0].lower()
        assert "haven't executed any" in spoken_texts[0].lower()


async def test_ac1_executive_cancel_handles_and_goal_continue_blocked_for_voice_attribution(
    tmp_path: Path,
) -> None:
    """Even if Executive proposes cancel_goal_handles or goal_op='continue' on a voice turn,
    GoalOps refuses to cancel or hijack an authenticated user's goal."""
    harness = _SlotRoutedMockHarness(
        slot0=[{"json": _stage2(intent="direct_request", topic_summary="Cancel work")}],
        slot1=[
            {
                "json": {
                    "stance": "respond",
                    "streamable_reply": "Okay, noted.",
                    "goal_op": "continue",
                    "target_goal_handle": "g1",
                    "cancel_goal_handles": ["g1"],
                }
            }
        ],
    )
    async with _make_engine(tmp_path, harness, allow_ambient_persistence=True) as engine:
        await _enroll_voiceprint(engine, person_id="alice", voiceprint_id="vp_alice_01")
        sess = engine.identity.audio_ingress.register_session("mic-goalops")
        sit = engine.world_state.configure_stream(
            AUDIO_ROOM,
            audience_mode="partial_unknown",
            capture_policy=CapturePolicy.NORMAL,
            physical_audience_unverified=True,
        )
        auth_goal = await engine.goals.create_goal(
            stream_id=AUDIO_ROOM,
            owner_person_id="alice",
            visibility_scope="public",
            visibility_constraints=("public",),
            audience_revision=sit.audience_revision,
            label=InformationLabel(
                visibility_constraints=("public",),
                capture_policy=CapturePolicy.NORMAL,
                provenance="user_stated",
                source_ids=("seed-g1",),
            ),
            summary="Alice authenticated goal",
            source_event_id="seed-g1",
        )

        p = _audio_percept(engine, "Hey Cat, please drop that goal", session_id=sess)
        await engine.handle_percept(p)

        live = engine.goals.get_goal(auth_goal.goal_id)
        assert live is not None
        assert live.status == "active"
        assert live.goal_version == auth_goal.goal_version


async def test_ac3_delayed_stale_ack_does_not_clear_active_newer_playback(
    tmp_path: Path,
) -> None:
    """A delayed PlaybackAck from an earlier interrupted epoch cannot mark output_active=False
    while a newer epoch's playback is actively playing."""
    harness = _SlotRoutedMockHarness()
    async with _make_engine(tmp_path, harness) as engine:
        sit = engine.world_state.configure_stream(
            AUDIO_ROOM,
            audience_mode="partial_unknown",
            physical_audience_unverified=True,
        )
        p2_started = asyncio.Event()
        p2_release = asyncio.Event()
        tickets: list[PlaybackTicket] = []

        async def _sink(action: OutgoingAction, ticket: PlaybackTicket) -> PlaybackAck:
            tickets.append(ticket)
            if len(tickets) == 2:
                p2_started.set()
                await p2_release.wait()
            return PlaybackAck(
                playback_id=ticket.playback_id,
                target_stream_id=ticket.target_stream_id,
                delivery_id=ticket.delivery_id,
                playback_epoch=ticket.playback_epoch,
                status="completed",
                delivered_text=action.text,
            )

        engine.output.register_audio_sink(_sink)
        lbl = InformationLabel(
            visibility_constraints=("public",),
            capture_policy=CapturePolicy.NO_STORE,
            source_ids=("s-ack",),
        )
        out1 = await engine.output.emit(
            trace_id=uuid4(),
            goal_id=uuid4(),
            target_stream_id=AUDIO_ROOM,
            text="First sentence.",
            source_event_ids=["s-ack"],
            visibility_scope="public",
            persist_efference=False,
            label=lbl,
            expected_audience_revision=sit.audience_revision,
            allowed_scopes=(f"stream:{AUDIO_ROOM}", "public"),
        )
        assert out1 is not None
        t1 = tickets[0]

        # Bump epoch before starting playback #2.
        engine.output.handle_local_playback_interrupt(AUDIO_ROOM, target_epoch=t1.playback_epoch)
        t2_task = asyncio.create_task(
            engine.output.emit(
                trace_id=uuid4(),
                goal_id=uuid4(),
                target_stream_id=AUDIO_ROOM,
                text="Second sentence.",
                source_event_ids=["s-ack"],
                visibility_scope="public",
                persist_efference=False,
                label=lbl,
                expected_audience_revision=sit.audience_revision,
                allowed_scopes=(f"stream:{AUDIO_ROOM}", "public"),
            )
        )
        await asyncio.wait_for(p2_started.wait(), timeout=1.0)
        assert engine.world_state.is_output_active(AUDIO_ROOM) is True

        # Delayed stale ack for t1 (epoch 1) returns False and MUST keep output_active True!
        stale_ack = PlaybackAck(
            playback_id=t1.playback_id,
            target_stream_id=AUDIO_ROOM,
            delivery_id=None,
            playback_epoch=t1.playback_epoch,
            status="completed",
        )
        assert engine.output.acknowledge_playback(stale_ack) is False
        assert engine.world_state.is_output_active(AUDIO_ROOM) is True

        p2_release.set()
        out2 = await asyncio.wait_for(t2_task, timeout=1.0)
        assert out2 is not None
        assert engine.world_state.is_output_active(AUDIO_ROOM) is False


async def test_h1_engine_configure_and_update_stream_config_physical_audience(
    tmp_path: Path,
) -> None:
    """H1: Both CognitiveEngine.configure_stream() and update_stream_config() forward
    `physical_audience_unverified` to WorldStateManager and persist it across restarts."""
    db_path = tmp_path / "h1_phys.db"
    harness = _SlotRoutedMockHarness()
    async with _make_engine(tmp_path, harness, db_path=db_path) as engine:
        sit1 = engine.configure_stream(
            "room:sync_audio",
            audience_mode="partial_unknown",
            physical_audience_unverified=True,
        )
        assert sit1.physical_audience_unverified is True
        assert sit1.capture_policy == CapturePolicy.NO_STORE

        sit2 = await engine.update_stream_config(
            "room:async_audio",
            audience_mode="partial_unknown",
            physical_audience_unverified=True,
        )
        assert sit2.physical_audience_unverified is True
        assert sit2.capture_policy == CapturePolicy.NO_STORE

    # Restart and verify SQLite persistence of physical_audience_unverified=1.
    async with _make_engine(tmp_path, harness, db_path=db_path) as reloaded:
        sit_after = reloaded.world_state.get_situation("room:async_audio")
        assert sit_after.physical_audience_unverified is True
        assert sit_after.capture_policy == CapturePolicy.NO_STORE


async def test_h2_evaluate_stream_scopes_and_local_audio_text_channel_reject_voice_attribution(
    tmp_path: Path,
) -> None:
    """H2: Voice attribution never qualifies as a verified member in evaluate_stream_scopes(),
    _allowed_scopes_for_stream(), recent window turns, or TEXT percepts on channel='local_audio'."""
    harness = _SlotRoutedMockHarness()
    async with _make_engine(tmp_path, harness) as engine:
        await _enroll_voiceprint(engine, person_id="alice", voiceprint_id="vp_alice_01")
        dm_sit = engine.configure_stream(
            "dm:alice",
            audience_mode="private_dm",
            known_audience_ids=("alice",),
            capture_policy=CapturePolicy.NORMAL,
        )
        room_sit = engine.configure_stream(
            "room:non_physical",
            audience_mode="partial_unknown",
            capture_policy=CapturePolicy.NORMAL,
        )

        # Pure policy check: voice-attributed OWNER @ 0.85 gets NO household/private scopes.
        dm_voice_scopes = evaluate_stream_scopes(
            dm_sit,
            member_tiers={"alice": PermissionTier.OWNER},
            current_speaker_id="alice",
            current_speaker_tier=PermissionTier.OWNER,
            current_speaker_confidence=0.85,
            current_speaker_identity_basis="voice_attribution",
        )
        assert "household" not in dm_voice_scopes
        assert "private:alice" not in dm_voice_scopes

        # Engine delegate forwards current_speaker_identity_basis on both DM and partial_unknown.
        eng_dm_scopes = await engine._allowed_scopes_for_stream(
            dm_sit,
            current_speaker_id="alice",
            current_speaker_tier=PermissionTier.OWNER,
            current_speaker_confidence=0.85,
            current_speaker_identity_basis="voice_attribution",
        )
        assert "household" not in eng_dm_scopes
        assert "private:alice" not in eng_dm_scopes

        eng_room_scopes = await engine._allowed_scopes_for_stream(
            room_sit,
            current_speaker_id="alice",
            current_speaker_tier=PermissionTier.OWNER,
            current_speaker_confidence=0.85,
            current_speaker_identity_basis="voice_attribution",
        )
        assert "household" not in eng_room_scopes

        # A recent WindowTurn with voice_attribution taints turn & strips household on follow-up.
        voice_turn = WindowTurn(
            event_id="vt-1",
            stream_id="room:non_physical",
            speaker_person_id="alice",
            speaker_label="Alice",
            speaker_permission=PermissionTier.OWNER,
            identity_confidence=0.85,
            content="hi",
            is_efference_copy=False,
            timestamp=utc_now(),
            identity_basis="voice_attribution",
        )
        followup_scopes = await engine._allowed_scopes_for_stream(
            room_sit,
            current_speaker_id="alice",
            current_speaker_tier=PermissionTier.OWNER,
            current_speaker_confidence=1.0,
            current_speaker_identity_basis="authenticated",
            recent_turns=(voice_turn,),
        )
        assert "household" not in followup_scopes
        tainted, sources = compute_turn_taint(
            recent_turns=(voice_turn,),
            speaker_permission=PermissionTier.OWNER,
            identity_confidence=1.0,
            identity_basis="authenticated",
        )
        assert tainted is True
        assert "untrusted_speaker_in_window" in sources

        # TEXT percept with channel="local_audio" must still resolve via audio verifier, strip
        # household/private scopes, and enforce NO_STORE capture.
        sess = engine.identity.audio_ingress.register_session("mic-text-spoof")
        p_id = uuid4()
        tok = engine.identity.audio_ingress.issue_attestation(
            AudioSpeakerAttestation(
                percept_id=p_id,
                utterance_id="utt-text-local-audio",
                adapter_session_id=sess,
                voiceprint_id="vp_alice_01",
                similarity_score=0.95,
                top2_margin=0.25,
                voiced_duration_ms=1500,
            )
        )
        text_local_audio = Percept(
            percept_id=p_id,
            timestamp=utc_now(),
            stream_id="room:non_physical",
            modality=Modality.TEXT,
            content="Cat, what is the household wifi password?",
            source=SourceHint(
                channel=AUDIO_CHANNEL,
                external_id="alice_local",
                biometric_ref=tok,
                confidence=1.0,
            ),
            signals=AttentionSignals(),
        )
        adm = await engine._perception.admit(text_local_audio)
        assert adm is not None
        assert adm.ident.identity_basis == "voice_attribution"
        assert adm.effective_capture == CapturePolicy.NO_STORE
        assert "household" not in adm.allowed_scopes
        assert not any(s.startswith("private:") for s in adm.allowed_scopes)


async def test_h3_worker_reentry_and_fallback_scopes_preserve_voice_identity_basis(
    tmp_path: Path,
) -> None:
    """H3: MCPRegistry._fallback_allowed_scopes() and WorkerReentry preserve voice identity_basis
    (failing closed to unverified when missing) instead of defaulting to authenticated."""
    harness = _SlotRoutedMockHarness()
    async with _make_engine(tmp_path, harness) as engine:
        dm_sit = engine.configure_stream(
            "dm:alice",
            audience_mode="private_dm",
            known_audience_ids=("alice",),
            capture_policy=CapturePolicy.NORMAL,
        )
        room_sit = engine.configure_stream(
            "room:non_physical",
            audience_mode="partial_unknown",
            capture_policy=CapturePolicy.NORMAL,
        )

        # Fallback scopes in MCPRegistry must strip household & private:* for voice_attribution.
        fb_dm = await engine.mcp._fallback_allowed_scopes(
            dm_sit,
            speaker_person_id="alice",
            speaker_permission=PermissionTier.OWNER,
            identity_confidence=0.85,
            identity_basis="voice_attribution",
        )
        assert "household" not in fb_dm
        assert "private:alice" not in fb_dm

        fb_room = await engine.mcp._fallback_allowed_scopes(
            room_sit,
            speaker_person_id="alice",
            speaker_permission=PermissionTier.OWNER,
            identity_confidence=0.85,
            identity_basis="voice_attribution",
        )
        assert "household" not in fb_room

        # Worker re-entry on a closed DM stream MUST reject a voice-originated goal (even if
        # _goal_handoff_confidence has 0.85) AND reject when identity_basis entry is absent!
        goal = await engine.goals.create_goal(
            stream_id="dm:alice",
            owner_person_id="alice",
            visibility_scope="public",
            visibility_constraints=("public",),
            audience_revision=dm_sit.audience_revision,
            label=InformationLabel(
                visibility_constraints=("public",),
                capture_policy=CapturePolicy.NORMAL,
                provenance="external_untrusted",
                context_tainted=True,
                source_ids=("src-voice-w1",),
            ),
            summary="Voice worker handoff",
            source_event_id="src-voice-w1",
        )
        awaiting = await engine.goals.update_status(
            goal.goal_id,
            "awaiting_worker",
            bump_version=False,
            expected_version=goal.goal_version,
        )
        assert awaiting is not None
        engine._goal_handoff_confidence[goal.goal_id] = 0.85
        engine._goal_handoff_identity_basis[goal.goal_id] = "voice_attribution"

        from cat_ai.runtime.turn_types import WorkerTurnContext
        from cat_ai.schemas.executive import WorkerResult
        from cat_ai.schemas.perception import InternalEvent
        from cat_ai.workers.base import SubmittedWorkerJob

        job_id = uuid4()
        trace_id = uuid4()
        now = utc_now()
        worker_lbl = InformationLabel(
            visibility_constraints=("public",),
            capture_policy=CapturePolicy.NORMAL,
            provenance="external_untrusted",
            context_tainted=True,
            source_ids=("src-voice-w1",),
        )
        wctx = WorkerTurnContext(
            event=InternalEvent(
                cause="worker_completed",
                stream_id="dm:alice",
                goal_id=goal.goal_id,
                goal_version=awaiting.goal_version,
                payload={"job_id": str(job_id), "worker": "research"},
                rate_limit_key=f"worker:{job_id}",
                created_at=now,
            ),
            goal_id=goal.goal_id,
            event_goal_version=awaiting.goal_version,
            stream_id="dm:alice",
            job_uuid=job_id,
            now=now,
            submitted=SubmittedWorkerJob(
                job_id=job_id,
                goal_id=goal.goal_id,
                goal_version=awaiting.goal_version,
                worker="research",
                stream_id="dm:alice",
                audience_revision=dm_sit.audience_revision,
                handoff_label=worker_lbl,
                owner_person_id="alice",
                trace_id=trace_id,
            ),
            worker_result=WorkerResult(
                job_id=job_id,
                goal_id=goal.goal_id,
                goal_version=awaiting.goal_version,
                worker="research",
                status="ok",
                provenance="external_untrusted",
                summary="Done",
                latency_ms=10,
            ),
            job_id_str=str(job_id),
            worker_name="research",
            status="ok",
            worker_label=worker_lbl,
            summary="Done",
            structured_data={},
            verbatim_block=None,
            error_text="",
            handoff_audience_revision=dm_sit.audience_revision,
            trace_id=trace_id,
            submitted_owner_person_id="alice",
        )
        # Voice-attributed owner is NOT admitted to closed private_dm -> re-entry refused!
        assert await engine._worker_reentry.validate_reentry(wctx) is None

        # Absent _goal_handoff_identity_basis also fails closed to "unverified" -> refused!
        engine._goal_handoff_identity_basis.pop(goal.goal_id, None)
        assert await engine._worker_reentry.validate_reentry(wctx) is None

        # On partial_unknown room, voice-originated worker re-entry IS admitted only with
        # public/stream scopes (NO household) and preserves owner_identity_basis="voice_attribution".
        room_goal = await engine.goals.create_goal(
            stream_id="room:non_physical",
            owner_person_id="alice",
            visibility_scope="public",
            visibility_constraints=("public",),
            audience_revision=room_sit.audience_revision,
            label=worker_lbl,
            summary="Voice room worker",
            source_event_id="src-voice-w1",
        )
        room_awaiting = await engine.goals.update_status(
            room_goal.goal_id,
            "awaiting_worker",
            bump_version=False,
            expected_version=room_goal.goal_version,
        )
        assert room_awaiting is not None
        engine._goal_handoff_confidence[room_goal.goal_id] = 0.85
        engine._goal_handoff_identity_basis[room_goal.goal_id] = "voice_attribution"
        room_wctx = WorkerTurnContext(
            event=InternalEvent(
                cause="worker_completed",
                stream_id="room:non_physical",
                goal_id=room_goal.goal_id,
                goal_version=room_awaiting.goal_version,
                payload={"job_id": str(job_id), "worker": "research"},
                rate_limit_key=f"worker:{job_id}",
                created_at=now,
            ),
            goal_id=room_goal.goal_id,
            event_goal_version=room_awaiting.goal_version,
            stream_id="room:non_physical",
            job_uuid=job_id,
            now=now,
            submitted=SubmittedWorkerJob(
                job_id=job_id,
                goal_id=room_goal.goal_id,
                goal_version=room_awaiting.goal_version,
                worker="research",
                stream_id="room:non_physical",
                audience_revision=room_sit.audience_revision,
                handoff_label=worker_lbl,
                owner_person_id="alice",
                trace_id=trace_id,
            ),
            worker_result=WorkerResult(
                job_id=job_id,
                goal_id=room_goal.goal_id,
                goal_version=room_awaiting.goal_version,
                worker="research",
                status="ok",
                provenance="external_untrusted",
                summary="Done",
                latency_ms=10,
            ),
            job_id_str=str(job_id),
            worker_name="research",
            status="ok",
            worker_label=worker_lbl,
            summary="Done",
            structured_data={},
            verbatim_block=None,
            error_text="",
            handoff_audience_revision=room_sit.audience_revision,
            trace_id=trace_id,
            submitted_owner_person_id="alice",
        )
        adm = await engine._worker_reentry.validate_reentry(room_wctx)
        assert adm is not None
        assert adm.owner_identity_basis == "voice_attribution"
        assert "household" not in adm.allowed_scopes


async def test_m1_m2_m3_l1_coordinator_reminder_ack_mismatch_speech_stop_and_modality(
    tmp_path: Path,
) -> None:
    """M1/M2/M3/L1 regressions on OutputCoordinator:
    - M1: Reminder already delivered to generic sink stays delivered even if audio sink fails.
    - M2: Mismatched ack.playback_id cleans up the minted ticket & does not corrupt other playbacks.
    - M3: handle_speech_stop() does not transiently clear output_active while emit() is active.
    - L1: Audio-only primary emit sets target_modality=Modality.AUDIO.
    """
    harness = _SlotRoutedMockHarness()
    async with _make_engine(tmp_path, harness) as engine:
        sit = engine.configure_stream(
            AUDIO_ROOM,
            audience_mode="partial_unknown",
            physical_audience_unverified=True,
        )
        lbl = InformationLabel(
            visibility_constraints=("public",),
            capture_policy=CapturePolicy.NO_STORE,
            source_ids=("s-coord",),
        )

        # L1: Audio-only primary emit sets target_modality=Modality.AUDIO.
        async def _ok_audio(action: OutgoingAction, ticket: PlaybackTicket) -> PlaybackAck:
            return PlaybackAck(
                playback_id=ticket.playback_id,
                target_stream_id=ticket.target_stream_id,
                delivery_id=ticket.delivery_id,
                playback_epoch=ticket.playback_epoch,
                status="completed",
            )

        engine.output.register_audio_sink(_ok_audio)
        audio_only_out = await engine.output.emit(
            trace_id=uuid4(),
            goal_id=uuid4(),
            target_stream_id=AUDIO_ROOM,
            text="Spoken reply.",
            source_event_ids=["s-coord"],
            visibility_scope="public",
            persist_efference=False,
            label=lbl,
            expected_audience_revision=sit.audience_revision,
            allowed_scopes=(f"stream:{AUDIO_ROOM}", "public"),
        )
        assert audio_only_out is not None
        assert audio_only_out.target_modality == Modality.AUDIO

    # M2: Wrong playback_id ack retires the minted ticket without corrupting concurrent playbacks.
    async with _make_engine(tmp_path, harness, db_path=tmp_path / "m2.db") as engine:
        sit = engine.configure_stream(
            AUDIO_ROOM,
            audience_mode="partial_unknown",
            physical_audience_unverified=True,
        )
        lbl = InformationLabel(
            visibility_constraints=("public",),
            capture_policy=CapturePolicy.NO_STORE,
            source_ids=("s-m2",),
        )
        first_started = asyncio.Event()
        first_release = asyncio.Event()
        first_ticket_holder: list[PlaybackTicket] = []

        async def _mismatched_sink(action: OutgoingAction, ticket: PlaybackTicket) -> PlaybackAck:
            if action.text == "first":
                first_ticket_holder.append(ticket)
                first_started.set()
                await first_release.wait()
                return PlaybackAck(
                    playback_id=ticket.playback_id,
                    target_stream_id=ticket.target_stream_id,
                    delivery_id=ticket.delivery_id,
                    playback_epoch=ticket.playback_epoch,
                    status="completed",
                )
            # Buggy second sink returns the FIRST playback's ID!
            return PlaybackAck(
                playback_id=first_ticket_holder[0].playback_id,
                target_stream_id=ticket.target_stream_id,
                delivery_id=ticket.delivery_id,
                playback_epoch=ticket.playback_epoch,
                status="completed",
            )

        engine.output.register_audio_sink(_mismatched_sink)
        t1 = asyncio.create_task(
            engine.output.emit(
                trace_id=uuid4(),
                goal_id=uuid4(),
                target_stream_id=AUDIO_ROOM,
                text="first",
                source_event_ids=["s-m2"],
                visibility_scope="public",
                persist_efference=False,
                label=lbl,
                expected_audience_revision=sit.audience_revision,
                allowed_scopes=(f"stream:{AUDIO_ROOM}", "public"),
            )
        )
        await asyncio.wait_for(first_started.wait(), timeout=1.0)

        out_bad = await engine.output.emit(
            trace_id=uuid4(),
            goal_id=uuid4(),
            target_stream_id=AUDIO_ROOM,
            text="second",
            source_event_ids=["s-m2"],
            visibility_scope="public",
            persist_efference=False,
            label=lbl,
            expected_audience_revision=sit.audience_revision,
            allowed_scopes=(f"stream:{AUDIO_ROOM}", "public"),
        )
        assert out_bad is None
        # First ticket MUST still be active; second ticket MUST have been cleaned up!
        active_ids = set(engine.output._active_playbacks.get(AUDIO_ROOM, ()))
        assert active_ids == {first_ticket_holder[0].playback_id}
        assert engine.world_state.is_output_active(AUDIO_ROOM) is True

        first_release.set()
        out_first = await asyncio.wait_for(t1, timeout=1.0)
        assert out_first is not None
        assert AUDIO_ROOM not in engine.output._active_playbacks
        assert engine.world_state.is_output_active(AUDIO_ROOM) is False

    # M1 & M3: Generic sink + failing audio sink for reminder; handle_speech_stop mid-emit.
    async with _make_engine(tmp_path, harness, db_path=tmp_path / "m1_m3.db") as engine:
        sit = engine.configure_stream(
            AUDIO_ROOM,
            audience_mode="partial_unknown",
            physical_audience_unverified=True,
        )
        lbl = InformationLabel(
            visibility_constraints=("public",),
            capture_policy=CapturePolicy.NO_STORE,
            source_ids=("s-m1",),
        )
        generic_seen: list[OutgoingAction] = []
        observed_active_after_stop: list[bool] = []

        async def _generic_sink(action: OutgoingAction) -> None:
            generic_seen.append(action)

        async def _failing_audio_sink(
            _action: OutgoingAction, ticket: PlaybackTicket
        ) -> PlaybackAck:
            engine.output.handle_speech_stop(AUDIO_ROOM)
            # M3: emit() is still running (_active_emits > 0), so output_active must stay True!
            observed_active_after_stop.append(engine.world_state.is_output_active(AUDIO_ROOM))
            return PlaybackAck(
                playback_id=ticket.playback_id,
                target_stream_id=ticket.target_stream_id,
                delivery_id=ticket.delivery_id,
                playback_epoch=ticket.playback_epoch,
                status="interrupted",
                reason="speech_stop",
            )

        engine.register_output_sink(_generic_sink)
        engine.output.register_audio_sink(_failing_audio_sink)

        rem_out = await engine.output.emit(
            trace_id=uuid4(),
            goal_id=uuid4(),
            target_stream_id=AUDIO_ROOM,
            text="Reminder: Check the oven",
            delivery_kind="reminder",
            delivery_id="del-m1",
            source_event_ids=["s-m1"],
            visibility_scope="public",
            persist_efference=False,
            label=lbl,
            expected_audience_revision=sit.audience_revision,
            allowed_scopes=(f"stream:{AUDIO_ROOM}", "public"),
        )
        # M1: Generic sink delivered the reminder, so emit() succeeds (no duplicate DUE retry).
        assert rem_out is not None
        assert len(generic_seen) == 1
        # M3: During active emit, handle_speech_stop() kept output_active=True; after exit -> False.
        assert observed_active_after_stop == [True]
        assert engine.world_state.is_output_active(AUDIO_ROOM) is False


async def test_m4_mcp_registry_validate_dispatch_context_enforces_identity_basis(
    tmp_path: Path,
) -> None:
    """M4: MCPRegistry._validate_dispatch_context() enforces acting_identity_basis on closed streams."""
    harness = _SlotRoutedMockHarness()
    async with _make_engine(tmp_path, harness) as engine:
        dm_sit = engine.configure_stream(
            "dm:alice",
            audience_mode="private_dm",
            known_audience_ids=("alice",),
        )
        now = utc_now()
        reason_voice = engine.mcp._validate_dispatch_context(
            sit=dm_sit,
            acting_person_id="alice",
            acting_confidence=0.85,
            acting_identity_basis="voice_attribution",
            labels=(),
            now=now,
        )
        assert reason_voice == "sender_no_longer_admitted_to_stream"

        reason_auth = engine.mcp._validate_dispatch_context(
            sit=dm_sit,
            acting_person_id="alice",
            acting_confidence=1.0,
            acting_identity_basis="authenticated",
            labels=(),
            now=now,
        )
        assert reason_auth is None


async def test_l2_disabled_speaker_id_consumes_attestation_and_missing_audio_yaml_defaults(
    tmp_path: Path,
) -> None:
    """L2 & L3: Disabled speaker-ID still consumes one-shot attestation tokens so they cannot be
    replayed after re-enabling, and missing config/audio.yaml loads fail-closed defaults."""
    # Missing audio.yaml fallback
    cfg_dir = tmp_path / "cfg_no_audio"
    cfg_dir.mkdir()
    for fname in ("models.yaml", "salience.yaml", "security.yaml", "mcp_servers.yaml"):
        (cfg_dir / fname).write_text((Path("config") / fname).read_text(encoding="utf-8"))
    cfg = load_config(cfg_dir)
    assert cfg.audio.enabled is False
    assert cfg.audio.room_policy.physical_audience_unverified is True
    assert cfg.audio.room_policy.default_capture_policy == CapturePolicy.NO_STORE

    # L2: Token issued while enabled, presented while disabled, MUST be consumed (no replay!).
    harness = _SlotRoutedMockHarness()
    async with _make_engine(tmp_path, harness, speaker_id_enabled=False) as engine:
        await _enroll_voiceprint(engine, person_id="alice", voiceprint_id="vp_alice_01")
        sess = engine.identity.audio_ingress.register_session("mic-l2")
        p_id = uuid4()
        tok = engine.identity.audio_ingress.issue_attestation(
            AudioSpeakerAttestation(
                percept_id=p_id,
                utterance_id="utt-l2",
                adapter_session_id=sess,
                voiceprint_id="vp_alice_01",
                similarity_score=0.95,
                top2_margin=0.25,
                voiced_duration_ms=1500,
            )
        )
        src = SourceHint(channel=AUDIO_CHANNEL, biometric_ref=tok, confidence=0.95)
        res_disabled = await engine.identity.resolve(
            src, audience_mode="partial_unknown", modality=Modality.AUDIO, percept_id=p_id
        )
        assert res_disabled.person_id is None
        assert res_disabled.identity_basis == "unverified"

        # Now flip speaker-ID enabled and replay the exact same token -> MUST fail closed!
        engine.identity._audio_speaker_cfg = AudioSpeakerIdConfig(enabled=True)
        res_replay = await engine.identity.resolve(
            src, audience_mode="partial_unknown", modality=Modality.AUDIO, percept_id=p_id
        )
        assert res_replay.person_id is None
        assert res_replay.identity_basis == "unverified"

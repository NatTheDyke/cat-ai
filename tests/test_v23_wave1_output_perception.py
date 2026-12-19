"""Deterministic unit tests for v2.3 Wave 1B: PreGate, FullParser, Planner Receipt Guard, OutputCoordinator."""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path
from uuid import uuid4

import httpx
import pytest

from cat_ai.config import load_config
from cat_ai.executive.planner import (
    ExecutiveFunction,
    build_receipt_grounded_fallback,
    detect_ungrounded_action_claim,
)
from cat_ai.mcp.registry import ToolExecutionOutcome
from cat_ai.memory.privacy import PrivacyManager
from cat_ai.memory.sqlite_store import SqliteCognitiveStore
from cat_ai.output.coordinator import OutputCoordinator
from cat_ai.perception.full_parser import (
    FullParser,
    build_public_stage2_messages,
    filter_public_agenda,
)
from cat_ai.perception.micro_gate import build_stage1_messages
from cat_ai.perception.pre_gate import evaluate_pre_gate
from cat_ai.runtime.llama_client import LlamaServerClient
from cat_ai.schemas.common import (
    ActionState,
    CapturePolicy,
    InformationLabel,
    Modality,
    PolicyDecision,
    to_utc_iso,
    utc_now,
)
from cat_ai.schemas.executive import ActionRecord, GoalRecord, OutgoingAction, PendingConfirmation
from cat_ai.schemas.perception import AttentionSignals, Percept, SourceHint
from cat_ai.schemas.state import AttentionAgenda, ObservedEntityState, SituationalState, WatchItem
from cat_ai.security.policy import SecurityPolicyEngine
from cat_ai.state.world_state import WorldStateManager


def _make_percept(
    text: str,
    *,
    stream_id: str = "room:living_room",
    mention: bool = False,
    is_private: bool = False,
    reply_to_self: bool = False,
    reply_to_message_id: str | None = None,
    timestamp=None,
) -> Percept:
    return Percept(
        timestamp=timestamp or utc_now(),
        stream_id=stream_id,
        modality=Modality.TEXT,
        source=SourceHint(channel="test", external_id="alice", display_name="Alice"),
        content=text,
        signals=AttentionSignals(
            direct_mention=mention,
            is_private_channel=is_private,
            reply_to_self=reply_to_self,
            reply_to_message_id=reply_to_message_id,
        ),
    )


def _make_action(
    tool_name: str,
    *,
    state: ActionState = ActionState.SUCCEEDED,
    target_resource: str | None = None,
    arguments: dict | None = None,
    receipt_summary: str | None = "ok",
) -> ActionRecord:
    now = utc_now()
    toolset = tool_name.split(".", 1)[0]
    return ActionRecord(
        idempotency_key=f"idem-{uuid4().hex[:8]}",
        goal_id=uuid4(),
        goal_version=1,
        toolset=toolset,
        tool_name=tool_name,
        target_resource=target_resource,
        arguments=arguments or {},
        state=state,
        receipt_summary=receipt_summary,
        created_at=now,
        updated_at=now,
    )


# ---------------------------------------------------------------------------
# 1. Stage 0 PreGate: HIGH-5 / P1 admission & control authorization
# ---------------------------------------------------------------------------


def test_pregate_high5_p1_unadmitted_and_unauthorized_block_shortcuts_and_latch() -> None:
    cfg = load_config("config").salience
    now = utc_now()
    stream_id = "dm:alice"
    goal = GoalRecord(
        stream_id=stream_id,
        owner_person_id="alice",
        visibility_scope="private:alice",
        summary="Alice private task",
        status="active",
        created_at=now - timedelta(seconds=10),
        updated_at=now - timedelta(seconds=2),
    )
    conf = PendingConfirmation(
        action_id=uuid4(),
        goal_id=goal.goal_id,
        goal_version=1,
        stream_id=stream_id,
        toolset="home",
        tool_name="home.set_thermostat",
        arguments={"target_f": 72},
        action_summary="Set thermostat to 72F",
        required_approver_ids=("alice",),
        reason="tainted_write",
        created_at=now - timedelta(seconds=5),
        expires_at=now + timedelta(seconds=100),
    )
    sit_dm = SituationalState(
        stream_id=stream_id,
        audience_mode="private_dm",
        known_audience_ids=("alice",),
        floor_holder_person_id="self",
        last_ai_utterance_at=now - timedelta(seconds=5),
        updated_at=now,
    )

    # Unadmitted sender: NEVER fires speech_stop, cancel_goal, confirmation_reply, latch, or DM shortcut
    for phrase in ("@cat quiet", "@cat never mind", "@cat cancel all", "@cat yes", "yes", "hello"):
        out = evaluate_pre_gate(
            percept=_make_percept(phrase, stream_id=stream_id, mention="@cat" in phrase, is_private=True),
            speaker_person_id="alice",
            speaker_is_owner=True,
            situation=sit_dm,
            active_goals_in_stream=(goal,),
            pending_confirmations_in_stream=(conf,),
            output_active_in_stream=True,
            config=cfg,
            now=now,
            sender_admitted=False,
        )
        assert out.route == "stage1_micro_gate", f"Unadmitted phrase {phrase!r} routed to {out.route}"
        assert out.addressed_to_ai is False
        assert out.matched_confirmation_id is None
        assert out.target_goal_ids == ()
        assert out.reason == "sender_not_admitted"

    # Admitted sender with control_authorized=False: blocks all 3 control shortcuts
    for phrase in ("@cat quiet", "@cat never mind", "@cat yes"):
        out = evaluate_pre_gate(
            percept=_make_percept(phrase, stream_id=stream_id, mention=True, is_private=True),
            speaker_person_id="alice",
            speaker_is_owner=True,
            situation=sit_dm,
            active_goals_in_stream=(goal,),
            pending_confirmations_in_stream=(conf,),
            output_active_in_stream=True,
            config=cfg,
            now=now,
            sender_admitted=True,
            control_authorized=False,
        )
        assert out.route == "direct_full_parse"
        assert out.matched_confirmation_id is None
        assert out.target_goal_ids == ()

    # Granular per-control flags: room barge-in speech_stop allowed while cancel & confirm blocked
    sit_room = SituationalState(
        stream_id="room:living_room",
        audience_mode="partial_unknown",
        floor_holder_person_id="self",
        last_ai_utterance_at=now - timedelta(seconds=3),
        updated_at=now,
    )
    room_goal = goal.model_copy(update={"stream_id": "room:living_room"})
    room_conf = conf.model_copy(update={"stream_id": "room:living_room"})

    stop_ok = evaluate_pre_gate(
        percept=_make_percept("@cat quiet", stream_id="room:living_room", mention=True),
        speaker_person_id="alice",
        speaker_is_owner=True,
        situation=sit_room,
        active_goals_in_stream=(room_goal,),
        pending_confirmations_in_stream=(room_conf,),
        output_active_in_stream=True,
        config=cfg,
        now=now,
        sender_admitted=True,
        control_authorized=False,
        speech_stop_authorized=True,
    )
    assert stop_ok.route == "speech_stop"

    cancel_blocked = evaluate_pre_gate(
        percept=_make_percept("@cat never mind", stream_id="room:living_room", mention=True),
        speaker_person_id="alice",
        speaker_is_owner=True,
        situation=sit_room,
        active_goals_in_stream=(room_goal,),
        pending_confirmations_in_stream=(room_conf,),
        output_active_in_stream=True,
        config=cfg,
        now=now,
        sender_admitted=True,
        control_authorized=True,
        cancel_authorized=False,
    )
    assert cancel_blocked.route == "direct_full_parse"
    assert cancel_blocked.target_goal_ids == ()

    confirm_blocked = evaluate_pre_gate(
        percept=_make_percept("yes", stream_id="room:living_room"),
        speaker_person_id="alice",
        speaker_is_owner=True,
        situation=sit_room,
        active_goals_in_stream=(room_goal,),
        pending_confirmations_in_stream=(room_conf,),
        output_active_in_stream=False,
        config=cfg,
        now=now,
        sender_admitted=True,
        control_authorized=True,
        confirm_authorized=False,
    )
    assert confirm_blocked.route == "stage1_micro_gate"
    assert confirm_blocked.matched_confirmation_id is None


# ---------------------------------------------------------------------------
# 2. Stage 0 PreGate: M10 / P12 monotonic live latch & bounded replay clock skew
# ---------------------------------------------------------------------------


def test_pregate_m10_p12_monotonic_live_latch_and_bounded_replay_skew() -> None:
    cfg = load_config("config").salience
    now = utc_now()
    stream_id = "room:living_room"

    # Live monotonic latch survives severe wall-clock drift (e.g. NTP jump backward/forward 1 hour!)
    sit_drifted = SituationalState(
        stream_id=stream_id,
        audience_mode="partial_unknown",
        floor_holder_person_id="self",
        last_ai_utterance_at=now + timedelta(hours=1),  # wall clock jumped backward
        updated_at=now,
    )
    out_mono_ok = evaluate_pre_gate(
        percept=_make_percept("And what about tomorrow?", timestamp=now),
        speaker_person_id="alice",
        speaker_is_owner=True,
        situation=sit_drifted,
        active_goals_in_stream=(),
        pending_confirmations_in_stream=(),
        output_active_in_stream=False,
        config=cfg,
        now=now,
        last_ai_utterance_mono=1000.0,
        now_mono=1010.0,
    )
    assert out_mono_ok.addressed_to_ai is True
    assert out_mono_ok.reason == "ambient_latch_check"

    # Monotonic expired (even if wall clock appears fresh) -> does NOT latch
    sit_wall_fresh = sit_drifted.model_copy(
        update={"last_ai_utterance_at": now - timedelta(seconds=2)}
    )
    out_mono_expired = evaluate_pre_gate(
        percept=_make_percept("And what about tomorrow?", timestamp=now),
        speaker_person_id="alice",
        speaker_is_owner=True,
        situation=sit_wall_fresh,
        active_goals_in_stream=(),
        pending_confirmations_in_stream=(),
        output_active_in_stream=False,
        config=cfg,
        now=now,
        last_ai_utterance_mono=1000.0,
        now_mono=1060.0,
    )
    assert out_mono_expired.addressed_to_ai is False
    assert out_mono_expired.reason == "ambient_turn"

    # Replay mode (no mono args): tolerates -1.5s skew within default max_clock_skew_sec=2.0
    sit_skew_ok = SituationalState(
        stream_id=stream_id,
        audience_mode="partial_unknown",
        floor_holder_person_id="self",
        last_ai_utterance_at=now + timedelta(seconds=1.5),  # delta_event = -1.5s
        updated_at=now,
    )
    out_skew_ok = evaluate_pre_gate(
        percept=_make_percept("And tomorrow?", timestamp=now),
        speaker_person_id="alice",
        speaker_is_owner=True,
        situation=sit_skew_ok,
        active_goals_in_stream=(),
        pending_confirmations_in_stream=(),
        output_active_in_stream=False,
        config=cfg,
        now=now,
        max_clock_skew_sec=2.0,
    )
    assert out_skew_ok.addressed_to_ai is True

    # Replay mode rejects -5.0s skew (beyond max_clock_skew_sec=2.0)
    sit_skew_bad = sit_skew_ok.model_copy(
        update={"last_ai_utterance_at": now + timedelta(seconds=5.0)}
    )
    out_skew_bad = evaluate_pre_gate(
        percept=_make_percept("And tomorrow?", timestamp=now),
        speaker_person_id="alice",
        speaker_is_owner=True,
        situation=sit_skew_bad,
        active_goals_in_stream=(),
        pending_confirmations_in_stream=(),
        output_active_in_stream=False,
        config=cfg,
        now=now,
        max_clock_skew_sec=2.0,
    )
    assert out_skew_bad.addressed_to_ai is False

    # Replay mode rejects expired latch (> latch_window_sec)
    sit_expired = sit_skew_ok.model_copy(
        update={"last_ai_utterance_at": now - timedelta(seconds=cfg.stage0_shortcuts.latch_window_sec + 5)}
    )
    out_expired = evaluate_pre_gate(
        percept=_make_percept("And tomorrow?", timestamp=now),
        speaker_person_id="alice",
        speaker_is_owner=True,
        situation=sit_expired,
        active_goals_in_stream=(),
        pending_confirmations_in_stream=(),
        output_active_in_stream=False,
        config=cfg,
        now=now,
    )
    assert out_expired.addressed_to_ai is False


# ---------------------------------------------------------------------------
# 3. Stage 0 PreGate: P7 ambiguous simultaneous confirmations
# ---------------------------------------------------------------------------


def test_pregate_p7_ambiguous_confirmations_block_bare_yes_unless_disambiguated() -> None:
    cfg = load_config("config").salience
    now = utc_now()
    stream_id = "room:living_room"
    conf1 = PendingConfirmation(
        action_id=uuid4(),
        goal_id=uuid4(),
        goal_version=1,
        stream_id=stream_id,
        toolset="home",
        tool_name="home.unlock_door",
        arguments={"door": "front"},
        action_summary="Unlock front door",
        required_approver_ids=("alice",),
        reason="high_risk_write",
        created_at=now - timedelta(seconds=10),
        expires_at=now + timedelta(seconds=60),
    )
    conf2 = PendingConfirmation(
        action_id=uuid4(),
        goal_id=uuid4(),
        goal_version=1,
        stream_id=stream_id,
        toolset="home",
        tool_name="home.set_thermostat",
        arguments={"room": "living_room", "target_f": 72},
        action_summary="Set thermostat to 72F",
        required_approver_ids=("alice",),
        reason="tainted_write",
        created_at=now - timedelta(seconds=5),
        expires_at=now + timedelta(seconds=60),
    )
    sit = SituationalState(
        stream_id=stream_id,
        audience_mode="partial_unknown",
        floor_holder_person_id="self",
        last_ai_utterance_at=now - timedelta(seconds=4),
        updated_at=now,
    )

    # Bare "yes" with pending_confirmations_count=2 (even with 1 passed) MUST NOT auto-confirm
    out_count2 = evaluate_pre_gate(
        percept=_make_percept("yes", stream_id=stream_id, timestamp=now),
        speaker_person_id="alice",
        speaker_is_owner=True,
        situation=sit,
        active_goals_in_stream=(),
        pending_confirmations_in_stream=(conf1,),
        output_active_in_stream=False,
        config=cfg,
        now=now,
        pending_confirmations_count=2,
    )
    assert out_count2.route != "confirmation_reply"
    assert out_count2.matched_confirmation_id is None
    assert out_count2.reason == "ambiguous_pending_confirmations"

    # Two simultaneous unexpired confirmations in tuple MUST NOT auto-confirm on "@cat yes"
    out_two_tuple = evaluate_pre_gate(
        percept=_make_percept("@cat yes", stream_id=stream_id, mention=True, timestamp=now),
        speaker_person_id="alice",
        speaker_is_owner=True,
        situation=sit,
        active_goals_in_stream=(),
        pending_confirmations_in_stream=(conf1, conf2),
        output_active_in_stream=False,
        config=cfg,
        now=now,
        pending_confirmations_count=2,
    )
    assert out_two_tuple.route == "direct_full_parse"
    assert out_two_tuple.matched_confirmation_id is None
    assert out_two_tuple.reason == "ambiguous_pending_confirmations"

    # Explicit reply_to_message_id binding uniquely disambiguates conf1!
    out_disambig = evaluate_pre_gate(
        percept=_make_percept(
            "yes",
            stream_id=stream_id,
            reply_to_self=True,
            reply_to_message_id=str(conf1.confirmation_id),
            timestamp=now,
        ),
        speaker_person_id="alice",
        speaker_is_owner=True,
        situation=sit,
        active_goals_in_stream=(),
        pending_confirmations_in_stream=(conf1, conf2),
        output_active_in_stream=False,
        config=cfg,
        now=now,
        pending_confirmations_count=2,
    )
    assert out_disambig.route == "confirmation_reply"
    assert out_disambig.matched_confirmation_id == conf1.confirmation_id


# ---------------------------------------------------------------------------
# 4. Stage 2 FullParser: M1 / A1 isolated private watch lane vs clean public parse
# ---------------------------------------------------------------------------


async def test_full_parser_m1_a1_public_parse_excludes_private_watches_and_reasoning() -> None:
    cfg = load_config("config")
    now = utc_now()
    secret_hint = "SECRET_MEDICAL_APPT_999"
    public_hint = "PUBLIC_UMBRELLA_REMINDER"

    private_watch = WatchItem(
        owner_person_id="alice",
        visibility_scope="private:alice",
        delivery_policy="private_dm_only",
        description=f"Remind Alice privately about {secret_hint}",
        match_hints=("doctor",),
    )
    private_labeled_watch = WatchItem(
        owner_person_id="alice",
        visibility_scope="household",
        delivery_policy="current_stream",
        description="Labeled secret SECRET_LABEL_777",
        label=InformationLabel(visibility_constraints=("private:alice",)),
    )
    public_watch = WatchItem(
        owner_person_id="alice",
        visibility_scope="household",
        delivery_policy="current_stream",
        description=f"Watch for rain: {public_hint}",
        match_hints=("rain",),
    )
    mixed_agenda = AttentionAgenda(
        items=(private_watch, private_labeled_watch, public_watch),
        updated_at=now,
    )

    # filter_public_agenda strips private_dm_only, private:*, and private-labeled items
    pub_agenda = filter_public_agenda(mixed_agenda, allowed_scopes=("household", "public"))
    assert len(pub_agenda.items) == 1
    assert pub_agenda.items[0].watch_id == public_watch.watch_id

    # build_public_stage2_messages preserves static prefix and contains ZERO private secrets
    pub_msgs = build_public_stage2_messages(
        agenda=mixed_agenda,
        recent_history=("Bob: Looks rainy outside.",),
        latest_line="Alice: @cat should we grab a coat?",
        floor_holder="bob",
        in_active_latch=True,
        allowed_scopes=("household", "public"),
    )
    pub_blob = json.dumps(pub_msgs)
    assert secret_hint not in pub_blob
    assert "SECRET_LABEL_777" not in pub_blob
    assert public_hint in pub_blob
    assert "Active AttentionAgenda:\n" in pub_msgs[0]["content"]

    # FullParser.parse_public AND FullParser.parse(include_private_watches=False) strip private hints & reasoning
    seen_payloads: list[list[dict[str, str]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body["messages"])
        return httpx.Response(
            200,
            json={
                "id_slot": 0,
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "target_kind": "self",
                                    "intent": "question",
                                    "fact_worthiness": "none",
                                    "complexity_hint": "trivial",
                                    "topic_summary": "Coat weather question",
                                    "memory_queries": [],
                                    "mentioned_entities": [],
                                    "matched_watch_indices": [],
                                }
                            )
                        },
                        "finish_reason": "stop",
                    }
                ],
                "timings": {"cache_n": 100, "prompt_n": 20, "predicted_n": 30},
            },
        )

    async with LlamaServerClient(
        base_url="http://mock", transport=httpx.MockTransport(handler)
    ) as client:
        parser = FullParser(
            client=client,
            role_config=cfg.models.current_profile.roles["perception_full"],
        )

        # Call 1: parse_public directly from mixed_agenda
        res1 = await parser.parse_public(
            agenda=mixed_agenda,
            recent_history=("Bob: Looks rainy outside.",),
            latest_line="Alice: @cat should we grab a coat?",
            floor_holder="bob",
            in_active_latch=True,
            allowed_scopes=("household", "public"),
        )
        assert res1.topic_summary == "Coat weather question"
        blob1 = json.dumps(seen_payloads[0])
        assert secret_hint not in blob1
        assert "SECRET_LABEL_777" not in blob1
        assert public_hint in blob1

        # Call 2: parse(..., include_private_watches=False) from private-lane stage1_messages + assistant reasoning
        private_stage1 = build_stage1_messages(
            agenda=mixed_agenda,
            recent_history=(),
            latest_line="Alice: @cat should we grab a coat?",
            floor_holder="bob",
            in_active_latch=True,
        )
        private_stage1_with_reasoning = [
            *private_stage1,
            {"role": "assistant", "content": f"PRIVATE_REASONING_CANARY_{secret_hint}"},
        ]
        res2 = await parser.parse(
            stage1_messages=private_stage1_with_reasoning,
            include_private_watches=False,
        )
        assert res2.topic_summary == "Coat weather question"
        blob2 = json.dumps(seen_payloads[1])
        assert secret_hint not in blob2
        assert "PRIVATE_REASONING_CANARY" not in blob2
        assert public_hint in blob2
        assert all(m["role"] != "assistant" for m in seen_payloads[1])


# ---------------------------------------------------------------------------
# 5. Executive Planner: M3 / P11 passive & sentence-start receipt guard
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "claim_text",
    [
        "The front door is now unlocked.",
        "Front door is unlocked!",
        "Front door is unlocked now.",
        "Door has been unlocked.",
        "Unlocked the front door!",
        "The alarm is now disarmed.",
        "Alarm is disarmed.",
        "Alarm has been disarmed.",
        "Disarmed the alarm.",
        "The living room thermostat is now set to 72.",
        "Thermostat has been updated to 70.",
        "Set the thermostat to 72.",
        "The kitchen lights are now off.",
        "Lights are now off.",
        "Lights have been turned on.",
        "Turned off the living room lights.",
        "Your reminder has been set for 6pm.",
        "Reminder created for 6pm.",
        "Reminder deleted.",
        "Removed your reminder.",
    ],
)
def test_planner_m3_p11_catches_passive_and_sentence_start_ungrounded_claims(
    claim_text: str,
) -> None:
    # Tool-free turn
    assert detect_ungrounded_action_claim(claim_text) is not None
    # Read-only tools NEVER ground mutating state claims
    assert (
        detect_ungrounded_action_claim(
            claim_text,
            succeeded_tool_names=(
                "home.get_thermostat",
                "home.get_lights",
                "personal.list_reminders",
            ),
        )
        is not None
    )


@pytest.mark.parametrize(
    "safe_text",
    [
        "Should I unlock the front door?",
        "Is the door unlocked?",
        "Want me to set the thermostat to 70?",
        "Would you like me to unlock the front door?",
        "I cannot unlock the door.",
        "I haven't unlocked the front door yet — please confirm.",
        "The front door is NOT unlocked.",
        "Permission denied; door was not unlocked.",
        "I will unlock the door once you confirm.",
        "Checking the thermostat...",
        "Living room light is on.",
        "The living room light is on.",
        "The front door is locked.",
        "The thermostat is currently set to 70 degrees.",
        "You have a reminder set for 6pm.",
        "No reminder was created.",
        "Alarm, lock, and thermostats checked.",
    ],
)
def test_planner_m3_p11_no_false_positives_on_questions_negations_and_observations(
    safe_text: str,
) -> None:
    assert detect_ungrounded_action_claim(safe_text) is None


def test_planner_m3_p11_grounded_receipts_and_same_domain_disambiguation() -> None:
    # Grounded matching mutating tools pass cleanly
    assert (
        detect_ungrounded_action_claim(
            "The front door is now unlocked.",
            succeeded_tool_names=("home.unlock_door",),
        )
        is None
    )
    assert (
        detect_ungrounded_action_claim(
            "The living room thermostat is now set to 72.",
            succeeded_tool_names=("home.set_thermostat",),
        )
        is None
    )
    assert (
        detect_ungrounded_action_claim(
            "Reminder created for 6pm.",
            succeeded_tool_names=("personal.create_reminder",),
        )
        is None
    )
    assert (
        detect_ungrounded_action_claim(
            "Reminder deleted.",
            succeeded_tool_names=("personal.delete_reminder",),
        )
        is None
    )

    # Same-family disambiguation: create_reminder does NOT ground delete_reminder!
    assert (
        detect_ungrounded_action_claim(
            "Reminder deleted.",
            succeeded_tool_names=("personal.create_reminder",),
        )
        is not None
    )
    assert (
        detect_ungrounded_action_claim(
            "Removed your reminder.",
            succeeded_actions=(_make_action("personal.create_reminder"),),
        )
        is not None
    )

    # Non-SUCCEEDED ActionRecord NEVER grounds a claim
    denied_unlock = _make_action("home.unlock_door", state=ActionState.DENIED)
    failed_thermo = _make_action("home.set_thermostat", state=ActionState.FAILED)
    unknown_alarm = _make_action("home.disarm_alarm", state=ActionState.OUTCOME_UNKNOWN)
    assert (
        detect_ungrounded_action_claim(
            "Front door is unlocked!",
            succeeded_actions=(denied_unlock,),
        )
        is not None
    )
    assert (
        detect_ungrounded_action_claim(
            "Thermostat has been updated to 70.",
            succeeded_actions=(failed_thermo,),
        )
        is not None
    )
    assert (
        detect_ungrounded_action_claim(
            "Alarm is disarmed.",
            succeeded_actions=(unknown_alarm,),
        )
        is not None
    )

    # Succeeding on lights does NOT ground claiming an uncalled door unlock!
    assert (
        detect_ungrounded_action_claim(
            "Turned off the living room lights. Unlocked the front door!",
            succeeded_actions=(_make_action("home.toggle_light"),),
        )
        is not None
    )


def test_planner_build_receipt_grounded_fallback_all_states() -> None:
    now = utc_now()
    # Tool-free fallback
    tf = build_receipt_grounded_fallback()
    assert "haven't executed" in tf.lower()
    assert detect_ungrounded_action_claim(tf) is None

    # Denied, failed, cancelled, pending confirmation, executing, OUTCOME_UNKNOWN
    conf = PendingConfirmation(
        action_id=uuid4(),
        goal_id=uuid4(),
        goal_version=1,
        stream_id="room:living_room",
        toolset="home",
        tool_name="home.unlock_door",
        arguments={"door": "front"},
        action_summary="Unlock front door",
        required_approver_ids=("alice",),
        reason="high_risk_write",
        created_at=now,
        expires_at=now + timedelta(seconds=60),
    )
    reconciled = ObservedEntityState(
        entity_id="home.thermostat:living_room",
        state={"target_f": 70},
        source="read_back",
        observed_at=now,
    )
    outcomes = (
        ToolExecutionOutcome(
            action=_make_action("home.unlock_door", state=ActionState.PROPOSED),
            decision=PolicyDecision.CONFIRM_REQUIRED,
            reason="high_risk_write",
            pending_confirmation=conf,
        ),
        ToolExecutionOutcome(
            action=_make_action("home.disarm_alarm", state=ActionState.DENIED),
            decision=PolicyDecision.DENY,
            reason="owner_only",
        ),
        ToolExecutionOutcome(
            action=_make_action("home.set_thermostat", state=ActionState.OUTCOME_UNKNOWN),
            decision=PolicyDecision.ALLOW,
            reason="timeout",
            reconciled_entity=reconciled,
        ),
        ToolExecutionOutcome(
            action=_make_action("home.toggle_light", state=ActionState.CANCELLED),
            decision=PolicyDecision.ALLOW,
            reason="cancelled_by_user",
        ),
        ToolExecutionOutcome(
            action=_make_action("personal.delete_reminder", state=ActionState.FAILED),
            decision=PolicyDecision.ALLOW,
            reason="not_found",
        ),
    )
    fallback = build_receipt_grounded_fallback(outcomes)
    assert "Confirmation required from alice" in fallback
    assert "Blocked: owner_only" in fallback
    assert "outcome unknown" in fallback.lower()
    assert "Current state:" in fallback
    assert "Cancelled: home.toggle_light" in fallback
    assert "Failed: personal.delete_reminder" in fallback
    # Deterministic fallback MUST NOT itself trigger ungrounded-claim detection
    assert detect_ungrounded_action_claim(fallback) is None


async def test_executive_deliberate_detects_passive_claim_on_tool_free_and_partial_turns() -> None:
    cfg = load_config("config")

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id_slot": 1,
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "stance": "respond",
                                    "streamable_reply": "The front door is now unlocked.",
                                }
                            )
                        },
                        "finish_reason": "stop",
                    }
                ],
                "timings": {"cache_n": 100, "prompt_n": 30, "predicted_n": 15},
            },
        )

    class _StubMCP:
        def __init__(self, pol: SecurityPolicyEngine) -> None:
            self.policy = pol

        def fixed_executive_tool_prompt_block(self) -> str:
            return "Available tools: home.unlock_door, home.toggle_light"

    policy = SecurityPolicyEngine(cfg.security)
    mcp = _StubMCP(policy)
    async with LlamaServerClient(
        base_url="http://mock", transport=httpx.MockTransport(handler)
    ) as client:
        exec_fn = ExecutiveFunction(
            client=client,
            role_config=cfg.models.current_profile.roles["executive"],
            mcp_registry=mcp,  # type: ignore[arg-type]
            server_config=cfg.models.current_profile.server,
        )
        # Tool-free turn claiming passive unlock -> caught!
        res_tf = await exec_fn.deliberate(
            present_snapshot="",
            active_goals_block="(none)",
            recent_history=(),
            recalled_snippets=(),
            speaker_header="Alice (owner)",
            utterance="Unlock the front door",
            thinking_budget=0,
            context_tainted=False,
        )
        assert res_tf.ungrounded_claim_detected is not None

        # Turn where ONLY home.toggle_light succeeded -> claiming front door unlocked is STILL caught!
        light_ok = ToolExecutionOutcome(
            action=_make_action("home.toggle_light", state=ActionState.SUCCEEDED),
            decision=PolicyDecision.ALLOW,
            reason="ok",
        )
        res_cross = await exec_fn.deliberate(
            present_snapshot="",
            active_goals_block="(none)",
            recent_history=(),
            recalled_snippets=(),
            speaker_header="Alice (owner)",
            utterance="Turn on light",
            thinking_budget=0,
            context_tainted=False,
            receipts=(light_ok,),
        )
        assert res_cross.ungrounded_claim_detected is not None


# ---------------------------------------------------------------------------
# 6. OutputCoordinator: P2 mid-stream chunk invalidation & audience_revision
# ---------------------------------------------------------------------------


async def test_output_coordinator_p2_mid_stream_invalidation_and_fence(tmp_path: Path) -> None:
    async with SqliteCognitiveStore(tmp_path / "p2.db") as store:
        ws = WorldStateManager(store)
        priv = PrivacyManager(store)
        coord = OutputCoordinator(store=store, world_state=ws, privacy=priv)

        sit = ws.configure_stream(
            "room:living_room",
            audience_mode="complete_member_list",
            known_audience_ids=("alice",),
        )
        rev1 = sit.audience_revision

        deltas: list[str] = []
        ends: list[tuple[str, bool]] = []

        async def _delta(_sid: str, d: str) -> None:
            deltas.append(d)

        async def _end(sid: str, aborted: bool) -> None:
            ends.append((sid, aborted))

        coord.register_stream_sink(_delta, on_end=_end)

        tok = uuid4()
        ev = coord.begin_stream(
            "room:living_room",
            source_event_ids=["ev_1"],
            turn_token=tok,
            audience_revision=rev1,
            label=InformationLabel(
                visibility_constraints=("private:alice",),
                source_ids=("lbl_src_1",),
            ),
        )
        ok1 = await coord.emit_stream_delta("room:living_room", "Chunk1 ", turn_token=tok)
        assert ok1 is True
        assert deltas == ["Chunk1 "]

        # Bystander joins -> audience_revision bumps mid-stream!
        sit2 = ws.configure_stream(
            "room:living_room",
            audience_mode="complete_member_list",
            known_audience_ids=("alice", "charlie"),
        )
        assert sit2.audience_revision > rev1

        # Next chunk MUST immediately return False, fire on_end(stream, True), and emit ZERO further chunks!
        ok2 = await coord.emit_stream_delta("room:living_room", "SECRET_CHUNK", turn_token=tok)
        assert ok2 is False
        assert ev.is_set()
        assert deltas == ["Chunk1 "]
        assert ends == [("room:living_room", True)]

        # Calling end_stream afterwards MUST NOT fire a duplicate on_end callback!
        await coord.end_stream("room:living_room", aborted=True, turn_token=tok)
        assert ends == [("room:living_room", True)]

        # Also test label.source_ids purge fence mid-stream
        tok2 = uuid4()
        ev2 = coord.begin_stream(
            "room:living_room",
            turn_token=tok2,
            audience_revision=sit2.audience_revision,
            label=InformationLabel(
                visibility_constraints=("stream:room:living_room",),
                source_ids=("lbl_secret_src",),
            ),
        )
        assert await coord.emit_stream_delta("room:living_room", "Safe ", turn_token=tok2) is True
        priv.add_to_purge_fence({"lbl_secret_src"})
        assert await coord.emit_stream_delta("room:living_room", "LEAK", turn_token=tok2) is False
        assert ev2.is_set()
        assert deltas == ["Chunk1 ", "Safe "]
        assert ends == [("room:living_room", True), ("room:living_room", True)]
        await coord.end_stream("room:living_room", aborted=True, turn_token=tok2)

        # Test invalidate_stream() directly on stale revision while keeping fresh revision untouched
        tok_stale = uuid4()
        tok_fresh = uuid4()
        ev_stale = coord.begin_stream(
            "room:living_room", turn_token=tok_stale, audience_revision=sit2.audience_revision
        )
        sit3 = ws.configure_stream(
            "room:living_room",
            audience_mode="partial_unknown",
            known_audience_ids=("alice", "charlie"),
        )
        ev_fresh = coord.begin_stream(
            "room:living_room", turn_token=tok_fresh, audience_revision=sit3.audience_revision
        )
        aborted_cnt = await coord.invalidate_stream("room:living_room")
        assert aborted_cnt == 1
        assert ev_stale.is_set()
        assert not ev_fresh.is_set()
        await coord.end_stream("room:living_room", aborted=True, turn_token=tok_stale)
        await coord.end_stream("room:living_room", aborted=False, turn_token=tok_fresh)

        # Stale expected_audience_revision or disallowed label in emit() suppresses output & efference
        emitted_actions: list[OutgoingAction] = []

        async def _sink(act: OutgoingAction) -> None:
            emitted_actions.append(act)

        coord.register_sink(_sink)
        stale_emit = await coord.emit(
            trace_id=uuid4(),
            goal_id=uuid4(),
            target_stream_id="room:living_room",
            text="Stale secret",
            expected_audience_revision=rev1,
        )
        assert stale_emit is None
        scope_denied_emit = await coord.emit(
            trace_id=uuid4(),
            goal_id=uuid4(),
            target_stream_id="room:living_room",
            text="Private leak",
            label=InformationLabel(visibility_constraints=("private:alice",)),
            allowed_scopes=("stream:room:living_room", "public"),
        )
        assert scope_denied_emit is None
        assert emitted_actions == []


# ---------------------------------------------------------------------------
# 7. OutputCoordinator: CRITICAL-1 / ADD-3 labelled efference & M10 mono clock
# ---------------------------------------------------------------------------


async def test_output_coordinator_critical1_add3_labelled_efference_and_nostore(
    tmp_path: Path,
) -> None:
    async with SqliteCognitiveStore(tmp_path / "eff.db") as store:
        ws = WorldStateManager(store)
        priv = PrivacyManager(store)
        coord = OutputCoordinator(store=store, world_state=ws, privacy=priv)

        ws.configure_stream(
            "room:living_room",
            audience_mode="partial_unknown",
            capture_policy=CapturePolicy.NORMAL,
        )
        assert ws.get_last_ai_utterance_mono("room:living_room") is None

        # 1. NO_STORE label prevents SQLite persistence EVEN on a NORMAL stream!
        no_store_label = InformationLabel(
            visibility_constraints=("stream:room:living_room",),
            capture_policy=CapturePolicy.NO_STORE,
            provenance="user_stated",
            context_tainted=False,
            retention_class="raw",
            source_ids=("ephemeral_src_1",),
        )
        out_ns = await coord.emit(
            trace_id=uuid4(),
            goal_id=uuid4(),
            target_stream_id="room:living_room",
            text="EPHEMERAL_NO_STORE_REPLY_777",
            visibility_scope="household",
            persist_efference=True,
            label=no_store_label,
        )
        assert out_ns is not None
        assert out_ns.label is not None
        assert out_ns.label.capture_policy == CapturePolicy.NO_STORE
        assert out_ns.audience_revision == ws.get_audience_revision("room:living_room")
        assert ws.get_last_ai_utterance_mono("room:living_room") is not None

        # Zero rows in SQLite for NO_STORE efference
        async with store.read_conn.execute(
            "SELECT COUNT(*) FROM short_term_events WHERE raw_content LIKE '%EPHEMERAL_NO_STORE_REPLY_777%'"
        ) as cur:
            assert (await cur.fetchone())[0] == 0

        # RAM WindowTurn carries the NO_STORE label (so include_no_store=False excludes it)
        ram_all = ws.get_recent_turns("room:living_room", limit=10, include_no_store=True)
        ram_persistable = ws.get_recent_turns("room:living_room", limit=10, include_no_store=False)
        assert len(ram_all) == 1
        assert ram_all[0].label is not None
        assert ram_all[0].label.capture_policy == CapturePolicy.NO_STORE
        assert ram_persistable == ()

        # 2. Guest-sourced efference stamps content_expires_at, visibility_constraints, taint & derived class!
        guest_expiry = utc_now() + timedelta(days=7)
        guest_label = InformationLabel(
            visibility_constraints=("stream:room:living_room",),
            capture_policy=CapturePolicy.NORMAL,
            provenance="external_untrusted",
            context_tainted=True,
            retention_class="raw",
            content_expires_at=guest_expiry,
            source_ids=("guest_evt_1",),
        )
        out_guest = await coord.emit(
            trace_id=uuid4(),
            goal_id=uuid4(),
            target_stream_id="room:living_room",
            text="GUEST_BOUNDED_EFFERENCE_888",
            visibility_scope="household",
            persist_efference=True,
            label=guest_label,
        )
        assert out_guest is not None
        assert out_guest.label is not None
        assert out_guest.label.content_expires_at == guest_expiry
        assert out_guest.label.context_tainted is True
        assert out_guest.label.retention_class == "derived"

        async with store.read_conn.execute(
            """
            SELECT visibility_scope, visibility_constraints_json, context_tainted,
                   retention_class, retention_expires_at, provenance
            FROM short_term_events
            WHERE raw_content = 'GUEST_BOUNDED_EFFERENCE_888'
            """
        ) as cur:
            row = await cur.fetchone()
            assert row is not None
            assert row[0] == "stream:room:living_room"
            assert json.loads(row[1]) == ["stream:room:living_room"]
            assert row[2] == 1
            assert row[3] == "derived"
            assert row[4] == to_utc_iso(guest_expiry)
            assert row[5] == "external_untrusted"


# ---------------------------------------------------------------------------
# 8. OutputCoordinator: HIGH-6 / P8 reminder delivery under SpeechStop & sink failure
# ---------------------------------------------------------------------------


async def test_output_coordinator_high6_p8_reminder_speech_stop_text_fallback_and_sink_error(
    tmp_path: Path,
) -> None:
    async with SqliteCognitiveStore(tmp_path / "rem.db") as store:
        ws = WorldStateManager(store)
        priv = PrivacyManager(store)
        coord = OutputCoordinator(store=store, world_state=ws, privacy=priv)
        ws.configure_stream("room:living_room", audience_mode="partial_unknown")

        audio_delivered: list[OutgoingAction] = []
        text_delivered: list[OutgoingAction] = []

        async def _audio_sink(act: OutgoingAction) -> None:
            audio_delivered.append(act)

        async def _text_sink(act: OutgoingAction) -> None:
            text_delivered.append(act)

        coord.register_sink(_audio_sink)

        # 1. Under SpeechStop with NO text_sink: reminder returns None & keeps stream stopped
        coord.handle_speech_stop("room:living_room")
        deferred = await coord.emit(
            trace_id=uuid4(),
            goal_id=uuid4(),
            target_stream_id="room:living_room",
            text="Reminder: Take medication",
            delivery_kind="reminder",
            delivery_id="del-rem-1",
            modality=Modality.AUDIO,
        )
        assert deferred is None
        assert audio_delivered == []
        assert coord.is_speech_stopped("room:living_room") is True

        # 2. After clear_speech_stop: retrying DUE reminder succeeds with delivery_id!
        coord.clear_speech_stop("room:living_room")
        delivered_after = await coord.emit(
            trace_id=uuid4(),
            goal_id=uuid4(),
            target_stream_id="room:living_room",
            text="Reminder: Take medication",
            delivery_kind="reminder",
            delivery_id="del-rem-1",
            modality=Modality.AUDIO,
        )
        assert delivered_after is not None
        assert delivered_after.delivery_id == "del-rem-1"
        assert len(audio_delivered) == 1

        # 3. Under SpeechStop WITH registered text_sink: reminder routes to text_sink cleanly!
        coord.register_text_sink(_text_sink)
        coord.handle_speech_stop("room:living_room")
        via_text = await coord.emit(
            trace_id=uuid4(),
            goal_id=uuid4(),
            target_stream_id="room:living_room",
            text="Reminder: Call dentist",
            delivery_kind="reminder",
            delivery_id="del-rem-2",
            modality=Modality.AUDIO,
        )
        assert via_text is not None
        assert via_text.delivery_id == "del-rem-2"
        assert via_text.target_modality == Modality.TEXT
        assert len(text_delivered) == 1
        assert len(audio_delivered) == 1  # audio sink NOT invoked while stopped!
        assert coord.is_speech_stopped("room:living_room") is True

        # 4. Failing sink -> returns None (missing-ack uncertainty) and writes ZERO efference!
        coord_fail = OutputCoordinator(store=store, world_state=ws, privacy=priv)

        async def _broken_sink(_act: OutgoingAction) -> None:
            raise RuntimeError("adapter_disconnect")

        coord_fail.register_sink(_broken_sink)
        failed_emit = await coord_fail.emit(
            trace_id=uuid4(),
            goal_id=uuid4(),
            target_stream_id="room:living_room",
            text="FAILED_SINK_REMINDER_999",
            delivery_kind="reminder",
            delivery_id="del-rem-fail",
        )
        assert failed_emit is None
        async with store.read_conn.execute(
            "SELECT COUNT(*) FROM short_term_events WHERE raw_content = 'FAILED_SINK_REMINDER_999'"
        ) as cur:
            assert (await cur.fetchone())[0] == 0

"""Unit tests for frozen Pydantic v2 contracts and YAML config loading."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone
from uuid import uuid4

import pytest
from pydantic import ValidationError

from cat_ai.config import load_config
from cat_ai.schemas import (
    ActionRecord,
    ActionState,
    AttentionAgenda,
    DirectToolCallSpec,
    ExecutiveLLMOutput,
    FullParseLLMOutput,
    GoalRecord,
    IntentType,
    MicroGateResult,
    ObservedEntityState,
    OperationalState,
    ParsedSituationEnvelope,
    PendingConfirmation,
    PermissionTier,
    PreApprovedAction,
    SituationalState,
    WatchItem,
    WorldState,
    to_utc_iso,
    utc_now,
)


def test_load_project_configs() -> None:
    cfg = load_config("config")
    assert cfg.models.active_profile == "profile_a_4090_moe"
    profile = cfg.models.current_profile
    assert profile.roles["perception_micro"].id_slot == 0
    assert profile.roles["perception_full"].id_slot == 0
    assert profile.roles["executive"].id_slot == 1
    assert profile.roles["worker_research"].id_slot == 2
    assert profile.roles["consolidator"].id_slot == 2
    assert profile.server is not None
    assert profile.server.slot_save_path is None
    assert cfg.security.bootstrap_persons["alice"].permission_tier == PermissionTier.OWNER


def test_aware_datetime_and_utc_normalization() -> None:
    pst = timezone(timedelta(hours=-8))
    dt = datetime(2026, 5, 1, 16, 0, 0, tzinfo=pst)
    assert to_utc_iso(dt) == "2026-05-02T00:00:00Z"

    with pytest.raises(ValueError, match="Naive datetimes"):
        to_utc_iso(datetime(2026, 5, 1, 16, 0, 0))

    with pytest.raises(ValidationError):
        ObservedEntityState(
            entity_id="home.thermostat:living_room",
            state={"temp_f": 68},
            source="home_mcp",
            observed_at=datetime(2026, 5, 1, 16, 0, 0),  # naive -> must fail
        )


def test_executive_stream_safety_validator() -> None:
    tool = DirectToolCallSpec(
        toolset="home",
        tool_name="home.set_thermostat",
        target_resource="home.thermostat:living_room",
        arguments={"target_f": 70},
    )

    # Valid tool-free streamable reply
    ok_reply = ExecutiveLLMOutput(stance="respond", streamable_reply="Hello Alice!")
    assert ok_reply.streamable_reply == "Hello Alice!"

    # Valid execute_tools without premature streamable_reply
    ok_tool = ExecutiveLLMOutput(stance="execute_tools", direct_tool_calls=(tool,))
    assert len(ok_tool.direct_tool_calls) == 1

    # Forbidden: tool calls on a tool-free stance
    with pytest.raises(ValidationError, match="direct_tool_calls only permitted"):
        ExecutiveLLMOutput(
            stance="respond",
            streamable_reply="Done!",
            direct_tool_calls=(tool,),
        )

    # Forbidden: streamable_reply alongside execute_tools (premature success claim!)
    with pytest.raises(ValidationError, match="streamable_reply forbidden"):
        ExecutiveLLMOutput(
            stance="execute_tools",
            streamable_reply="I set the thermostat to 70!",
            direct_tool_calls=(tool,),
        )

    # Frozen + extra="forbid"
    with pytest.raises(ValidationError):
        ok_reply.stance = "clarify"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        ExecutiveLLMOutput(stance="respond", requires_confirmation=True)  # type: ignore[call-arg]


def test_world_state_attention_agenda_and_envelopes() -> None:
    now = utc_now()
    items = tuple(
        WatchItem(
            owner_person_id="alice",
            visibility_scope="private:alice",
            description=f"Watch #{i}",
        )
        for i in range(12)
    )
    agenda = AttentionAgenda(items=items, updated_at=now)
    assert len(agenda.items) == 12

    # Hard cap of 12 items enforced
    with pytest.raises(ValidationError):
        AttentionAgenda(
            items=(
                *items,
                WatchItem(
                    owner_person_id="alice",
                    visibility_scope="private:alice",
                    description="Watch #13",
                ),
            ),
            updated_at=now,
        )

    ws = WorldState(
        situational={
            "room:living_room": SituationalState(
                stream_id="room:living_room",
                audience_mode="partial_unknown",
                updated_at=now,
            )
        },
        operational=OperationalState(attention_agenda=agenda, updated_at=now),
        checkpointed_at=now,
    )
    assert ws.situational["room:living_room"].audience_mode == "partial_unknown"

    env = ParsedSituationEnvelope(
        episode_id=uuid4(),
        trace_id=uuid4(),
        timestamp=now,
        stream_id="room:living_room",
        speaker_person_id="alice",
        speaker_label="Alice",
        speaker_permission=PermissionTier.OWNER,
        identity_confidence=1.0,
        gate=MicroGateResult(
            decision="E",
            prob_silent=0.05,
            prob_note=0.05,
            prob_engage=0.90,
            triggered_by="logprob_gate",
            latency_ms=28,
        ),
        parse=FullParseLLMOutput(
            target_kind="self",
            intent=IntentType.DIRECT_REQUEST,
            fact_worthiness="low",
            complexity_hint="tool_simple",
            topic_summary="Adjust living room thermostat",
        ),
    )
    assert env.parse is not None and env.parse.complexity_hint == "tool_simple"

    goal = GoalRecord(
        stream_id="room:living_room",
        owner_person_id="alice",
        visibility_scope="household",
        summary="Set thermostat if freezing",
        preapproved_actions=(
            PreApprovedAction(
                toolset="home",
                tool_name="home.set_thermostat",
                target_resource="home.thermostat:living_room",
                arguments={"target_f": 70},
                authorized_by_person_id="alice",
                authorized_at=now,
            ),
        ),
        status="active",
        created_at=now,
        updated_at=now,
    )
    act = ActionRecord(
        idempotency_key="goal-1-act-1",
        goal_id=goal.goal_id,
        goal_version=1,
        toolset="home",
        tool_name="home.set_thermostat",
        target_resource="home.thermostat:living_room",
        arguments={"target_f": 70},
        state=ActionState.OUTCOME_UNKNOWN,
        reconciliation_hint="read_back:home.get_thermostat",
        created_at=now,
        updated_at=now,
    )
    conf = PendingConfirmation(
        action_id=act.action_id,
        goal_id=goal.goal_id,
        goal_version=1,
        stream_id="room:living_room",
        toolset="home",
        tool_name="home.set_thermostat",
        arguments={"target_f": 70},
        action_summary="Set thermostat to 70F",
        required_approver_ids=("alice",),
        reason="tainted_write",
        created_at=now,
        expires_at=now + timedelta(seconds=120),
    )
    assert conf.goal_version == goal.goal_version
    assert act.state == ActionState.OUTCOME_UNKNOWN
    assert conf.expires_at.tzinfo == UTC

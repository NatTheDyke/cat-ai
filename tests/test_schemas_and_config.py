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
    ExecuteToolsOutput,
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
    RespondOutput,
    SituationalState,
    WatchItem,
    WorldState,
    executive_output_json_schema,
    parse_executive_output_json,
    to_utc_iso,
    utc_now,
)


def test_load_project_configs() -> None:
    # Default profile is profile_a_4090_glimmer (Muse-Glimmer-1.5-30B + DFlash-2)
    cfg_default = load_config("config")
    assert cfg_default.models.active_profile == "profile_a_4090_glimmer"
    glimmer_prof = cfg_default.models.current_profile
    assert glimmer_prof.server is not None
    assert glimmer_prof.server.ctx_size == 131072
    assert glimmer_prof.server.effective_per_slot_limit() == 131072
    assert glimmer_prof.server.slot_save_path is None
    assert glimmer_prof.server.scheduler_mode == "dynamic_pooled"
    assert glimmer_prof.server.cache_ram_mib == 0
    assert glimmer_prof.server.context_shift is False
    assert glimmer_prof.server.speculative is not None
    assert glimmer_prof.roles["executive"].effective_input_budget(glimmer_prof.server) == 49152
    assert (
        glimmer_prof.roles["worker_research"].effective_input_budget(glimmer_prof.server) == 32768
    )
    assert cfg_default.salience.stage1_micro_gate.provisional_thresholds.engage_min_prob == 0.90
    assert cfg_default.salience.stage1_micro_gate.provisional_thresholds.note_min_prob == 0.35

    # Qwen3-30B-A3B profile remains fully intact and selectable via profile_override
    cfg = load_config("config", profile_override="profile_a_4090_moe")
    assert cfg.models.active_profile == "profile_a_4090_moe"
    profile = cfg.models.current_profile
    assert profile.roles["perception_micro"].effective_preferred_slot == 0
    assert profile.roles["perception_full"].effective_preferred_slot == 0
    assert profile.roles["executive"].effective_preferred_slot == 1
    assert profile.roles["worker_research"].effective_preferred_slot == 2
    assert profile.roles["consolidator"].effective_preferred_slot == 2
    assert profile.server is not None
    assert profile.server.slot_save_path is None
    assert profile.server.scheduler_mode == "dynamic_pooled"
    assert profile.server.kv_unified_per_slot is None
    assert profile.server.effective_per_slot_limit() == 24576
    assert profile.server.cache_ram_mib == 0
    assert profile.server.context_shift is False
    assert profile.server.scheduler.perception_reserve_tokens == 2560
    assert profile.server.scheduler.executive_reserve_tokens == 5632
    assert cfg.security.bootstrap_persons["alice"].permission_tier == PermissionTier.OWNER

    # ServerLaunchConfig.build_command() wires every server YAML field into CLI args
    cmd = profile.server.build_command("./models/Qwen3-30B-A3B-Q4_K_M.gguf")
    assert "--ctx-size" in cmd and cmd[cmd.index("--ctx-size") + 1] == "24576"
    assert "--parallel" in cmd and cmd[cmd.index("--parallel") + 1] == "3"
    assert "--kv-unified" in cmd
    assert "--kv-unified-per-slot" not in cmd
    assert "--cache-ram" in cmd and cmd[cmd.index("--cache-ram") + 1] == "0"
    assert "--no-context-shift" in cmd
    assert "--cache-type-k" in cmd and cmd[cmd.index("--cache-type-k") + 1] == "q8_0"
    assert "--slot-save-path" not in cmd

    # Legacy pinned rollback configuration preserves --kv-unified-per-slot and hard pinning
    legacy_srv = profile.server.model_copy(
        update={"scheduler_mode": "legacy_pinned", "kv_unified_per_slot": 16384}
    )
    assert legacy_srv.effective_per_slot_limit() == 16384
    legacy_cmd = legacy_srv.build_command("./models/Qwen3-30B-A3B-Q4_K_M.gguf")
    assert "--kv-unified-per-slot" in legacy_cmd
    assert legacy_cmd[legacy_cmd.index("--kv-unified-per-slot") + 1] == "16384"
    assert profile.roles["executive"].effective_pinned_slot("legacy_pinned") == 1
    assert profile.roles["executive"].effective_pinned_slot("dynamic_pooled") is None

    # Bounded role policy ceilings remain enforced even when kv_unified_per_slot is lifted
    worker = profile.roles["worker_research"]
    exec_role = profile.roles["executive"]
    assert worker.effective_input_budget(profile.server) == 14700
    assert exec_role.effective_input_budget(profile.server) == 19500
    assert (
        worker.effective_input_budget(profile.server)
        + worker.max_tokens
        + worker.reserved_thinking_tokens()
        + profile.server.scheduler.perception_reserve_tokens
        + profile.server.scheduler.executive_reserve_tokens
        <= profile.server.ctx_size
    )
    huge = "x" * 120000
    truncated = worker.truncate_to_input_budget(huge, server=profile.server)
    assert len(truncated) < len(huge)
    assert "truncated" in truncated


def test_aware_datetime_and_utc_normalization() -> None:
    pst = timezone(timedelta(hours=-8))
    dt = datetime(2026, 5, 1, 16, 0, 0, tzinfo=pst)
    assert to_utc_iso(dt) == "2026-05-02T00:00:00.000000Z"

    # Sub-second fixed-width microsecond timestamps sort deterministically within the same second
    t1 = datetime(2026, 5, 2, 0, 0, 0, 1500, tzinfo=UTC)
    t2 = datetime(2026, 5, 2, 0, 0, 0, 250000, tzinfo=UTC)
    assert to_utc_iso(t1) == "2026-05-02T00:00:00.001500Z"
    assert to_utc_iso(t2) == "2026-05-02T00:00:00.250000Z"
    assert to_utc_iso(t1) < to_utc_iso(t2)

    with pytest.raises(ValueError, match="Naive datetimes"):
        to_utc_iso(datetime(2026, 5, 1, 16, 0, 0))

    with pytest.raises(ValidationError):
        ObservedEntityState(
            entity_id="home.thermostat:living_room",
            state={"temp_f": 68},
            source="home_mcp",
            observed_at=datetime(2026, 5, 1, 16, 0, 0),  # naive -> must fail
        )


def test_executive_stream_safety_discriminated_union() -> None:
    tool = DirectToolCallSpec(
        toolset="home",
        tool_name="home.set_thermostat",
        target_resource="home.thermostat:living_room",
        arguments={"target_f": 70},
    )

    # Valid tool-free streamable reply
    ok_reply = parse_executive_output_json('{"stance":"respond","streamable_reply":"Hello Alice!"}')
    assert isinstance(ok_reply, RespondOutput)
    assert ok_reply.streamable_reply == "Hello Alice!"

    # Valid execute_tools without premature streamable_reply
    ok_tool = ExecuteToolsOutput(direct_tool_calls=(tool,))
    assert len(ok_tool.direct_tool_calls) == 1

    # GBNF JSON Schema itself encodes discriminated union (oneOf / anyOf) without cross-fields,
    # AND puts `stance` FIRST in both properties & required on EVERY branch for llama.cpp GBNF!
    schema = executive_output_json_schema()
    assert "oneOf" in schema or "anyOf" in schema
    assert "streamable_reply" not in ExecuteToolsOutput.model_json_schema()["properties"]
    assert "direct_tool_calls" not in RespondOutput.model_json_schema()["properties"]
    for branch_name in (
        "RespondOutput",
        "ClarifyOutput",
        "AckAndWorkOutput",
        "AskConfirmOutput",
        "ExecuteToolsOutput",
        "ObserveOnlyOutput",
        "EscalateThinkOutput",
        "RequestMoreMemoryOutput",
    ):
        b = schema["$defs"][branch_name]
        assert next(iter(b["properties"])) == "stance"
        assert b["required"][0] == "stance"
    for stream_branch in ("RespondOutput", "ClarifyOutput", "AckAndWorkOutput", "AskConfirmOutput"):
        b = schema["$defs"][stream_branch]
        assert list(b["properties"].keys())[1] == "streamable_reply"
        assert b["required"][1] == "streamable_reply"

    # Forbidden: tool calls on a tool-free stance (extra="forbid")
    with pytest.raises(ValidationError):
        parse_executive_output_json(
            '{"stance":"respond","streamable_reply":"Done!","direct_tool_calls":[]}'
        )

    # Forbidden: streamable_reply alongside execute_tools (premature success claim!)
    with pytest.raises(ValidationError):
        parse_executive_output_json(
            '{"stance":"execute_tools","streamable_reply":"I set the thermostat!",'
            '"direct_tool_calls":[{"toolset":"home","tool_name":"home.set_thermostat"}]}'
        )

    # Frozen + extra="forbid"
    with pytest.raises(ValidationError):
        ok_reply.stance = "clarify"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        RespondOutput(streamable_reply="hi", requires_confirmation=True)  # type: ignore[call-arg]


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

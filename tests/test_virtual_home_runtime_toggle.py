"""Regression tests for disabling `virtual_home` in default runtime config."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest

from cat_ai.config import load_config
from cat_ai.runtime.engine import CognitiveEngine
from cat_ai.runtime.llama_client import LlamaServerClient
from cat_ai.schemas.common import PermissionTier, PolicyDecision, utc_now
from cat_ai.schemas.executive import ActionRecord, ActionState, DirectToolCallSpec, GoalRecord

pytestmark = [pytest.mark.asyncio, pytest.mark.runtime_default_config]


def _noop_client() -> LlamaServerClient:
    return LlamaServerClient(
        base_url="http://mock-runtime-default.local",
        transport=httpx.MockTransport(lambda _req: httpx.Response(200, json={})),
    )


async def test_default_runtime_config_disables_virtual_home(tmp_path: Path) -> None:
    cfg = load_config("config")
    assert "home" not in cfg.mcp_servers.executive_fixed_toolsets
    assert cfg.mcp_servers.servers["home"].enabled is False
    assert cfg.mcp_servers.enabled_executive_toolsets() == frozenset({"personal"})
    assert cfg.mcp_servers.is_executive_toolset_enabled("personal") is True
    assert cfg.mcp_servers.is_executive_toolset_enabled("home") is False

    async with CognitiveEngine(
        db_path=tmp_path / "runtime_default.db",
        config_dir="config",
        llama_client=_noop_client(),
        enable_background_consolidation=False,
    ) as engine:
        # Facade attribute stays present while the toolset is unmounted from prompts & dispatch
        assert engine.home_mcp is not None
        assert engine.mcp.enabled_toolsets == frozenset({"personal"})
        prompt_block = engine.mcp.fixed_executive_tool_prompt_block()
        assert "[personal] personal.create_reminder" in prompt_block
        assert "[home]" not in prompt_block
        assert "home.set_thermostat" not in prompt_block
        assert "home.unlock_door" not in prompt_block


async def test_disabled_virtual_home_fails_closed_on_call_and_spoofed_toolset(
    tmp_path: Path,
) -> None:
    now = utc_now()
    async with CognitiveEngine(
        db_path=tmp_path / "disabled_home_calls.db",
        config_dir="config",
        llama_client=_noop_client(),
        enable_background_consolidation=False,
    ) as engine:
        engine.configure_stream(
            "dm:alice",
            audience_mode="private_dm",
            known_audience_ids=("alice",),
        )
        goal = await engine.goals.create_goal(
            stream_id="dm:alice",
            owner_person_id="alice",
            visibility_scope="private:alice",
            summary="Adjust temperature",
            now=now,
        )

        # Direct home call must fail closed with 0 invocations and 0 durable action/confirmation rows
        direct_out = await engine.mcp.execute_call(
            call=DirectToolCallSpec(
                toolset="home",
                tool_name="home.set_thermostat",
                arguments={"room": "living_room", "target_f": 72},
            ),
            goal=goal,
            speaker_person_id="alice",
            speaker_permission=PermissionTier.OWNER,
            identity_confidence=1.0,
            context_tainted=False,
            now=now,
        )
        assert direct_out.decision == PolicyDecision.DENY
        assert direct_out.reason == "toolset_disabled"
        assert direct_out.action.state == ActionState.DENIED
        assert direct_out.pending_confirmation is None
        assert engine.home_mcp.thermostats["living_room"]["target_f"] == 68

        # Spoofed toolset ("personal" + "home.unlock_door") must also fail closed
        spoof_out = await engine.mcp.execute_call(
            call=DirectToolCallSpec(
                toolset="personal",
                tool_name="home.unlock_door",
                arguments={"door": "front"},
            ),
            goal=goal,
            speaker_person_id="alice",
            speaker_permission=PermissionTier.OWNER,
            identity_confidence=1.0,
            context_tainted=False,
            now=now,
        )
        assert spoof_out.decision == PolicyDecision.DENY
        assert spoof_out.reason == "toolset_disabled"
        assert engine.home_mcp.locks["front"]["locked"] is True

        # Personal tools remain operational
        rem_out = await engine.mcp.execute_call(
            call=DirectToolCallSpec(
                toolset="personal",
                tool_name="personal.create_reminder",
                arguments={"text": "Buy coffee", "delay_sec": 300},
            ),
            goal=goal,
            speaker_person_id="alice",
            speaker_permission=PermissionTier.OWNER,
            identity_confidence=1.0,
            context_tainted=False,
            now=now,
        )
        assert rem_out.decision == PolicyDecision.ALLOW
        assert rem_out.action.state == ActionState.SUCCEEDED


async def test_disabled_virtual_home_refuses_surviving_pending_confirmation(
    tmp_path: Path,
) -> None:
    now = utc_now()
    async with CognitiveEngine(
        db_path=tmp_path / "disabled_home_confirm.db",
        config_dir="config",
        llama_client=_noop_client(),
        enable_background_consolidation=False,
    ) as engine:
        engine.configure_stream(
            "dm:alice",
            audience_mode="private_dm",
            known_audience_ids=("alice",),
        )
        goal = await engine.goals.create_goal(
            stream_id="dm:alice",
            owner_person_id="alice",
            visibility_scope="private:alice",
            summary="Unlock front door",
            now=now,
        )
        action = ActionRecord(
            idempotency_key=f"{goal.goal_id}:v1:home.unlock_door",
            goal_id=goal.goal_id,
            goal_version=goal.goal_version,
            toolset="home",
            tool_name="home.unlock_door",
            target_resource="home.lock:front",
            arguments={"door": "front"},
            state=ActionState.PROPOSED,
            created_at=now,
            updated_at=now,
        )
        await engine.store.upsert_action_record(action)
        conf = await engine.goals.register_confirmation(
            action=action,
            stream_id="dm:alice",
            action_summary="home.unlock_door(front)",
            required_approver_ids=("alice",),
            reason="high_risk_write",
            ttl_sec=120,
            now=now,
        )
        outcome = await engine.mcp.execute_approved_confirmation(
            conf.confirmation_id,
            approver_person_id="alice",
            approver_is_owner=True,
            approver_confidence=1.0,
            approver_permission=PermissionTier.OWNER,
            now=now + timedelta(seconds=1),
        )
        assert outcome is None
        assert engine.home_mcp.locks["front"]["locked"] is True


async def test_explicitly_reenabled_home_config_restores_virtual_home(tmp_path: Path) -> None:
    cfg = load_config("config")
    home_entry = cfg.mcp_servers.servers["home"].model_copy(update={"enabled": True})
    reenabled_mcp = cfg.mcp_servers.model_copy(
        update={
            "executive_fixed_toolsets": ("personal", "home"),
            "servers": {**cfg.mcp_servers.servers, "home": home_entry},
        }
    )
    reenabled_cfg = cfg.model_copy(update={"mcp_servers": reenabled_mcp})
    assert reenabled_cfg.mcp_servers.enabled_executive_toolsets() == frozenset({"personal", "home"})

    async with CognitiveEngine(
        db_path=tmp_path / "reenabled_home.db",
        config=reenabled_cfg,
        llama_client=_noop_client(),
        enable_background_consolidation=False,
    ) as engine:
        prompt_block = engine.mcp.fixed_executive_tool_prompt_block()
        assert "[home] home.set_thermostat" in prompt_block
        goal: GoalRecord = await engine.goals.create_goal(
            stream_id="dm:alice",
            owner_person_id="alice",
            visibility_scope="private:alice",
            summary="Check thermostat",
            now=utc_now(),
        )
        engine.configure_stream(
            "dm:alice",
            audience_mode="private_dm",
            known_audience_ids=("alice",),
        )
        out: Any = await engine.mcp.execute_call(
            call=DirectToolCallSpec(
                toolset="home",
                tool_name="home.get_thermostat",
                arguments={"room": "living_room"},
            ),
            goal=goal,
            speaker_person_id="alice",
            speaker_permission=PermissionTier.OWNER,
            identity_confidence=1.0,
            context_tainted=False,
        )
        assert out.decision == PolicyDecision.ALLOW
        assert out.action.state == ActionState.SUCCEEDED

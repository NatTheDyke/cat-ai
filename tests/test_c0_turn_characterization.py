"""
C0 turn characterization (docs/phase2_runtime_refactor_plan.md C0, §7 "Turn phases").

Pins the ordered observable effects (traces, goals, actions, confirmations, watches, emitted
replies, executive call count) and normalized prompt layouts of foreground turns across the
Pass-1 stances, both second-pass pathways, and their fail-closed guard exits. These are the
paths C7 splits into phases and C8 merges; see docs/phase2_refactor_c0_branch_inventory.md.

Expected values characterize baseline behavior; a pinned value is not a claim that the
behavior is desirable. Known defects are pinned as strict xfails in test_c0_known_defects.py.
Prompt layouts live in tests/golden/c0_turn_prompts.json (C0_UPDATE_GOLDEN=1 regenerates).
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from c0_effects import capture_effects, check_prompt_golden, normalized_prompts
from cat_ai.runtime.engine import CognitiveEngine
from cat_ai.schemas.common import utc_now
from cat_ai.schemas.executive import OutgoingAction
from test_phase2_acceptance import _percept, _SlotRoutedMockHarness, _stage2

pytestmark = pytest.mark.asyncio

ROOM = "room:c0"
FALLBACK = "I need a bit more detail before acting on that—could you clarify?"
BASE_TRACES = ["stage0_pre_gate", "stage2_full_parse"]

_RESPOND = {"stance": "respond", "streamable_reply": "C0 reply"}
_TOGGLE = {
    "toolset": "home",
    "tool_name": "home.toggle_light",
    "arguments": {"room": "kitchen", "on": True},
}
_ESC = {"stance": "escalate_think", "escalation_reason": "hard"}
_RMM = {"stance": "request_more_memory", "extra_memory_query": "kitchen"}
_OBSERVE = {"stance": "observe_only"}


def _effects(
    *,
    calls: int,
    traces: list[str],
    goals: list[tuple[str, str, str, str | None]] | None = None,
    ram_goals: list[tuple[str, str]] | None = None,
    actions: list[tuple[str, str]] | None = None,
    emitted: list[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    return {
        "executive_calls": calls,
        "traces": BASE_TRACES + traces,
        "goals": goals or [],
        "ram_goals": ram_goals or [],
        "actions": actions or [],
        "confirmations": [],
        "watches": [],
        "emitted": emitted or [],
    }


def _completed(summary: str) -> list[tuple[str, str, str, str | None]]:
    return [(ROOM, "completed", summary, "alice")]


# scenario -> (executive script, expected effects)
STANCE_SCENARIOS: dict[str, tuple[list[dict[str, Any]], dict[str, Any]]] = {
    # --- Pass 1 stances (ack_and_work is characterized end-to-end by P2-1 / H1-P2 suites) ---
    "p1_respond": (
        [dict(_RESPOND, goal_op="create", goal_summary="C0 goal")],
        _effects(
            calls=1,
            traces=["executive_plan:respond"],
            goals=_completed("C0 goal"),
            emitted=[(ROOM, "C0 reply")],
        ),
    ),
    "p1_clarify": (
        [
            {
                "stance": "clarify",
                "streamable_reply": "Which one?",
                "goal_op": "create",
                "goal_summary": "C0 goal",
            }
        ],
        _effects(
            calls=1,
            traces=["executive_plan:clarify"],
            goals=[(ROOM, "active", "C0 goal", "alice")],
            ram_goals=[(ROOM, "active")],
            emitted=[(ROOM, "Which one?")],
        ),
    ),
    "p1_ask_confirm": (
        [
            {
                "stance": "ask_confirm",
                "streamable_reply": "Shall I?",
                "goal_op": "create",
                "goal_summary": "C0 goal",
            }
        ],
        _effects(
            calls=1,
            traces=["executive_plan:ask_confirm"],
            goals=[(ROOM, "active", "C0 goal", "alice")],
            ram_goals=[(ROOM, "active")],
            emitted=[(ROOM, "Shall I?")],
        ),
    ),
    "p1_observe_only": (
        [_OBSERVE],
        _effects(calls=1, traces=["executive_plan:observe_only"]),
    ),
    "p1_execute_tools": (
        [
            {
                "stance": "execute_tools",
                "goal_op": "create",
                "goal_summary": "C0 goal",
                "direct_tool_calls": [_TOGGLE],
            },
            {"stance": "respond", "streamable_reply": "Kitchen light on."},
        ],
        _effects(
            calls=2,
            traces=["executive_plan:execute_tools", "executive_receipt_reply:respond"],
            goals=_completed("C0 goal"),
            actions=[("home.toggle_light", "succeeded")],
            emitted=[(ROOM, "Kitchen light on.")],
        ),
    ),
    # --- Thinking escalation (copy 2 of the post-deliberation block) ---
    "esc_then_respond": (
        # Pass-1 goal_summary carries into the deferred goal via safe_default_summary.
        [dict(_ESC, goal_summary="C0 esc summary"), dict(_RESPOND, goal_op="create")],
        _effects(
            calls=2,
            traces=["executive_plan:escalate_think", "executive_escalated_think:respond"],
            goals=_completed("C0 esc summary"),
            emitted=[(ROOM, "C0 reply")],
        ),
    ),
    "esc_then_observe_only": (
        [_ESC, _OBSERVE],
        _effects(
            calls=2,
            traces=["executive_plan:escalate_think", "executive_escalated_think:observe_only"],
        ),
    ),
    "esc_then_esc_fallback": (
        [_ESC, dict(_ESC, escalation_reason="still hard")],
        _effects(
            calls=2,
            traces=["executive_plan:escalate_think", "executive_escalated_think:escalate_think"],
            emitted=[(ROOM, FALLBACK)],
        ),
    ),
    "esc_then_execute_tools": (
        [
            _ESC,
            {"stance": "execute_tools", "goal_op": "create", "direct_tool_calls": [_TOGGLE]},
            {"stance": "respond", "streamable_reply": "Kitchen light on."},
        ],
        _effects(
            calls=3,
            traces=[
                "executive_plan:escalate_think",
                "executive_escalated_think:execute_tools",
                "executive_receipt_reply:respond",
            ],
            goals=_completed("C0 topic"),  # Stage 2 topic_summary as default summary
            actions=[("home.toggle_light", "succeeded")],
            emitted=[(ROOM, "Kitchen light on.")],
        ),
    ),
    # --- Thinking escalation chained into recall escalation (copies 2 then 3) ---
    "esc_then_rmm_then_respond": (
        [dict(_ESC, goal_summary="C0 esc summary"), _RMM, dict(_RESPOND, goal_op="create")],
        _effects(
            calls=3,
            traces=[
                "executive_plan:escalate_think",
                "executive_escalated_think:request_more_memory",
                "executive_reentry_memory:respond",
            ],
            goals=_completed("C0 esc summary"),
            emitted=[(ROOM, "C0 reply")],
        ),
    ),
    "esc_then_rmm_then_rmm_fallback": (
        [_ESC, _RMM, dict(_RMM, extra_memory_query="again")],
        _effects(
            calls=3,
            traces=[
                "executive_plan:escalate_think",
                "executive_escalated_think:request_more_memory",
                "executive_reentry_memory:request_more_memory",
            ],
            emitted=[(ROOM, FALLBACK)],
        ),
    ),
    # --- Recall escalation (copy 3 of the post-deliberation block) ---
    "rmm_then_respond": (
        [dict(_RMM, goal_summary="C0 rmm summary"), dict(_RESPOND, goal_op="create")],
        _effects(
            calls=2,
            traces=["executive_plan:request_more_memory", "executive_reentry_memory:respond"],
            goals=_completed("C0 rmm summary"),
            emitted=[(ROOM, "C0 reply")],
        ),
    ),
    "rmm_then_observe_only": (
        [_RMM, _OBSERVE],
        _effects(
            calls=2,
            traces=["executive_plan:request_more_memory", "executive_reentry_memory:observe_only"],
        ),
    ),
    "rmm_then_rmm_fallback": (
        [_RMM, dict(_RMM, extra_memory_query="again")],
        _effects(
            calls=2,
            traces=[
                "executive_plan:request_more_memory",
                "executive_reentry_memory:request_more_memory",
            ],
            emitted=[(ROOM, FALLBACK)],
        ),
    ),
    "rmm_then_esc_fallback": (
        [_RMM, _ESC],
        _effects(
            calls=2,
            traces=["executive_plan:request_more_memory", "executive_reentry_memory:escalate_think"],
            emitted=[(ROOM, FALLBACK)],
        ),
    ),
}


class _TurnRig:
    """One engine, one clean owner turn in a complete_member_list room."""

    def __init__(self, tmp_path: Path, script: list[dict[str, Any]]) -> None:
        self.tmp_path = tmp_path
        self.script = script
        self.t0 = utc_now() - timedelta(minutes=5)
        self.percept = _percept(
            "alice",
            "@cat turn on the kitchen light",
            stream_id=ROOM,
            mention=True,
            timestamp=self.t0,
        )
        self.harness = _SlotRoutedMockHarness(
            slot0=[{"json": _stage2(topic_summary="C0 topic")}], slot1=list(script)
        )
        self.emitted: list[OutgoingAction] = []
        self.engine: CognitiveEngine | None = None

    async def _sink(self, action: OutgoingAction) -> None:
        self.emitted.append(action)

    async def purge_turn_event(self) -> None:
        assert self.engine is not None
        await self.engine.privacy.purge_events(
            [str(self.percept.percept_id)], now=self.t0 + timedelta(seconds=1)
        )

    async def change_roster(self) -> None:
        assert self.engine is not None
        self.engine.configure_stream(ROOM, known_audience_ids=("alice", "bob"))

    async def run(
        self,
        *,
        after_escalate_recall: Callable[[], Awaitable[None]] | None = None,
    ) -> tuple[OutgoingAction | None, dict[str, Any]]:
        async with CognitiveEngine(
            db_path=self.tmp_path / "c0_turn.db",
            config_dir="config",
            llama_client=self.harness.client,
            output_sinks=(self._sink,),
        ) as engine:
            self.engine = engine
            engine.configure_stream(
                ROOM, audience_mode="complete_member_list", known_audience_ids=("alice",)
            )
            if after_escalate_recall is not None:
                orig = engine.memory_merger.escalate_recall

                async def _wrapped(*args: Any, **kwargs: Any) -> Any:
                    res = await orig(*args, **kwargs)
                    await after_escalate_recall()
                    return res

                engine.memory_merger.escalate_recall = _wrapped  # type: ignore[method-assign]
            result = await engine.handle_percept(self.percept)
            await engine.wait_idle()
            effects = await capture_effects(
                engine,
                emitted=self.emitted,
                executive_calls=len(self.script) - len(self.harness.queues[1]),
            )
        assert self.harness.queues[0] == []
        return result, effects


@pytest.mark.parametrize("scenario", sorted(STANCE_SCENARIOS))
async def test_c0_stance_and_second_pass_effects(tmp_path: Path, scenario: str) -> None:
    script, expected = STANCE_SCENARIOS[scenario]
    rig = _TurnRig(tmp_path, [{"json": j} for j in script])
    _result, effects = await rig.run()
    assert rig.harness.queues[1] == [], "scripted executive calls were not all consumed"
    assert effects == expected
    systems: dict[str, str] = {}
    check_prompt_golden(
        f"stance:{scenario}", normalized_prompts(rig.harness.recorded_prompts, systems), systems
    )


# ---------------------------------------------------------------------------
# Fail-closed guard exits around the second passes
# ---------------------------------------------------------------------------


async def test_c0_guard_purge_during_pass1_writes_no_plan_trace(tmp_path: Path) -> None:
    rig = _TurnRig(tmp_path, [])
    rig.script.append({"before_return": rig.purge_turn_event, "json": dict(_RESPOND, goal_op="create")})
    rig.harness.queues[1] = list(rig.script)
    result, effects = await rig.run()
    assert result is None
    assert effects == _effects(calls=1, traces=[])


async def test_c0_guard_purge_during_deep_pass(tmp_path: Path) -> None:
    rig = _TurnRig(tmp_path, [])
    rig.script.extend(
        [{"json": _ESC}, {"before_return": rig.purge_turn_event, "json": dict(_RESPOND, goal_op="create")}]
    )
    rig.harness.queues[1] = list(rig.script)
    result, effects = await rig.run()
    assert result is None
    # The Pass-1 plan trace was exposed to the purged event, so purge redacts its payload.
    assert effects == _effects(calls=2, traces=["executive_plan"])


async def test_c0_guard_roster_change_during_deep_pass(tmp_path: Path) -> None:
    rig = _TurnRig(tmp_path, [])
    rig.script.extend(
        [{"json": _ESC}, {"before_return": rig.change_roster, "json": dict(_RESPOND, goal_op="create")}]
    )
    rig.harness.queues[1] = list(rig.script)
    result, effects = await rig.run()
    assert result is None
    assert effects == _effects(calls=2, traces=["executive_plan:escalate_think"])


async def test_c0_guard_purge_during_escalate_recall_skips_reentry(tmp_path: Path) -> None:
    rig = _TurnRig(tmp_path, [])
    rig.script.extend([{"json": _RMM}, {"json": dict(_RESPOND, goal_op="create")}])
    rig.harness.queues[1] = list(rig.script)
    result, effects = await rig.run(after_escalate_recall=rig.purge_turn_event)
    assert result is None
    assert len(rig.harness.queues[1]) == 1, "recall re-entry must not run after a purge fence"
    assert effects == _effects(calls=1, traces=["executive_plan"])


async def test_c0_guard_roster_change_during_escalate_recall_skips_reentry(
    tmp_path: Path,
) -> None:
    rig = _TurnRig(tmp_path, [])
    rig.script.extend([{"json": _RMM}, {"json": dict(_RESPOND, goal_op="create")}])
    rig.harness.queues[1] = list(rig.script)
    result, effects = await rig.run(after_escalate_recall=rig.change_roster)
    assert result is None
    assert len(rig.harness.queues[1]) == 1, "recall re-entry must not run on a stale audience"
    assert effects == _effects(calls=1, traces=["executive_plan:request_more_memory"])


async def test_c0_guard_purge_during_recall_reentry(tmp_path: Path) -> None:
    rig = _TurnRig(tmp_path, [])
    rig.script.extend(
        [{"json": _RMM}, {"before_return": rig.purge_turn_event, "json": dict(_RESPOND, goal_op="create")}]
    )
    rig.harness.queues[1] = list(rig.script)
    result, effects = await rig.run()
    assert result is None
    assert effects == _effects(calls=2, traces=["executive_plan"])

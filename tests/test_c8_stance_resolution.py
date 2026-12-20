"""
C8: the post-deliberation stance resolution shared by the first pass and both second passes
(`ExecutiveTurn.resolve_stance` since C10, formerly `_fg_resolve_stance`; block A of
docs/phase2_refactor_c0_branch_inventory.md).

The C0 turn characterization pins the stance and second-pass effects. These tests pin what the
shared helper must keep per call site and what the effects alone cannot show:

- a second pass that ends the turn never reaches dispatch (dispatch's own entry guard would
  also return, so effects alone cannot tell);
- the restricted commitment pass reuses the active pass's thinking budget: first pass, deeper
  thinking pass or recall re-entry (inventory §4.1, intentional);
- a purge landing during the restricted pass ends the turn on the active pass's fence set,
  before any goal, reminder or reply, on the first pass and on the deeper pass.

The behavioural pins were observed identically on the pre-merge engine.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from c0_effects import capture_effects
from cat_ai.runtime.engine import CognitiveEngine
from cat_ai.schemas.common import utc_now
from test_c0_turn_characterization import _ESC, _OBSERVE, _RESPOND, _RMM, ROOM, _TurnRig
from test_phase2_acceptance import _gate, _percept, _SlotRoutedMockHarness, _stage2

pytestmark = pytest.mark.asyncio

_CREATE = dict(_RESPOND, goal_op="create")


async def _run_turn(
    tmp_path: Path,
    script: list[dict[str, Any]],
    patch: Callable[[CognitiveEngine], None],
) -> tuple[Any, dict[str, Any], _TurnRig]:
    rig = _TurnRig(tmp_path, [{"json": j} for j in script])
    async with CognitiveEngine(
        db_path=tmp_path / "c8_stance.db",
        config_dir="config",
        llama_client=rig.harness.client,
        output_sinks=(rig._sink,),
    ) as engine:
        rig.engine = engine
        engine.configure_stream(
            ROOM, audience_mode="complete_member_list", known_audience_ids=("alice",)
        )
        patch(engine)
        result = await engine.handle_percept(rig.percept)
        await engine.wait_idle()
        effects = await capture_effects(
            engine, emitted=rig.emitted, executive_calls=len(script) - len(rig.harness.queues[1])
        )
    assert rig.harness.queues[1] == []
    return result, effects, rig


# scenario -> (script, dispatch reached)
DISPATCH_SCENARIOS: dict[str, tuple[list[dict[str, Any]], bool]] = {
    "deep_pass_observe_only": ([_ESC, _OBSERVE], False),
    "recall_pass_observe_only": ([_RMM, _OBSERVE], False),
    "deep_then_recall_observe_only": ([_ESC, _RMM, _OBSERVE], False),
    "deep_pass_respond": ([_ESC, _CREATE], True),
    "recall_pass_respond": ([_RMM, _CREATE], True),
}


@pytest.mark.parametrize("scenario", sorted(DISPATCH_SCENARIOS))
async def test_second_pass_that_ends_the_turn_never_reaches_dispatch(
    tmp_path: Path, scenario: str
) -> None:
    script, reaches_dispatch = DISPATCH_SCENARIOS[scenario]
    dispatched: list[object] = []

    def _spy(engine: CognitiveEngine) -> None:
        original = engine._stances.dispatch

        async def _dispatch(*args: Any) -> Any:
            dispatched.append(args[3].out)
            return await original(*args)

        engine._stances.dispatch = _dispatch  # type: ignore[method-assign]

    result, effects, _ = await _run_turn(tmp_path, script, _spy)
    assert len(dispatched) == (1 if reaches_dispatch else 0)
    if not reaches_dispatch:
        assert result is None
        assert (effects["goals"], effects["emitted"]) == ([], [])


# scenario -> (script, which thinking budget the restricted pass must reuse)
BUDGET_SCENARIOS: dict[str, tuple[list[dict[str, Any]], str]] = {
    "first_pass": ([_CREATE], "first"),
    "deep_pass": ([_ESC, _CREATE], "complex"),
    "recall_pass": ([_RMM, _CREATE], "reentry"),
}


@pytest.mark.parametrize("scenario", sorted(BUDGET_SCENARIOS))
async def test_restricted_pass_reuses_the_active_pass_budget(tmp_path: Path, scenario: str) -> None:
    script, which = BUDGET_SCENARIOS[scenario]
    budgets: list[int] = []
    deliberation_budgets: list[int] = []

    def _spy(engine: CognitiveEngine) -> None:
        isolate = engine._executive_turn._isolate_durable_commitment_if_needed
        deliberate = engine._deliberation.deliberate

        async def _isolate(**kwargs: Any) -> Any:
            budgets.append(kwargs["budget"])
            return await isolate(**kwargs)

        async def _deliberate(**kwargs: Any) -> Any:
            deliberation_budgets.append(kwargs["thinking_budget"])
            return await deliberate(**kwargs)

        engine._executive_turn._isolate_durable_commitment_if_needed = _isolate  # type: ignore[method-assign]
        engine._deliberation.deliberate = _deliberate  # type: ignore[method-assign]

    _, effects, rig = await _run_turn(tmp_path, script, _spy)
    assert effects["goals"] == [(ROOM, "completed", "C0 topic", "alice")]
    # One restricted-pass resolution, on the pass that produced the committing output, with
    # that pass's own budget (the last deliberation before it).
    assert budgets == [deliberation_budgets[-1]]
    assert rig.engine is not None
    complex_budget = rig.engine.config.models.current_profile.roles["executive"].thinking_budgets[
        "complex"
    ]
    if which == "complex":
        assert budgets == [complex_budget]
    if which == "reentry":
        # Distinct from the first-pass budget, so reusing the wrong pass's budget would show.
        assert deliberation_budgets[0] != deliberation_budgets[1]


# ---------------------------------------------------------------------------
# Purge during the restricted commitment pass
# ---------------------------------------------------------------------------

_REMINDER = {
    "stance": "execute_tools",
    "goal_op": "create",
    "goal_summary": "Broad proposal",
    "direct_tool_calls": [
        {
            "toolset": "personal",
            "tool_name": "personal.create_reminder",
            "arguments": {"text": "take vitamins", "delay_sec": 300},
        }
    ],
}


@pytest.mark.parametrize("deep", [False, True], ids=["first_pass", "deep_pass"])
async def test_purge_during_restricted_pass_ends_turn_before_any_commitment(
    tmp_path: Path, deep: bool
) -> None:
    t0 = utc_now() - timedelta(minutes=5)
    owner = _percept(
        "alice",
        "@cat remind me to take vitamins",
        stream_id="room:iso",
        mention=True,
        timestamp=t0 + timedelta(seconds=2),
    )
    holder: dict[str, CognitiveEngine] = {}

    async def _purge() -> None:
        await holder["engine"].privacy.purge_events(
            [str(owner.percept_id)], now=t0 + timedelta(seconds=3)
        )

    restricted: dict[str, Any] = {
        "assert_prompt_contains": "Restricted commitment pass",
        "before_return": _purge,
        "json": _REMINDER,
    }
    slot1: list[dict[str, Any]] = [{"json": _ESC}] if deep else []
    slot1 += [{"json": _REMINDER}, restricted, {"json": {"stance": "respond", "streamable_reply": "LATE"}}]
    harness = _SlotRoutedMockHarness(
        slot0=[_gate("S"), {"json": _stage2(topic_summary="Vitamin reminder")}], slot1=slot1
    )
    emitted: list[Any] = []

    async def _sink(action: Any) -> None:
        emitted.append(action)

    async with CognitiveEngine(
        db_path=tmp_path / "c8_iso_purge.db",
        config_dir="config",
        llama_client=harness.client,
        output_sinks=(_sink,),
    ) as engine:
        holder["engine"] = engine
        engine.configure_stream("room:iso", audience_mode="partial_unknown")
        await engine.handle_percept(
            _percept(
                None,
                "just passing through",
                stream_id="room:iso",
                channel="mic_room",
                confidence=0.20,
                timestamp=t0,
            )
        )
        result = await engine.handle_percept(owner)
        await engine.wait_idle()
        assert result is None
        assert len(harness.queues[1]) == 1, "no call may follow the purged restricted pass"
        effects = await capture_effects(engine, emitted=emitted, executive_calls=0)
        assert (effects["goals"], effects["ram_goals"], effects["actions"]) == ([], [], [])
        assert not engine.personal_mcp._reminders and not engine.personal_mcp._due_reminders
        assert emitted == []


# scenario -> expected shared-tail arguments per second pass (inventory §4.2, intentional)
SECOND_PASS_ARGS: dict[str, tuple[list[dict[str, Any]], list[tuple[int, bool, str]]]] = {
    "thinking": ([_ESC, _CREATE], [(8, True, "executive_escalated_think")]),
    "recall": ([_RMM, _CREATE], [(14, False, "executive_reentry_memory")]),
    "thinking_then_recall": (
        [_ESC, _RMM, _CREATE],
        [(8, True, "executive_escalated_think"), (14, False, "executive_reentry_memory")],
    ),
}


@pytest.mark.parametrize("scenario", sorted(SECOND_PASS_ARGS))
async def test_second_passes_keep_their_own_caps_notes_and_trace_stages(
    tmp_path: Path, scenario: str
) -> None:
    script, expected = SECOND_PASS_ARGS[scenario]
    seen: list[tuple[int, bool, str]] = []

    def _spy(engine: CognitiveEngine) -> None:
        original = engine._executive_turn.second_pass_deliberation

        async def _tail(*args: Any, **kwargs: Any) -> Any:
            note = kwargs["extra_note"]
            deeper = bool(note and "Deeper pass requested" in note)
            seen.append((kwargs["snippet_cap"], deeper, kwargs["trace_stage"]))
            return await original(*args, **kwargs)

        engine._executive_turn.second_pass_deliberation = _tail  # type: ignore[method-assign]

    _, effects, _ = await _run_turn(tmp_path, script, _spy)
    assert seen == expected
    assert effects["goals"] == [(ROOM, "completed", "C0 topic", "alice")]

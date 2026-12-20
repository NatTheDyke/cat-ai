"""
C8 narrow helpers shared by the foreground turn and worker re-entry.

`classify_tool_batch` replaced two inline outcome rules. The oracles below are those rules as
written before C8, so each goal policy is checked over every batch of up to three calls (every
action state, with and without an open confirmation). The call-site pins below them cover the
two goal policies and the label-taint sites. In the existing suite no label-taint site ever
changed a turn's taint, so the pins inject a tainted label.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import sys
from collections.abc import Awaitable, Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from cat_ai.executive.tool_outcomes import classify_tool_batch
from cat_ai.runtime.engine import CognitiveEngine
from cat_ai.schemas.common import ActionState
from cat_ai.security.policy import add_label_taint
from test_c0_foreground_guard_characterization import _FIRST, _GuardRig
from test_c0_foreground_guard_characterization import ROOM as GROOM
from test_c0_turn_characterization import _TOGGLE, _TurnRig
from test_c0_worker_reentry_characterization import _WorkerRig

_UNSUCCESSFUL = (ActionState.DENIED, ActionState.FAILED, ActionState.CANCELLED)


def _outcome(state: ActionState, pending: bool) -> Any:
    return SimpleNamespace(
        action=SimpleNamespace(state=state), pending_confirmation=object() if pending else None
    )


def _batches() -> list[tuple[Any, ...]]:
    kinds = [(s, p) for s in ActionState for p in (False, True)]
    out: list[tuple[Any, ...]] = [()]
    for n in (1, 2, 3):
        out += [
            tuple(_outcome(s, p) for s, p in combo)
            for combo in itertools.combinations_with_replacement(kinds, n)
        ]
    return out


def _pre_c8_foreground(outcomes: Any, created_here: bool, has_open: bool) -> str | None:
    if (
        outcomes
        and all(o.pending_confirmation is None for o in outcomes)
        and not has_open
        and any(o.action.state == ActionState.SUCCEEDED for o in outcomes)
        and all(o.action.state != ActionState.OUTCOME_UNKNOWN for o in outcomes)
    ):
        return "completed"
    if (
        created_here
        and outcomes
        and not has_open
        and all(o.pending_confirmation is None for o in outcomes)
        and all(o.action.state in _UNSUCCESSFUL for o in outcomes)
    ):
        return "cancelled"
    return None


def _foreground(outcomes: Any, created_here: bool, has_open: bool) -> str | None:
    # Mirrors StanceHandlers.settle_goal_after_tools.
    if has_open:
        return None
    verdict = classify_tool_batch(outcomes)
    if verdict == "succeeded":
        return "completed"
    if verdict == "all_unsuccessful" and created_here:
        return "cancelled"
    return None


def _pre_c8_worker(outcomes: Any, has_open: bool) -> str:
    if has_open or any(o.pending_confirmation is not None for o in outcomes):
        return "awaiting_confirmation"
    if (
        outcomes
        and any(o.action.state == ActionState.SUCCEEDED for o in outcomes)
        and all(o.action.state != ActionState.OUTCOME_UNKNOWN for o in outcomes)
    ):
        return "completed"
    if outcomes and all(o.action.state in _UNSUCCESSFUL for o in outcomes):
        return "cancelled"
    return "active"


def _worker(outcomes: Any, has_open: bool) -> str:
    # Mirrors WorkerReentry.dispatch with no jobs remaining.
    verdict = classify_tool_batch(outcomes)
    if has_open or verdict == "pending_confirmation":
        return "awaiting_confirmation"
    return {"succeeded": "completed", "all_unsuccessful": "cancelled"}.get(verdict, "active")


def test_classification_preserves_both_goal_policies() -> None:
    batches = _batches()
    assert len(batches) == 969  # every multiset of up to 3 (state, confirmation) pairs
    for outcomes in batches:
        for has_open in (False, True):
            assert _worker(outcomes, has_open) == _pre_c8_worker(outcomes, has_open)
            for created in (False, True):
                assert _foreground(outcomes, created, has_open) == _pre_c8_foreground(
                    outcomes, created, has_open
                )


@pytest.mark.parametrize(
    ("states", "pending", "verdict"),
    [
        ((), (), "inconclusive"),
        ((ActionState.SUCCEEDED,), (False,), "succeeded"),
        ((ActionState.SUCCEEDED, ActionState.FAILED), (False, False), "succeeded"),
        ((ActionState.SUCCEEDED, ActionState.OUTCOME_UNKNOWN), (False, False), "inconclusive"),
        ((ActionState.DENIED, ActionState.CANCELLED), (False, False), "all_unsuccessful"),
        ((ActionState.SUCCEEDED, ActionState.PROPOSED), (False, True), "pending_confirmation"),
        ((ActionState.PROPOSED,), (False,), "inconclusive"),
    ],
)
def test_classify_tool_batch_examples(
    states: tuple[ActionState, ...], pending: tuple[bool, ...], verdict: str
) -> None:
    assert classify_tool_batch([_outcome(s, p) for s, p in zip(states, pending, strict=True)]) == (
        verdict
    )


def test_add_label_taint() -> None:
    assert add_label_taint(False, (), label_tainted=False, source="x") == (False, ())
    assert add_label_taint(False, ("a",), label_tainted=True, source="x") == (True, ("a", "x"))
    # An already tainted turn keeps its sources; the label adds nothing.
    assert add_label_taint(True, ("a",), label_tainted=True, source="x") == (True, ("a",))
    assert add_label_taint(True, ("a",), label_tainted=False, source="x") == (True, ("a",))


# ---------------------------------------------------------------------------
# Call-site pins: the goal policies (decision 4) and the label-taint sites
# ---------------------------------------------------------------------------

_BAD_TOGGLE = {
    "toolset": "home",
    "tool_name": "home.toggle_light",
    "arguments": {"room": "garage", "on": True},
}
_RECEIPT = {"stance": "respond", "streamable_reply": "That did not work."}


def _exec_bad(goal_op: str, **extra: Any) -> dict[str, Any]:
    return {
        "stance": "execute_tools",
        "goal_op": goal_op,
        "goal_summary": "Light",
        "direct_tool_calls": [_BAD_TOGGLE],
        **extra,
    }


@pytest.mark.asyncio
async def test_foreground_all_failed_batch_cancels_only_a_goal_created_this_turn(
    tmp_path: Path,
) -> None:
    (tmp_path / "created").mkdir()
    (tmp_path / "continued").mkdir()
    created = _GuardRig(
        tmp_path / "created",
        turns=[("alice", "@cat the garage light")],
        slot1=[_exec_bad("create"), _RECEIPT],
    )
    effects = await created.run()
    assert effects["actions"] == [("home.toggle_light", "failed")]
    assert effects["goals"] == [(GROOM, "cancelled", "Light", "alice")]

    continued = _GuardRig(
        tmp_path / "continued",
        turns=[("alice", "@cat start"), ("alice", "@cat the garage light")],
        slot1=[_FIRST, _exec_bad("continue", target_goal_handle="g1"), _RECEIPT],
    )
    effects = await continued.run()
    assert effects["actions"] == [("home.toggle_light", "failed")]
    assert effects["goals"] == [(GROOM, "active", "First goal", "alice")]


@pytest.mark.asyncio
async def test_worker_reentry_all_failed_batch_cancels_its_goal(tmp_path: Path) -> None:
    rig = _WorkerRig(
        tmp_path, [{"stance": "execute_tools", "direct_tool_calls": [_BAD_TOGGLE]}, _RECEIPT]
    )
    effects = await rig.run()
    assert effects["actions"] == [("home.toggle_light", "failed")]
    assert [status for _, status, _, _ in effects["goals"]] == ["cancelled"]


def _taint_goal_context_label_for(engine: CognitiveEngine, caller: str) -> None:
    """Make `goal_context_with_label` return a tainted label when `caller` calls it, as if a
    goal in the block had become tainted after the turn's taint was computed."""
    original = engine._goal_context.goal_context_with_label

    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        handle_map, block, label, frags = original(*args, **kwargs)
        if sys._getframe(1).f_code.co_name == caller:
            label = label.model_copy(update={"context_tainted": True})
        return handle_map, block, label, frags

    engine._goal_context.goal_context_with_label = _wrapped  # type: ignore[method-assign]


def _slot1_prompts(harness: Any) -> list[str]:
    return list(harness.recorded_prompts[1])


@pytest.mark.asyncio
async def test_foreground_receipt_folds_in_its_label_taint(tmp_path: Path) -> None:
    rig = _TurnRig(tmp_path, [])

    async def _install() -> None:
        assert rig.engine is not None
        _taint_goal_context_label_for(rig.engine, "execute_tools_and_reply")

    rig.script.extend(
        [
            {"before_return": _install, "json": _exec_bad("create")},
            {"json": _RECEIPT},
        ]
    )
    rig.harness.queues[1] = list(rig.script)
    await rig.run()
    plan, receipt = _slot1_prompts(rig.harness)
    assert "TAINTED (" not in plan
    assert "TAINTED (labelled_context_taint)" in receipt


async def _reentry_with(rig: _WorkerRig, patch: Callable[[CognitiveEngine], None]) -> None:
    async def _hook(handler: Callable[[Any], Awaitable[None]], event: Any) -> None:
        assert rig.engine is not None
        patch(rig.engine)
        await handler(event)

    rig.on_completion = _hook


@pytest.mark.asyncio
async def test_worker_receipt_folds_in_its_label_taint(tmp_path: Path) -> None:
    rig = _WorkerRig(
        tmp_path, [{"stance": "execute_tools", "direct_tool_calls": [_TOGGLE]}, _RECEIPT]
    )
    await _reentry_with(rig, lambda e: _taint_goal_context_label_for(e, "dispatch"))
    await rig.run()
    _ack, reentry, receipt = _slot1_prompts(rig.harness)
    assert "TAINTED (" not in reentry
    assert "TAINTED (labelled_context_taint)" in receipt


@pytest.mark.asyncio
async def test_worker_reentry_is_tainted_by_a_tainted_worker_output_label(tmp_path: Path) -> None:
    """The worker output fragment carries the admission label into the resume bundle, so the
    turn is tainted through `has_untrusted_memory` before the `worker_output_tainted` fold
    runs. That fold is a backstop: changing it alone is not observable (an equivalent mutant)."""

    def _patch(engine: CognitiveEngine) -> None:
        original = engine._worker_reentry.validate_reentry

        async def _validate(*args: Any, **kwargs: Any) -> Any:
            adm = await original(*args, **kwargs)
            if adm is None:
                return adm
            tainted = adm.effective_label.model_copy(update={"context_tainted": True})
            return dataclasses.replace(adm, effective_label=tainted)

        engine._worker_reentry.validate_reentry = _validate  # type: ignore[method-assign]

    rig = _WorkerRig(tmp_path, [{"stance": "respond", "streamable_reply": "Read it."}])
    payloads: list[dict[str, Any]] = []

    async def _hook(handler: Callable[[Any], Awaitable[None]], event: Any) -> None:
        engine = rig.engine
        assert engine is not None
        _patch(engine)
        await handler(event)
        async with engine.store.read_conn.execute(
            "SELECT payload_json FROM cognitive_traces WHERE stage = 'executive_worker_reentry'"
        ) as cur:
            payloads.extend(json.loads(r[0]) for r in await cur.fetchall())

    rig.on_completion = _hook
    await rig.run()
    (payload,) = payloads
    assert payload["context_tainted"] is True
    assert payload["taint_sources"] == ["external_untrusted_memory"]

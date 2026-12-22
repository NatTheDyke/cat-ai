"""
C7: explicit foreground and worker re-entry phases (docs/phase2_runtime_refactor_plan.md C7, §5.1).

The split itself is verified by AST comparison against the pre-C7 engine (see the C7 close-out
in the plan). These tests pin what the phase boundaries must preserve:

- the §5.1 types: frozen phase results, a slotted turn-local state, and no engine or service
  imports at runtime;
- the phase sequencing: each phase may end the turn, with its own result or `None`, and no
  later phase then runs; the context and state reach every phase unchanged;
- the worker re-entry handler around its phases: a phase that ends the re-entry skips the
  rest, and the abort registration, job removal and stranded-goal release still run;
- intermediate failure and cancel paths, as ordered effects. A stop signal lands in each
  foreground phase (perception, first pass, restricted commitment pass, deep pass, recall
  re-entry, receipt re-entry), and an exception is raised inside each foreground and worker
  phase. These pins were observed identically on the pre-C7 engine. They characterize
  baseline behavior and are not endorsed here. C8 decision 5a changed one of them: a stop
  during the receipt re-entry now settles the goal from its outcomes.
"""

from __future__ import annotations

import ast
import asyncio
import dataclasses
from collections.abc import Awaitable, Callable
from datetime import timedelta
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from c0_effects import capture_effects
from cat_ai.bus.event_bus import SpeechStopSignal
from cat_ai.runtime import stance_handlers, turn_types
from cat_ai.runtime.engine import CognitiveEngine
from cat_ai.runtime.turn_types import (
    CONTINUE_TURN,
    ExecutiveContext,
    PerceptionResult,
    TurnContext,
    TurnState,
    WorkerDeliberation,
    WorkerReentryAdmission,
    WorkerReentryContext,
    WorkerTurnContext,
)
from cat_ai.schemas.common import utc_now
from cat_ai.schemas.perception import InternalEvent
from test_c0_turn_characterization import _ESC, _RESPOND, _RMM, _TOGGLE, ROOM, _TurnRig
from test_c0_worker_reentry_characterization import _LATE, _WorkerRig
from test_c0_worker_reentry_characterization import ROOM as WROOM
from test_c6_wiring_turn_control import _mock_client, _registries_empty
from test_phase2_acceptance import _gate, _percept, _SlotRoutedMockHarness, _stage2

pytestmark = pytest.mark.asyncio

BASE = ["stage0_pre_gate", "stage2_full_parse"]
# The foreground phases in order, as (engine attribute holding the phase, method) (C9/C10).
_PHASES = (
    ("_perception", "run"),
    ("_executive_turn", "first_pass"),
    ("_executive_turn", "resolve_commitment"),
    ("_executive_turn", "second_pass"),
    ("_stances", "dispatch"),
)
_FRAMES: dict[type[Any], int] = {
    TurnContext: 21,
    PerceptionResult: 6,  # P4I-1: + agenda_rendered
    ExecutiveContext: 15,
    WorkerTurnContext: 19,
    WorkerReentryAdmission: 12,  # A0/A-C1: + owner_identity_basis
    WorkerReentryContext: 20,
    WorkerDeliberation: 3,
}


def _dummy(cls: type[Any]) -> Any:
    return cls(**{f.name: object() for f in dataclasses.fields(cls)})


# ---------------------------------------------------------------------------
# §5.1 types
# ---------------------------------------------------------------------------


async def test_phase_results_are_frozen_and_turn_state_is_slotted() -> None:
    for cls, n_fields in _FRAMES.items():
        value = _dummy(cls)
        assert len(dataclasses.fields(cls)) == n_fields
        first = dataclasses.fields(cls)[0].name
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(value, first, None)

    st = TurnState()
    with pytest.raises(AttributeError):
        _ = st.out  # unset, as reading an unbound local was
    st.out = "x"
    assert st.out == "x"
    with pytest.raises(AttributeError):
        st.not_a_turn_field = 1  # type: ignore[attr-defined]
    assert not hasattr(st, "__dict__")
    assert CONTINUE_TURN is type(CONTINUE_TURN).CONTINUE_TURN


async def test_turn_types_import_no_engine_or_services_at_runtime() -> None:
    tree = ast.parse(Path(turn_types.__file__).read_text())
    runtime_imports: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.If):  # `if TYPE_CHECKING:` only
            assert ast.unparse(node.test) == "TYPE_CHECKING"
            continue
        if isinstance(node, ast.ImportFrom) and node.module:
            runtime_imports.add(node.module)
        elif isinstance(node, ast.Import):
            runtime_imports.update(a.name for a in node.names)
    assert runtime_imports <= {
        "__future__",
        "asyncio",
        "collections.abc",
        "dataclasses",
        "enum",
        "typing",
    }


# ---------------------------------------------------------------------------
# Foreground phase sequencing
# ---------------------------------------------------------------------------


def _foreground_kwargs() -> dict[str, Any]:
    kwargs: dict[str, Any] = {f.name: object() for f in dataclasses.fields(TurnContext)}
    kwargs["turn_abort"] = asyncio.Event()
    return kwargs


@pytest.mark.parametrize("ending", ["none", "action"])
@pytest.mark.parametrize("stop_at", range(len(_PHASES)))
async def test_foreground_phases_run_in_order_and_an_ending_phase_stops_the_turn(
    tmp_path: Path, stop_at: int, ending: str
) -> None:
    engine = CognitiveEngine(
        db_path=tmp_path / "c7_seq.db", config_dir="config", llama_client=_mock_client()
    )
    perc, ex = _dummy(PerceptionResult), _dummy(ExecutiveContext)
    continues = (perc, ex, CONTINUE_TURN, CONTINUE_TURN, None)
    result_of_turn: Any = None if ending == "none" else object()
    calls: list[tuple[str, tuple[Any, ...]]] = []

    def _stub(i: int) -> Callable[..., Awaitable[Any]]:
        async def _phase(*args: Any) -> Any:
            calls.append((_PHASES[i], args))
            return result_of_turn if i == stop_at else continues[i]

        return _phase

    for i, (owner, name) in enumerate(_PHASES):
        setattr(getattr(engine, owner), name, _stub(i))
    kwargs = _foreground_kwargs()
    result = await engine._handle_perception_and_executive(**kwargs)

    assert [name for name, _ in calls] == list(_PHASES[: stop_at + 1])
    assert result is result_of_turn
    ctx = calls[0][1][0]
    assert isinstance(ctx, TurnContext)
    assert all(getattr(ctx, k) is v for k, v in kwargs.items())
    # One context and one state reach every phase; each result is handed on unchanged.
    assert all(args[0] is ctx for _, args in calls)
    states = [args[2 if name == _PHASES[1] else 3] for name, args in calls[1:]]
    assert all(isinstance(st, TurnState) and st is states[0] for st in states)
    for _, args in calls[1:]:
        assert args[1] is perc
    for _, args in calls[2:]:
        assert args[2] is ex


# ---------------------------------------------------------------------------
# Worker re-entry handler around its phases
# ---------------------------------------------------------------------------


def _assert_goal_released(rig: _WorkerRig, paused_version: int) -> None:
    assert rig.engine is not None
    (goal,) = rig.engine.goals.active_goals_for_stream(WROOM)
    assert (goal.status, goal.goal_version, goal.active_worker_job_ids) == (
        "active",
        paused_version + 1,
        (),
    )
    assert rig.engine.workers.active_job_ids() == ()
    assert _registries_empty(rig.engine._turns)


@pytest.mark.parametrize("ending_phase", ["validate_reentry", "build_reentry_context", "deliberate"])
async def test_worker_phase_ending_reentry_skips_the_rest_and_still_cleans_up(
    tmp_path: Path, ending_phase: str
) -> None:
    rig = _WorkerRig(tmp_path, _LATE)
    # The worker re-entry phases on `WorkerReentry` (C11).
    order = ("validate_reentry", "build_reentry_context", "deliberate", "dispatch")
    seen: dict[str, Any] = {"ran": [], "registered_during_deliberate": None}

    async def _hook(handler: Callable[[InternalEvent], Awaitable[None]], event: InternalEvent) -> None:
        engine = rig.engine
        assert engine is not None
        (goal,) = engine.goals.active_goals_for_stream(WROOM)
        seen["version"] = goal.goal_version
        for name in order:
            original = getattr(engine._worker_reentry, name)

            def _wrap(name: str = name, original: Any = original) -> Callable[..., Awaitable[Any]]:
                async def _phase(*args: Any, **kwargs: Any) -> Any:
                    seen["ran"].append(name)
                    if name == "deliberate":
                        seen["registered_during_deliberate"] = (
                            engine._turns.has_inflight_turns(WROOM),
                            goal.goal_id in engine._turns.goal_ids_with_turns(),
                            set(kwargs),
                        )
                    if name == ending_phase:
                        return None
                    return await original(*args, **kwargs)

                return _phase

            setattr(engine._worker_reentry, name, _wrap())
        await handler(event)

    rig.on_completion = _hook
    effects = await rig.run()
    assert seen["ran"] == list(order[: order.index(ending_phase) + 1])
    if ending_phase == "deliberate":
        assert seen["registered_during_deliberate"] == (
            True,
            True,
            {"turn_abort", "_goal_still_active_for_reentry"},
        )
    assert effects["executive_calls"] == 1  # no re-entry call was made
    assert effects["emitted"] == [(WROOM, "On it.")]
    _assert_goal_released(rig, seen["version"])


# ---------------------------------------------------------------------------
# Foreground stop signal in each phase (pins observed identically on the pre-C7 engine)
# ---------------------------------------------------------------------------


def _effects(
    *,
    calls: int,
    traces: list[str],
    goals: list[tuple[str, str, str, str | None]] | None = None,
    ram_goals: list[tuple[str, str]] | None = None,
    actions: list[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    return {
        "executive_calls": calls,
        "traces": traces,
        "goals": goals or [],
        "ram_goals": ram_goals or [],
        "actions": actions or [],
        "confirmations": [],
        "watches": [],
        "emitted": [],
    }


def _stop(rig: _TurnRig) -> Callable[[], Awaitable[None]]:
    async def _signal() -> None:
        assert rig.engine is not None
        await rig.engine.bus.publish_control(
            SpeechStopSignal(stream_id=ROOM, speaker_person_id="alice")
        )

    return _signal


_CREATE = dict(_RESPOND, goal_op="create")
_EXEC = {
    "stance": "execute_tools",
    "goal_op": "create",
    "goal_summary": "Light",
    "direct_tool_calls": [_TOGGLE],
}
STOP_SCENARIOS: dict[str, tuple[Callable[[_TurnRig], list[dict[str, Any]]], dict[str, Any]]] = {
    # Stage 2 is aborted: the executive is never called.
    "perception": (
        lambda rig: [{"json": _CREATE}],
        _effects(calls=0, traces=["stage0_pre_gate"]),
    ),
    "first_pass": (
        lambda rig: [{"before_return": _stop(rig), "json": _CREATE}],
        _effects(calls=1, traces=BASE),
    ),
    "deep_pass": (
        lambda rig: [{"json": _ESC}, {"before_return": _stop(rig), "json": _CREATE}],
        _effects(calls=2, traces=[*BASE, "executive_plan:escalate_think"]),
    ),
    "recall_reentry": (
        lambda rig: [{"json": _RMM}, {"before_return": _stop(rig), "json": _CREATE}],
        _effects(calls=2, traces=[*BASE, "executive_plan:request_more_memory"]),
    ),
    # After the goal is bound and the tool has run: no receipt reply. Since C8 decision 5a the
    # goal still settles from the outcomes (it stayed active before).
    "receipt_reentry": (
        lambda rig: [
            {"json": _EXEC},
            {"before_return": _stop(rig), "json": {"stance": "respond", "streamable_reply": "On."}},
        ],
        _effects(
            calls=2,
            traces=[*BASE, "executive_plan:execute_tools"],
            goals=[(ROOM, "completed", "Light", "alice")],
            actions=[("home.toggle_light", "succeeded")],
        ),
    ),
}


@pytest.mark.parametrize("scenario", sorted(STOP_SCENARIOS))
async def test_stop_signal_in_each_foreground_phase(tmp_path: Path, scenario: str) -> None:
    build, expected = STOP_SCENARIOS[scenario]
    rig = _TurnRig(tmp_path, [])
    rig.script.extend(build(rig))
    if scenario == "perception":
        rig.harness.queues[0][0]["before_return"] = _stop(rig)
    rig.harness.queues[1] = list(rig.script)
    result, effects = await rig.run()
    assert result is None
    assert effects == expected
    assert rig.engine is not None and _registries_empty(rig.engine._turns)


async def test_stop_signal_during_restricted_commitment_pass(tmp_path: Path) -> None:
    """The restricted pass is aborted before any goal, grant or reminder is created."""
    t0 = utc_now() - timedelta(minutes=5)
    reminder = {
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
    holder: dict[str, CognitiveEngine] = {}

    async def _stop_iso() -> None:
        await holder["engine"].bus.publish_control(
            SpeechStopSignal(stream_id="room:iso", speaker_person_id="alice")
        )

    harness = _SlotRoutedMockHarness(
        slot0=[_gate("S"), {"json": _stage2(topic_summary="Vitamin reminder")}],
        slot1=[
            {"json": reminder},
            {
                "assert_prompt_contains": "Restricted commitment pass",
                "before_return": _stop_iso,
                "json": reminder,
            },
        ],
    )
    async with CognitiveEngine(
        db_path=tmp_path / "c7_iso.db", config_dir="config", llama_client=harness.client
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
        result = await engine.handle_percept(
            _percept(
                "alice",
                "@cat remind me to take vitamins",
                stream_id="room:iso",
                mention=True,
                timestamp=t0 + timedelta(seconds=2),
            )
        )
        await engine.wait_idle()
        assert result is None
        assert harness.queues[1] == []
        effects = await capture_effects(engine, emitted=[], executive_calls=2)
        assert (effects["goals"], effects["ram_goals"], effects["actions"]) == ([], [], [])
        assert not engine.personal_mcp._reminders and not engine.personal_mcp._due_reminders
        assert _registries_empty(engine._turns)


# ---------------------------------------------------------------------------
# Exceptions inside each phase (pins observed identically on the pre-C7 engine)
# ---------------------------------------------------------------------------

_Target = str | ModuleType | None


def _patch_target(engine: CognitiveEngine, owner: _Target) -> object:
    if owner is None:
        return engine
    return getattr(engine, owner) if isinstance(owner, str) else owner


# phase -> (executive script, (patch target, method), expected effects). A target is an engine
# attribute (None for the engine itself) or a module whose function the phase calls (C10).
FOREGROUND_FAILURES: dict[str, tuple[list[dict[str, Any]], tuple[_Target, str], dict[str, Any]]] = {
    "first_pass": (
        [_CREATE],
        ("memory_merger", "recall"),
        _effects(calls=0, traces=BASE),
    ),
    "commitment": (
        [_CREATE],
        ("_executive_turn", "_apply_goal_ops"),
        _effects(calls=1, traces=[*BASE, "executive_plan:respond"]),
    ),
    "second_pass": (
        [_RMM, _CREATE],
        ("memory_merger", "escalate_recall"),
        _effects(calls=1, traces=[*BASE, "executive_plan:request_more_memory"]),
    ),
    # The goal was created and bound before dispatch failed. Reversed in C14 (P4-3, R-EXC1):
    # the turn-level settle cancels it, since no tool ran; it was left active, unreplied.
    "dispatch": (
        [_CREATE],
        (stance_handlers, "extract_streamable_reply"),
        _effects(
            calls=1,
            traces=[*BASE, "executive_plan:respond"],
            goals=[(ROOM, "cancelled", "C0 topic", "alice")],
        ),
    ),
}


def _boom(*_: Any, **__: Any) -> Any:
    raise RuntimeError("c7 phase failure")


@pytest.mark.parametrize("phase", sorted(FOREGROUND_FAILURES))
async def test_exception_in_each_foreground_phase_propagates_and_releases_the_turn(
    tmp_path: Path, phase: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    script, (owner, method), expected = FOREGROUND_FAILURES[phase]
    rig = _TurnRig(tmp_path, [{"json": j} for j in script])
    async with CognitiveEngine(
        db_path=tmp_path / "c7_fail.db",
        config_dir="config",
        llama_client=rig.harness.client,
        output_sinks=(rig._sink,),
    ) as engine:
        engine.configure_stream(
            ROOM, audience_mode="complete_member_list", known_audience_ids=("alice",)
        )
        monkeypatch.setattr(_patch_target(engine, owner), method, _boom)
        with pytest.raises(RuntimeError, match="c7 phase failure"):
            await engine.handle_percept(rig.percept)
        await engine.wait_idle()
        assert _registries_empty(engine._turns)
        effects = await capture_effects(
            engine,
            emitted=rig.emitted,
            executive_calls=len(rig.script) - len(rig.harness.queues[1]),
        )
    assert effects == expected


# phase -> (patch target, method, executive calls); the result is dropped and the goal released.
WORKER_FAILURES: dict[str, tuple[_Target, str, int]] = {
    "validate": ("_worker_reentry", "_allowed_scopes_for_stream", 1),
    "context": ("world_state", "format_present_snapshot", 1),
    "deliberate": ("_deliberation", "deliberate", 1),
    "dispatch": (stance_handlers, "extract_streamable_reply", 2),
}


@pytest.mark.parametrize("phase", sorted(WORKER_FAILURES))
async def test_exception_in_each_worker_phase_still_releases_job_goal_and_turn(
    tmp_path: Path, phase: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    owner, method, calls = WORKER_FAILURES[phase]
    rig = _WorkerRig(tmp_path, _LATE)
    seen: dict[str, Any] = {}

    async def _hook(handler: Callable[[InternalEvent], Awaitable[None]], event: InternalEvent) -> None:
        engine = rig.engine
        assert engine is not None
        (goal,) = engine.goals.active_goals_for_stream(WROOM)
        seen["version"] = goal.goal_version
        monkeypatch.setattr(_patch_target(engine, owner), method, _boom)
        with pytest.raises(RuntimeError, match="c7 phase failure"):
            await handler(event)
        seen["released"] = True

    rig.on_completion = _hook
    effects = await rig.run()
    assert seen["released"]
    assert effects["executive_calls"] == calls
    assert effects["emitted"] == [(WROOM, "On it.")]
    assert effects["goals"] == [(WROOM, "active", "C0 worker goal", "alice")]
    _assert_goal_released(rig, seen["version"])


async def test_stop_signal_during_worker_reentry_emits_nothing_and_releases_goal(
    tmp_path: Path,
) -> None:
    rig = _WorkerRig(tmp_path, _LATE)
    rig.pause_reentry()
    versions: list[int] = []

    async def _stop_while_paused(engine: CognitiveEngine) -> None:
        (goal,) = engine.goals.active_goals_for_stream(WROOM)
        versions.append(goal.goal_version)
        await engine.bus.publish_control(
            SpeechStopSignal(stream_id=WROOM, speaker_person_id="alice")
        )

    effects = await rig.run(while_paused=_stop_while_paused)
    assert effects["executive_calls"] == 2
    assert effects["traces"] == [*BASE, "executive_plan:ack_and_work"]
    assert effects["emitted"] == [(WROOM, "On it.")]
    _assert_goal_released(rig, versions[0])


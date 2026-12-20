"""
Refactor C10: the executive turn, stance handlers and shared executive services
(docs/phase2_runtime_refactor_plan.md).

The moved bodies are unchanged (checked by AST comparison when the change was made). These
tests pin what the new structure must keep:

- `StanceHandlers.dispatch` sends each stance to exactly one narrow handler, and sends none
  once the turn is aborted or has no bound goal;
- every holder of the Slot 1 deliberation, the goal-context renderer, the turn-control
  registries and the worker hand-off confidences shares the engine's single instance, so a
  speaker cancel, a closing engine or a worker re-entry sees the state the foreground wrote;
- the engine operations the executive turn and the stance handlers call back (goal ops,
  cancel handles, scope resolution, goal transitions) are bound methods of their owners;
- the private watch lane grounds its nudge text like every other reply (M3 / P11);
- the prompt-token estimate the queue reservations use is unchanged and shared.

They also pin the module boundaries: no new module imports the engine or reaches into another
module's private members.
"""

from __future__ import annotations

import ast
import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from cat_ai.executive.planner import build_receipt_grounded_fallback
from cat_ai.runtime import deliberation as deliberation_module
from cat_ai.runtime import inference_queue, perception_turn
from cat_ai.runtime.engine import CognitiveEngine
from cat_ai.runtime.goal_ops import GoalOps
from cat_ai.runtime.inference_queue import estimate_prompt_tokens
from cat_ai.runtime.stance_handlers import grounded_reply_text
from cat_ai.runtime.turn_types import TurnState
from cat_ai.schemas.common import CapturePolicy, InformationLabel
from cat_ai.schemas.executive import (
    AckAndWorkOutput,
    AskConfirmOutput,
    ClarifyOutput,
    ExecuteToolsOutput,
    OutgoingAction,
    RespondOutput,
)
from cat_ai.schemas.state import WatchItem
from test_phase1_v23_pass5_fixes import _mock_client, _percept

pytestmark = pytest.mark.asyncio

MODULES = ("executive_turn", "stance_handlers", "deliberation", "goal_context")
RUNTIME = Path(__file__).resolve().parents[1] / "src" / "cat_ai" / "runtime"


def _engine(tmp_path: Path, script: list[dict[str, Any]] | None = None, **kw: Any) -> CognitiveEngine:
    return CognitiveEngine(
        db_path=tmp_path / "c10.db",
        config_dir="config",
        llama_client=_mock_client(script or []),
        **kw,
    )


# ---------------------------------------------------------------------------
# Stance dispatch
# ---------------------------------------------------------------------------

ROUTES: dict[str, tuple[type[Any], str]] = {
    "execute_tools": (ExecuteToolsOutput, "execute_tools_and_reply"),
    "ack_and_work": (AckAndWorkOutput, "hand_off_to_workers"),
    "respond": (RespondOutput, "reply_without_tools"),
    "clarify": (ClarifyOutput, "reply_without_tools"),
    "ask_confirm": (AskConfirmOutput, "reply_without_tools"),
}
HANDLERS = ("execute_tools_and_reply", "hand_off_to_workers", "reply_without_tools")


def _record_handlers(engine: CognitiveEngine, calls: list[str]) -> object:
    result = object()
    for name in HANDLERS:

        async def _handler(ctx: Any, ex: Any, st: Any, _name: str = name) -> Any:
            calls.append(_name)
            return result

        setattr(engine._stances, name, _handler)
    return result


@pytest.mark.parametrize("stance", sorted(ROUTES))
async def test_dispatch_sends_each_stance_to_one_handler(tmp_path: Path, stance: str) -> None:
    out_type, handler = ROUTES[stance]
    async with _engine(tmp_path) as engine:
        calls: list[str] = []
        result = _record_handlers(engine, calls)
        ctx = SimpleNamespace(turn_abort=asyncio.Event())
        st = TurnState()
        st.out = out_type.model_construct()
        st.active_goal = object()  # type: ignore[assignment]
        assert await engine._stances.dispatch(ctx, object(), object(), st) is result  # type: ignore[arg-type]
    assert calls == [handler]


@pytest.mark.parametrize("why", ["no_goal", "aborted"])
async def test_dispatch_without_a_goal_or_after_an_abort_calls_no_handler(
    tmp_path: Path, why: str
) -> None:
    async with _engine(tmp_path) as engine:
        calls: list[str] = []
        _record_handlers(engine, calls)
        ctx = SimpleNamespace(turn_abort=asyncio.Event())
        st = TurnState()
        st.out = ExecuteToolsOutput.model_construct()
        st.active_goal = None
        if why == "aborted":
            st.active_goal = object()  # type: ignore[assignment]
            ctx.turn_abort.set()
        assert await engine._stances.dispatch(ctx, object(), object(), st) is None  # type: ignore[arg-type]
    assert calls == []


# ---------------------------------------------------------------------------
# Wiring
# ---------------------------------------------------------------------------


async def test_executive_services_share_the_engines_component_instances(tmp_path: Path) -> None:
    async with _engine(tmp_path) as engine:
        holders = (
            engine._executive_turn,
            engine._stances,
            engine._deliberation,
            engine._goal_context,
        )
        shared = 0
        for holder in holders:
            for name, value in vars(holder).items():
                if not name.startswith("_") and hasattr(engine, name):
                    assert value is getattr(engine, name), (type(holder).__name__, name)
                    shared += 1
        assert shared == 22
        # One turn-control registry: a speaker cancel and engine shutdown reach every holder.
        for holder in (engine._executive_turn, engine._stances, engine._deliberation):
            assert holder._turns is engine._turns, type(holder).__name__
        # One hand-off confidence map: worker re-entry reads what the hand-off wrote.
        assert engine._stances._goal_handoff_confidence is engine._goal_handoff_confidence
        # One deliberation service and one goal-context renderer for every caller.
        for holder in (engine._executive_turn, engine._stances):
            assert holder._deliberation is engine._deliberation
            assert holder._goal_context is engine._goal_context
        watch = engine._watch_lane
        assert watch._deliberate_with_optional_stream.__self__ is engine._deliberation
        assert watch._render_goal_context.__self__ is engine._goal_context
        assert watch._grounded_reply_text is grounded_reply_text


# holder -> {callback attribute: (owner of the bound method, class, method)}. Since C11 the goal
# operations are `GoalOps` methods; scope resolution stays on the engine.
CALLBACKS: dict[str, dict[str, tuple[str | None, type[Any], str]]] = {
    "_executive_turn": {
        "_allowed_scopes_for_stream": (None, CognitiveEngine, "_allowed_scopes_for_stream"),
        "_apply_goal_ops": ("_goal_ops", GoalOps, "apply_goal_ops"),
        "_apply_cancel_handles": ("_goal_ops", GoalOps, "apply_cancel_handles"),
    },
    "_stances": {
        "_update_goal_status": ("_goal_ops", GoalOps, "update_goal_status"),
        "_release_stranded_worker_goal": ("_goal_ops", GoalOps, "release_stranded_worker_goal"),
    },
}


async def test_engine_operations_are_passed_as_bound_methods_of_their_owners(
    tmp_path: Path,
) -> None:
    async with _engine(tmp_path) as engine:
        for holder_name, callbacks in CALLBACKS.items():
            holder = getattr(engine, holder_name)
            for name, (owner, cls, method) in callbacks.items():
                bound = getattr(holder, name)
                assert bound.__self__ is (engine if owner is None else getattr(engine, owner))
                assert bound.__func__ is getattr(cls, method), (holder_name, name)


async def test_prompt_token_estimate_is_unchanged_and_shared() -> None:
    # Float division: 2800 / 2.8 rounds up to 1001.
    sizes = (-5, 0, 1, 28, 29, 2800)
    assert [estimate_prompt_tokens(n) for n in sizes] == [1, 1, 1, 10, 11, 1001]
    assert perception_turn.estimate_prompt_tokens is inference_queue.estimate_prompt_tokens
    assert deliberation_module.estimate_prompt_tokens is inference_queue.estimate_prompt_tokens


# ---------------------------------------------------------------------------
# Private watch lane grounding
# ---------------------------------------------------------------------------


async def test_private_watch_nudge_with_an_ungrounded_claim_sends_the_fallback(
    tmp_path: Path,
) -> None:
    emitted: list[OutgoingAction] = []

    async def _sink(act: OutgoingAction) -> None:
        emitted.append(act)

    reply = "I already set the thermostat to 70!"
    script = [{"json": {"stance": "respond", "streamable_reply": reply}}]
    async with _engine(tmp_path, script, output_sinks=(_sink,)) as engine:
        engine.configure_stream("room:shared", audience_mode="partial_unknown")
        engine.configure_stream("dm:alice", audience_mode="private_dm", known_audience_ids=("alice",))
        watch = WatchItem(
            owner_person_id="alice",
            visibility_scope="private:alice",
            delivery_policy="private_dm_only",
            description="Watch pizza",
            match_hints=("pizza",),
        )
        trig = _percept("alice", "Let's order pizza", stream_id="room:shared")
        ident = await engine.identity.resolve(trig.source, audience_mode="partial_unknown")
        label = InformationLabel(
            visibility_constraints=("household",),
            capture_policy=CapturePolicy.NORMAL,
            provenance="user_stated",
            context_tainted=False,
            source_ids=(str(trig.percept_id),),
        )
        await engine._handle_ambient_private_watches(
            percept=trig,
            sit=engine.world_state.get_situation("room:shared"),
            ident=ident,
            event_id=str(trig.percept_id),
            effective_capture=CapturePolicy.NORMAL,
            is_ephemeral=False,
            percept_label=label,
            private_by_owner={"alice": [watch]},
            recent_admitted=(),
            recent_before_raw=(),
            allowed_scopes=("household", "public", "private:alice"),
            parsed=engine.full_parser._fallback_parse("Pizza"),
            turn_abort=asyncio.Event(),
        )
    assert [(a.target_stream_id, a.text) for a in emitted] == [
        ("dm:alice", build_receipt_grounded_fallback(()))
    ]


# ---------------------------------------------------------------------------
# Module boundaries
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("module", MODULES)
async def test_module_does_not_import_the_engine_or_reach_into_private_members(
    module: str,
) -> None:
    tree = ast.parse((RUNTIME / f"{module}.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.module != "cat_ai.runtime.engine"
            assert all(not a.name.startswith("_") for a in node.names), node.module
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            assert isinstance(node.value, ast.Name) and node.value.id == "self", ast.unparse(node)

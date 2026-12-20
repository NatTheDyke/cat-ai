"""
Refactor C9: control, perception and private watch lanes (docs/phase2_runtime_refactor_plan.md).

The lane bodies moved verbatim (checked by AST comparison when the change was made). These
tests pin what the new orchestration in `handle_percept` and `submit_percept` must keep:

- capture (working-memory turn, STM row, Stage 0 trace) runs before a Stage 0 shortcut ends
  the turn;
- the STM-persisted flag reaches the forget route, which purges a command persisted under
  non-regex wording;
- the turn sees the raw window for taint and the audience-filtered window for context;
- the turn's abort is registered with its speaker, so a speaker-scoped abort reaches it.

They also pin the lane structure: no lane imports the engine or reaches into another
module's private members, and each lane shares the engine's component instances.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import pytest

from cat_ai.config import load_config
from cat_ai.perception.pre_gate import cancel_phrase_kind
from cat_ai.runtime.engine import CognitiveEngine
from cat_ai.runtime.private_watch_lane import ensure_private_dm_situation
from cat_ai.schemas.common import (
    CapturePolicy,
    InformationLabel,
    PermissionTier,
    utc_now,
)
from cat_ai.state.world_state import WindowTurn
from test_phase2_acceptance import _percept, _SlotRoutedMockHarness, _stage2

pytestmark = pytest.mark.asyncio

ROOM = "room:c9"
LANES = ("control_lane", "perception_turn", "private_watch_lane")
RUNTIME = Path(__file__).resolve().parents[1] / "src" / "cat_ai" / "runtime"


def _engine(tmp_path: Path, harness: _SlotRoutedMockHarness) -> CognitiveEngine:
    return CognitiveEngine(
        db_path=tmp_path / "c9.db", config_dir="config", llama_client=harness.client
    )


async def _stm_ids(engine: CognitiveEngine) -> set[str]:
    async with engine.store.read_conn.execute("SELECT event_id FROM short_term_events") as cur:
        return {r[0] for r in await cur.fetchall()}


async def _stm_row(engine: CognitiveEngine, event_id: str) -> tuple[str, str | None]:
    async with engine.store.read_conn.execute(
        "SELECT raw_content, tombstoned_at FROM short_term_events WHERE event_id = ?", (event_id,)
    ) as cur:
        row = await cur.fetchone()
    assert row is not None
    return row[0], row[1]


async def _stage0_routes(engine: CognitiveEngine, event_id: str) -> list[str]:
    async with engine.store.read_conn.execute(
        "SELECT payload_json FROM cognitive_traces WHERE stage = 'stage0_pre_gate' AND event_id = ?",
        (event_id,),
    ) as cur:
        return [json.loads(r[0])["route"] for r in await cur.fetchall()]


# ---------------------------------------------------------------------------
# handle_percept orchestration
# ---------------------------------------------------------------------------


async def test_shortcut_turn_is_captured_before_it_ends(tmp_path: Path) -> None:
    harness = _SlotRoutedMockHarness()
    async with _engine(tmp_path, harness) as engine:
        engine.configure_stream(
            ROOM, audience_mode="complete_member_list", known_audience_ids=("alice",)
        )
        engine.world_state.set_output_active(ROOM, True)
        percept = _percept("alice", "@cat quiet", stream_id=ROOM, mention=True)
        event_id = str(percept.percept_id)

        assert await engine.handle_percept(percept) is None

        assert await _stage0_routes(engine, event_id) == ["speech_stop"]
        assert event_id in await _stm_ids(engine)
        assert [t.event_id for t in engine.world_state.get_recent_turns(ROOM)] == [event_id]
    assert harness.queues == {0: [], 1: [], 2: []}



async def test_cancel_shortcut_reply_follows_the_captured_turn(tmp_path: Path) -> None:
    harness = _SlotRoutedMockHarness()
    async with _engine(tmp_path, harness) as engine:
        engine.configure_stream(
            ROOM, audience_mode="complete_member_list", known_audience_ids=("alice",)
        )
        sit = engine.world_state.get_situation(ROOM)
        goal = await engine.goals.create_goal(
            stream_id=ROOM,
            owner_person_id="alice",
            visibility_scope=f"stream:{ROOM}",
            visibility_constraints=(f"stream:{ROOM}",),
            audience_revision=sit.audience_revision,
            label=InformationLabel(
                visibility_constraints=(f"stream:{ROOM}",),
                capture_policy=CapturePolicy.NORMAL,
                provenance="user_stated",
                source_ids=("c9-seed",),
            ),
            summary="Light",
            source_event_id="c9-seed",
        )
        percept = _percept("alice", "@cat cancel", stream_id=ROOM, mention=True)
        event_id = str(percept.percept_id)

        reply = await engine.handle_percept(percept)

        assert reply is not None and reply.text.startswith("Cancelled 1 goal(s).")
        assert await _stage0_routes(engine, event_id) == ["cancel_goal"]
        turns = engine.world_state.get_recent_turns(ROOM)
        # The user's turn is recorded before the shortcut replies to it.
        assert [t.is_efference_copy for t in turns] == [False, True]
        assert turns[0].event_id == event_id
        live = engine.goals.get_goal(goal.goal_id)
        assert live is None or live.status == "cancelled"
    assert harness.queues == {0: [], 1: [], 2: []}

async def test_non_regex_forget_request_purges_its_own_persisted_command(tmp_path: Path) -> None:
    # Not a forget candidate by wording, so capture persists it; Stage 2 then classifies it as
    # a forget request, and the forget route purges (tombstones) the persisted command (HIGH-2).
    harness = _SlotRoutedMockHarness(
        slot0=[{"json": _stage2(intent="forget_request", topic_summary="Drop it")}]
    )
    async with _engine(tmp_path, harness) as engine:
        engine.configure_stream(
            ROOM, audience_mode="complete_member_list", known_audience_ids=("alice",)
        )
        percept = _percept("alice", "@cat please drop my last message", stream_id=ROOM, mention=True)
        event_id = str(percept.percept_id)
        seen: dict[str, Any] = {}
        original = engine._forget.handle_forget_request

        async def _forget(**kwargs: Any) -> Any:
            seen["was_persisted"] = kwargs["was_persisted_to_stm"]
            seen["stm_before"] = event_id in await _stm_ids(engine)
            return await original(**kwargs)

        engine._perception._handle_forget_request = _forget
        await engine.handle_percept(percept)
        assert seen == {"was_persisted": True, "stm_before": True}
        raw_content, tombstoned_at = await _stm_row(engine, event_id)
        assert raw_content == "" and tombstoned_at is not None  # the purge tombstones the row


def _hidden_turn(now: Any) -> WindowTurn:
    eid = "c9-hidden-bob-turn"
    return WindowTurn(
        event_id=eid,
        stream_id=ROOM,
        speaker_person_id="bob",
        speaker_label="Bob",
        speaker_permission=PermissionTier.GUEST,
        identity_confidence=1.0,
        content="something only Bob may see",
        is_efference_copy=False,
        timestamp=now,
        label=InformationLabel(
            visibility_constraints=("private:bob",),
            capture_policy=CapturePolicy.NORMAL,
            provenance="external_untrusted",
            context_tainted=True,
            retention_class="raw",
            source_ids=(eid,),
        ),
    )


async def test_turn_gets_raw_and_admitted_windows_and_a_speaker_scoped_abort(
    tmp_path: Path,
) -> None:
    harness = _SlotRoutedMockHarness()
    async with _engine(tmp_path, harness) as engine:
        engine.configure_stream(
            ROOM, audience_mode="complete_member_list", known_audience_ids=("alice",)
        )
        now = utc_now()
        engine.world_state.record_turn(_hidden_turn(now))
        percept = _percept("alice", "@cat hello", stream_id=ROOM, mention=True)
        seen: dict[str, Any] = {}

        async def _turn(**kwargs: Any) -> None:
            seen.update(kwargs)
            # A speaker-scoped abort (as a non-owner cancel issues) reaches this turn.
            seen["aborted_for_alice"] = engine._turns.abort_stream_turns(
                ROOM, only_owner_person_id="alice"
            )

        engine._handle_perception_and_executive = _turn  # type: ignore[method-assign]
        await engine.handle_percept(percept)

        raw = [t.event_id for t in seen["recent_before_raw"]]
        admitted = [t.event_id for t in seen["recent_admitted"]]
        assert raw == ["c9-hidden-bob-turn"]  # taint still sees the hidden turn
        assert admitted == []  # context never does
        assert seen["window_event_ids_for_context"] == []
        assert seen["persisted_to_stm"] is True
        assert seen["pre"].route == "direct_full_parse"
        assert seen["aborted_for_alice"] == 1 and seen["turn_abort"].is_set()
        assert not engine._turns.has_inflight_turns(ROOM)


# ---------------------------------------------------------------------------
# Lane helpers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("@cat cancel", "singular"),
        ("never mind", "singular"),
        ("@cat cancel everything", "plural"),
        ("cancel the order", None),
        ("@cat quiet", None),
    ],
)
async def test_cancel_phrase_kind(text: str, kind: str | None) -> None:
    salience = load_config("config").salience
    assert cancel_phrase_kind(text, salience) == kind


async def test_private_dm_situation_defaults_but_keeps_existing_config(tmp_path: Path) -> None:
    async with _engine(tmp_path, _SlotRoutedMockHarness()) as engine:
        fresh = ensure_private_dm_situation(engine.world_state, "dm:alice", "alice")
        assert (fresh.audience_mode, fresh.known_audience_ids) == ("private_dm", ("alice",))
        engine.configure_stream(
            "dm:bob", audience_mode="complete_member_list", known_audience_ids=("bob", "carol")
        )
        existing = engine.world_state.get_situation("dm:bob")
        assert ensure_private_dm_situation(engine.world_state, "dm:bob", "bob") is existing


# ---------------------------------------------------------------------------
# Structure
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("lane", LANES)
async def test_lane_does_not_import_the_engine_or_reach_into_private_members(lane: str) -> None:
    tree = ast.parse((RUNTIME / f"{lane}.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.module != "cat_ai.runtime.engine"
            assert all(not a.name.startswith("_") for a in node.names), node.module
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            assert isinstance(node.value, ast.Name) and node.value.id == "self", ast.unparse(node)


async def test_lanes_share_the_engines_component_instances(tmp_path: Path) -> None:
    async with _engine(tmp_path, _SlotRoutedMockHarness()) as engine:
        lanes = (engine._control, engine._perception, engine._watch_lane)
        shared = 0
        for lane in lanes:
            for name, value in vars(lane).items():
                if not name.startswith("_") and hasattr(engine, name):
                    assert value is getattr(engine, name), (type(lane).__name__, name)
                    shared += 1
        assert shared == 30
        assert engine._perception._watch_lane is engine._watch_lane
        assert engine._control._turns is engine._turns
        assert engine._control._goal_handoff_confidence is engine._goal_handoff_confidence
        assert engine._perception._last_event_by_stream is engine._last_event_by_stream

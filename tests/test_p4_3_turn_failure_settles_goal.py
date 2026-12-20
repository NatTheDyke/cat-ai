"""
P4-3 (Pass 4; closes R-EXC1): a failing output adapter or a phase error must not strand a goal.

Before the fix a stream sink that raised (a client gone away) during the receipt pass escaped
`handle_percept` after the tools had run, and the goal created that turn stayed `active` with no
reply. Two changes:

- stream sinks and stream-end sinks fail closed like text sinks: the failure is logged, the
  stream is aborted, and the turn settles its goal as it does for any aborted receipt;
- an exception that still escapes a foreground phase settles the goal created that turn (by
  its tool outcomes, otherwise cancelled; an `awaiting_worker` goal with no job is released)
  and then propagates. A goal continued from an earlier turn is left as it was.
"""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest

from cat_ai.runtime import stance_handlers
from cat_ai.runtime.engine import CognitiveEngine
from cat_ai.schemas.common import utc_now
from cat_ai.schemas.executive import OutgoingAction
from test_c0_foreground_guard_characterization import _FIRST, _continue
from test_c6_wiring_turn_control import _registries_empty
from test_p4_2_dropped_worker_release import _Rig
from test_phase1_audit_fixes import _mock_client
from test_phase1_audit_fixes import _percept as _p1_percept
from test_phase2_acceptance import _percept, _SlotRoutedMockHarness, _stage2

pytestmark = pytest.mark.asyncio

LIVING = "room:living_room"
_PARSE = {
    "json": {
        "target_kind": "self",
        "intent": "direct_request",
        "fact_worthiness": "none",
        "complexity_hint": "trivial",
        "topic_summary": "Thermostat",
        "memory_queries": [],
        "mentioned_entities": [],
    }
}
_SET_70 = {
    "stance": "execute_tools",
    "goal_op": "create",
    "goal_summary": "Set thermostat",
    "direct_tool_calls": [
        {
            "toolset": "home",
            "tool_name": "home.set_thermostat",
            "arguments": {"room": "living_room", "target_f": 70},
        }
    ],
}
_RECEIPT = {"stance": "respond", "streamable_reply": "Done, the living room is set to 70 now."}


def _sse(obj: dict[str, Any]) -> dict[str, Any]:
    s = json.dumps(obj)
    return {"sse_chunks": [s[: len(s) // 2], s[len(s) // 2 :]]}


async def _goal_rows(engine: CognitiveEngine) -> list[tuple[str, str]]:
    async with engine.store.read_conn.execute(
        "SELECT status, summary FROM goals ORDER BY created_at"
    ) as cur:
        return [(r[0], r[1]) for r in await cur.fetchall()]


async def _thermostat_turn(
    tmp_path: Path,
    *,
    stream_sink: Any = None,
    on_end: Any = None,
    patch: Any = None,
) -> dict[str, Any]:
    script = [_PARSE, _sse(_SET_70), _sse(_RECEIPT)]
    async with CognitiveEngine(
        db_path=tmp_path / "p43.db", config_dir="config", llama_client=_mock_client(script)
    ) as engine:
        engine.configure_stream(
            LIVING, audience_mode="complete_member_list", known_audience_ids=("alice",)
        )
        engine.register_stream_sink(stream_sink, on_end=on_end)
        if patch is not None:
            patch()
        raised: BaseException | None = None
        try:
            await engine.handle_percept(
                _p1_percept("alice", "@cat set the living room to 70", mention=True)
            )
        except Exception as exc:  # noqa: BLE001 - recorded for the assertion
            raised = exc
        await engine.wait_idle()
        return {
            "raised": raised,
            "thermostat": engine.home_mcp.thermostats["living_room"]["target_f"],
            "goals": await _goal_rows(engine),
            "ram_active": [g.status for g in engine.goals.active_goals_for_stream(LIVING)],
            "registries_empty": _registries_empty(engine._turns),
        }


async def test_failing_stream_sink_during_receipt_settles_goal(tmp_path: Path) -> None:
    """The Pass 4 reproduction: the client goes away during the receipt; the goal completes."""
    chunks: list[str] = []

    async def _gone(sid: str, chunk: str) -> None:
        chunks.append(chunk)
        raise ConnectionResetError("client went away")

    out = await _thermostat_turn(tmp_path, stream_sink=_gone)
    assert out["raised"] is None
    assert out["thermostat"] == 70
    assert out["goals"] == [("completed", "Set thermostat")]
    assert out["ram_active"] == []
    assert out["registries_empty"]
    assert len(chunks) == 1, "the stream stops at the first failed chunk"


async def test_failing_stream_end_sink_does_not_abort_the_turn(tmp_path: Path) -> None:
    chunks: list[str] = []

    async def _ok(sid: str, chunk: str) -> None:
        chunks.append(chunk)

    async def _end_gone(sid: str, aborted: bool) -> None:
        raise ConnectionResetError("client went away")

    out = await _thermostat_turn(tmp_path, stream_sink=_ok, on_end=_end_gone)
    assert out["raised"] is None
    assert out["goals"] == [("completed", "Set thermostat")]
    assert "".join(chunks).startswith("Done, the living room")
    assert out["registries_empty"]


async def test_error_after_tools_ran_settles_goal_by_outcome_and_propagates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A phase error after a tool succeeded completes the goal, then still propagates."""

    async def _ok(sid: str, chunk: str) -> None:
        return None

    def _boom(*_: Any, **__: Any) -> Any:
        raise RuntimeError("p43 receipt failure")

    out = await _thermostat_turn(
        tmp_path,
        stream_sink=_ok,
        patch=lambda: monkeypatch.setattr(stance_handlers, "receipt_reply_text", _boom),
    )
    assert isinstance(out["raised"], RuntimeError)
    assert out["thermostat"] == 70
    assert out["goals"] == [("completed", "Set thermostat")]
    assert out["ram_active"] == []
    assert out["registries_empty"]


async def test_error_leaves_a_continued_goal_as_it_was(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only a goal created by the failed turn is settled; a continued goal stays active."""
    room = "room:p43"
    t0 = utc_now() - timedelta(minutes=5)
    harness = _SlotRoutedMockHarness(
        slot0=[{"json": _stage2(topic_summary="p43")} for _ in range(2)],
        slot1=[{"json": _FIRST}, {"json": _continue("g1")}],
    )
    emitted: list[OutgoingAction] = []

    async def _sink(action: OutgoingAction) -> None:
        emitted.append(action)

    async with CognitiveEngine(
        db_path=tmp_path / "p43c.db",
        config_dir="config",
        llama_client=harness.client,
        output_sinks=(_sink,),
    ) as engine:
        engine.configure_stream(
            room, audience_mode="complete_member_list", known_audience_ids=("alice",)
        )
        await engine.handle_percept(
            _percept("alice", "@cat start", stream_id=room, mention=True, timestamp=t0)
        )
        (goal,) = engine.goals.active_goals_for_stream(room)

        def _boom(*_: Any, **__: Any) -> Any:
            raise RuntimeError("p43 dispatch failure")

        monkeypatch.setattr(stance_handlers, "extract_streamable_reply", _boom)
        with pytest.raises(RuntimeError, match="p43 dispatch failure"):
            await engine.handle_percept(
                _percept(
                    "alice",
                    "@cat the kitchen",
                    stream_id=room,
                    mention=True,
                    timestamp=t0 + timedelta(seconds=3),
                )
            )
        await engine.wait_idle()
        stored = await engine.store.get_goal(goal.goal_id)
        assert stored is not None
        assert (stored.status, stored.goal_version) == ("active", goal.goal_version)
        assert _registries_empty(engine._turns)


async def test_error_before_submit_releases_an_awaiting_worker_goal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A hand-off that fails before any job is submitted releases its goal (R-WK1)."""
    rig = _Rig(tmp_path)
    rig.pause_on_ack = True

    async def _during(engine: CognitiveEngine) -> None:
        def _boom(*_: Any, **__: Any) -> Any:
            raise RuntimeError("p43 submit failure")

        monkeypatch.setattr(engine.workers, "submit_job", _boom)

    out = await rig.run(_during)
    assert isinstance(rig.turn_error, RuntimeError)
    assert out["stored"] == ("active", out["paused_version"] + 1), "goal stranded"
    assert out["ram"] == ("active", ())
    assert out["runner_jobs"] == ()


async def test_failed_chunk_closes_the_stream_itself(tmp_path: Path) -> None:
    """The coordinator, not only its caller, ends a stream whose sink failed: later chunks are
    refused without reaching any sink, and the end sinks hear one aborted end."""
    calls: list[str] = []
    ends: list[bool] = []

    async def _gone(sid: str, chunk: str) -> None:
        calls.append(chunk)
        raise ConnectionResetError("client went away")

    async def _end(sid: str, aborted: bool) -> None:
        ends.append(aborted)

    async with CognitiveEngine(
        db_path=tmp_path / "p43s.db", config_dir="config", llama_client=_mock_client([])
    ) as engine:
        engine.configure_stream(
            LIVING, audience_mode="complete_member_list", known_audience_ids=("alice",)
        )
        engine.register_stream_sink(_gone, on_end=_end)
        token = uuid4()
        abort_ev = engine.output.begin_stream(LIVING, turn_token=token)
        assert await engine.output.emit_stream_delta(LIVING, "one", turn_token=token) is False
        assert abort_ev.is_set()
        assert await engine.output.emit_stream_delta(LIVING, "two", turn_token=token) is False
        await engine.output.end_stream(LIVING, aborted=True, turn_token=token)
    assert calls == ["one"]
    assert ends == [True]

"""
C0 foreground guard characterization (docs/phase2_runtime_refactor_plan.md C0, C8-C10).

Pins the fail-closed exits of the foreground commitment paths that the stance and worker
characterization suites do not reach:

- `ExecuteToolsOutput` mid-batch: cancellation or purge between two tool calls.
- `AckAndWorkOutput` pre-submit re-verification: cancellation or an audience change after the
  acknowledgement is emitted and before the worker job is submitted.
- `_apply_goal_ops` `continue`: owner continuation, a non-owner naming another person's goal
  handle, and an unknown handle.

Interference is always performed from the test task while the turn is paused, never from
inside the task being interrupted.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from c0_effects import capture_effects
from cat_ai.bus.event_bus import CancelGoalSignal
from cat_ai.mcp.builtin_servers.dev_readonly import DevReadonlyToolset
from cat_ai.runtime.engine import CognitiveEngine
from cat_ai.schemas.common import CapturePolicy, utc_now
from cat_ai.schemas.executive import OutgoingAction
from test_phase2_acceptance import _percept, _SlotRoutedMockHarness, _stage2

pytestmark = pytest.mark.asyncio

ROOM = "room:c0g"
BASE_TRACES = ["stage0_pre_gate", "stage2_full_parse"]


def _toggle(on: bool) -> dict[str, Any]:
    return {
        "toolset": "home",
        "tool_name": "home.toggle_light",
        "arguments": {"room": "kitchen", "on": on},
    }


BATCH = {
    "stance": "execute_tools",
    "goal_op": "create",
    "goal_summary": "C0 batch goal",
    "direct_tool_calls": [_toggle(True), _toggle(False)],
}
ACK = {
    "stance": "ack_and_work",
    "streamable_reply": "On it.",
    "goal_op": "create",
    "goal_summary": "C0 ack goal",
    "worker_jobs": [{"worker": "coding", "phrased_context": "Read calc.py"}],
}
LATE_RECEIPT = {"stance": "respond", "streamable_reply": "LATE_RECEIPT"}


class _GuardRig:
    def __init__(
        self,
        tmp_path: Path,
        *,
        turns: list[tuple[str, str]],
        slot1: list[dict[str, Any]],
        slot2: list[dict[str, Any]] | None = None,
        roster: tuple[str, ...] = ("alice",),
    ) -> None:
        self.tmp_path = tmp_path
        self.roster = roster
        self.t0 = utc_now() - timedelta(minutes=5)
        self.percepts = [
            _percept(
                who,
                text,
                stream_id=ROOM,
                mention=True,
                timestamp=self.t0 + timedelta(seconds=3 * i),
            )
            for i, (who, text) in enumerate(turns)
        ]
        self.harness = _SlotRoutedMockHarness(
            slot0=[{"json": _stage2(topic_summary="C0 guard topic")} for _ in turns],
            slot1=[{"json": j} for j in slot1],
            slot2=[{"json": j} for j in (slot2 or [])],
        )
        self.slot1_len = len(slot1)
        self.slot2_len = len(slot2 or [])
        self.emitted: list[OutgoingAction] = []
        self.paused = asyncio.Event()
        self.release = asyncio.Event()
        self.pause_on_first_emit = False
        self.pause_after_first_tool = False

    async def _pause(self) -> None:
        self.paused.set()
        await self.release.wait()

    async def _sink(self, action: OutgoingAction) -> None:
        self.emitted.append(action)
        if self.pause_on_first_emit and len(self.emitted) == 1:
            await self._pause()

    async def run(
        self,
        *,
        while_paused: Callable[[CognitiveEngine], Awaitable[None]] | None = None,
        between_turns: Callable[[CognitiveEngine], Awaitable[None]] | None = None,
        inspect: Callable[[CognitiveEngine], Awaitable[dict[str, Any]]] | None = None,
    ) -> dict[str, Any]:
        repo = self.tmp_path / "repo"
        repo.mkdir()
        (repo / "calc.py").write_text("x = 1\n", encoding="utf-8")
        async with CognitiveEngine(
            db_path=self.tmp_path / "c0_guard.db",
            config_dir="config",
            llama_client=self.harness.client,
            coding_toolset=DevReadonlyToolset(root_dir=repo),
            output_sinks=(self._sink,),
        ) as engine:
            engine.configure_stream(
                ROOM, audience_mode="complete_member_list", known_audience_ids=self.roster
            )
            if self.pause_after_first_tool:
                orig = engine.mcp.execute_call
                calls = 0

                async def _wrapped(*args: Any, **kwargs: Any) -> Any:
                    nonlocal calls
                    res = await orig(*args, **kwargs)
                    calls += 1
                    if calls == 1:
                        await self._pause()
                    return res

                engine.mcp.execute_call = _wrapped  # type: ignore[method-assign]
            for index, percept in enumerate(self.percepts):
                if index and between_turns is not None:
                    await between_turns(engine)
                turn = asyncio.create_task(engine.handle_percept(percept))
                if while_paused is not None:
                    await asyncio.wait_for(self.paused.wait(), timeout=5.0)
                    await while_paused(engine)
                    self.release.set()
                await asyncio.wait_for(turn, timeout=10.0)
                await asyncio.wait_for(engine.wait_idle(), timeout=10.0)
            effects = await capture_effects(
                engine,
                emitted=self.emitted,
                executive_calls=self.slot1_len - len(self.harness.queues[1]),
            )
            if inspect is not None:
                effects.update(await inspect(engine))
        effects["worker_calls"] = self.slot2_len - len(self.harness.queues[2])
        return effects

    async def cancel_goal(self, engine: CognitiveEngine) -> None:
        goal = engine.goals.active_goals_for_stream(ROOM)[0]
        await engine.bus.publish_control(
            CancelGoalSignal(
                stream_id=ROOM,
                speaker_person_id="alice",
                cancel_scope="most_recent_owned",
                target_goal_ids=(goal.goal_id,),
            )
        )

    async def purge_turn(self, engine: CognitiveEngine) -> None:
        await engine.privacy.purge_events(
            [str(self.percepts[0].percept_id)], now=self.t0 + timedelta(seconds=1)
        )

    async def change_roster(self, engine: CognitiveEngine) -> None:
        await engine.update_stream_config(ROOM, known_audience_ids=("alice", "carol"))


def _expected(
    *,
    calls: int,
    traces: list[str],
    goals: list[tuple[str, str, str]],
    ram: list[str],
    emitted: list[str],
    actions: list[tuple[str, str]] | None = None,
    worker_calls: int = 0,
) -> dict[str, Any]:
    return {
        "executive_calls": calls,
        "traces": traces,
        "goals": [(ROOM, status, summary, owner) for status, summary, owner in goals],
        "ram_goals": [(ROOM, status) for status in ram],
        "actions": actions or [],
        "confirmations": [],
        "watches": [],
        "emitted": [(ROOM, text) for text in emitted],
        "worker_calls": worker_calls,
    }


# --- ExecuteToolsOutput mid-batch -------------------------------------------------------------


async def test_c0_batch_unguarded_runs_both_calls_and_receipt(tmp_path: Path) -> None:
    rig = _GuardRig(
        tmp_path,
        turns=[("alice", "@cat flick the kitchen light")],
        slot1=[BATCH, {"stance": "respond", "streamable_reply": "Receipt."}],
    )
    assert await rig.run() == _expected(
        calls=2,
        traces=[*BASE_TRACES, "executive_plan:execute_tools", "executive_receipt_reply:respond"],
        goals=[("completed", "C0 batch goal", "alice")],
        ram=[],
        emitted=["Receipt."],
        actions=[("home.toggle_light", "succeeded"), ("home.toggle_light", "succeeded")],
    )


async def test_c0_batch_cancel_between_calls_stops_batch(tmp_path: Path) -> None:
    rig = _GuardRig(
        tmp_path,
        turns=[("alice", "@cat flick the kitchen light")],
        slot1=[BATCH, LATE_RECEIPT],
    )
    rig.pause_after_first_tool = True
    assert await rig.run(while_paused=rig.cancel_goal) == _expected(
        calls=1,
        traces=[*BASE_TRACES, "executive_plan:execute_tools"],
        goals=[("cancelled", "C0 batch goal", "alice")],
        ram=[],
        emitted=[],
        actions=[("home.toggle_light", "succeeded")],
    )


async def test_c0_batch_purge_between_calls_stops_batch(tmp_path: Path) -> None:
    rig = _GuardRig(
        tmp_path,
        turns=[("alice", "@cat flick the kitchen light")],
        slot1=[BATCH, LATE_RECEIPT],
    )
    rig.pause_after_first_tool = True
    # The first call's ActionRecord survives the purge; the plan trace payload is redacted.
    assert await rig.run(while_paused=rig.purge_turn) == _expected(
        calls=1,
        traces=[*BASE_TRACES, "executive_plan"],
        goals=[("cancelled", "", "alice")],
        ram=[],
        emitted=[],
        actions=[("home.toggle_light", "succeeded")],
    )


# --- AckAndWorkOutput pre-submit re-verification ----------------------------------------------


async def test_c0_ack_cancel_before_submit_skips_worker(tmp_path: Path) -> None:
    rig = _GuardRig(
        tmp_path,
        turns=[("alice", "@cat look at calc.py")],
        slot1=[ACK],
        slot2=[{"action": "finish", "summary": "unused"}],
    )
    rig.pause_on_first_emit = True
    assert await rig.run(while_paused=rig.cancel_goal) == _expected(
        calls=1,
        traces=[*BASE_TRACES, "executive_plan:ack_and_work"],
        goals=[("cancelled", "C0 ack goal", "alice")],
        ram=[],
        emitted=["On it."],
    )


async def test_c0_ack_roster_change_before_submit_releases_goal(tmp_path: Path) -> None:
    """
    R-WK1 (inventory §3), reversed in C3 per D-I: no job is submitted, so the goal returns from
    awaiting_worker to active with a bumped version and no active job (it was stranded before).
    """
    rig = _GuardRig(
        tmp_path,
        turns=[("alice", "@cat look at calc.py")],
        slot1=[ACK, {"stance": "respond", "streamable_reply": "LATE_REENTRY"}],
        slot2=[{"action": "finish", "summary": "unused"}],
    )
    rig.pause_on_first_emit = True
    paused_versions: list[int] = []

    async def _change_roster(engine: CognitiveEngine) -> None:
        (goal,) = engine.goals.active_goals_for_stream(ROOM)
        assert goal.status == "awaiting_worker"
        paused_versions.append(goal.goal_version)
        await rig.change_roster(engine)

    async def _inspect(engine: CognitiveEngine) -> dict[str, Any]:
        (goal,) = engine.goals.active_goals_for_stream(ROOM)
        return {
            "version_bump": goal.goal_version - paused_versions[0],
            "active_jobs": (goal.active_worker_job_ids, engine.workers.active_job_ids()),
        }

    assert await rig.run(while_paused=_change_roster, inspect=_inspect) == {
        **_expected(
            calls=1,
            traces=[*BASE_TRACES, "executive_plan:ack_and_work"],
            goals=[("active", "C0 ack goal", "alice")],
            ram=["active"],
            emitted=["On it."],
        ),
        "version_bump": 1,
        "active_jobs": ((), ()),
    }


# --- _apply_goal_ops continue ------------------------------------------------------------------

_FIRST = {
    "stance": "clarify",
    "streamable_reply": "Which room?",
    "goal_op": "create",
    "goal_summary": "First goal",
}


def _continue(handle: str) -> dict[str, Any]:
    return {
        "stance": "respond",
        "streamable_reply": "Done.",
        "goal_op": "continue",
        "target_goal_handle": handle,
        "goal_summary": "Second summary",
    }


_TWO_TURN_TRACES = [
    *BASE_TRACES,
    "executive_plan:clarify",
    *BASE_TRACES,
    "executive_plan:respond",
]


async def test_c0_goal_continue_by_owner_completes_target(tmp_path: Path) -> None:
    rig = _GuardRig(
        tmp_path,
        turns=[("alice", "@cat start"), ("alice", "@cat the kitchen")],
        slot1=[_FIRST, _continue("g1")],
        roster=("alice", "bob"),
    )
    # The continued goal keeps its original summary.
    assert await rig.run() == _expected(
        calls=2,
        traces=_TWO_TURN_TRACES,
        goals=[("completed", "First goal", "alice")],
        ram=[],
        emitted=["Which room?", "Done."],
    )


async def test_c0_goal_continue_by_non_owner_creates_own_goal(tmp_path: Path) -> None:
    rig = _GuardRig(
        tmp_path,
        turns=[("alice", "@cat start"), ("bob", "@cat the kitchen")],
        slot1=[_FIRST, _continue("g1")],
        roster=("alice", "bob"),
    )
    assert await rig.run() == _expected(
        calls=2,
        traces=_TWO_TURN_TRACES,
        # C2 commitment provenance: "Second summary" is not grounded in Bob's request while
        # Alice (another speaker) is in his window, so the goal is summarized by the request.
        goals=[("active", "First goal", "alice"), ("completed", "@cat the kitchen", "bob")],
        ram=["active"],
        emitted=["Which room?", "Done."],
    )


async def test_c0_goal_continue_unknown_handle_creates_goal(tmp_path: Path) -> None:
    rig = _GuardRig(
        tmp_path,
        turns=[("alice", "@cat start"), ("alice", "@cat the kitchen")],
        slot1=[_FIRST, _continue("g9")],
        roster=("alice", "bob"),
    )
    assert await rig.run() == _expected(
        calls=2,
        traces=_TWO_TURN_TRACES,
        # P4F-2: the first turn is in view, so a summary adding words beyond the request is
        # not stored; the goal is summarized by the request.
        goals=[("active", "First goal", "alice"), ("completed", "@cat the kitchen", "alice")],
        ram=["active"],
        emitted=["Which room?", "Done."],
    )


# --- _apply_goal_ops continue: label narrowing ------------------------------------------------


async def _goal_storage(engine: CognitiveEngine) -> dict[str, Any]:
    conn = engine.store._conn
    assert conn is not None
    rows = await conn.execute_fetchall(
        "SELECT status, visibility_scope, tombstoned_at IS NOT NULL FROM goals"
    )
    ram = [
        (
            g.status,
            g.visibility_scope,
            g.label.capture_policy.value if g.label else None,
            engine.goals.is_ephemeral(g.goal_id),
        )
        for g in engine.goals.active_goals_for_stream(ROOM)
    ]
    return {"goal_rows": [tuple(r) for r in rows], "ram_goal_labels": ram}


def _set_capture(policy: CapturePolicy) -> Callable[[CognitiveEngine], Awaitable[None]]:
    async def _apply(engine: CognitiveEngine) -> None:
        await engine.update_stream_config(ROOM, capture_policy=policy)

    return _apply


def _continue_clarify(handle: str) -> dict[str, Any]:
    return {**_continue(handle), "stance": "clarify"}


_ONE_TRACE_TURN = [*BASE_TRACES, "executive_plan:clarify"]


async def test_c0_goal_continue_under_no_store_makes_goal_ephemeral(tmp_path: Path) -> None:
    """Narrowing to NO_STORE moves the persisted goal into RAM only and removes its row."""
    rig = _GuardRig(
        tmp_path,
        turns=[("alice", "@cat start"), ("alice", "@cat the kitchen")],
        slot1=[_FIRST, _continue_clarify("g1")],
    )
    effects = await rig.run(
        between_turns=_set_capture(CapturePolicy.NO_STORE), inspect=_goal_storage
    )
    assert effects == {
        **_expected(
            calls=2,
            traces=_ONE_TRACE_TURN,
            goals=[],
            ram=["active"],
            emitted=["Which room?", "Done."],
        ),
        "goal_rows": [],
        "ram_goal_labels": [("active", f"stream:{ROOM}", "no_store", True)],
    }


async def test_c0_goal_continue_under_no_store_respond_leaves_nothing(tmp_path: Path) -> None:
    rig = _GuardRig(
        tmp_path,
        turns=[("alice", "@cat start"), ("alice", "@cat the kitchen")],
        slot1=[_FIRST, _continue("g1")],
    )
    effects = await rig.run(
        between_turns=_set_capture(CapturePolicy.NO_STORE), inspect=_goal_storage
    )
    assert effects == {
        **_expected(
            calls=2,
            traces=_ONE_TRACE_TURN,
            goals=[],
            ram=[],
            emitted=["Which room?", "Done."],
        ),
        "goal_rows": [],
        "ram_goal_labels": [],
    }


async def test_c0_goal_continue_under_private_only_narrows_visibility(tmp_path: Path) -> None:
    """
    The only audience member is the owner, so PRIVATE_ONLY output stays in the room (no DM
    redirect), and the goal's visibility narrows durably to `private:alice`.
    """
    rig = _GuardRig(
        tmp_path,
        turns=[("alice", "@cat start"), ("alice", "@cat the kitchen")],
        slot1=[_FIRST, _continue_clarify("g1")],
    )
    effects = await rig.run(
        between_turns=_set_capture(CapturePolicy.PRIVATE_ONLY), inspect=_goal_storage
    )
    assert effects == {
        **_expected(
            calls=2,
            traces=[*_ONE_TRACE_TURN, *_ONE_TRACE_TURN],
            goals=[("active", "First goal", "alice")],
            ram=["active"],
            emitted=["Which room?", "Done."],
        ),
        "goal_rows": [("active", "private:alice", 0)],
        "ram_goal_labels": [("active", "private:alice", "private_only", False)],
    }


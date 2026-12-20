"""
C0 worker re-entry characterization (docs/phase2_runtime_refactor_plan.md C0, C10-C11; §7 "Workers").

Drives the real foreground -> AckAndWorkOutput -> CodingWorker (Slot 2, jailed fixture repo)
-> InternalEvent(worker_completed) -> Slot 1 re-entry path and pins its ordered effects and
prompt layouts for every re-entry stance and for cancellation, purge and audience changes
before and during re-entry. Cancellation is always issued from the test task (the control
lane), never from inside the task being cancelled.

Pinned values characterize baseline behavior and are not endorsed here. The re-entry stance
rows of docs/phase2_refactor_c0_branch_inventory.md §4.3 were decided in C8 (decision 3, §8.5):
escalations and ack_and_work stay bounded as pinned, and observe_only now delivers a coding
worker's verbatim_block. The R-WK1 pins (§3: stranded awaiting_worker goals) were reversed in
C3 per D-I: the goal now returns to active with a bumped version.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from datetime import timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest

from c0_effects import capture_effects, check_prompt_golden, normalized_prompts
from cat_ai.bus.event_bus import CancelGoalSignal
from cat_ai.mcp.builtin_servers.dev_readonly import DevReadonlyToolset
from cat_ai.runtime.engine import CognitiveEngine
from cat_ai.schemas.common import utc_now
from cat_ai.schemas.executive import OutgoingAction
from cat_ai.schemas.perception import InternalEvent
from test_phase2_acceptance import _percept, _SlotRoutedMockHarness, _stage2

pytestmark = pytest.mark.asyncio

ROOM = "room:wk"
VERBATIM = "def add(a, b):\n    return a + b\n"
BASE_TRACES = ["stage0_pre_gate", "stage2_full_parse"]
ACK = {
    "stance": "ack_and_work",
    "streamable_reply": "On it.",
    "goal_op": "create",
    "goal_summary": "C0 worker goal",
    "worker_jobs": [{"worker": "coding", "phrased_context": "Read calc.py"}],
}
_TOGGLE = {
    "toolset": "home",
    "tool_name": "home.toggle_light",
    "arguments": {"room": "kitchen", "on": True},
}
_GOAL = "C0 worker goal"


def _effects(
    *,
    calls: int,
    traces: list[str],
    goal_status: str,
    goal_summary: str = _GOAL,
    ram_status: str | None = None,
    emitted: list[str],
    verbatim: list[bool],
    actions: list[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    return {
        "executive_calls": calls,
        "traces": BASE_TRACES + traces,
        "goals": [(ROOM, goal_status, goal_summary, "alice")],
        "ram_goals": [(ROOM, ram_status)] if ram_status else [],
        "actions": actions or [],
        "confirmations": [],
        "watches": [],
        "emitted": [(ROOM, text) for text in emitted],
        "worker_calls": 1,
        "verbatim": verbatim,
    }


_PLAN_ACK = "executive_plan:ack_and_work"

# scenario -> (re-entry executive script, worker returns verbatim_block, expected effects)
REENTRY_SCENARIOS: dict[str, tuple[list[dict[str, Any]], bool, dict[str, Any]]] = {
    "respond": (
        [{"stance": "respond", "streamable_reply": "Here it is."}],
        True,
        _effects(
            calls=2,
            traces=[_PLAN_ACK, "executive_worker_reentry:respond"],
            goal_status="completed",
            emitted=["On it.", "Here it is."],
            verbatim=[False, True],
        ),
    ),
    "clarify": (
        [{"stance": "clarify", "streamable_reply": "Which file?"}],
        True,
        _effects(
            calls=2,
            traces=[_PLAN_ACK, "executive_worker_reentry:clarify"],
            goal_status="active",
            ram_status="active",
            emitted=["On it.", "Which file?"],
            verbatim=[False, True],
        ),
    ),
    "ask_confirm": (
        [{"stance": "ask_confirm", "streamable_reply": "Apply it?"}],
        True,
        _effects(
            calls=2,
            traces=[_PLAN_ACK, "executive_worker_reentry:ask_confirm"],
            goal_status="awaiting_confirmation",
            ram_status="awaiting_confirmation",
            emitted=["On it.", "Apply it?"],
            verbatim=[False, True],
        ),
    ),
    # C8 decision 3 (inventory §8.5): the coding worker's verbatim_block is delivered on
    # observe_only too (it was dropped silently before), and the goal completes.
    "observe_only_delivers_verbatim": (
        [{"stance": "observe_only"}],
        True,
        _effects(
            calls=2,
            traces=[_PLAN_ACK, "executive_worker_reentry:observe_only"],
            goal_status="completed",
            emitted=["On it.", ""],
            verbatim=[False, True],
        ),
    ),
    # Without a verbatim_block, observe_only settles the goal silently.
    "observe_only_without_verbatim": (
        [{"stance": "observe_only"}],
        False,
        _effects(
            calls=2,
            traces=[_PLAN_ACK, "executive_worker_reentry:observe_only"],
            goal_status="completed",
            emitted=["On it."],
            verbatim=[False],
        ),
    ),
    "execute_tools": (
        [
            {"stance": "execute_tools", "direct_tool_calls": [_TOGGLE]},
            {"stance": "respond", "streamable_reply": "Light on."},
        ],
        True,
        _effects(
            calls=3,
            traces=[
                _PLAN_ACK,
                "executive_worker_reentry:execute_tools",
                "executive_worker_receipt_reply:respond",
            ],
            goal_status="completed",
            actions=[("home.toggle_light", "succeeded")],
            emitted=["On it.", "Light on."],
            verbatim=[False, True],
        ),
    ),
    # Inventory §4.3: escalation is not honored on re-entry; the goal stays active.
    # Confirmed intentional in C8 (decision 3): re-entry stays bounded.
    "escalate_with_verbatim": (
        [{"stance": "escalate_think", "escalation_reason": "hard"}],
        True,
        _effects(
            calls=2,
            traces=[_PLAN_ACK, "executive_worker_reentry:escalate_think"],
            goal_status="active",
            ram_status="active",
            emitted=["On it.", ""],
            verbatim=[False, True],
        ),
    ),
    "escalate_without_verbatim_uses_summary": (
        [{"stance": "escalate_think", "escalation_reason": "hard"}],
        False,
        _effects(
            calls=2,
            traces=[_PLAN_ACK, "executive_worker_reentry:escalate_think"],
            goal_status="active",
            ram_status="active",
            emitted=["On it.", "C0 worker summary"],
            verbatim=[False, False],
        ),
    ),
    # Inventory §4.3: the reply implies more work, but no worker is dispatched.
    # Confirmed intentional in C8 (decision 3): re-entry stays bounded.
    "ack_and_work_dispatches_nothing": (
        [dict(ACK, streamable_reply="More work.")],
        True,
        _effects(
            calls=2,
            traces=[_PLAN_ACK, "executive_worker_reentry:ack_and_work"],
            goal_status="active",
            ram_status="active",
            emitted=["On it.", "More work."],
            verbatim=[False, True],
        ),
    ),
}


class _WorkerRig:
    def __init__(
        self, tmp_path: Path, reentry: list[dict[str, Any]], *, verbatim: bool = True
    ) -> None:
        self.tmp_path = tmp_path
        self.repo = tmp_path / "repo"
        self.repo.mkdir()
        (self.repo / "calc.py").write_text(VERBATIM, encoding="utf-8")
        self.t0 = utc_now() - timedelta(minutes=5)
        self.percept = _percept(
            "alice", "@cat look at calc.py", stream_id=ROOM, mention=True, timestamp=self.t0
        )
        finish: dict[str, Any] = {"action": "finish", "summary": "C0 worker summary"}
        if verbatim:
            finish["verbatim_block"] = VERBATIM
        self.worker_spec: dict[str, Any] = {"json": finish}
        self.reentry = [{"json": j} for j in reentry]
        self.harness = _SlotRoutedMockHarness(
            slot0=[
                {"json": _stage2(complexity_hint="complex", topic_summary="C0 worker topic")}
            ],
            slot1=[{"json": ACK}, *self.reentry],
            slot2=[self.worker_spec],
        )
        self.emitted: list[OutgoingAction] = []
        self.engine: CognitiveEngine | None = None
        self.paused = asyncio.Event()
        self.release = asyncio.Event()
        # Called instead of the engine's worker-completion handler with (handler, event).
        self.on_completion: (
            Callable[[Callable[[InternalEvent], Awaitable[None]], InternalEvent], Awaitable[None]]
            | None
        ) = None

    async def _sink(self, action: OutgoingAction) -> None:
        self.emitted.append(action)

    async def pause(self) -> None:
        self.paused.set()
        await self.release.wait()

    def pause_worker(self) -> None:
        self.worker_spec["before_return"] = self.pause

    def pause_reentry(self) -> None:
        self.reentry[0]["before_return"] = self.pause

    async def run(
        self, *, while_paused: Callable[[CognitiveEngine], Awaitable[None]] | None = None
    ) -> dict[str, Any]:
        async with CognitiveEngine(
            db_path=self.tmp_path / "c0_worker.db",
            config_dir="config",
            llama_client=self.harness.client,
            coding_toolset=DevReadonlyToolset(root_dir=self.repo),
            output_sinks=(self._sink,),
        ) as engine:
            self.engine = engine
            engine.configure_stream(
                ROOM, audience_mode="complete_member_list", known_audience_ids=("alice",)
            )
            if self.on_completion is not None:
                handler = engine._worker_reentry.handle_completed
                hook = self.on_completion

                async def _intercept(event: InternalEvent) -> None:
                    await hook(handler, event)

                engine._worker_reentry.handle_completed = _intercept  # type: ignore[method-assign]
            await engine.handle_percept(self.percept)
            if while_paused is not None:
                await asyncio.wait_for(self.paused.wait(), timeout=5.0)
                await while_paused(engine)
                self.release.set()
            await asyncio.wait_for(engine.wait_idle(), timeout=10.0)
            effects = await capture_effects(
                engine,
                emitted=self.emitted,
                executive_calls=1 + len(self.reentry) - len(self.harness.queues[1]),
            )
        effects["worker_calls"] = 1 - len(self.harness.queues[2])
        effects["verbatim"] = [a.verbatim_block is not None for a in self.emitted]
        assert all(a.verbatim_block in (None, VERBATIM) for a in self.emitted)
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
        assert engine.goals.get_goal(goal.goal_id) is None

    async def purge_turn(self, engine: CognitiveEngine) -> None:
        await engine.privacy.purge_events(
            [str(self.percept.percept_id)], now=self.t0 + timedelta(seconds=1)
        )

    async def change_roster(self, engine: CognitiveEngine) -> None:
        await engine.update_stream_config(ROOM, known_audience_ids=("alice", "bob"))


@pytest.mark.parametrize("scenario", sorted(REENTRY_SCENARIOS))
async def test_c0_worker_reentry_stance_effects(tmp_path: Path, scenario: str) -> None:
    reentry, verbatim, expected = REENTRY_SCENARIOS[scenario]
    rig = _WorkerRig(tmp_path, reentry, verbatim=verbatim)
    effects = await rig.run()
    assert rig.harness.queues == {0: [], 1: [], 2: []}
    assert effects == expected
    systems: dict[str, str] = {}
    check_prompt_golden(
        f"worker:{scenario}",
        normalized_prompts(
            rig.harness.recorded_prompts, systems, replacements={str(tmp_path): "<tmp>"}
        ),
        systems,
    )


_LATE = [{"stance": "respond", "streamable_reply": "LATE_WORKER_REPLY"}]


def _guard_effects(
    *, calls: int, traces: list[str], goal: tuple[str, str], ram: str | None
) -> dict[str, Any]:
    status, summary = goal
    return _effects(
        calls=calls,
        traces=traces,
        goal_status=status,
        goal_summary=summary,
        ram_status=ram,
        emitted=["On it."],
        verbatim=[False],
    )


async def test_c0_worker_cancel_during_job_skips_reentry(tmp_path: Path) -> None:
    rig = _WorkerRig(tmp_path, _LATE)
    rig.pause_worker()
    effects = await rig.run(while_paused=rig.cancel_goal)
    assert effects == _guard_effects(
        calls=1, traces=[_PLAN_ACK], goal=("cancelled", _GOAL), ram=None
    )


async def test_c0_worker_cancel_during_reentry_emits_nothing(tmp_path: Path) -> None:
    rig = _WorkerRig(tmp_path, _LATE)
    rig.pause_reentry()
    effects = await rig.run(while_paused=rig.cancel_goal)
    assert effects == _guard_effects(
        calls=2, traces=[_PLAN_ACK], goal=("cancelled", _GOAL), ram=None
    )


async def test_c0_worker_purge_during_job_wipes_goal(tmp_path: Path) -> None:
    rig = _WorkerRig(tmp_path, _LATE)
    rig.pause_worker()
    effects = await rig.run(while_paused=rig.purge_turn)
    # The plan trace was exposed to the purged turn, so its payload is redacted.
    assert effects == _guard_effects(
        calls=1, traces=["executive_plan"], goal=("cancelled", ""), ram=None
    )


async def test_c0_worker_purge_during_reentry_emits_nothing(tmp_path: Path) -> None:
    rig = _WorkerRig(tmp_path, _LATE)
    rig.pause_reentry()
    effects = await rig.run(while_paused=rig.purge_turn)
    assert effects == _guard_effects(
        calls=2, traces=["executive_plan"], goal=("cancelled", ""), ram=None
    )


def _assert_released(rig: _WorkerRig, paused_version: int) -> None:
    """R-WK1 / D-I: active again, version bumped by one, and no job left on the goal."""
    assert rig.engine is not None
    (goal,) = rig.engine.goals.active_goals_for_stream(ROOM)
    assert goal.status == "active"
    assert goal.goal_version == paused_version + 1
    assert goal.active_worker_job_ids == ()
    assert rig.engine.workers.active_job_ids() == ()


async def _roster_change_recording_version(
    rig: _WorkerRig, engine: CognitiveEngine, versions: list[int]
) -> None:
    (goal,) = engine.goals.active_goals_for_stream(ROOM)
    assert goal.status == "awaiting_worker"
    versions.append(goal.goal_version)
    await rig.change_roster(engine)


async def test_c0_worker_roster_change_during_job_releases_goal(tmp_path: Path) -> None:
    """
    R-WK1 (inventory §3), reversed in C3 per D-I: the dropped result returns the goal to active
    (it was stranded in awaiting_worker before). Delivering the dropped job's completion again,
    as is or re-stamped with the new goal version, is rejected.
    """
    rig = _WorkerRig(tmp_path, _LATE)
    rig.pause_worker()
    versions: list[int] = []
    redeliveries: list[int] = []

    async def _redeliver(
        handler: Callable[[InternalEvent], Awaitable[None]], event: InternalEvent
    ) -> None:
        await handler(event)
        assert event.goal_version is not None
        for late in (event, event.model_copy(update={"goal_version": event.goal_version + 1})):
            await handler(late)
            redeliveries.append(len(rig.harness.queues[1]))

    rig.on_completion = _redeliver
    effects = await rig.run(
        while_paused=lambda engine: _roster_change_recording_version(rig, engine, versions)
    )
    assert effects == _guard_effects(calls=1, traces=[_PLAN_ACK], goal=("active", _GOAL), ram="active")
    assert redeliveries == [len(_LATE), len(_LATE)]  # no re-entry call was made
    _assert_released(rig, versions[0])


async def test_c0_worker_roster_change_during_reentry_releases_goal(tmp_path: Path) -> None:
    """R-WK1 (inventory §3), reversed in C3 per D-I: the aborted re-entry returns the goal to active."""
    rig = _WorkerRig(tmp_path, _LATE)
    rig.pause_reentry()
    versions: list[int] = []
    effects = await rig.run(
        while_paused=lambda engine: _roster_change_recording_version(rig, engine, versions)
    )
    assert effects == _guard_effects(calls=2, traces=[_PLAN_ACK], goal=("active", _GOAL), ram="active")
    _assert_released(rig, versions[0])


def _claim_variants(event: InternalEvent) -> dict[str, InternalEvent]:
    payload = dict(event.payload or {})
    assert event.goal_version is not None

    def with_payload(**changes: Any) -> InternalEvent:
        return event.model_copy(update={"payload": {**payload, **changes}})

    return {
        "unknown_job": with_payload(job_id=str(uuid4())),
        "malformed_job_id": with_payload(job_id="not-a-uuid"),
        "missing_job_id": with_payload(job_id=""),
        "wrong_worker": with_payload(worker="research"),
        "unsupported_worker": with_payload(worker="plumber"),
        "wrong_goal_version": event.model_copy(update={"goal_version": event.goal_version + 1}),
        "wrong_goal": event.model_copy(update={"goal_id": uuid4()}),
        "missing_goal": event.model_copy(update={"goal_id": None}),
        "wrong_stream": event.model_copy(update={"stream_id": "room:other"}),
    }


async def test_c0_worker_claim_rejects_mismatched_and_duplicate_events(tmp_path: Path) -> None:
    """
    Every mismatched `worker_completed` event is rejected without an executive call and without
    consuming the job, so the genuine event still re-enters afterwards. A second delivery of the
    genuine event is rejected (one-shot claim).
    """
    rig = _WorkerRig(tmp_path, [{"stance": "respond", "streamable_reply": "Here it is."}])
    seen: list[tuple[str, int, int]] = []
    variant_names: list[str] = []

    async def _replay(
        handler: Callable[[InternalEvent], Awaitable[None]], event: InternalEvent
    ) -> None:
        def mark(name: str) -> None:
            seen.append((name, len(rig.harness.queues[1]), len(rig.emitted)))

        variants = _claim_variants(event)
        variant_names.extend(variants)
        for name, variant in variants.items():
            await handler(variant)
            mark(name)
        await handler(event)
        mark("genuine")
        await handler(event)
        mark("duplicate")

    rig.on_completion = _replay
    effects = await rig.run()
    assert len(variant_names) == 9
    # (variant, slot 1 scripts left, emissions so far): only the genuine event moves either.
    assert seen == [
        *((name, 1, 1) for name in variant_names),
        ("genuine", 0, 2),
        ("duplicate", 0, 2),
    ]
    assert effects == REENTRY_SCENARIOS["respond"][2]


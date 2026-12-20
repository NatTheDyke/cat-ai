"""
P4-2 (Pass 4, R-WK1 residual): a goal whose worker job the runner drops returns to `active`.

Forgetting a message that is in a worker job's hand-off label, but is not one of the goal's own
sources, leaves the goal alive and drops the job. Before the fix three exits left the goal
`awaiting_worker` with no job to end it (I-07, decision D-I):

- the runner suppresses the completion of a job fenced while it runs;
- the purge evicts a published but unclaimed completion, so the re-entry claim fails;
- the pre-submit re-check sees the fenced hand-off source and submits nothing.

Forgetting one of the goal's own sources still ends the goal: the release never revives it.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from cat_ai.mcp.builtin_servers.dev_readonly import DevReadonlyToolset
from cat_ai.runtime.engine import CognitiveEngine
from cat_ai.schemas.common import utc_now
from cat_ai.schemas.executive import OutgoingAction
from test_c0_worker_reentry_characterization import ACK, VERBATIM
from test_phase2_acceptance import _gate, _percept, _SlotRoutedMockHarness, _stage2

pytestmark = pytest.mark.asyncio

ROOM = "room:p42"
REENTRY_REPLY = "P42_REENTRY_REPLY"


class _Rig:
    """One owner turn that hands off a coding job, after an unrelated earlier message."""

    def __init__(self, tmp_path: Path) -> None:
        self.tmp_path = tmp_path
        self.t0 = utc_now() - timedelta(minutes=5)
        self.unrelated = _percept(
            "alice", "my gym locker code is 4417", stream_id=ROOM, timestamp=self.t0
        )
        self.request = _percept(
            "alice",
            "@cat look at calc.py",
            stream_id=ROOM,
            mention=True,
            timestamp=self.t0 + timedelta(seconds=5),
        )
        self.paused = asyncio.Event()
        self.release = asyncio.Event()
        self.pause_on_ack = False
        self.worker_spec: dict[str, Any] = {
            "json": {"action": "finish", "summary": "s", "verbatim_block": VERBATIM}
        }
        self.harness = _SlotRoutedMockHarness(
            slot0=[
                _gate("S"),
                {"json": _stage2(complexity_hint="complex", topic_summary="calc")},
            ],
            slot1=[{"json": ACK}, {"json": {"stance": "respond", "streamable_reply": REENTRY_REPLY}}],
            slot2=[self.worker_spec],
        )
        self.emitted: list[str] = []
        self.turn_error: BaseException | None = None

    async def pause(self) -> None:
        self.paused.set()
        await self.release.wait()

    def pause_worker(self) -> None:
        self.worker_spec["before_return"] = self.pause

    async def _sink(self, action: OutgoingAction) -> None:
        self.emitted.append(action.text or "")
        if self.pause_on_ack and len(self.emitted) == 1:
            await self.pause()

    async def run(
        self,
        while_paused: Callable[[CognitiveEngine], Awaitable[None]],
    ) -> dict[str, Any]:
        repo = self.tmp_path / "repo"
        repo.mkdir()
        (repo / "calc.py").write_text(VERBATIM, encoding="utf-8")
        async with CognitiveEngine(
            db_path=self.tmp_path / "p42.db",
            config_dir="config",
            llama_client=self.harness.client,
            coding_toolset=DevReadonlyToolset(root_dir=repo),
            output_sinks=(self._sink,),
        ) as engine:
            engine.configure_stream(
                ROOM, audience_mode="complete_member_list", known_audience_ids=("alice",)
            )
            await engine.handle_percept(self.unrelated)
            turn = asyncio.create_task(engine.handle_percept(self.request))
            await asyncio.wait_for(self.paused.wait(), timeout=5)
            (goal,) = engine.goals.active_goals_for_stream(ROOM)
            assert goal.status == "awaiting_worker"
            await while_paused(engine)
            self.release.set()
            try:
                await asyncio.wait_for(turn, timeout=10)
            except Exception as exc:  # noqa: BLE001 - recorded for the caller to check
                self.turn_error = exc
            await asyncio.wait_for(engine.wait_idle(), timeout=10)
            stored = await engine.store.get_goal(goal.goal_id)
            ram = engine.goals.get_goal(goal.goal_id)
            return {
                "stored": None if stored is None else (stored.status, stored.goal_version),
                "ram": None if ram is None else (ram.status, ram.active_worker_job_ids),
                "paused_version": goal.goal_version,
                "runner_jobs": engine.workers.active_job_ids(),
                "reentry_ran": REENTRY_REPLY in self.emitted,
            }


async def _forget_unrelated(rig: _Rig, engine: CognitiveEngine) -> None:
    await engine.privacy.purge_events([str(rig.unrelated.percept_id)])


def _assert_released(out: dict[str, Any]) -> None:
    assert out["stored"] == ("active", out["paused_version"] + 1), "goal stranded"
    assert out["ram"] == ("active", ())
    assert out["runner_jobs"] == ()
    assert out["reentry_ran"] is False


async def test_job_fenced_while_running_releases_goal(tmp_path: Path) -> None:
    """The runner suppresses the fenced job's completion; the goal returns to `active`."""
    rig = _Rig(tmp_path)
    rig.pause_worker()

    async def _during(engine: CognitiveEngine) -> None:
        (sub,) = engine.workers._submitted_jobs.values()
        assert str(rig.unrelated.percept_id) in sub.handoff_label.source_ids
        await _forget_unrelated(rig, engine)

    _assert_released(await rig.run(_during))


async def test_completion_evicted_before_claim_releases_goal(tmp_path: Path) -> None:
    """The completion is published, then the purge evicts it before re-entry claims it."""
    rig = _Rig(tmp_path)
    rig.pause_worker()

    async def _during(engine: CognitiveEngine) -> None:
        # Hold the stream so the re-entry cannot claim, let the job publish, then forget.
        lock = engine._turns.stream_lock(ROOM)
        await lock.acquire()
        try:
            rig.release.set()
            for _ in range(200):
                if engine.workers._completed_records:
                    break
                await asyncio.sleep(0.01)
            assert engine.workers._completed_records, "job never completed"
            await _forget_unrelated(rig, engine)
        finally:
            lock.release()

    _assert_released(await rig.run(_during))


async def test_handoff_source_fenced_before_submit_releases_goal(tmp_path: Path) -> None:
    """The pre-submit re-check sees the fenced hand-off source; no job runs, the goal is released."""
    rig = _Rig(tmp_path)
    rig.pause_on_ack = True
    out = await rig.run(lambda engine: _forget_unrelated(rig, engine))
    _assert_released(out)
    assert len(rig.harness.queues[2]) == 1, "no worker job should have run"


async def test_forgetting_the_goals_own_source_still_ends_it(tmp_path: Path) -> None:
    """The release never revives a goal whose own source was forgotten."""
    rig = _Rig(tmp_path)
    rig.pause_worker()

    async def _during(engine: CognitiveEngine) -> None:
        await engine.privacy.purge_events([str(rig.request.percept_id)])

    out = await rig.run(_during)
    assert out["stored"] is None or out["stored"][0] != "active"
    assert out["ram"] is None
    assert out["runner_jobs"] == ()
    assert out["reentry_ran"] is False


async def test_fence_seen_only_by_the_claim_releases_goal(tmp_path: Path) -> None:
    """A fence the purge did not signal is caught by the claim, which drops and reports the job."""
    rig = _Rig(tmp_path)
    rig.pause_worker()

    async def _during(engine: CognitiveEngine) -> None:
        lock = engine._turns.stream_lock(ROOM)
        await lock.acquire()
        try:
            rig.release.set()
            for _ in range(200):
                if engine.workers._completed_records:
                    break
                await asyncio.sleep(0.01)
            assert engine.workers._completed_records, "job never completed"
            # Fence without `signal_fenced_jobs`, so only the claim's own check sees it.
            engine.privacy.add_to_purge_fence({str(rig.unrelated.percept_id)})
        finally:
            lock.release()

    _assert_released(await rig.run(_during))


async def test_delivered_job_is_never_reported_dropped(tmp_path: Path) -> None:
    """A job whose completion re-enters is consumed: the runner reports no drop for it."""
    rig = _Rig(tmp_path)
    rig.pause_worker()
    reported: list[Any] = []

    async def _during(engine: CognitiveEngine) -> None:
        listener = engine.workers._drop_listener
        assert listener is not None

        def _count(job: Any) -> None:
            reported.append(job.job_id)
            listener(job)

        engine.workers.set_drop_listener(_count)

    out = await rig.run(_during)
    assert out["reentry_ran"] is True
    assert reported == []

"""
C3 / R-WK1 (decision D-I): stranded `awaiting_worker` goals are released.

A goal whose worker work is dropped without ending the goal returns to `active` with a bumped
`goal_version` and no active job. The reversed C0 pins cover the three in-run exits
(`test_c0_ack_roster_change_before_submit_releases_goal`,
`test_c0_worker_roster_change_during_{job,reentry}_releases_goal`); cancel and purge on those
paths still end the goal `cancelled` (the neighbouring C0 tests). This file covers the release
on load, the version bump rejecting a late completion, and the active-job guard.
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest

from cat_ai.executive.goals import GoalManager
from cat_ai.memory.sqlite_store import SqliteCognitiveStore
from cat_ai.runtime.engine import CognitiveEngine
from cat_ai.schemas.common import CapturePolicy, InformationLabel, utc_now
from test_c0_worker_reentry_characterization import _LATE, ROOM, _WorkerRig

pytestmark = pytest.mark.asyncio


async def test_awaiting_worker_goal_persisted_before_restart_reloads_active(
    tmp_path: Path,
) -> None:
    db = tmp_path / "c3_wk_restart.db"
    t0 = utc_now() - timedelta(minutes=5)
    async with SqliteCognitiveStore(db) as store:
        goals = GoalManager(store)
        goal = await goals.create_goal(
            stream_id=ROOM,
            owner_person_id="alice",
            visibility_scope="household",
            visibility_constraints=("household",),
            summary="Look at calc.py",
            label=InformationLabel(
                visibility_constraints=("household",),
                capture_policy=CapturePolicy.NORMAL,
                retention_class="derived",
            ),
            now=t0,
        )
        awaiting = await goals.update_status(
            goal.goal_id, "awaiting_worker", expected_version=goal.goal_version, now=t0
        )
        assert awaiting is not None and awaiting.status == "awaiting_worker"
        version_before = awaiting.goal_version

    for expected_version in (version_before + 1, version_before + 1):  # idempotent on reload
        async with SqliteCognitiveStore(db) as store:
            goals = GoalManager(store)
            await goals.load_from_store()
            reloaded = goals.get_goal(goal.goal_id)
            assert reloaded is not None
            assert reloaded.status == "active"
            assert reloaded.goal_version == expected_version
            assert reloaded.active_worker_job_ids == ()
            stored = await store.get_goal(goal.goal_id)
            assert stored is not None and stored.status == "active"
            assert stored.goal_version == expected_version


async def test_late_completion_after_release_is_rejected(tmp_path: Path) -> None:
    """The job's completion is still a valid claim, but the bumped version no longer matches."""
    rig = _WorkerRig(tmp_path, _LATE)
    rig.pause_worker()
    versions: list[int] = []

    async def _release_while_job_runs(engine: CognitiveEngine) -> None:
        (goal,) = engine.goals.active_goals_for_stream(ROOM)
        versions.append(goal.goal_version)
        # Stand-in for an exit that released the goal while this job was still in flight.
        released = await engine.goals.update_status(
            goal.goal_id,
            "active",
            bump_version=True,
            expected_version=goal.goal_version,
            from_statuses=("awaiting_worker",),
        )
        assert released is not None

    effects = await rig.run(while_paused=_release_while_job_runs)
    assert effects["executive_calls"] == 1  # no re-entry
    assert [a.text for a in rig.emitted] == ["On it."]
    assert rig.engine is not None
    (goal,) = rig.engine.goals.active_goals_for_stream(ROOM)
    assert goal.status == "active" and goal.goal_version == versions[0] + 1
    assert goal.active_worker_job_ids == ()


async def test_release_leaves_a_goal_with_an_active_job_alone(tmp_path: Path) -> None:
    rig = _WorkerRig(tmp_path, [{"stance": "respond", "streamable_reply": "Here it is."}])
    rig.pause_worker()

    async def _try_release(engine: CognitiveEngine) -> None:
        (goal,) = engine.goals.active_goals_for_stream(ROOM)
        assert goal.active_worker_job_ids
        assert (
            await engine.goals.release_stranded_worker_goal(
                goal.goal_id, expected_version=goal.goal_version
            )
            is None
        )
        (still,) = engine.goals.active_goals_for_stream(ROOM)
        assert still.status == "awaiting_worker" and still.goal_version == goal.goal_version

    effects = await rig.run(while_paused=_try_release)
    # The job's result is then delivered normally.
    assert effects["executive_calls"] == 2
    assert [a.text for a in rig.emitted] == ["On it.", "Here it is."]

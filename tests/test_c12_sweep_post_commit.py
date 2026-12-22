"""
R-PC1: the retention sweep's post-commit steps (docs/phase2_runtime_refactor_plan.md C12,
transaction contract: failure after DB commit).

Once the sweep's transaction commits, the wipe is durable. RAM eviction, the goal resync and
the WAL checkpoint then each run even if an earlier one failed. The first failure is re-raised
at the end, so the caller still sees it.

Fixture: an `awaiting_confirmation` goal whose only pending confirmation has expired. The sweep
deletes the confirmation (an ID to evict) and cancels the orphaned goal in place (a goal to
resync).
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from cat_ai.config import load_config
from cat_ai.memory.privacy import PrivacyManager
from cat_ai.memory.sqlite_store import SqliteCognitiveStore
from cat_ai.schemas import ActionRecord, ActionState, GoalRecord, PendingConfirmation
from cat_ai.schemas.common import PermissionTier

pytestmark = pytest.mark.asyncio

T0 = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
SWEEP_AT = T0 + timedelta(days=2)
S = "room:post_commit"


class _Steps:
    """Records each post-commit step; any step named in `fail` raises."""

    def __init__(self, store: SqliteCognitiveStore, fail: set[str]) -> None:
        self.calls: list[str] = []
        self.fail = fail
        self._checkpoint = store.checkpoint_wal_truncate

    def evict(self, ids: set[str]) -> None:
        self.calls.append("ram_evict")
        if "ram_evict" in self.fail:
            raise RuntimeError("evict failed")

    async def resync(self, goal_ids: set[str]) -> None:
        self.calls.append("goal_resync")
        if "goal_resync" in self.fail:
            raise RuntimeError("resync failed")

    async def checkpoint(self, **kwargs: Any) -> bool:
        self.calls.append("wal_checkpoint")
        if "wal_checkpoint" in self.fail:
            raise RuntimeError("checkpoint failed")
        return await self._checkpoint(**kwargs)


async def _build(store: SqliteCognitiveStore) -> tuple[str, str]:
    await store.upsert_person(
        person_id="olive", display_name="olive", permission_tier=PermissionTier.OWNER
    )
    goal = GoalRecord(
        stream_id=S,
        owner_person_id="olive",
        visibility_scope="household",
        summary="awaiting approval",
        status="awaiting_confirmation",
        created_at=T0,
        updated_at=T0,
    )
    assert await store.upsert_goal(goal)
    action = ActionRecord(
        idempotency_key="key_pc",
        goal_id=goal.goal_id,
        goal_version=1,
        toolset="home",
        tool_name="home.toggle_light",
        target_resource="home.light:kitchen",
        arguments={"on": True},
        state=ActionState.PROPOSED,
        created_at=T0,
        updated_at=T0,
    )
    assert await store.upsert_action_record(action)
    conf = PendingConfirmation(
        action_id=action.action_id,
        goal_id=goal.goal_id,
        goal_version=1,
        stream_id=S,
        toolset="home",
        tool_name="home.toggle_light",
        arguments={"on": True},
        action_summary="turn on the kitchen light",
        required_approver_ids=("olive",),
        reason="tainted_write",
        created_at=T0,
        expires_at=T0 + timedelta(days=1),
    )
    assert await store.upsert_pending_confirmation(conf)
    return str(goal.goal_id), str(conf.confirmation_id)


async def _committed(store: SqliteCognitiveStore, goal_id: str, conf_id: str) -> tuple[Any, ...]:
    async with store.read_conn.execute(
        "SELECT status FROM goals WHERE goal_id = ?", (goal_id,)
    ) as cur:
        goal_row = await cur.fetchone()
    async with store.read_conn.execute(
        "SELECT COUNT(*) FROM pending_confirmations WHERE confirmation_id = ?", (conf_id,)
    ) as cur:
        conf_row = await cur.fetchone()
    assert goal_row is not None and conf_row is not None
    return goal_row[0], conf_row[0]


async def _sweep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail: set[str]
) -> tuple[_Steps, Callable[[], Any], PrivacyManager, tuple[Any, ...], str]:
    store = SqliteCognitiveStore(tmp_path / "post_commit.db")
    await store.open()
    goal_id, conf_id = await _build(store)
    steps = _Steps(store, fail)
    monkeypatch.setattr(store, "checkpoint_wal_truncate", steps.checkpoint)
    privacy = PrivacyManager(
        store,
        security_cfg=load_config("config").security,
        on_retention_ram_evict=steps.evict,
        on_retention_goals_changed=steps.resync,
    )

    async def _run() -> Any:
        try:
            return await privacy.sweep_expired_retention(now=SWEEP_AT)
        finally:
            steps.committed = await _committed(store, goal_id, conf_id)  # type: ignore[attr-defined]
            await store.close()

    return steps, _run, privacy, (), conf_id


ALL_STEPS = ["ram_evict", "goal_resync", "wal_checkpoint"]


async def test_post_commit_steps_all_run_when_none_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    steps, run, _, _, _ = await _sweep(tmp_path, monkeypatch, set())
    report = await run()
    assert steps.calls == ALL_STEPS
    assert (report.confirmations_deleted, report.goals_reconciled) == (1, 1)
    assert steps.committed == ("cancelled", 0)  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    ("fail", "raised"),
    [
        ({"ram_evict"}, "evict failed"),
        ({"goal_resync"}, "resync failed"),
        ({"wal_checkpoint"}, "checkpoint failed"),
        ({"ram_evict", "wal_checkpoint"}, "evict failed"),
        ({"goal_resync", "wal_checkpoint"}, "resync failed"),
    ],
)
async def test_a_failed_post_commit_step_runs_the_rest_then_raises_the_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail: set[str], raised: str
) -> None:
    steps, run, privacy, _, conf_id = await _sweep(tmp_path, monkeypatch, fail)
    with pytest.raises(RuntimeError, match=raised):
        await run()
    assert steps.calls == ALL_STEPS
    # The wipe and its fence are durable whichever step failed.
    assert steps.committed == ("cancelled", 0)  # type: ignore[attr-defined]
    assert privacy.is_fenced(conf_id)
    assert privacy._fence_claims == {}
    assert privacy._retention_anchor_fence_suppress == set()


# ---------------------------------------------------------------------------
# R-PC1 parity: `PrivacyManager.purge_events` post-commit steps
# ---------------------------------------------------------------------------

PURGE_STEPS = ["ram_evict", "wal_checkpoint"]


async def _purge_rig(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fail: set[str],
    *,
    cancel: set[str] | None = None,
) -> tuple[list[str], Callable[[], Any], PrivacyManager, SqliteCognitiveStore, str]:
    cancel_steps = cancel or set()
    store = SqliteCognitiveStore(tmp_path / "purge_post_commit.db")
    await store.open()
    ev_id = "ev_purge_pc"
    await store.append_short_term_event(
        event_id=ev_id,
        trace_id="trace_purge_pc",
        stream_id=S,
        visibility_scope=f"stream:{S}",
        speaker_person_id="olive",
        raw_content="SECRET_PURGE_PC",
        provenance="user_stated",
        event_timestamp=T0,
    )
    calls: list[str] = []
    orig_checkpoint = store.checkpoint_wal_truncate

    def _evict(ids: set[str]) -> None:
        calls.append("ram_evict")
        if "ram_evict" in cancel_steps:
            raise asyncio.CancelledError("evict cancelled")
        if "ram_evict" in fail:
            raise RuntimeError("purge evict failed")

    async def _checkpoint(**kwargs: Any) -> bool:
        calls.append("wal_checkpoint")
        if "wal_checkpoint" in cancel_steps:
            raise asyncio.CancelledError("checkpoint cancelled")
        if "wal_checkpoint" in fail:
            raise RuntimeError("purge checkpoint failed")
        return await orig_checkpoint(**kwargs)

    monkeypatch.setattr(store, "checkpoint_wal_truncate", _checkpoint)
    privacy = PrivacyManager(
        store,
        security_cfg=load_config("config").security,
        on_ram_evict=_evict,
    )

    async def _run() -> Any:
        return await privacy.purge_events([ev_id], now=SWEEP_AT)

    return calls, _run, privacy, store, ev_id


async def _stm_wiped(store: SqliteCognitiveStore, ev_id: str) -> tuple[str, bool]:
    async with store.read_conn.execute(
        "SELECT raw_content, tombstoned_at IS NOT NULL FROM short_term_events WHERE event_id = ?",
        (ev_id,),
    ) as cur:
        row = await cur.fetchone()
    assert row is not None
    return str(row[0]), bool(row[1])


async def test_purge_post_commit_steps_all_run_when_none_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls, run, privacy, store, ev_id = await _purge_rig(tmp_path, monkeypatch, set())
    try:
        report = await run()
        assert calls == PURGE_STEPS
        assert report.stm_purged == 1 and report.wal_truncated is True
        assert await _stm_wiped(store, ev_id) == ("", True)
        assert privacy.is_fenced(ev_id) and privacy._fence_claims == {}
    finally:
        await store.close()


@pytest.mark.parametrize(
    ("fail", "raised", "expect_second_log"),
    [
        ({"ram_evict"}, "purge evict failed", False),
        ({"wal_checkpoint"}, "purge checkpoint failed", False),
        ({"ram_evict", "wal_checkpoint"}, "purge evict failed", True),
    ],
)
async def test_purge_failed_post_commit_step_runs_the_rest_then_raises_the_first(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    fail: set[str],
    raised: str,
    expect_second_log: bool,
) -> None:
    calls, run, privacy, store, ev_id = await _purge_rig(tmp_path, monkeypatch, fail)
    try:
        with caplog.at_level(logging.ERROR), pytest.raises(RuntimeError, match=raised):
            await run()
        assert calls == PURGE_STEPS
        assert await _stm_wiped(store, ev_id) == ("", True)
        assert privacy.is_fenced(ev_id) and privacy._fence_claims == {}
        if expect_second_log:
            assert any("wal_checkpoint" in rec.message for rec in caplog.records)
    finally:
        await store.close()


@pytest.mark.parametrize(
    ("cancel_step", "expected_calls"),
    [
        ("ram_evict", ["ram_evict"]),
        ("wal_checkpoint", ["ram_evict", "wal_checkpoint"]),
    ],
)
async def test_purge_post_commit_cancellation_propagates_immediately(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cancel_step: str,
    expected_calls: list[str],
) -> None:
    calls, run, privacy, store, ev_id = await _purge_rig(
        tmp_path, monkeypatch, set(), cancel={cancel_step}
    )
    try:
        with pytest.raises(asyncio.CancelledError):
            await run()
        assert calls == expected_calls
        assert await _stm_wiped(store, ev_id) == ("", True)
        assert privacy.is_fenced(ev_id) and privacy._fence_claims == {}
    finally:
        await store.close()

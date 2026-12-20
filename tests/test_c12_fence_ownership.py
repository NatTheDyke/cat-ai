"""
R-FN1: purge-fence ownership across concurrent purge and retention sweep flows
(docs/phase2_runtime_refactor_plan.md C12, transaction contract).

The purge fence blocks writers (checked inside the write lock) and in-flight turns from
re-deriving purged IDs. `purge_events` fences its roots *before* waiting for the write lock,
and both flows remove what they added when they roll back. Before R-FN1 a flow recorded only
the IDs it newly added, so one flow's rollback could drop a fence another flow relied on:

- a sweep that rolls back while an explicit purge of the same ID waits for the lock unfenced
  that ID until the purge took the lock;
- a purge that rolls back after a sweep committed the ID's wipe unfenced it for good.

The contract: rollback clears only a flow's own provisional fences, and never one another
in-flight flow still claims or a committed flow made permanent.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest

from cat_ai.config import load_config
from cat_ai.memory.privacy import PrivacyManager
from cat_ai.memory.sqlite_store import SqliteCognitiveStore

pytestmark = pytest.mark.asyncio

T0 = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
SWEEP_AT = T0 + timedelta(days=2)
X = "ev_fenced"


async def _expired_event(store: SqliteCognitiveStore) -> None:
    await store.append_short_term_event(
        event_id=X,
        trace_id=str(uuid4()),
        stream_id="room:fence",
        visibility_scope="household",
        speaker_person_id="alice",
        raw_content="FENCE_CANARY",
        provenance="user_stated",
        is_efference_copy=False,
        event_timestamp=T0,
        retention_expires_at=T0 + timedelta(days=1),
    )


async def _tombstoned(store: SqliteCognitiveStore, event_id: str) -> bool:
    async with store.read_conn.execute(
        "SELECT raw_content, tombstoned_at FROM short_term_events WHERE event_id = ?", (event_id,)
    ) as cur:
        row = await cur.fetchone()
    assert row is not None
    return row[0] == "" and row[1] is not None


async def _settle() -> None:
    for _ in range(20):
        await asyncio.sleep(0)


def _gate(
    original: Callable[..., Awaitable[Any]],
    *,
    reached: asyncio.Event,
    release: asyncio.Event,
    fail_first: bool = False,
    fail_in: dict[str, asyncio.Task[Any]] | None = None,
) -> Callable[..., Awaitable[Any]]:
    """Pause the first call until `release`; optionally make it fail, or fail any call made
    from the task stored in `fail_in["task"]`."""
    calls = 0

    async def _wrapped(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 1:
            reached.set()
            await release.wait()
            if fail_first:
                raise RuntimeError("injected sweep failure")
        if fail_in and asyncio.current_task() is fail_in.get("task"):
            raise RuntimeError("injected purge failure")
        return await original(*args, **kwargs)

    return _wrapped


async def test_sweep_rollback_keeps_the_fence_a_waiting_purge_relies_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with SqliteCognitiveStore(tmp_path / "fence_a.db") as store:
        privacy = PrivacyManager(store, security_cfg=load_config("config").security)
        await _expired_event(store)
        fenced, release = asyncio.Event(), asyncio.Event()
        # Orphan-anchor GC runs after the sweep fenced its wiped IDs: fail there.
        monkeypatch.setattr(
            store,
            "_gc_orphan_source_anchors_in_tx",
            _gate(
                store._gc_orphan_source_anchors_in_tx,
                reached=fenced,
                release=release,
                fail_first=True,
            ),
        )
        sweep = asyncio.create_task(privacy.sweep_expired_retention(now=SWEEP_AT))
        await fenced.wait()
        assert privacy.is_fenced(X)

        seen: dict[str, bool] = {}

        async def _writer_probe() -> None:
            # A writer checks the fence inside the write lock before it writes.
            async with store.write_lock:
                seen["fenced"] = privacy.is_fenced(X)

        probe = asyncio.create_task(_writer_probe())  # first in line for the lock
        await _settle()
        purge = asyncio.create_task(privacy.purge_events([X]))  # fences X, then waits
        await _settle()
        release.set()

        with pytest.raises(RuntimeError, match="injected sweep failure"):
            await sweep
        await probe
        await purge
        assert seen == {"fenced": True}
        assert privacy.is_fenced(X)
        assert await _tombstoned(store, X)
        assert privacy._fence_claims == {}  # the purge committed: X is fenced for good


async def test_purge_rollback_keeps_the_fence_of_a_committed_sweep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with SqliteCognitiveStore(tmp_path / "fence_b.db") as store:
        privacy = PrivacyManager(store, security_cfg=load_config("config").security)
        await _expired_event(store)
        in_tx, release = asyncio.Event(), asyncio.Event()
        # The sweep's first descendant collection runs inside its transaction, before it fences;
        # the purge's descendant collection fails inside the purge's transaction.
        purge_task: dict[str, asyncio.Task[Any]] = {}
        monkeypatch.setattr(
            store,
            "collect_descendants",
            _gate(store.collect_descendants, reached=in_tx, release=release, fail_in=purge_task),
        )
        sweep = asyncio.create_task(privacy.sweep_expired_retention(now=SWEEP_AT))
        await in_tx.wait()
        purge = asyncio.create_task(privacy.purge_events([X]))  # fences X, then waits
        purge_task["task"] = purge
        await _settle()
        assert privacy.is_fenced(X)
        release.set()

        report = await sweep
        assert report.stm_purged == 1
        with pytest.raises(RuntimeError, match="injected purge failure"):
            await purge
        assert await _tombstoned(store, X)  # the sweep's wipe is committed
        assert privacy.is_fenced(X)
        assert privacy._fence_claims == {}  # made permanent by the sweep's commit


async def test_rollback_still_clears_a_fence_no_other_flow_claims(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with SqliteCognitiveStore(tmp_path / "fence_c.db") as store:
        privacy = PrivacyManager(store, security_cfg=load_config("config").security)
        await _expired_event(store)
        privacy.add_to_purge_fence({"ev_already_fenced"})
        reached, release = asyncio.Event(), asyncio.Event()
        release.set()
        monkeypatch.setattr(
            store,
            "_gc_orphan_source_anchors_in_tx",
            _gate(
                store._gc_orphan_source_anchors_in_tx,
                reached=reached,
                release=release,
                fail_first=True,
            ),
        )
        with pytest.raises(RuntimeError, match="injected sweep failure"):
            await privacy.sweep_expired_retention(now=SWEEP_AT)
        assert not privacy.is_fenced(X)  # the sweep's own provisional fence is gone
        assert privacy.is_fenced("ev_already_fenced")  # a prior fence is kept
        assert not await _tombstoned(store, X)  # rolled back
        assert privacy._fence_claims == {}


async def test_ram_only_fence_added_during_a_flow_survives_its_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with SqliteCognitiveStore(tmp_path / "fence_d.db") as store:
        privacy = PrivacyManager(store, security_cfg=load_config("config").security)
        await _expired_event(store)
        fenced, release = asyncio.Event(), asyncio.Event()
        monkeypatch.setattr(
            store,
            "_gc_orphan_source_anchors_in_tx",
            _gate(
                store._gc_orphan_source_anchors_in_tx,
                reached=fenced,
                release=release,
                fail_first=True,
            ),
        )
        sweep = asyncio.create_task(privacy.sweep_expired_retention(now=SWEEP_AT))
        await fenced.wait()
        # A forget command evicts X from RAM while the sweep still holds it provisionally.
        privacy.add_to_purge_fence({X})
        release.set()
        with pytest.raises(RuntimeError, match="injected sweep failure"):
            await sweep
        assert privacy.is_fenced(X)
        assert privacy._fence_claims == {}

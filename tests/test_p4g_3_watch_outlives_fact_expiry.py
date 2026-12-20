"""
Architect decision (December 20, 2026, after Pass 4 re-run 6): a commitment derived from trusted
content outlives the trusted fact's own expiry.

Reminders already did (`P4E-2`). A watch paraphrasing a recalled household fact took the fact's
own bound (here 30 days) into its label, so once the fact expired the watch stayed stored but
could never be used. A watch from trusted content now drops that expiry when it is stored or
loaded, and lasts until its own `expires_at`. A purge of the fact still removes it
(`P4G-1`), and tainted or untrusted content keeps its binding expiry.
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from cat_ai.runtime.engine import CognitiveEngine
from cat_ai.schemas.common import CapturePolicy, InformationLabel, utc_now
from cat_ai.schemas.state import WatchItem
from test_p4g_1_watch_label_lineage import BELIEF, CANARY, PRED, ROOM, _harness
from test_phase2_acceptance import _percept, _SlotRoutedMockHarness

pytestmark = pytest.mark.asyncio


async def _rows(engine: CognitiveEngine, sql: str, args: tuple[Any, ...] = ()) -> list[Any]:
    async with engine.store.read_conn.execute(sql, args) as cur:
        return list(await cur.fetchall())


def _watch(**label_update: Any) -> WatchItem:
    label = InformationLabel(
        visibility_constraints=("private:alice",),
        capture_policy=CapturePolicy.PRIVATE_ONLY,
        provenance="user_stated",
        context_tainted=False,
        retention_class="derived",
        content_expires_at=utc_now() - timedelta(days=3),
        source_ids=(),
    ).model_copy(update=label_update)
    return WatchItem(
        owner_person_id="alice",
        visibility_scope="private:alice",
        delivery_policy="private_dm_only",
        description="package: arrival",
        match_hints=("package",),
        label=label,
    )


async def test_watch_outlives_the_trusted_fact_it_paraphrases(tmp_path: Path) -> None:
    t0 = utc_now() - timedelta(days=40)
    async with CognitiveEngine(
        db_path=tmp_path / "w.db",
        config_dir="config",
        llama_client=_harness("observe_only").client,
    ) as engine:
        engine.configure_stream(
            ROOM, audience_mode="complete_member_list", known_audience_ids=("alice",)
        )
        # A household fact bounded to 30 days after t0: expired 10 days ago.
        await engine.store.upsert_belief_assertion(
            assertion_id=BELIEF,
            subject_key="bob_surgery",
            predicate="surgery",
            object_value=f"bob knee surgery {CANARY}",
            provenance="user_stated",
            visibility_scope=f"stream:{ROOM}",
            content_expires_at=t0 + timedelta(days=30),
            source_event_time=t0 - timedelta(days=335),
            recorded_at=t0 - timedelta(days=335),
            context_tainted=False,
        )
        for i, text in enumerate(
            ("@cat what did bob say about his surgery", "@cat keep an eye out for that")
        ):
            await engine.handle_percept(
                _percept(
                    "alice",
                    text,
                    stream_id=ROOM,
                    mention=True,
                    timestamp=t0 + timedelta(seconds=30 * i),
                )
            )
            await engine.wait_idle()
        await engine.privacy.sweep_expired_retention(now=utc_now())
        ((tomb,),) = await _rows(
            engine,
            "SELECT tombstoned_at FROM belief_assertions WHERE assertion_id = ?",
            (BELIEF,),
        )
        assert tomb is not None  # the fact itself has expired and is gone
        rows = await _rows(
            engine,
            "SELECT label_json FROM watch_items "
            "WHERE description LIKE ? AND tombstoned_at IS NULL",
            (f"{PRED}%",),
        )
        ram = [w for w in engine.agenda._items.values() if w.description.startswith(PRED)]
    ((label_json,),) = rows
    stored = InformationLabel.model_validate_json(label_json)
    assert stored.content_expires_at is None
    assert BELIEF in stored.source_ids  # lineage kept: a purge still reaches it (P4G-1)
    (watch,) = ram
    assert watch.label is not None and watch.label.content_expires_at is None


async def test_an_already_stored_clean_expiry_is_dropped_on_load(tmp_path: Path) -> None:
    db = tmp_path / "l.db"
    async with CognitiveEngine(
        db_path=db, config_dir="config", llama_client=_SlotRoutedMockHarness().client
    ) as engine:
        stored = await engine.agenda.add_watch_item(_watch())
        assert stored is not None and stored.label is not None
        # Written as a pre-rule row would have recorded it.
        legacy = stored.label.model_copy(
            update={"content_expires_at": utc_now() - timedelta(days=3)}
        )
        async with engine.store.transaction() as conn:
            await conn.execute(
                "UPDATE watch_items SET label_json = ? WHERE watch_id = ?",
                (legacy.model_dump_json(), str(stored.watch_id)),
            )
    async with CognitiveEngine(
        db_path=db, config_dir="config", llama_client=_SlotRoutedMockHarness().client
    ) as engine:
        loaded = engine.agenda._items.get(stored.watch_id)
    assert loaded is not None and loaded.label is not None
    assert loaded.label.content_expires_at is None


async def test_a_tainted_watch_keeps_its_expiry(tmp_path: Path) -> None:
    expires = utc_now() + timedelta(days=2)
    async with CognitiveEngine(
        db_path=tmp_path / "t.db",
        config_dir="config",
        llama_client=_SlotRoutedMockHarness().client,
    ) as engine:
        stored = await engine.agenda.add_watch_item(
            _watch(
                provenance="external_untrusted", context_tainted=True, content_expires_at=expires
            )
        )
    assert stored is not None and stored.label is not None
    assert stored.label.content_expires_at == expires

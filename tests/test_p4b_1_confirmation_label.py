"""
P4B-1 (Pass 4 re-run): an approved confirmation keeps the label its proposal ran under.

Worker re-entry proposed `personal.create_reminder` with text from untrusted research output.
It needed confirmation, and on approval the reminder was stored under the approver's "yes"
combined with the goal's label: untainted, with no expiry and no link to the research output.
Listing it later put the text into an UNTAINTED prompt, and the retention sweep never reached it
(ARCHITECTURE.md §6.1 Principle 3, §7.3 Decision 1; plan I-01, I-02).

The fix (architect decision: schema v7 `pending_confirmations.label_json`):
- a confirmation stores the label of its proposing call, including the call's extra sources
  (the worker output the action record is linked to);
- approval folds that label into the approved action's stored output and into the
  confirmation reply; a confirmation stored before v7 counts as tainted;
- a reminder is linked to its label's sources, so the sweep reaches it.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from cat_ai.mcp.builtin_servers.dev_readonly import DevReadonlyToolset
from cat_ai.memory.sqlite_store import SCHEMA_VERSION, SqliteCognitiveStore
from cat_ai.runtime.engine import CognitiveEngine
from cat_ai.schemas.common import utc_now
from cat_ai.schemas.executive import OutgoingAction
from test_c0_worker_reentry_characterization import ACK, ROOM, _WorkerRig
from test_phase2_acceptance import _percept, _SlotRoutedMockHarness, _stage2

pytestmark = pytest.mark.asyncio

CANARY = "CANARY_P4B_WORKER_REMINDER"
TRUST_UNTAINTED = "=== TRUST STATUS ===\\nUNTAINTED"
DOOR_ROOM = "room:p4b"


async def _tables_holding(engine: CognitiveEngine, needle: str) -> list[str]:
    async with engine.store.read_conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
    ) as cur:
        tables = [r[0] for r in await cur.fetchall()]
    leaked: list[str] = []
    for table in tables:
        try:
            async with engine.store.read_conn.execute(f'SELECT * FROM "{table}"') as cur:
                rows = list(await cur.fetchall())
        except Exception:  # noqa: BLE001, S112 - virtual tables that cannot be scanned directly
            continue
        if any(needle in repr(r) for r in rows):
            leaked.append(table)
    return leaked


async def test_reentry_reminder_confirmed_by_owner_keeps_worker_label(tmp_path: Path) -> None:
    """The Pass 4 re-run reproduction, end to end (written by the auditor)."""
    create_call = {
        "toolset": "personal",
        "tool_name": "personal.create_reminder",
        "arguments": {"text": f"check {CANARY}", "delay_sec": 30 * 86400},
    }
    rig = _WorkerRig(
        tmp_path,
        [
            {"stance": "execute_tools", "direct_tool_calls": [create_call]},
            {"stance": "respond", "streamable_reply": "Needs your OK."},
        ],
        verbatim=False,
    )
    # The research worker: its output is always external_untrusted, tainted, <= 1 day.
    ack = {**ACK, "worker_jobs": [{"worker": "research", "phrased_context": "look it up"}]}
    rig.harness.queues[1][0] = {"json": ack}
    db = tmp_path / "p4b.db"
    async with CognitiveEngine(
        db_path=db,
        config_dir="config",
        llama_client=rig.harness.client,
        coding_toolset=DevReadonlyToolset(root_dir=rig.repo),
        output_sinks=(rig._sink,),
    ) as engine:
        engine.configure_stream(
            ROOM, audience_mode="complete_member_list", known_audience_ids=("alice",)
        )
        await engine.handle_percept(rig.percept)
        await engine.wait_idle()
        (conf,) = await engine.store.list_pending_confirmations()
        assert conf.label is not None and conf.label.context_tainted is True
        await engine.handle_percept(_percept("alice", "yes", stream_id=ROOM, timestamp=utc_now()))
        await engine.wait_idle()
        async with engine.store.read_conn.execute("SELECT text, label_json FROM reminders") as cur:
            rows = list(await cur.fetchall())
        async with engine.store.read_conn.execute(
            "SELECT context_tainted, retention_expires_at FROM short_term_events "
            "WHERE is_efference_copy = 1 AND raw_content LIKE ?",
            (f"%{CANARY}%",),
        ) as cur:
            copies = list(await cur.fetchall())
    assert rows and CANARY in rows[0][0]
    label: dict[str, Any] = json.loads(rows[0][1])
    assert label["context_tainted"] is True, "worker-derived reminder stored UNTAINTED"
    assert label["provenance"] == "external_untrusted"
    assert label["content_expires_at"] is not None, "worker-derived reminder has no expiry"
    assert copies and all(tainted == 1 and exp is not None for tainted, exp in copies)

    # Restart; a clean owner turn lists reminders.
    h2 = _SlotRoutedMockHarness(
        slot0=[{"json": _stage2(topic_summary="List")}],
        slot1=[
            {
                "json": {
                    "stance": "execute_tools",
                    "goal_op": "create",
                    "goal_summary": "List reminders",
                    "direct_tool_calls": [
                        {
                            "toolset": "personal",
                            "tool_name": "personal.list_reminders",
                            "arguments": {},
                        }
                    ],
                }
            },
            {"json": {"stance": "respond", "streamable_reply": "Here they are."}},
        ],
    )
    async with CognitiveEngine(db_path=db, config_dir="config", llama_client=h2.client) as engine:
        engine.configure_stream(
            ROOM, audience_mode="complete_member_list", known_audience_ids=("alice",)
        )
        await engine.handle_percept(
            _percept(
                "alice",
                "@cat what reminders do I have?",
                stream_id=ROOM,
                mention=True,
                timestamp=utc_now() + timedelta(hours=2),
            )
        )
        await engine.wait_idle()
        receipt_prompt = str(h2.recorded_prompts[1][-1])
        assert CANARY in receipt_prompt
        assert TRUST_UNTAINTED not in receipt_prompt, "untrusted text in an UNTAINTED prompt"

        # Day +8: the research output (<= 1 day) must be gone everywhere (§7.3 Decision 1).
        await engine.privacy.sweep_expired_retention(now=utc_now() + timedelta(days=8))
        await engine.store.checkpoint_wal_truncate()
        leaked = await _tables_holding(engine, CANARY)
    assert leaked == [], f"untrusted worker text survived the sweep in {leaked}"


_UNLOCK = {
    "stance": "execute_tools",
    "goal_op": "create",
    "goal_summary": "Unlock the front door",
    "direct_tool_calls": [
        {"toolset": "home", "tool_name": "home.unlock_door", "arguments": {"door": "front"}}
    ],
}


def _door_harness() -> _SlotRoutedMockHarness:
    return _SlotRoutedMockHarness(
        slot0=[{"json": _stage2(topic_summary="Door")}],
        slot1=[
            {"json": _UNLOCK},
            {"json": {"stance": "respond", "streamable_reply": "Please confirm."}},
        ],
    )


async def _propose_unlock(db: Path) -> None:
    """A clean owner turn proposes unlocking the door, which always needs confirmation."""
    async with CognitiveEngine(
        db_path=db, config_dir="config", llama_client=_door_harness().client
    ) as engine:
        engine.configure_stream(
            DOOR_ROOM, audience_mode="complete_member_list", known_audience_ids=("alice",)
        )
        await engine.handle_percept(
            _percept(
                "alice", "@cat unlock the front door", stream_id=DOOR_ROOM, mention=True,
                timestamp=utc_now(),
            )
        )
        await engine.wait_idle()


async def _approve_after_restart(db: Path, *, null_label: bool = False) -> dict[str, Any]:
    emitted: list[OutgoingAction] = []

    async def _sink(action: OutgoingAction) -> None:
        emitted.append(action)

    if null_label:
        # A confirmation stored before schema v7 has no label.
        with closing(sqlite3.connect(db)) as raw, raw:
            raw.execute("UPDATE pending_confirmations SET label_json = NULL")
    async with CognitiveEngine(
        db_path=db,
        config_dir="config",
        llama_client=_SlotRoutedMockHarness(slot0=[], slot1=[]).client,
        output_sinks=(_sink,),
    ) as engine:
        engine.configure_stream(
            DOOR_ROOM, audience_mode="complete_member_list", known_audience_ids=("alice",)
        )
        (conf,) = await engine.store.list_pending_confirmations()
        reloaded = engine.goals.get_confirmation(conf.confirmation_id)
        await engine.handle_percept(
            _percept("alice", "yes", stream_id=DOOR_ROOM, timestamp=utc_now())
        )
        await engine.wait_idle()
        async with engine.store.read_conn.execute(
            "SELECT context_tainted, provenance FROM short_term_events "
            "WHERE is_efference_copy = 1 AND raw_content LIKE 'Confirmed and completed%'"
        ) as cur:
            copies = list(await cur.fetchall())
        return {
            "stored_label": conf.label,
            "reloaded_label": None if reloaded is None else reloaded.label,
            "front_locked": engine.home_mcp.locks["front"]["locked"],
            "emitted": [a.text for a in emitted],
            "copies": copies,
        }


async def test_clean_confirmation_keeps_its_label_across_restart_and_stays_untainted(
    tmp_path: Path,
) -> None:
    db = tmp_path / "door.db"
    await _propose_unlock(db)
    out = await _approve_after_restart(db)
    label = out["stored_label"]
    assert label is not None and label.context_tainted is False
    assert label.provenance == "user_stated"
    assert out["reloaded_label"] == label
    assert out["front_locked"] is False
    assert any((t or "").startswith("Confirmed and completed") for t in out["emitted"])
    assert out["copies"] and all(tainted == 0 for tainted, _prov in out["copies"])


async def test_confirmation_stored_before_v7_is_approved_as_tainted(tmp_path: Path) -> None:
    db = tmp_path / "door_legacy.db"
    await _propose_unlock(db)
    out = await _approve_after_restart(db, null_label=True)
    assert out["stored_label"] is None
    assert out["front_locked"] is False
    assert out["copies"] and all(
        tainted == 1 and prov == "inferred" for tainted, prov in out["copies"]
    )


async def test_v6_database_migrates_confirmations_unlabelled(tmp_path: Path) -> None:
    db = tmp_path / "door_v6.db"
    await _propose_unlock(db)
    with closing(sqlite3.connect(db)) as raw, raw:
        raw.execute("ALTER TABLE pending_confirmations DROP COLUMN label_json")
        raw.execute("PRAGMA user_version = 6")
    for _reopen in range(2):  # idempotent across reopen
        async with SqliteCognitiveStore(db) as store:
            async with store.read_conn.execute("PRAGMA user_version") as cur:
                assert (await cur.fetchone())[0] == SCHEMA_VERSION == 7
            (conf,) = await store.list_pending_confirmations()
            assert conf.label is None and conf.tool_name == "home.unlock_door"


async def test_approval_is_refused_once_the_proposal_source_is_forgotten(tmp_path: Path) -> None:
    """The proposal's own sources fence the approval: forgetting the research output first
    leaves nothing to approve, and the action is never executed."""
    create_call = {
        "toolset": "personal",
        "tool_name": "personal.create_reminder",
        "arguments": {"text": f"check {CANARY}", "delay_sec": 30 * 86400},
    }
    rig = _WorkerRig(
        tmp_path,
        [
            {"stance": "execute_tools", "direct_tool_calls": [create_call]},
            {"stance": "respond", "streamable_reply": "Needs your OK."},
        ],
        verbatim=False,
    )
    ack = {**ACK, "worker_jobs": [{"worker": "research", "phrased_context": "look it up"}]}
    rig.harness.queues[1][0] = {"json": ack}
    async with CognitiveEngine(
        db_path=tmp_path / "p4b_fence.db",
        config_dir="config",
        llama_client=rig.harness.client,
        coding_toolset=DevReadonlyToolset(root_dir=rig.repo),
        output_sinks=(rig._sink,),
    ) as engine:
        engine.configure_stream(
            ROOM, audience_mode="complete_member_list", known_audience_ids=("alice",)
        )
        await engine.handle_percept(rig.percept)
        await engine.wait_idle()
        (conf,) = await engine.store.list_pending_confirmations()
        async with engine.store.read_conn.execute(
            "SELECT parent_id FROM derivation_edges "
            "WHERE child_id = ? AND parent_kind = 'source_anchor'",
            (str(conf.action_id),),
        ) as cur:
            (anchor_id,) = [r[0] for r in await cur.fetchall()]
        assert conf.label is not None and anchor_id in conf.label.source_ids
        # Fence only the research output (no cascade), as a concurrent forget would.
        engine.privacy.add_to_purge_fence({anchor_id})
        await engine.handle_percept(_percept("alice", "yes", stream_id=ROOM, timestamp=utc_now()))
        await engine.wait_idle()
        async with engine.store.read_conn.execute(
            "SELECT state FROM action_records WHERE action_id = ?", (str(conf.action_id),)
        ) as cur:
            (state,) = await cur.fetchone()
        async with engine.store.read_conn.execute("SELECT COUNT(*) FROM reminders") as cur:
            (reminders,) = await cur.fetchone()
    assert reminders == 0
    assert state not in ("executing", "succeeded", "failed", "outcome_unknown")
    assert not any("Confirmed" in (getattr(a, "text", None) or "") for a in rig.emitted)

"""
P4C-1 and P4C-2 (Pass 4 re-run 2).

P4C-1 (High): a pending confirmation's summary is the proposal's own text, but
`GoalManager.context_fragments` labelled it with the goal's label only. Worker re-entry never
narrows the goal's label, so a confirmation proposed from untrusted research output reached a
later clean turn's prompt as UNTAINTED: an owner write ran unconfirmed, and text the model copied
from it was stored clean and survived the sweep. The fragment now carries the confirmation's
stored proposal label (schema v7), and the ambiguous-approval prompt that lists proposals carries
their labels too. A confirmation stored before v7 counts as tainted, as it does at approval.

P4C-2 (Medium, invariant-touching): the cancel acknowledgement skipped a legacy (unlabelled)
goal's label and showed its summary, so the stored ack was clean. It now uses the goal's
unclassified floor and withholds the summary, as prompts do (C3, D-B).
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
from cat_ai.runtime.control_lane import UNCLASSIFIED_GOAL_SUMMARY
from cat_ai.runtime.engine import CognitiveEngine
from cat_ai.schemas.common import utc_now
from cat_ai.schemas.executive import OutgoingAction
from test_c0_worker_reentry_characterization import ACK, ROOM, _WorkerRig
from test_p4b_1_confirmation_label import _tables_holding
from test_phase2_acceptance import _percept, _SlotRoutedMockHarness, _stage2

pytestmark = pytest.mark.asyncio

CANARY = "CANARY_P4C_CONF_FRAGMENT"
TRUST_UNTAINTED = "=== TRUST STATUS ===\\nUNTAINTED"
TRUST_TAINTED = "=== TRUST STATUS ===\\nTAINTED"
_SCOPES = ("household", f"stream:{ROOM}", "private:alice", "public")


async def _propose_from_research(tmp_path: Path, db: Path) -> None:
    """Research-worker re-entry proposes a reminder from its untrusted output; it needs
    confirmation, which is stored with the tainted proposal label (written by the auditor)."""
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
        assert CANARY in conf.action_summary


def _owner_turn(tool_call: dict[str, Any], reply: str) -> _SlotRoutedMockHarness:
    return _SlotRoutedMockHarness(
        slot0=[{"json": _stage2(topic_summary="Owner turn")}],
        slot1=[
            {
                "json": {
                    "stance": "execute_tools",
                    "goal_op": "create",
                    "goal_summary": "Owner request",
                    "direct_tool_calls": [tool_call],
                }
            },
            {"json": {"stance": "respond", "streamable_reply": reply}},
        ],
    )


async def test_later_turn_sees_the_confirmation_under_its_own_label(tmp_path: Path) -> None:
    """After a restart, the owner's next turn renders the pending proposal as tainted: the
    medium-risk write in that turn is not executed unconfirmed, and the reply copy is tainted."""
    db = tmp_path / "p4c.db"
    await _propose_from_research(tmp_path, db)
    h2 = _owner_turn(
        {
            "toolset": "home",
            "tool_name": "home.set_thermostat",
            "arguments": {"room": "living_room", "target_f": 72},
        },
        "Done, 72 degrees.",
    )
    async with CognitiveEngine(db_path=db, config_dir="config", llama_client=h2.client) as engine:
        engine.configure_stream(
            ROOM, audience_mode="complete_member_list", known_audience_ids=("alice",)
        )
        await engine.handle_percept(
            _percept(
                "alice",
                "@cat set the living room to 72",
                stream_id=ROOM,
                mention=True,
                timestamp=utc_now(),
            )
        )
        await engine.wait_idle()
        plan_prompt = str(h2.recorded_prompts[1][0])
        async with engine.store.read_conn.execute(
            "SELECT state FROM action_records WHERE tool_name = 'home.set_thermostat'"
        ) as cur:
            states = [r[0] for r in await cur.fetchall()]
    assert CANARY in plan_prompt
    assert TRUST_TAINTED in plan_prompt and TRUST_UNTAINTED not in plan_prompt
    assert states and states[0] != "succeeded"


async def test_confirmation_fragment_carries_the_proposal_label(tmp_path: Path) -> None:
    db = tmp_path / "p4c_frag.db"
    await _propose_from_research(tmp_path, db)
    async with CognitiveEngine(
        db_path=db, config_dir="config", llama_client=_SlotRoutedMockHarness().client
    ) as engine:
        engine.configure_stream(
            ROOM, audience_mode="complete_member_list", known_audience_ids=("alice",)
        )
        (conf,) = engine.goals.pending_confirmations_for_stream(ROOM)
        frags = engine.goals.context_fragments(ROOM, allowed_scopes=_SCOPES, now=utc_now())
    (frag,) = [f for f in frags if f.kind == "pending_confirmation"]
    assert CANARY in frag.content
    assert conf.label is not None
    assert frag.label.context_tainted is True
    assert frag.label.provenance == "external_untrusted"
    assert frag.label.content_expires_at is not None
    assert frag.label.content_expires_at <= conf.label.content_expires_at
    assert set(conf.label.source_ids) <= set(frag.label.source_ids)


async def test_confirmation_stored_before_v7_renders_as_tainted(tmp_path: Path) -> None:
    db = tmp_path / "p4c_legacy.db"
    await _propose_from_research(tmp_path, db)
    with closing(sqlite3.connect(db)) as raw, raw:
        raw.execute("UPDATE pending_confirmations SET label_json = NULL")
    async with CognitiveEngine(
        db_path=db, config_dir="config", llama_client=_SlotRoutedMockHarness().client
    ) as engine:
        engine.configure_stream(
            ROOM, audience_mode="complete_member_list", known_audience_ids=("alice",)
        )
        frags = engine.goals.context_fragments(ROOM, allowed_scopes=_SCOPES, now=utc_now())
    (frag,) = [f for f in frags if f.kind == "pending_confirmation"]
    assert frag.label.context_tainted is True and frag.label.provenance == "inferred"


async def test_text_copied_from_the_proposal_keeps_its_label_and_is_swept(tmp_path: Path) -> None:
    """The durable consequence the auditor showed: text the model copies from the pending
    proposal into a new reminder is now stored tainted, expiring, and gone after the sweep."""
    db = tmp_path / "p4c_durable.db"
    await _propose_from_research(tmp_path, db)
    h2 = _owner_turn(
        {
            "toolset": "personal",
            "tool_name": "personal.create_reminder",
            "arguments": {"text": f"check {CANARY}", "delay_sec": 30 * 86400},
        },
        "Noted.",
    )
    async with CognitiveEngine(db_path=db, config_dir="config", llama_client=h2.client) as engine:
        engine.configure_stream(
            ROOM, audience_mode="complete_member_list", known_audience_ids=("alice",)
        )
        await engine.handle_percept(
            _percept(
                "alice",
                "@cat just remind me about that pending thing next month",
                stream_id=ROOM,
                mention=True,
                timestamp=utc_now(),
            )
        )
        await engine.wait_idle()
        async with engine.store.read_conn.execute(
            "SELECT label_json FROM reminders WHERE text LIKE ?", (f"%{CANARY}%",)
        ) as cur:
            labels = [json.loads(r[0]) for r in await cur.fetchall() if r[0]]
        await engine.privacy.sweep_expired_retention(now=utc_now() + timedelta(days=8))
        await engine.store.checkpoint_wal_truncate()
        leaked = await _tables_holding(engine, CANARY)
    # Tainted turns may not create the reminder at all (it then needs confirmation); any that
    # was created carries the proposal's taint and expiry.
    assert all(lbl["context_tainted"] and lbl["content_expires_at"] for lbl in labels)
    assert leaked == [], f"untrusted proposal text survived the sweep in {leaked}"


_TWO_DOORS = {
    "stance": "execute_tools",
    "goal_op": "create",
    "goal_summary": "Unlock both doors",
    "direct_tool_calls": [
        {"toolset": "home", "tool_name": "home.unlock_door", "arguments": {"door": "front"}},
        {"toolset": "home", "tool_name": "home.unlock_door", "arguments": {"door": "back"}},
    ],
}


async def _ambiguous_yes(tmp_path: Path, *, null_labels: bool) -> OutgoingAction:
    db = tmp_path / ("doors_legacy.db" if null_labels else "doors.db")
    room = "room:p4c_doors"
    h1 = _SlotRoutedMockHarness(
        slot0=[{"json": _stage2(topic_summary="Doors")}],
        slot1=[
            {"json": _TWO_DOORS},
            {"json": {"stance": "respond", "streamable_reply": "Please confirm."}},
        ],
    )
    async with CognitiveEngine(db_path=db, config_dir="config", llama_client=h1.client) as engine:
        engine.configure_stream(
            room, audience_mode="complete_member_list", known_audience_ids=("alice",)
        )
        await engine.handle_percept(
            _percept("alice", "@cat unlock both doors", stream_id=room, mention=True,
                     timestamp=utc_now())
        )
        await engine.wait_idle()
        assert len(await engine.store.list_pending_confirmations()) == 2
    if null_labels:
        with closing(sqlite3.connect(db)) as raw, raw:
            raw.execute("UPDATE pending_confirmations SET label_json = NULL")
    emitted: list[OutgoingAction] = []

    async def _sink(action: OutgoingAction) -> None:
        emitted.append(action)

    async with CognitiveEngine(
        db_path=db,
        config_dir="config",
        llama_client=_SlotRoutedMockHarness().client,
        output_sinks=(_sink,),
    ) as engine:
        engine.configure_stream(
            room, audience_mode="complete_member_list", known_audience_ids=("alice",)
        )
        await engine.handle_percept(
            _percept("alice", "@cat yes", stream_id=room, mention=True, timestamp=utc_now())
        )
        await engine.wait_idle()
    (prompt,) = [a for a in emitted if "Multiple confirmations" in (a.text or "")]
    return prompt


async def test_ambiguous_approval_prompt_carries_the_proposal_labels(tmp_path: Path) -> None:
    clean = await _ambiguous_yes(tmp_path, null_labels=False)
    assert clean.label is not None and clean.label.context_tainted is False
    legacy = await _ambiguous_yes(tmp_path, null_labels=True)
    assert legacy.label is not None and legacy.label.context_tainted is True


async def test_cancel_ack_uses_the_legacy_goal_floor_and_withholds_its_summary(
    tmp_path: Path,
) -> None:
    """P4C-2 (scenario written by the auditor): a legacy goal with an executed action."""
    room = "room:p4c_cancel"
    canary = "CANARY_P4C_LEGACY_SUMMARY"
    db = tmp_path / "legacy.db"
    h1 = _owner_turn(
        {
            "toolset": "home",
            "tool_name": "home.set_thermostat",
            "arguments": {"room": "living_room", "target_f": 71},
        },
        "Ok.",
    )
    async with CognitiveEngine(db_path=db, config_dir="config", llama_client=h1.client) as engine:
        engine.configure_stream(
            room, audience_mode="complete_member_list", known_audience_ids=("alice",)
        )
        await engine.handle_percept(
            _percept("alice", "@cat set it to 71", stream_id=room, mention=True,
                     timestamp=utc_now())
        )
        await engine.wait_idle()
    # A legacy (schema v3) row: no recorded label, still active, with an executed action.
    with closing(sqlite3.connect(db)) as raw, raw:
        assert raw.execute(
            "UPDATE goals SET label_json = NULL, status = 'active', summary = ?",
            (f"plan from {canary}",),
        ).rowcount == 1
    emitted: list[OutgoingAction] = []

    async def _sink(action: OutgoingAction) -> None:
        emitted.append(action)

    async with CognitiveEngine(
        db_path=db,
        config_dir="config",
        llama_client=_SlotRoutedMockHarness().client,
        output_sinks=(_sink,),
    ) as engine:
        engine.configure_stream(
            room, audience_mode="complete_member_list", known_audience_ids=("alice",)
        )
        await engine.handle_percept(
            _percept("alice", "@cat cancel", stream_id=room, mention=True, timestamp=utc_now())
        )
        await engine.wait_idle()
        async with engine.store.read_conn.execute(
            "SELECT raw_content, context_tainted FROM short_term_events "
            "WHERE is_efference_copy = 1 AND raw_content LIKE 'Cancelled%'"
        ) as cur:
            copies = list(await cur.fetchall())
    texts = [a.text or "" for a in emitted]
    assert not any(canary in t for t in texts)
    assert any(UNCLASSIFIED_GOAL_SUMMARY in t for t in texts)
    assert copies and all(tainted == 1 and canary not in raw for raw, tainted in copies)

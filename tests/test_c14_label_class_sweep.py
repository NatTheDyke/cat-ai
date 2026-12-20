"""
C14 label-class sweep (after Pass 4 re-run 3): the remaining places where stored content could
take a scope or label broader or cleaner than its source.

- A watch item's recorded scope (which routes it) follows its label, so a watch proposed from
  a private recall is private to its owner.
- An unlabelled (legacy) watch item counts as unclassified: tainted and inferred (I-01).
- A due reminder recovered from SQLite on playback resume keeps the label it was created
  under (the P4-1 gap on that path).
- The worker anchor recorded during re-entry takes the turn's label scope, not the goal's.
"""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path

import pytest

from cat_ai.mcp.builtin_servers.dev_readonly import DevReadonlyToolset
from cat_ai.runtime.engine import CognitiveEngine
from cat_ai.schemas.common import (
    CapturePolicy,
    InformationLabel,
    ReminderDeliveryState,
    utc_now,
)
from cat_ai.schemas.executive import OutgoingAction
from cat_ai.schemas.state import WatchItem
from cat_ai.security.context_assembler import label_from_watch_item
from test_p4d_1_reminder_visibility import CANARY as REENTRY_CANARY
from test_p4d_1_reminder_visibility import ROOM as REENTRY_ROOM
from test_p4d_1_reminder_visibility import _harness as _reentry_harness
from test_phase2_acceptance import _percept, _SlotRoutedMockHarness, _stage2

pytestmark = pytest.mark.asyncio

ROOM = "chan:sweep"
CANARY = "CANARYPRIVATEWATCH"


async def _private_belief(engine: CognitiveEngine, text: str, *, expires: bool) -> None:
    t = utc_now() - timedelta(days=1)
    await engine.store.upsert_belief_assertion(
        assertion_id=f"b-{text[:12]}",
        subject_key="alice_appointment",
        predicate="appointment",
        object_value=f"oncology appointment friday {text}",
        provenance="user_stated",
        visibility_scope="private:alice",
        content_expires_at=(utc_now() + timedelta(days=1)) if expires else None,
        source_event_time=t,
        recorded_at=t,
        context_tainted=False,
    )


async def test_watch_from_a_private_recall_is_private_to_its_owner(tmp_path: Path) -> None:
    t0 = utc_now() - timedelta(minutes=5)
    harness = _SlotRoutedMockHarness(
        slot0=[
            {"json": _stage2(topic_summary="Appointment", memory_queries=["appointment"])},
        ],
        slot1=[
            {
                "assert_prompt_contains": CANARY,
                "json": {
                    "stance": "respond",
                    "streamable_reply": "I'll keep an eye out.",
                    "goal_op": "create",
                    "goal_summary": "Watch appointment",
                    "memory_proposals": [
                        {
                            "kind": "watch_item",
                            "subject": "alice",
                            "predicate": "appointment",
                            "value": f"alert when {CANARY} oncology comes up",
                        }
                    ],
                },
            },
        ],
    )
    async with CognitiveEngine(
        db_path=tmp_path / "w.db", config_dir="config", llama_client=harness.client
    ) as engine:
        engine.configure_stream(
            ROOM, audience_mode="complete_member_list", known_audience_ids=("alice",)
        )
        await _private_belief(engine, CANARY, expires=False)
        await engine.handle_percept(
            _percept("alice", "@cat watch for my appointment coming up", stream_id=ROOM,
                     mention=True, timestamp=t0)
        )
        await engine.wait_idle()
        async with engine.store.read_conn.execute(
            "SELECT visibility_scope, delivery_policy, label_json FROM watch_items"
        ) as cur:
            ((scope, policy, label_json),) = list(await cur.fetchall())
    assert "private:alice" in json.loads(label_json)["visibility_constraints"]
    assert scope == "private:alice"
    assert policy == "private_dm_only"


async def test_unlabelled_watch_item_counts_as_unclassified() -> None:
    label = label_from_watch_item(
        WatchItem(
            owner_person_id="alice",
            visibility_scope="household",
            delivery_policy="current_stream",
            description="legacy watch",
        )
    )
    assert label.context_tainted is True
    assert label.provenance == "inferred"
    assert label.visibility_constraints == ("household",)


async def test_due_reminder_recovered_on_playback_resume_keeps_its_label(
    tmp_path: Path,
) -> None:
    expires = utc_now() + timedelta(hours=6)
    stored = InformationLabel(
        visibility_constraints=("private:alice",),
        capture_policy=CapturePolicy.NORMAL,
        provenance="external_untrusted",
        context_tainted=True,
        retention_class="derived",
        content_expires_at=expires,
        source_ids=(),
    )
    emitted: list[OutgoingAction] = []

    async def _sink(action: OutgoingAction) -> None:
        emitted.append(action)

    async with CognitiveEngine(
        db_path=tmp_path / "r.db",
        config_dir="config",
        llama_client=_SlotRoutedMockHarness().client,
        output_sinks=(_sink,),
    ) as engine:
        engine.configure_stream(
            ROOM, audience_mode="complete_member_list", known_audience_ids=("alice",)
        )
        out = await engine.personal_mcp.invoke(
            "personal.create_reminder",
            {"text": "check the research note", "delay_sec": 3600},
            caller_person_id="alice",
            stream_id=ROOM,
            visibility_scope="private:alice",
            caller_is_owner=True,
            label=stored,
        )
        rid = out["reminder_id"]
        # Due while playback was stopped, and recovered from SQLite (not held in RAM).
        assert await engine.store.claim_reminder_due(
            rid, expected_statuses=(ReminderDeliveryState.PENDING.value,)
        )
        engine.personal_mcp._reminders.pop(rid, None)
        engine.personal_mcp._due_reminders.pop(rid, None)
        assert await engine.resume_stream_playback(ROOM) == 1
        await engine.wait_idle()
    (delivered,) = [a for a in emitted if "check the research note" in (a.text or "")]
    assert delivered.label is not None
    assert delivered.label.provenance == "external_untrusted"
    assert delivered.label.context_tainted is True
    assert delivered.label.content_expires_at is not None
    assert delivered.label.content_expires_at <= expires


async def test_reentry_worker_anchor_takes_the_turn_label_scope(tmp_path: Path) -> None:
    """Re-entry after an expiring private recall records its worker anchor as private, not
    under the goal's channel scope (the P4D-1 scenario, with an expiring belief)."""
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    t0 = utc_now() - timedelta(minutes=5)
    async with CognitiveEngine(
        db_path=tmp_path / "a.db",
        config_dir="config",
        llama_client=_reentry_harness().client,
        coding_toolset=DevReadonlyToolset(root_dir=repo),
    ) as engine:
        engine.configure_stream(
            REENTRY_ROOM, audience_mode="complete_member_list", known_audience_ids=("alice",)
        )
        await _private_belief(engine, REENTRY_CANARY, expires=True)
        await engine.handle_percept(
            _percept("alice", "@cat when is my appointment", stream_id=REENTRY_ROOM,
                     mention=True, timestamp=t0)
        )
        await engine.wait_idle()
        await engine.handle_percept(
            _percept("alice", "@cat look at calc.py", stream_id=REENTRY_ROOM, mention=True,
                     timestamp=t0 + timedelta(seconds=30))
        )
        await engine.wait_idle()
        async with engine.store.read_conn.execute(
            "SELECT s.visibility_scope FROM source_anchors s "
            "JOIN derivation_edges d ON d.parent_id = s.source_id "
            "WHERE d.child_kind = 'cognitive_trace'"
        ) as cur:
            scopes = {r[0] for r in await cur.fetchall()}
    assert scopes == {"private:alice"}

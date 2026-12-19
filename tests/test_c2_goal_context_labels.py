"""
C2 / R-IF1: active-goal and pending-confirmation text is labelled context
(docs/phase2_runtime_refactor_plan.md §5.2, C2).

Goal summaries rendered into an Executive prompt enter the context assembler as labelled
`active_goal` fragments, so they are filtered at entry (audience, expiry, unclassifiable
labels) and their taint, expiry and lineage reach the prompt label, the trace and the
reply's efference copy. Durable commitments inherit a goal's label only when deterministic
validation shows the goal contributed.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from cat_ai.runtime.engine import CognitiveEngine
from cat_ai.schemas.common import CapturePolicy, InformationLabel, utc_now
from cat_ai.schemas.executive import OutgoingAction
from cat_ai.schemas.state import WatchItem
from test_phase2_acceptance import _gate, _percept, _SlotRoutedMockHarness, _stage2

pytestmark = pytest.mark.asyncio

STREAM = "room:living_room"


def _goal_label(
    *,
    tainted: bool,
    expires_at: datetime | None,
    source_id: str,
) -> InformationLabel:
    return InformationLabel(
        visibility_constraints=("household",),
        capture_policy=CapturePolicy.NORMAL,
        provenance="external_untrusted" if tainted else "user_stated",
        context_tainted=tainted,
        retention_class="derived",
        content_expires_at=expires_at,
        source_ids=(source_id,),
    )


async def _seed_goal(
    engine: CognitiveEngine,
    *,
    summary: str,
    label: InformationLabel | None,
    now: datetime,
) -> Any:
    return await engine.goals.create_goal(
        stream_id=STREAM,
        owner_person_id="alice",
        visibility_scope="household",
        visibility_constraints=("household",),
        summary=summary,
        label=label,
        ephemeral=True,
        now=now,
    )


async def _trace_payload(engine: CognitiveEngine, event_id: str, stage: str) -> dict[str, Any]:
    async with engine.store.read_conn.execute(
        "SELECT payload_json FROM cognitive_traces WHERE event_id = ? AND stage = ?",
        (event_id, stage),
    ) as cur:
        row = await cur.fetchone()
    assert row is not None, stage
    return dict(json.loads(row[0]))


async def test_tainted_goal_labels_prompt_trace_and_reply_efference(tmp_path: Path) -> None:
    canary = "CANARY_C2_TAINTED_GOAL"
    t0 = utc_now() - timedelta(minutes=5)
    expiry = t0 + timedelta(hours=6)
    harness = _SlotRoutedMockHarness(
        slot0=[{"json": _stage2(topic_summary="Greeting")}],
        slot1=[{"json": {"stance": "respond", "streamable_reply": "Hello there."}}],
    )
    async with CognitiveEngine(
        db_path=tmp_path / "c2_taint.db", config_dir="config", llama_client=harness.client
    ) as engine:
        await _seed_goal(
            engine,
            summary=f"Track {canary}",
            label=_goal_label(tainted=True, expires_at=expiry, source_id="ev_c2_untrusted_root"),
            now=t0,
        )
        p = _percept("alice", "@cat hello", mention=True, timestamp=t0 + timedelta(seconds=5))
        await engine.handle_percept(p)
        await engine.wait_idle()

        assert canary in harness.recorded_prompts[1][-1]
        plan = await _trace_payload(engine, str(p.percept_id), "executive_plan")
        assert plan["context_tainted"] is True

        reply = [
            t
            for t in engine.world_state.get_recent_turns(STREAM, now=t0 + timedelta(seconds=6))
            if t.is_efference_copy
        ]
        assert len(reply) == 1
        label = reply[0].effective_label
        assert label.context_tainted
        assert label.content_expires_at == expiry
        assert "ev_c2_untrusted_root" in label.source_ids


async def test_expired_goal_is_not_rendered_before_sweep(tmp_path: Path) -> None:
    canary = "CANARY_C2_EXPIRED_GOAL"
    t0 = utc_now() - timedelta(minutes=5)
    harness = _SlotRoutedMockHarness(
        slot0=[{"json": _stage2(topic_summary="Greeting")}],
        slot1=[{"json": {"stance": "respond", "streamable_reply": "Hi."}}],
    )
    async with CognitiveEngine(
        db_path=tmp_path / "c2_expired.db", config_dir="config", llama_client=harness.client
    ) as engine:
        goal = await _seed_goal(
            engine,
            summary=f"Track {canary}",
            label=_goal_label(
                tainted=False,
                expires_at=t0 + timedelta(seconds=2),
                source_id="ev_c2_short_lived",
            ),
            now=t0,
        )
        # The goal is still live in RAM (no sweep has run), but its content has expired.
        await engine.handle_percept(
            _percept("alice", "@cat hello", mention=True, timestamp=t0 + timedelta(seconds=10))
        )
        await engine.wait_idle()
        assert engine.goals.get_goal(goal.goal_id) is not None
        prompt = harness.recorded_prompts[1][-1]
        assert canary not in prompt
        assert "g1:" not in prompt


async def test_unlabelled_goal_keeps_handle_with_summary_withheld(tmp_path: Path) -> None:
    canary = "CANARY_C2_UNLABELLED_GOAL"
    t0 = utc_now() - timedelta(minutes=5)
    harness = _SlotRoutedMockHarness(
        slot0=[{"json": _stage2(topic_summary="Cancel request")}],
        slot1=[{"json": {"stance": "observe_only", "cancel_goal_handles": ["g1"]}}],
    )
    async with CognitiveEngine(
        db_path=tmp_path / "c2_unlabelled.db", config_dir="config", llama_client=harness.client
    ) as engine:
        goal = await _seed_goal(engine, summary=f"Track {canary}", label=None, now=t0)
        await engine.handle_percept(
            _percept(
                "alice", "@cat drop that quietly", mention=True, timestamp=t0 + timedelta(seconds=5)
            )
        )
        await engine.wait_idle()
        prompt = harness.recorded_prompts[1][-1]
        assert canary not in prompt
        assert "g1: [active]" in prompt and "summary withheld: unlabelled goal" in prompt
        # The handle still resolves, so the owner can cancel it.
        assert engine.goals.get_goal(goal.goal_id) is None


def _reminder_call(text: str) -> dict[str, Any]:
    return {
        "stance": "execute_tools",
        "goal_op": "create",
        "goal_summary": f"Reminder: {text}",
        "direct_tool_calls": [
            {
                "toolset": "personal",
                "tool_name": "personal.create_reminder",
                "arguments": {"text": text, "delay_sec": 300},
            }
        ],
    }


async def _created_goal_labels(
    engine: CognitiveEngine, monkeypatch: pytest.MonkeyPatch
) -> list[InformationLabel | None]:
    labels: list[InformationLabel | None] = []
    original = engine.goals.create_goal

    async def _recording(**kwargs: Any) -> Any:
        labels.append(kwargs.get("label"))
        return await original(**kwargs)

    monkeypatch.setattr(engine.goals, "create_goal", _recording)
    return labels


async def test_commitment_does_not_inherit_unrelated_tainted_goal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    t0 = utc_now() - timedelta(minutes=5)
    harness = _SlotRoutedMockHarness(
        slot0=[{"json": _stage2(topic_summary="Plant reminder")}],
        slot1=[
            {"json": _reminder_call("water the plants")},
            {"json": {"stance": "respond", "streamable_reply": "Reminder set."}},
        ],
    )
    async with CognitiveEngine(
        db_path=tmp_path / "c2_unrelated.db", config_dir="config", llama_client=harness.client
    ) as engine:
        await _seed_goal(
            engine,
            summary="Order CANARYWIDGET supplies",
            label=_goal_label(
                tainted=True,
                expires_at=t0 + timedelta(hours=6),
                source_id="ev_c2_untrusted_root",
            ),
            now=t0,
        )
        labels = await _created_goal_labels(engine, monkeypatch)
        await engine.handle_percept(
            _percept(
                "alice",
                "@cat remind me to water the plants in 5 minutes",
                mention=True,
                timestamp=t0 + timedelta(seconds=5),
            )
        )
        await engine.wait_idle()
        assert len(labels) == 1 and labels[0] is not None
        assert not labels[0].context_tainted
        assert labels[0].content_expires_at is None
        assert "ev_c2_untrusted_root" not in labels[0].source_ids
        # The receipt prompt still shows the tainted goal, so that call is labelled tainted.
        assert "TAINTED (" in harness.recorded_prompts[1][-1]


async def test_commitment_copying_goal_text_inherits_its_label(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    t0 = utc_now() - timedelta(minutes=5)
    harness = _SlotRoutedMockHarness(
        slot0=[{"json": _stage2(topic_summary="Supply reminder")}],
        slot1=[
            {"json": _reminder_call("order canarywidget supplies")},
            {"json": {"stance": "respond", "streamable_reply": "Reminder set."}},
        ],
    )
    async with CognitiveEngine(
        db_path=tmp_path / "c2_copied.db", config_dir="config", llama_client=harness.client
    ) as engine:
        expiry = t0 + timedelta(hours=6)
        await _seed_goal(
            engine,
            summary="Order CANARYWIDGET supplies",
            label=_goal_label(tainted=True, expires_at=expiry, source_id="ev_c2_untrusted_root"),
            now=t0,
        )
        labels = await _created_goal_labels(engine, monkeypatch)
        await engine.handle_percept(
            _percept(
                "alice",
                "@cat remind me about that in 5 minutes",
                mention=True,
                timestamp=t0 + timedelta(seconds=5),
            )
        )
        await engine.wait_idle()
        assert len(labels) == 1 and labels[0] is not None
        assert labels[0].context_tainted
        assert labels[0].content_expires_at == expiry
        assert "ev_c2_untrusted_root" in labels[0].source_ids


async def test_worker_reentry_goal_block_is_labelled(tmp_path: Path) -> None:
    """Worker re-entry renders the stream's goal block; a tainted goal there labels the call."""
    from test_c0_worker_reentry_characterization import ROOM, _WorkerRig

    canary = "CANARY_C2_WORKER_GOAL"
    rig = _WorkerRig(tmp_path, [{"stance": "respond", "streamable_reply": "Done."}])
    rig.pause_worker()

    async def _seed(engine: CognitiveEngine) -> None:
        await engine.goals.create_goal(
            stream_id=ROOM,
            owner_person_id="alice",
            visibility_scope="household",
            visibility_constraints=("household",),
            summary=f"Track {canary}",
            label=_goal_label(
                tainted=True,
                expires_at=rig.t0 + timedelta(hours=6),
                source_id="ev_c2_worker_untrusted_root",
            ),
            ephemeral=True,
            now=rig.t0,
        )

    await rig.run(while_paused=_seed)
    reentry_prompt = rig.harness.recorded_prompts[1][-1]
    assert canary in reentry_prompt
    assert "TAINTED (" in reentry_prompt
    reply = [a for a in rig.emitted if a.text == "Done."]
    assert len(reply) == 1
    assert reply[0].label is not None and reply[0].label.context_tainted
    assert "ev_c2_worker_untrusted_root" in reply[0].label.source_ids


async def test_private_dm_nudge_goal_block_is_labelled(tmp_path: Path) -> None:
    """The private-watch DM nudge renders the DM stream's goals; their labels reach the nudge."""
    canary = "CANARY_C2_DM_GOAL"
    t0 = utc_now() - timedelta(minutes=5)
    harness = _SlotRoutedMockHarness(
        slot0=[_gate("E"), {"json": _stage2(topic_summary="Wednesday evening drinks plan")}],
        slot1=[
            {
                "assert_prompt_contains": "dm:alice",
                "json": {"stance": "respond", "streamable_reply": "Heads up about Wednesday."},
            }
        ],
    )
    emitted: list[OutgoingAction] = []

    async def _sink(action: OutgoingAction) -> None:
        emitted.append(action)

    async with CognitiveEngine(
        db_path=tmp_path / "c2_dm.db",
        config_dir="config",
        llama_client=harness.client,
        output_sinks=(_sink,),
    ) as engine:
        engine.configure_stream(STREAM, audience_mode="partial_unknown")
        engine.configure_stream("dm:alice", audience_mode="private_dm", known_audience_ids=("alice",))
        await engine.agenda.add_watch_item(
            WatchItem(
                owner_person_id="alice",
                visibility_scope="private:alice",
                delivery_policy="private_dm_only",
                description="Wednesday paper deadline conflict",
                match_hints=("wednesday", "evening"),
                cooldown_sec=300,
            )
        )
        await engine.goals.create_goal(
            stream_id="dm:alice",
            owner_person_id="alice",
            visibility_scope="private:alice",
            visibility_constraints=("private:alice",),
            summary=f"Track {canary}",
            label=InformationLabel(
                visibility_constraints=("private:alice",),
                capture_policy=CapturePolicy.NORMAL,
                provenance="external_untrusted",
                context_tainted=True,
                retention_class="derived",
                content_expires_at=t0 + timedelta(hours=6),
                source_ids=("ev_c2_dm_untrusted_root",),
            ),
            ephemeral=True,
            now=t0,
        )
        await engine.handle_percept(
            _percept(
                "alice",
                "Hey Bob, let's go out for drinks Wednesday evening!",
                timestamp=t0 + timedelta(seconds=5),
            )
        )
        await engine.wait_idle()
        assert canary in harness.recorded_prompts[1][-1]
        dm = [a for a in emitted if a.target_stream_id == "dm:alice"]
        assert len(dm) == 1
        assert dm[0].label is not None and dm[0].label.context_tainted
        assert "ev_c2_dm_untrusted_root" in dm[0].label.source_ids

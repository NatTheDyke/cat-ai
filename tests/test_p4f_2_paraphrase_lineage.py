"""
P4F-2 (Pass 4 re-run 5): a no-overlap paraphrase keeps the dependencies of what it paraphrased.

The ungrounded fallback (MEDIUM-2, P4E-1) widened an ungrounded commitment's label only by
content in view that was another speaker's, lower-trust, tainted or narrower. A paraphrase of a
clean, same-scope recall that the assistant had quoted back therefore kept neither its lineage
nor its expiry, and forgetting the fact left the paraphrase in a reminder or a goal summary
(acceptance matrix: "No-overlap paraphrase retains prior dependencies"; I-02, I-08).

Architect decision (December 20, 2026): everything in view is a possible source. An ungrounded
proposal combines the label of every window turn and goal in view; a goal summary that adds
words beyond the restricted context is kept only when nothing else is in view.
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from cat_ai.runtime.engine import CognitiveEngine
from cat_ai.schemas.common import (
    CapturePolicy,
    ContextBundle,
    ContextFragment,
    InformationLabel,
    PermissionTier,
    utc_now,
)
from cat_ai.schemas.executive import ExecuteToolsOutput
from cat_ai.security.commitment_labels import goal_summary_is_eligible, resolve_commitment_label
from cat_ai.state.world_state import WindowTurn
from test_phase2_acceptance import _percept, _SlotRoutedMockHarness, _stage2

pytestmark = pytest.mark.asyncio

ROOM = "chan:p4f2"
CANARY = "CANARYBOBSURGERYKNEE"
PARAPHRASE = "arrange post-op care"
BELIEF = "b-bob-surgery"


def _harness(*, reminder: bool) -> _SlotRoutedMockHarness:
    second: dict[str, Any] = (
        {
            "stance": "execute_tools",
            "goal_op": "create",
            "goal_summary": "Reminder",
            "direct_tool_calls": [
                {
                    "toolset": "personal",
                    "tool_name": "personal.create_reminder",
                    "arguments": {"text": PARAPHRASE, "delay_sec": 3600},
                }
            ],
        }
        if reminder
        else {
            "stance": "respond",
            "streamable_reply": "Noted.",
            "goal_op": "create",
            "goal_summary": PARAPHRASE,
        }
    )
    slot1: list[dict[str, Any]] = [
        {
            "assert_prompt_contains": CANARY,
            "json": {
                "stance": "respond",
                "streamable_reply": f"Bob mentioned: {CANARY}.",
                "goal_op": "create",
                "goal_summary": "Answer question",
            },
        },
        {"assert_prompt_contains": CANARY, "json": second},
    ]
    if reminder:
        slot1.append({"json": {"stance": "respond", "streamable_reply": "Reminder set."}})
    return _SlotRoutedMockHarness(
        slot0=[
            {"json": _stage2(topic_summary="Bob", memory_queries=["bob surgery"])},
            {"json": _stage2(topic_summary="Follow up")},
        ],
        slot1=slot1,
    )


async def _run(
    tmp_path: Path,
    *,
    reminder: bool,
    room: str = ROOM,
    mode: str = "complete_member_list",
    scope: str | None = None,
) -> dict[str, Any]:
    t0 = utc_now() - timedelta(minutes=5)
    async with CognitiveEngine(
        db_path=tmp_path / "lin.db",
        config_dir="config",
        llama_client=_harness(reminder=reminder).client,
    ) as engine:
        engine.configure_stream(room, audience_mode=mode, known_audience_ids=("alice",))
        # Bob's household fact, bounded by household LTM retention (Decision 1).
        await engine.store.upsert_belief_assertion(
            assertion_id=BELIEF,
            subject_key="bob_surgery",
            predicate="surgery",
            object_value=f"bob knee surgery {CANARY}",
            provenance="user_stated",
            visibility_scope=scope or f"stream:{room}",
            content_expires_at=t0 + timedelta(days=30),
            source_event_time=t0 - timedelta(days=335),
            recorded_at=t0 - timedelta(days=335),
            context_tainted=False,
        )
        await engine.handle_percept(
            _percept(
                "alice",
                "@cat what did bob say about his surgery",
                stream_id=room,
                mention=True,
                timestamp=t0,
            )
        )
        await engine.wait_idle()
        await engine.handle_percept(
            _percept(
                "alice",
                "@cat help me follow up on that",
                stream_id=room,
                mention=True,
                timestamp=t0 + timedelta(seconds=30),
            )
        )
        await engine.wait_idle()
        async with engine.store.read_conn.execute(
            "SELECT label_json FROM reminders WHERE text = ?", (PARAPHRASE,)
        ) as cur:
            rem_labels = [InformationLabel.model_validate_json(r[0]) for r in await cur.fetchall()]
        goal_labels = [
            g.label for g in engine.goals.active_goals_for_stream(room) if g.summary == PARAPHRASE
        ]
        # The fact is forgotten.
        await engine.privacy.purge_events([BELIEF])
        async with engine.store.read_conn.execute(
            "SELECT text FROM reminders WHERE text = ? AND tombstoned_at IS NULL", (PARAPHRASE,)
        ) as cur:
            rem_after = list(await cur.fetchall())
        async with engine.store.read_conn.execute(
            "SELECT summary FROM goals WHERE summary = ? AND tombstoned_at IS NULL",
            (PARAPHRASE,),
        ) as cur:
            goal_after = list(await cur.fetchall())
        async with engine.store.read_conn.execute(
            "SELECT raw_content FROM short_term_events WHERE raw_content LIKE ? "
            "AND tombstoned_at IS NULL",
            (f"%{CANARY}%",),
        ) as cur:
            efference_after = list(await cur.fetchall())
    return {
        "rem_labels": rem_labels,
        "goal_labels": goal_labels,
        "rem_after": rem_after,
        "goal_after": goal_after,
        "efference_after": efference_after,
    }


async def test_reminder_paraphrase_of_recalled_fact_keeps_its_lineage(tmp_path: Path) -> None:
    res = await _run(tmp_path, reminder=True)
    (label,) = res["rem_labels"]
    # The quoting reply itself is purged with the fact (it is linked).
    assert not res["efference_after"]
    assert BELIEF in label.source_ids, label
    assert not res["rem_after"], "the paraphrase survived the purge of the fact it came from"


async def test_goal_summary_paraphrase_of_recalled_fact_keeps_its_lineage(
    tmp_path: Path,
) -> None:
    res = await _run(tmp_path, reminder=False)
    assert not res["efference_after"]
    assert not res["goal_after"], res["goal_labels"]


async def test_household_fact_in_living_room_reminder_keeps_its_lineage(tmp_path: Path) -> None:
    """Same in a partial_unknown room: a household-scoped fact, household-scoped request."""
    res = await _run(
        tmp_path, reminder=True, room="room:p4f2", mode="partial_unknown", scope="household"
    )
    (label,) = res["rem_labels"]
    assert not res["efference_after"]
    assert BELIEF in label.source_ids, label
    assert not res["rem_after"]


def _clean(source: str, scope: str = "stream:c") -> InformationLabel:
    return InformationLabel(
        visibility_constraints=(scope,),
        capture_policy=CapturePolicy.NORMAL,
        provenance="user_stated",
        context_tainted=False,
        retention_class="raw",
        content_expires_at=None,
        source_ids=(source,),
    )


def _turn(event_id: str, content: str) -> WindowTurn:
    return WindowTurn(
        event_id=event_id,
        stream_id="c",
        speaker_person_id="alice",
        speaker_label="Alice",
        speaker_permission=PermissionTier.OWNER,
        identity_confidence=1.0,
        content=content,
        is_efference_copy=False,
        timestamp=utc_now(),
        label=_clean(event_id),
    )


_BUNDLE = ContextBundle(
    purpose="commitment",
    target_stream_id="c",
    fragments=(
        ContextFragment(fragment_id="req", kind="turn", content="remind me", label=_clean("req")),
    ),
    effective_label=_clean("req"),
)
_GOAL = ContextFragment(
    fragment_id="g1", kind="goal", content="knee surgery plans", label=_clean("g1")
)


async def test_ungrounded_proposal_takes_every_source_in_view() -> None:
    """Clean, same-scope, same-speaker content in view still lends its lineage."""
    out = ExecuteToolsOutput.model_validate(
        {
            "stance": "execute_tools",
            "direct_tool_calls": [
                {
                    "toolset": "personal",
                    "tool_name": "personal.create_reminder",
                    "arguments": {"text": PARAPHRASE},
                }
            ],
        }
    )
    label = resolve_commitment_label(
        out=out,
        commitment_bundle=_BUNDLE,
        admitted_window_turns=(_turn("t1", "unrelated small talk"),),
        speaker_person_id="alice",
        goal_fragments=(_GOAL,),
        has_durable_commitment=True,
    )
    assert {"req", "t1", "g1"} <= set(label.source_ids)


async def test_goal_summary_adding_words_needs_nothing_in_view() -> None:
    def _eligible(turns: tuple[WindowTurn, ...], goals: tuple[ContextFragment, ...]) -> bool:
        return goal_summary_is_eligible(
            PARAPHRASE,
            commitment_bundle=_BUNDLE,
            admitted_window_turns=turns,
            goal_fragments=goals,
            speaker_person_id="alice",
        )

    assert _eligible((), ())
    assert not _eligible((_turn("t1", "unrelated small talk"),), ())
    assert not _eligible((), (_GOAL,))
    # A summary that adds no words is always eligible.
    assert goal_summary_is_eligible(
        "remind me",
        commitment_bundle=_BUNDLE,
        admitted_window_turns=(_turn("t1", "x"),),
        goal_fragments=(_GOAL,),
        speaker_person_id="alice",
    )

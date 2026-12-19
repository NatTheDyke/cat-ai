"""
C2: durable commitment provenance (docs/phase2_runtime_refactor_plan.md C2, fourth bullet).

A goal summary is durable content: it is stored with the goal. Like tool arguments, it must be
formed in the authorized restricted context or deterministically validated against it, and a
fallback summary must come from eligible content. A NO_STORE or tainted turn in the broad
window must not be exempted merely because the summary's words differ from it.
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from cat_ai.runtime.engine import CognitiveEngine
from cat_ai.schemas.common import utc_now
from test_phase2_acceptance import _gate, _percept, _SlotRoutedMockHarness, _stage2

pytestmark = pytest.mark.asyncio

ROOM = "room:prov"
CANARY = "CANARYPARAPHRASE"


async def _disk_summaries(engine: CognitiveEngine) -> list[str]:
    async with engine.store.read_conn.execute(
        "SELECT summary FROM goals WHERE stream_id = ?", (ROOM,)
    ) as cur:
        return [str(r[0]) for r in await cur.fetchall()]


def _clean_goal_summaries(engine: CognitiveEngine) -> list[str]:
    """Summaries of live goals whose label claims neither taint nor NO_STORE."""
    out = []
    for g in engine.goals.active_goals_for_stream(ROOM):
        lbl = g.label
        if lbl is not None and not lbl.context_tainted and lbl.capture_policy.value == "normal":
            out.append(g.summary)
    return out


async def _bystander_then_owner(
    engine: CognitiveEngine, owner_text: str, *, t0: Any
) -> None:
    engine.configure_stream(ROOM, audience_mode="partial_unknown")
    await engine.handle_percept(
        _percept(
            None,
            "the surprise party for Dana is on Friday, keep it quiet",
            stream_id=ROOM,
            channel="mic_room",
            confidence=0.20,
            timestamp=t0,
        )
    )
    await engine.handle_percept(
        _percept(
            "alice",
            owner_text,
            stream_id=ROOM,
            mention=True,
            timestamp=t0 + timedelta(seconds=2),
        )
    )
    await engine.wait_idle()


async def test_goal_only_summary_paraphrasing_no_store_turn_is_not_persisted(
    tmp_path: Path,
) -> None:
    t0 = utc_now() - timedelta(minutes=5)
    harness = _SlotRoutedMockHarness(
        slot0=[_gate("S"), {"json": _stage2(topic_summary="Follow-up")}],
        slot1=[
            {
                "json": {
                    "stance": "clarify",
                    "streamable_reply": "Which part should I track?",
                    "goal_op": "create",
                    "goal_summary": f"Monitor {CANARY} celebration arrangements",
                }
            }
        ],
    )
    async with CognitiveEngine(
        db_path=tmp_path / "prov_a.db", config_dir="config", llama_client=harness.client
    ) as engine:
        await _bystander_then_owner(engine, "@cat keep track of that for me", t0=t0)
        assert harness.queues[1] == []
        assert len(engine.goals.active_goals_for_stream(ROOM)) == 1
        assert not any(CANARY in s for s in await _disk_summaries(engine))
        assert not any(CANARY in s for s in _clean_goal_summaries(engine))


async def test_goal_only_summary_paraphrasing_guest_turn_is_not_clean(tmp_path: Path) -> None:
    t0 = utc_now() - timedelta(minutes=5)
    harness = _SlotRoutedMockHarness(
        slot0=[
            {"json": _stage2(topic_summary="Guest chatter")},
            {"json": _stage2(topic_summary="Follow-up")},
        ],
        slot1=[
            {"json": {"stance": "observe_only"}},
            {
                "json": {
                    "stance": "clarify",
                    "streamable_reply": "Which part should I track?",
                    "goal_op": "create",
                    "goal_summary": f"Monitor {CANARY} celebration arrangements",
                }
            },
        ],
    )
    async with CognitiveEngine(
        db_path=tmp_path / "prov_b.db", config_dir="config", llama_client=harness.client
    ) as engine:
        engine.configure_stream(ROOM, audience_mode="partial_unknown")
        await engine.handle_percept(
            _percept(
                "charlie",
                "@cat the surprise party for Dana is on Friday",
                stream_id=ROOM,
                mention=True,
                timestamp=t0,
            )
        )
        await engine.handle_percept(
            _percept(
                "alice",
                "@cat keep track of that for me",
                stream_id=ROOM,
                mention=True,
                timestamp=t0 + timedelta(seconds=2),
            )
        )
        await engine.wait_idle()
        assert harness.queues[1] == []
        assert len(engine.goals.active_goals_for_stream(ROOM)) == 1
        assert not any(CANARY in s for s in _clean_goal_summaries(engine))


async def test_escalation_summary_is_not_carried_into_isolated_commitment(
    tmp_path: Path,
) -> None:
    durable_without_summary: dict[str, Any] = {
        "stance": "execute_tools",
        "goal_op": "create",
        "direct_tool_calls": [
            {
                "toolset": "personal",
                "tool_name": "personal.create_reminder",
                "arguments": {"text": "take vitamins", "delay_sec": 300},
            }
        ],
    }
    t0 = utc_now() - timedelta(minutes=5)
    harness = _SlotRoutedMockHarness(
        slot0=[_gate("S"), {"json": _stage2(topic_summary="Vitamin reminder")}],
        slot1=[
            {
                "json": {
                    "stance": "escalate_think",
                    "escalation_reason": "unsure",
                    "goal_summary": f"Vitamins and {CANARY} party",
                }
            },
            {"assert_prompt_contains": "Deeper pass requested", "json": durable_without_summary},
            {
                "assert_prompt_contains": "Restricted commitment pass",
                "json": durable_without_summary,
            },
            {"json": {"stance": "respond", "streamable_reply": "Reminder set."}},
        ],
    )
    async with CognitiveEngine(
        db_path=tmp_path / "prov_c.db", config_dir="config", llama_client=harness.client
    ) as engine:
        await _bystander_then_owner(
            engine, "@cat remind me to take vitamins in 5 minutes", t0=t0
        )
        assert harness.queues[1] == []
        assert not any(CANARY in s for s in await _disk_summaries(engine))

"""
C2 / R-IF2: measured efference propagation under decision D-G (horizon H = 8 turns with
lexical carry-over), docs/phase2_runtime_refactor_plan.md C2.

A restriction enters a conversation once, through a tainted, expiring goal rendered into the
first prompt; the goal is then completed, so later turns can only inherit the restriction
through earlier replies. Every exchange is one human turn plus one reply (two stream turns),
so with the restriction introduced at turn 1:

- replies 1-4 inherit it (turn numbers 1, 3, 5, 7 are within 8 turns of turn 1), including
  paraphrases that share no words with the reply that carried it (the R-IF2 case);
- reply 5 onwards does not, unless it repeats content tokens from the carrying reply, which
  reintroduces the restriction at that turn;
- the prompt itself stays tainted while any tainted reply is still in the 8-turn window
  (through exchange 8), which is what drives confirmation prompts for owner writes;
- each inheriting reply carries the goal's expiry, so it would be swept with it.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from cat_ai.runtime.engine import CognitiveEngine
from cat_ai.schemas.common import CapturePolicy, InformationLabel, utc_now
from test_phase2_acceptance import _percept, _SlotRoutedMockHarness, _stage2

pytestmark = pytest.mark.asyncio

STREAM = "room:living_room"
ROOT = "ev_dg_untrusted_root"

# Replies chosen to share no content tokens with one another.
REPLIES = [
    "You have one tracked item.",
    "Sunshine expected tomorrow afternoon.",
    "Remember hydration matters.",
    "Pancakes sound delicious.",
    "Jupiter appears brightly tonight.",
    "Violins practice Thursdays.",
    "Gardens bloom quickly.",
    "Owls hunt silently.",
]
LIGHT_CALL = {
    "stance": "execute_tools",
    "goal_op": "create",
    "goal_summary": "Kitchen light",
    "direct_tool_calls": [
        {
            "toolset": "home",
            "tool_name": "home.toggle_light",
            "arguments": {"room": "kitchen", "on": True},
        }
    ],
}


def _respond(text: str) -> dict[str, Any]:
    return {"json": {"stance": "respond", "streamable_reply": text}}


async def _run_conversation(
    tmp_path: Path, replies: list[str], *, write_after: bool = False
) -> tuple[CognitiveEngine, list[dict[str, Any]], datetime]:
    """One exchange per reply; with `write_after`, one more exchange requesting an owner write."""
    t0 = utc_now() - timedelta(minutes=30)
    expiry = t0 + timedelta(hours=6)
    slot1: list[dict[str, Any]] = [_respond(r) for r in replies]
    if write_after:
        slot1 += [{"json": LIGHT_CALL}, _respond("Switched.")]
    exchanges = len(replies) + (1 if write_after else 0)
    harness = _SlotRoutedMockHarness(
        slot0=[{"json": _stage2(topic_summary="Chat")} for _ in range(exchanges)],
        slot1=slot1,
    )
    engine = CognitiveEngine(
        db_path=tmp_path / "dg.db", config_dir="config", llama_client=harness.client
    )
    await engine.__aenter__()
    goal = await engine.goals.create_goal(
        stream_id=STREAM,
        owner_person_id="alice",
        visibility_scope="household",
        visibility_constraints=("household",),
        summary="Track an imported list",
        label=InformationLabel(
            visibility_constraints=("household",),
            capture_policy=CapturePolicy.NORMAL,
            provenance="external_untrusted",
            context_tainted=True,
            retention_class="derived",
            content_expires_at=expiry,
            source_ids=(ROOT,),
        ),
        ephemeral=True,
        now=t0,
    )
    rows: list[dict[str, Any]] = []
    for idx in range(exchanges):
        ts = t0 + timedelta(seconds=10 * (idx + 1))
        p = _percept("alice", f"@cat exchange {idx + 1}", mention=True, timestamp=ts)
        await engine.handle_percept(p)
        await engine.wait_idle()
        if idx == 0:
            # The goal leaves the prompt; from here on only replies can carry its restriction.
            await engine._goal_ops.update_goal_status(goal.goal_id, "completed")
        async with engine.store.read_conn.execute(
            "SELECT payload_json FROM cognitive_traces WHERE event_id = ? AND stage = ?",
            (str(p.percept_id), "executive_plan"),
        ) as cur:
            plan = await cur.fetchone()
        reply = [
            t
            for t in engine.world_state.get_recent_turns(STREAM, limit=40, now=ts)
            if t.is_efference_copy
        ][-1]
        rows.append(
            {
                "exchange": idx + 1,
                "prompt_tainted": bool(json.loads(plan[0])["context_tainted"]),
                "reply_tainted": reply.effective_label.context_tainted,
                "reply_expires": reply.effective_label.content_expires_at == expiry,
                "reply_root": ROOT in reply.effective_label.source_ids,
                "reply_seq": reply.seq,
            }
        )
    return engine, rows, expiry


async def test_dg_horizon_measured_propagation(tmp_path: Path) -> None:
    engine, rows, _ = await _run_conversation(tmp_path, REPLIES)
    try:
        inherited = [r["exchange"] for r in rows if r["reply_tainted"]]
        tainted_prompts = [r["exchange"] for r in rows if r["prompt_tainted"]]
        # Replies 1-4 inherit (paraphrases with no shared words included); 5+ are released.
        assert inherited == [1, 2, 3, 4]
        assert all(r["reply_expires"] and r["reply_root"] for r in rows if r["reply_tainted"])
        assert not any(r["reply_expires"] or r["reply_root"] for r in rows[4:])
        # The prompt stays tainted while reply 4 (turn 8) is in the 8-turn window.
        assert tainted_prompts == [1, 2, 3, 4, 5, 6, 7, 8]
        assert [r["reply_seq"] for r in rows] == [2 * i for i in range(1, len(rows) + 1)]
    finally:
        await engine.__aexit__(None, None, None)


async def _light_action_state(engine: CognitiveEngine) -> list[str]:
    async with engine.store.read_conn.execute(
        "SELECT state FROM action_records WHERE tool_name = 'home.toggle_light'"
    ) as cur:
        return [str(r[0]) for r in await cur.fetchall()]


@pytest.mark.parametrize(
    ("chat_exchanges", "expected_state"),
    [(7, "proposed"), (8, "succeeded")],
    ids=["write_at_exchange_8_tainted_prompt", "write_at_exchange_9_released"],
)
async def test_dg_confirmation_effect_of_carried_restriction(
    tmp_path: Path, chat_exchanges: int, expected_state: str
) -> None:
    """An owner write needs confirmation while a carried restriction taints the prompt."""
    engine, rows, expiry = await _run_conversation(
        tmp_path, REPLIES[:chat_exchanges], write_after=True
    )
    conversation_end = expiry - timedelta(hours=6) + timedelta(minutes=2)
    try:
        needs_confirmation = expected_state == "proposed"
        assert rows[-1]["prompt_tainted"] is needs_confirmation
        assert await _light_action_state(engine) == [expected_state]
        pending = engine.goals.pending_confirmations_for_stream(STREAM, now=conversation_end)
        assert len(pending) == (1 if needs_confirmation else 0)
    finally:
        await engine.__aexit__(None, None, None)


async def test_dg_verbatim_repetition_after_horizon_carries_restriction(tmp_path: Path) -> None:
    # Reply 5 repeats "Pancakes" from reply 4, which carried the restriction.
    replies = [*REPLIES[:4], "Pancakes again, honestly.", "Violins practice Thursdays."]
    engine, rows, _ = await _run_conversation(tmp_path, replies)
    try:
        assert [r["exchange"] for r in rows if r["reply_tainted"]] == [1, 2, 3, 4, 5, 6]
        assert all(r["reply_expires"] and r["reply_root"] for r in rows)
    finally:
        await engine.__aexit__(None, None, None)

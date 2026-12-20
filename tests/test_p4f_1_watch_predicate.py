"""
P4F-1 (Pass 4 re-run 5): a watch proposal's predicate is grounded as well as its value.

A watch item's stored description is `predicate: value`, but the MEDIUM-2 grounding check looked
only at the value. A predicate that paraphrased Alice's private recall (no shared words) skipped
the P4E-1 fallback, so the watch was stored under the channel label and its text reached Bob's
Stage 1/2 prompt once he joined.
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from cat_ai.runtime.engine import CognitiveEngine
from cat_ai.schemas.common import InformationLabel, utc_now
from cat_ai.schemas.executive import MemoryProposalSpec, RespondOutput
from cat_ai.security.commitment_labels import extract_content_tokens, has_ungrounded_durable_args
from test_phase2_acceptance import _percept, _SlotRoutedMockHarness, _stage2

pytestmark = pytest.mark.asyncio

ROOM = "chan:p4f1"
CANARY = "CANARYPRIVATEONCOLOGY"
PARAPHRASE = "prep for the hospital visit"


def _harness() -> _SlotRoutedMockHarness:
    return _SlotRoutedMockHarness(
        slot0=[
            {"json": _stage2(topic_summary="Appointment", memory_queries=["appointment"])},
            {"json": _stage2(topic_summary="Watch")},
            {"json": _stage2(topic_summary="Hello", matched_watch_indices=[0])},
        ],
        slot1=[
            {
                "assert_prompt_contains": CANARY,
                "json": {
                    "stance": "respond",
                    "streamable_reply": f"Your appointment note: {CANARY}.",
                    "goal_op": "create",
                    "goal_summary": "Answer question",
                },
            },
            {
                "assert_prompt_contains": CANARY,
                "json": {
                    "stance": "respond",
                    "streamable_reply": "Will do.",
                    "goal_op": "create",
                    "goal_summary": "Watch",
                    "memory_proposals": [
                        {
                            "kind": "watch_item",
                            "subject": "alice",
                            "predicate": PARAPHRASE,
                            "value": "package",
                        }
                    ],
                },
            },
            {"json": {"stance": "respond", "streamable_reply": "Hi Bob."}},
        ],
    )


async def _run(tmp_path: Path, *, private: bool) -> dict[str, Any]:
    t0 = utc_now() - timedelta(minutes=5)
    h = _harness()
    async with CognitiveEngine(
        db_path=tmp_path / "p4fw.db", config_dir="config", llama_client=h.client
    ) as engine:
        engine.configure_stream(
            ROOM, audience_mode="complete_member_list", known_audience_ids=("alice",)
        )
        await engine.store.upsert_belief_assertion(
            assertion_id="b-p4fw",
            subject_key="alice_appointment",
            predicate="appointment",
            object_value=f"oncology appointment friday {CANARY}",
            provenance="user_stated",
            visibility_scope="private:alice" if private else f"stream:{ROOM}",
            content_expires_at=None,
            source_event_time=t0 - timedelta(days=1),
            recorded_at=t0 - timedelta(days=1),
            context_tainted=False,
        )
        await engine.handle_percept(
            _percept(
                "alice", "@cat when is my appointment", stream_id=ROOM, mention=True, timestamp=t0
            )
        )
        await engine.wait_idle()
        await engine.handle_percept(
            _percept(
                "alice",
                "@cat tell me when the package arrives",
                stream_id=ROOM,
                mention=True,
                timestamp=t0 + timedelta(seconds=30),
            )
        )
        await engine.wait_idle()
        async with engine.store.read_conn.execute(
            "SELECT visibility_scope, delivery_policy, label_json, description FROM watch_items"
        ) as cur:
            watches = list(await cur.fetchall())
        n0 = len(h.recorded_prompts[0])
        n1 = len(h.recorded_prompts[1])
        engine.configure_stream(ROOM, known_audience_ids=("alice", "bob"))
        await engine.handle_percept(
            _percept(
                "bob",
                "@cat the package arrived",
                stream_id=ROOM,
                mention=True,
                timestamp=t0 + timedelta(seconds=60),
            )
        )
        await engine.wait_idle()
        bob_prompts = h.recorded_prompts[0][n0:] + h.recorded_prompts[1][n1:]
        bob_slot1 = h.recorded_prompts[1][n1:]
    return {"watches": watches, "bob_prompts": bob_prompts, "bob_slot1": bob_slot1}


async def test_watch_predicate_paraphrasing_private_recall_keeps_private_label(
    tmp_path: Path,
) -> None:
    res = await _run(tmp_path, private=True)
    ((scope, policy, label_json, desc),) = res["watches"]
    assert PARAPHRASE in desc
    label = InformationLabel.model_validate_json(label_json)
    # I-02: the watch text paraphrases Alice's private recall.
    assert "private:alice" in label.visibility_constraints, (scope, policy, label)
    assert scope == "private:alice"


async def test_watch_predicate_paraphrase_reaches_bobs_prompt(tmp_path: Path) -> None:
    """Once Bob joins, none of his turn's prompts carries Alice's private paraphrase."""
    res = await _run(tmp_path, private=True)
    leaked = [p for p in res["bob_prompts"] if PARAPHRASE in p]
    assert not leaked, f"{len(leaked)} of Bob's prompts contain the private paraphrase"


async def test_control_channel_recall_keeps_channel_scope(tmp_path: Path) -> None:
    res = await _run(tmp_path, private=False)
    ((scope, _policy, _label_json, _desc),) = res["watches"]
    assert scope == f"stream:{ROOM}"


async def test_bobs_executive_prompt_does_not_render_the_watch(tmp_path: Path) -> None:
    """Scope note: the Executive prompt does not render public watch text; the exposure was
    the Slot 0 perception (Stage 1/2 agenda) prompt of Bob's turn."""
    res = await _run(tmp_path, private=True)
    assert res["bob_slot1"], "Bob's turn reached the Executive"
    assert not any(PARAPHRASE in p for p in res["bob_slot1"])


async def test_grounding_checks_the_watch_predicate() -> None:
    bundle = "tell me when the package arrives"
    tokens = extract_content_tokens(bundle)

    def _watch(predicate: str) -> RespondOutput:
        return RespondOutput(
            stance="respond",
            streamable_reply="ok",
            memory_proposals=(
                MemoryProposalSpec(
                    kind="watch_item", subject="alice", predicate=predicate, value="package"
                ),
            ),
        )

    assert not has_ungrounded_durable_args(
        _watch("arrives"), bundle_text=bundle, bundle_tokens=tokens
    )
    assert has_ungrounded_durable_args(
        _watch(PARAPHRASE), bundle_text=bundle, bundle_tokens=tokens
    )

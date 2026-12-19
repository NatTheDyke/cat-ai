"""
C0 known-defect regressions (docs/phase2_runtime_refactor_plan.md §4, C0).

Each test asserts the CORRECT behavior. Open defects are marked `xfail(strict=True)`; the
fix commit named in each marker must remove it, and an unexpected pass fails the suite so a
fix can never land silently. Tests whose defect is fixed stay here as plain regressions
(L1-P3 and R-OUT1, fixed in C1; H1-P3 D1, D2 and D4 and R-ISO1, fixed in C2).
"""

from __future__ import annotations

import json
import time
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from cat_ai.bus.event_bus import CancelGoalSignal
from cat_ai.mcp.builtin_servers.dev_readonly import DevReadonlyToolset
from cat_ai.runtime.engine import CognitiveEngine
from cat_ai.schemas.common import (
    CapturePolicy,
    ContextBundle,
    InformationLabel,
    PermissionTier,
    utc_now,
)
from cat_ai.schemas.executive import OutgoingAction
from cat_ai.state.world_state import WindowTurn
from test_phase2_acceptance import (
    _gate,
    _live_db_wal_shm_bytes,
    _percept,
    _SlotRoutedMockHarness,
    _stage2,
)

pytestmark = pytest.mark.asyncio


async def _goal_rows(engine: CognitiveEngine, stream_id: str) -> list[tuple[str, str, str]]:
    async with engine.store.read_conn.execute(
        "SELECT goal_id, status, summary FROM goals WHERE stream_id = ? ORDER BY created_at",
        (stream_id,),
    ) as cur:
        return [(str(r[0]), str(r[1]), str(r[2])) for r in await cur.fetchall()]


# ---------------------------------------------------------------------------
# R-ISO1 (fixed in C2): the restricted commitment pass is dispatched by its own stance
# ---------------------------------------------------------------------------


async def test_r_iso1_restricted_pass_observe_only_creates_no_goal(tmp_path: Path) -> None:
    """
    Broad pass proposes a durable write while an unknown bystander's NO_STORE turn sits in the
    window, so the engine re-runs the Executive on the restricted commitment bundle. When that
    restricted pass decides `observe_only`, the engine must honor it exactly as it does for a
    Pass-1 `observe_only`: no GoalRecord, no tool call, no reply.
    """
    t0 = utc_now() - timedelta(minutes=5)
    harness = _SlotRoutedMockHarness(
        slot0=[
            _gate("S"),  # bystander ambient turn -> silent
            {"json": _stage2(topic_summary="Vitamin reminder")},
        ],
        slot1=[
            {  # broad pass: durable write proposal
                "json": {
                    "stance": "execute_tools",
                    "goal_op": "create",
                    "goal_summary": "Broad proposal",
                    "direct_tool_calls": [
                        {
                            "toolset": "personal",
                            "tool_name": "personal.create_reminder",
                            "arguments": {"text": "take vitamins", "delay_sec": 300},
                        }
                    ],
                }
            },
            {  # restricted commitment pass: decides to only observe
                "assert_prompt_contains": "Restricted commitment pass",
                "json": {"stance": "observe_only", "goal_summary": "RISO1_ORPHAN_SUMMARY"},
            },
        ],
    )
    emitted: list[OutgoingAction] = []

    async def _sink(action: OutgoingAction) -> None:
        emitted.append(action)

    async with CognitiveEngine(
        db_path=tmp_path / "r_iso1.db",
        config_dir="config",
        llama_client=harness.client,
        output_sinks=(_sink,),
    ) as engine:
        engine.configure_stream("room:iso", audience_mode="partial_unknown")
        await engine.handle_percept(
            _percept(
                None,
                "just passing through",
                stream_id="room:iso",
                channel="mic_room",
                confidence=0.20,
                timestamp=t0,
            )
        )
        await engine.handle_percept(
            _percept(
                "alice",
                "@cat remind me to take vitamins",
                stream_id="room:iso",
                mention=True,
                timestamp=t0 + timedelta(seconds=2),
            )
        )
        await engine.wait_idle()

        # Harness consumed both executive passes: the isolation path really ran.
        assert harness.queues[1] == []
        assert engine.goals.active_goals_for_stream("room:iso") == ()
        assert await _goal_rows(engine, "room:iso") == []
        assert all(a.target_stream_id != "room:iso" for a in emitted)


async def test_r_iso1_restricted_pass_escalate_defers_goal_creation(tmp_path: Path) -> None:
    """
    Restricted commitment pass returns `escalate_think`; the deeper pass then returns
    `observe_only`. Goal creation must stay deferred across escalation, so the turn must end
    with no GoalRecord at all (not a created-then-completed one).
    """
    t0 = utc_now() - timedelta(minutes=5)
    harness = _SlotRoutedMockHarness(
        slot0=[_gate("S"), {"json": _stage2(topic_summary="Vitamin reminder")}],
        slot1=[
            {
                "json": {
                    "stance": "execute_tools",
                    "goal_op": "create",
                    "goal_summary": "Broad proposal",
                    "direct_tool_calls": [
                        {
                            "toolset": "personal",
                            "tool_name": "personal.create_reminder",
                            "arguments": {"text": "take vitamins", "delay_sec": 300},
                        }
                    ],
                }
            },
            {
                "assert_prompt_contains": "Restricted commitment pass",
                "json": {"stance": "escalate_think", "escalation_reason": "unsure"},
            },
            {
                "assert_prompt_contains": "Deeper pass requested",
                "json": {"stance": "observe_only"},
            },
        ],
    )
    async with CognitiveEngine(
        db_path=tmp_path / "r_iso1b.db",
        config_dir="config",
        llama_client=harness.client,
    ) as engine:
        engine.configure_stream("room:iso", audience_mode="partial_unknown")
        await engine.handle_percept(
            _percept(
                None,
                "just passing through",
                stream_id="room:iso",
                channel="mic_room",
                confidence=0.20,
                timestamp=t0,
            )
        )
        await engine.handle_percept(
            _percept(
                "alice",
                "@cat remind me to take vitamins",
                stream_id="room:iso",
                mention=True,
                timestamp=t0 + timedelta(seconds=2),
            )
        )
        await engine.wait_idle()
        assert harness.queues[1] == []
        assert await _goal_rows(engine, "room:iso") == []


async def test_r_iso1_restricted_pass_after_think_escalation_observe_only_creates_no_goal(
    tmp_path: Path,
) -> None:
    """
    Second isolation site: Pass 1 escalates, the deeper pass proposes a durable write, and the
    restricted commitment pass then decides `observe_only`. The turn must end with no goal.
    """
    t0 = utc_now() - timedelta(minutes=5)
    durable = {
        "stance": "execute_tools",
        "goal_op": "create",
        "goal_summary": "Broad proposal",
        "direct_tool_calls": [
            {
                "toolset": "personal",
                "tool_name": "personal.create_reminder",
                "arguments": {"text": "take vitamins", "delay_sec": 300},
            }
        ],
    }
    harness = _SlotRoutedMockHarness(
        slot0=[_gate("S"), {"json": _stage2(topic_summary="Vitamin reminder")}],
        slot1=[
            {"json": {"stance": "escalate_think", "escalation_reason": "unsure"}},
            {"assert_prompt_contains": "Deeper pass requested", "json": durable},
            {
                "assert_prompt_contains": "Restricted commitment pass",
                "json": {"stance": "observe_only", "goal_summary": "RISO1_A2_ORPHAN"},
            },
        ],
    )
    emitted: list[OutgoingAction] = []

    async def _sink(action: OutgoingAction) -> None:
        emitted.append(action)

    async with CognitiveEngine(
        db_path=tmp_path / "r_iso1c.db",
        config_dir="config",
        llama_client=harness.client,
        output_sinks=(_sink,),
    ) as engine:
        engine.configure_stream("room:iso", audience_mode="partial_unknown")
        await engine.handle_percept(
            _percept(
                None,
                "just passing through",
                stream_id="room:iso",
                channel="mic_room",
                confidence=0.20,
                timestamp=t0,
            )
        )
        await engine.handle_percept(
            _percept(
                "alice",
                "@cat remind me to take vitamins",
                stream_id="room:iso",
                mention=True,
                timestamp=t0 + timedelta(seconds=2),
            )
        )
        await engine.wait_idle()
        assert harness.queues[1] == []
        assert await _goal_rows(engine, "room:iso") == []
        assert all(a.target_stream_id != "room:iso" for a in emitted)


# ---------------------------------------------------------------------------
# L1-P3 (fixed in C1): cancellation during the receipt trace must not emit a late reply
# ---------------------------------------------------------------------------


async def test_l1_p3_cancel_during_receipt_trace_emits_no_late_reply(tmp_path: Path) -> None:
    t0 = utc_now() - timedelta(minutes=5)
    harness = _SlotRoutedMockHarness(
        slot0=[{"json": _stage2(topic_summary="Thermostat change")}],
        slot1=[
            {
                "json": {
                    "stance": "execute_tools",
                    "goal_op": "create",
                    "goal_summary": "Set thermostat",
                    "direct_tool_calls": [
                        {
                            "toolset": "home",
                            "tool_name": "home.set_thermostat",
                            "arguments": {"room": "living_room", "target_f": 70},
                        }
                    ],
                }
            },
            {"json": {"stance": "respond", "streamable_reply": "L1P3_LATE_RECEIPT"}},
        ],
    )
    emitted: list[OutgoingAction] = []

    async def _sink(action: OutgoingAction) -> None:
        emitted.append(action)

    async with CognitiveEngine(
        db_path=tmp_path / "l1_p3.db",
        config_dir="config",
        llama_client=harness.client,
        output_sinks=(_sink,),
    ) as engine:
        engine.configure_stream(
            "room:l1", audience_mode="complete_member_list", known_audience_ids=("alice",)
        )
        cancelled: list[str] = []
        orig_record_trace = engine.store.record_trace

        async def _record_trace_then_cancel(**kwargs: Any) -> str | None:
            result = await orig_record_trace(**kwargs)
            if kwargs.get("stage") == "executive_receipt_reply":
                goal = engine.goals.active_goals_for_stream("room:l1")[0]
                cancelled.append(str(goal.goal_id))
                await engine.bus.publish_control(
                    CancelGoalSignal(
                        stream_id="room:l1",
                        speaker_person_id="alice",
                        cancel_scope="most_recent_owned",
                        target_goal_ids=(goal.goal_id,),
                    )
                )
            return result

        engine.store.record_trace = _record_trace_then_cancel  # type: ignore[method-assign]
        await engine.handle_percept(
            _percept(
                "alice",
                "@cat set the living room to 70",
                stream_id="room:l1",
                mention=True,
                timestamp=t0,
            )
        )
        await engine.wait_idle()

        assert len(cancelled) == 1, "receipt trace stage was not reached"
        assert engine.home_mcp.thermostats["living_room"]["target_f"] == 70
        assert all("L1P3_LATE_RECEIPT" not in (a.text or "") for a in emitted)
        assert [(gid, st) for gid, st, _ in await _goal_rows(engine, "room:l1")] == [
            (cancelled[0], "cancelled")
        ]


# ---------------------------------------------------------------------------
# R-OUT1 (fixed in C1): an audience change between adapter sinks stops the second sink
# ---------------------------------------------------------------------------


async def test_r_out1_roster_change_between_sinks_blocks_second_sink(tmp_path: Path) -> None:
    t0 = utc_now() - timedelta(minutes=5)
    harness = _SlotRoutedMockHarness(
        slot0=[{"json": _stage2(topic_summary="Private question")}],
        slot1=[{"json": {"stance": "respond", "streamable_reply": "ROUT1_PRIVATE_REPLY"}}],
    )
    first: list[OutgoingAction] = []
    second: list[OutgoingAction] = []
    engine_ref: list[CognitiveEngine] = []

    async def _sink_one(action: OutgoingAction) -> None:
        first.append(action)
        # A concurrent adapter event lands while this emission is in progress: Bob joins.
        engine_ref[0].configure_stream("room:out", known_audience_ids=("alice", "bob"))

    async def _sink_two(action: OutgoingAction) -> None:
        second.append(action)

    async with CognitiveEngine(
        db_path=tmp_path / "r_out1.db",
        config_dir="config",
        llama_client=harness.client,
        output_sinks=(_sink_one, _sink_two),
    ) as engine:
        engine_ref.append(engine)
        engine.configure_stream(
            "room:out", audience_mode="complete_member_list", known_audience_ids=("alice",)
        )
        rev_before = engine.world_state.get_audience_revision("room:out")
        await engine.handle_percept(
            _percept(
                "alice",
                "@cat what is on my private list?",
                stream_id="room:out",
                mention=True,
                timestamp=t0,
            )
        )
        await engine.wait_idle()

        assert len(first) == 1 and first[0].text == "ROUT1_PRIVATE_REPLY"
        assert engine.world_state.get_audience_revision("room:out") == rev_before + 1
        assert second == [], "second sink received content bound to an obsolete audience revision"


# ---------------------------------------------------------------------------
# R-IF1: tainted goal summary enters a clean-labelled executive prompt
# ---------------------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    reason=(
        "R-IF1: active_goals_block is rendered after the bundle label and taint are computed "
        "(engine.py:2406-2478); goal labels never reach the prompt label. Remove in C2."
    ),
)
async def test_r_if1_tainted_goal_summary_cannot_enter_clean_prompt(tmp_path: Path) -> None:
    canary = "CANARY_RIF1_GOAL"
    t0 = utc_now() - timedelta(minutes=5)
    harness = _SlotRoutedMockHarness(
        slot0=[
            {"json": _stage2(topic_summary="Low confidence request")},
            {"json": _stage2(topic_summary="Clean follow-up")},
        ],
        slot1=[
            {
                "json": {
                    "stance": "clarify",
                    "streamable_reply": "Which list?",
                    "goal_op": "create",
                    "goal_summary": f"Confirm task {canary}",
                }
            },
            {"json": {"stance": "respond", "streamable_reply": "All set."}},
        ],
    )
    async with CognitiveEngine(
        db_path=tmp_path / "r_if1.db",
        config_dir="config",
        llama_client=harness.client,
    ) as engine:
        engine.configure_stream("room:if1", audience_mode="partial_unknown")
        # Unverified speaker claiming to be Alice (below the 0.80 verified-identity floor).
        await engine.handle_percept(
            _percept(
                "alice",
                "@cat add this to my list",
                stream_id="room:if1",
                mention=True,
                confidence=0.78,
                timestamp=t0,
            )
        )
        tainted_goals = engine.goals.active_goals_for_stream("room:if1")
        assert len(tainted_goals) == 1
        assert tainted_goals[0].label is not None and tainted_goals[0].label.context_tainted

        # Age the low-confidence turn out of the 8-turn window so window taint cannot mask
        # the goal-block path.
        for idx in range(8):
            fid = f"ev_rif1_filler_{idx}"
            engine.world_state.record_turn(
                WindowTurn(
                    event_id=fid,
                    stream_id="room:if1",
                    speaker_person_id="alice",
                    speaker_label="Alice",
                    speaker_permission=PermissionTier.OWNER,
                    identity_confidence=1.0,
                    content=f"Unrelated filler turn {idx}",
                    is_efference_copy=False,
                    timestamp=t0 + timedelta(seconds=1 + idx),
                    label=InformationLabel(
                        visibility_constraints=("household",),
                        capture_policy=CapturePolicy.NORMAL,
                        provenance="user_stated",
                        context_tainted=False,
                        retention_class="raw",
                        content_expires_at=None,
                        source_ids=(fid,),
                    ),
                )
            )

        clean = _percept(
            "alice",
            "@cat thanks, that is everything",
            stream_id="room:if1",
            mention=True,
            confidence=1.0,
            timestamp=t0 + timedelta(seconds=20),
        )
        await engine.handle_percept(clean)
        await engine.wait_idle()

        prompt_had_canary = canary in harness.recorded_prompts[1][-1]
        async with engine.store.read_conn.execute(
            "SELECT payload_json FROM cognitive_traces WHERE event_id = ? AND stage = ?",
            (str(clean.percept_id), "executive_plan"),
        ) as cur:
            row = await cur.fetchone()
        assert row is not None
        trace_tainted = bool(json.loads(row[0])["context_tainted"])
        assert not (prompt_had_canary and not trace_tainted), (
            "tainted goal summary rendered into an executive prompt labelled context_tainted=False"
        )


# ---------------------------------------------------------------------------
# R-IF2: paraphrase without token overlap sheds a prior efference copy's restrictions
# ---------------------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    reason=(
        "R-IF2: _compute_efference_label inherits a prior efference turn's label only on "
        "lexical overlap (engine.py:3446-3453). Expected outcome holds under every D-G option "
        "except keeping the overlap rule. Remove in C2."
    ),
)
async def test_r_if2_paraphrase_retains_prior_efference_taint_and_expiry() -> None:
    now = utc_now()
    expiry = now + timedelta(hours=20)
    clean_label = InformationLabel(
        visibility_constraints=("household",),
        capture_policy=CapturePolicy.NORMAL,
        provenance="user_stated",
        context_tainted=False,
        retention_class="raw",
        content_expires_at=None,
        source_ids=("ev_rif2_percept",),
    )
    tainted_efference_label = InformationLabel(
        visibility_constraints=("household",),
        capture_policy=CapturePolicy.NORMAL,
        provenance="external_untrusted",
        context_tainted=True,
        retention_class="derived",
        content_expires_at=expiry,
        source_ids=("ev_rif2_prior_reply",),
    )
    prior_reply = WindowTurn(
        event_id="ev_rif2_prior_reply",
        stream_id="room:if2",
        speaker_person_id=None,
        speaker_label="cat",
        speaker_permission=PermissionTier.OWNER,
        identity_confidence=1.0,
        content="The ferry timetable shows departures hourly from pier nine.",
        is_efference_copy=True,
        timestamp=now - timedelta(seconds=10),
        label=tainted_efference_label,
    )
    broad = ContextBundle(
        purpose="executive_broad",
        target_stream_id="room:if2",
        effective_label=clean_label,
    )
    eff = CognitiveEngine._compute_efference_label(
        reply_text="Boats leave once every sixty minutes.",  # paraphrase, no shared tokens
        percept_content="when do they go?",
        percept_label=clean_label,
        broad_bundle=broad,
        recalled_fragments=(),
        public_watch_fragments=(),
        admitted_window_turns=(prior_reply,),
    )
    assert eff.context_tainted is True
    assert eff.content_expires_at is not None and eff.content_expires_at <= expiry
    assert "ev_rif2_prior_reply" in eff.source_ids


# ---------------------------------------------------------------------------
# M1-P3: fixed-repeat backtracking regex passes validation and stalls search_code
# ---------------------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    reason=(
        "M1-P3: _validate_safe_regex_ast admits multi-atom fixed repeats after an overlapping "
        "loop (mcp/builtin_servers/dev_readonly.py:449-475, 1115). Remove in C4."
    ),
)
async def test_m1_p3_fixed_repeat_pattern_completes_or_rejects_fast(tmp_path: Path) -> None:
    # {16} is the cheapest member of the ledger's family that still fails (~0.6 s baseline);
    # the ledger's {256}/{512} variants stall for 6.7-8+ s and stay covered by C4's own tests.
    repo = tmp_path / "m1_p3_repo"
    repo.mkdir()
    (repo / "sample.py").write_text("a" * 4095 + "!\n", encoding="utf-8")
    toolset = DevReadonlyToolset(root_dir=repo)
    started = time.perf_counter()
    res = await toolset.invoke(
        "dev_tools.search_code",
        {"path": "sample.py", "pattern": r"a+(?:aa){16}$", "literal": False},
    )
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert res["read_only"] is True
    assert elapsed_ms < 50.0, f"search_code took {elapsed_ms:.0f} ms on a 4096-byte line"


# ---------------------------------------------------------------------------
# H1-P3 (OUTSTANDING_ISSUES.md §2.1) reproductions D1-D4. Since C2 (remediation 1, verified
# ownership floor), D1, D2 and D4 pass as regressions; D3 stays an xfail for C3.
#   D1 / D2: unverified speaker (0.60 / 0.78) claiming OWNER -> goal survives Day+2 sweep
#   D3:      clean OWNER goal echoing a recalled, expiring external_untrusted belief
#   D4:      post-restart reload of the D2 goal into a clean, untainted prompt
# ---------------------------------------------------------------------------

_H1_REASON = (
    "H1-P3: untrusted-derived goals of a verified protected owner are exempt from the "
    "retention sweep via _is_protected_owner and omitted from untrusted descendants "
    "(memory/privacy.py:1378-1394, 2120-2131, 2260-2293), and reloaded goals carry no label "
    "(executive/goals.py:254-307). Remove in C3."
)


async def _indefinite_anchor_ids(engine: CognitiveEngine) -> set[str]:
    async with engine.store.read_conn.execute(
        "SELECT source_id FROM source_anchors WHERE content_expires_at IS NULL"
    ) as cur:
        return {str(r[0]) for r in await cur.fetchall()}


async def _canary_in_goals(engine: CognitiveEngine, canary: str) -> int:
    async with engine.store.read_conn.execute(
        "SELECT COUNT(*) FROM goals WHERE summary LIKE ?", (f"%{canary}%",)
    ) as cur:
        return int((await cur.fetchone())[0])


async def _run_unverified_owner_goal_turn(
    tmp_path: Path, case: str, confidence: float
) -> tuple[CognitiveEngine, Path, Any, str]:
    """Shared D1/D2 setup; caller must close the returned engine."""
    canary = f"CANARY_H1P3_{case}"
    t0 = utc_now() - timedelta(minutes=5)
    harness = _SlotRoutedMockHarness(
        slot0=[{"json": _stage2(topic_summary="Unverified request")}],
        slot1=[
            {
                "json": {
                    "stance": "clarify",
                    "streamable_reply": "Which task?",
                    "goal_op": "create",
                    "goal_summary": f"Confirm task: {canary}",
                }
            }
        ],
    )
    db_path = tmp_path / f"h1_p3_{case}.db"
    engine = CognitiveEngine(db_path=db_path, config_dir="config", llama_client=harness.client)
    await engine.start()
    engine.configure_stream("room:h1", audience_mode="partial_unknown")
    p_low = _percept(
        "alice",
        "@cat put this on my list",
        stream_id="room:h1",
        mention=True,
        confidence=confidence,
        timestamp=t0,
    )
    await engine.handle_percept(p_low)
    await engine.wait_idle()
    assert len(engine.goals.active_goals_for_stream("room:h1")) == 1  # precondition
    return engine, db_path, p_low, canary


_UNVERIFIED_CASES = pytest.mark.parametrize(
    ("case", "confidence"), [("D1", 0.60), ("D2", 0.78)]
)


@_UNVERIFIED_CASES
async def test_h1_p3_d1_d2_unverified_speaker_is_not_goal_owner(
    tmp_path: Path, case: str, confidence: float
) -> None:
    engine, _db, _p, _c = await _run_unverified_owner_goal_turn(tmp_path, case, confidence)
    try:
        goal = engine.goals.active_goals_for_stream("room:h1")[0]
        assert goal.owner_person_id is None
    finally:
        await engine.close()


@_UNVERIFIED_CASES
async def test_h1_p3_d1_d2_unverified_owner_goal_expires_with_source(
    tmp_path: Path, case: str, confidence: float
) -> None:
    engine, db_path, p_low, canary = await _run_unverified_owner_goal_turn(
        tmp_path, case, confidence
    )
    t0 = p_low.timestamp
    try:
        rep = await engine.privacy.sweep_expired_retention(now=t0 + timedelta(days=2))
        assert rep.wal_truncated is True
        assert await engine.store.get_short_term_event(str(p_low.percept_id)) is None

        assert await _canary_in_goals(engine, canary) == 0
        assert str(p_low.percept_id) not in await _indefinite_anchor_ids(engine)
        db_bytes, wal_bytes, shm_bytes = _live_db_wal_shm_bytes(db_path)
        for blob in (db_bytes, wal_bytes, shm_bytes):
            assert canary.encode() not in blob
    finally:
        await engine.close()


@pytest.mark.xfail(strict=True, reason=_H1_REASON)
async def test_h1_p3_d3_clean_owner_goal_echoing_expiring_untrusted_belief(
    tmp_path: Path,
) -> None:
    canary = "CANARY_H1P3_D3_BELIEF"
    t0 = utc_now() - timedelta(minutes=5)
    harness = _SlotRoutedMockHarness(
        slot0=[{"json": _stage2(topic_summary="Ferry plan", memory_queries=[canary])}],
        slot1=[
            {
                "assert_prompt_contains": canary,  # precondition: the belief was recalled
                "json": {
                    "stance": "clarify",
                    "streamable_reply": "Which day?",
                    "goal_op": "create",
                    "goal_summary": f"Plan around {canary}",
                },
            }
        ],
    )
    db_path = tmp_path / "h1_p3_d3.db"
    async with CognitiveEngine(
        db_path=db_path, config_dir="config", llama_client=harness.client
    ) as engine:
        engine.configure_stream(
            "room:h1d3", audience_mode="complete_member_list", known_audience_ids=("alice",)
        )
        await engine.store.upsert_belief_assertion(
            assertion_id="bel_h1p3_d3",
            subject_key="ferry",
            predicate="schedule",
            object_value=f"ferry departs hourly {canary}",
            provenance="external_untrusted",
            visibility_scope="household",
            content_expires_at=t0 + timedelta(days=1),
            source_event_time=t0 - timedelta(minutes=1),
            recorded_at=t0 - timedelta(minutes=1),
            context_tainted=True,
        )
        await engine.handle_percept(
            _percept(
                "alice",
                "@cat plan my ferry trip",
                stream_id="room:h1d3",
                mention=True,
                timestamp=t0,
            )
        )
        await engine.wait_idle()
        assert len(engine.goals.active_goals_for_stream("room:h1d3")) == 1

        rep = await engine.privacy.sweep_expired_retention(now=t0 + timedelta(days=2))
        assert rep.wal_truncated is True
        assert await engine.store.get_belief_assertion("bel_h1p3_d3") is None

        assert await _canary_in_goals(engine, canary) == 0
        db_bytes, wal_bytes, shm_bytes = _live_db_wal_shm_bytes(db_path)
        for blob in (db_bytes, wal_bytes, shm_bytes):
            assert canary.encode() not in blob


async def test_h1_p3_d4_restart_never_launders_untrusted_goal_into_clean_prompt(
    tmp_path: Path,
) -> None:
    canary = "CANARY_H1P3_D4_RESTART"
    t0 = utc_now() - timedelta(minutes=5)
    db_path = tmp_path / "h1_p3_d4.db"
    harness_a = _SlotRoutedMockHarness(
        slot0=[{"json": _stage2(topic_summary="Unverified reminder")}],
        slot1=[
            {
                "json": {
                    "stance": "execute_tools",
                    "goal_op": "create",
                    "goal_summary": f"Confirm task: {canary}",
                    "direct_tool_calls": [
                        {
                            "toolset": "personal",
                            "tool_name": "personal.create_reminder",
                            "arguments": {"text": "call the bank", "delay_sec": 600},
                        }
                    ],
                }
            },
            {"json": {"stance": "respond", "streamable_reply": "Please confirm first."}},
        ],
    )
    async with CognitiveEngine(
        db_path=db_path, config_dir="config", llama_client=harness_a.client
    ) as engine_a:
        engine_a.configure_stream("room:h1d4", audience_mode="partial_unknown")
        await engine_a.handle_percept(
            _percept(
                "alice",
                "@cat remind me to call the bank",
                stream_id="room:h1d4",
                mention=True,
                confidence=0.78,
                timestamp=t0,
            )
        )
        await engine_a.wait_idle()
        goals = engine_a.goals.active_goals_for_stream("room:h1d4")
        assert len(goals) == 1 and goals[0].status == "awaiting_confirmation"  # precondition
        await engine_a.privacy.sweep_expired_retention(now=t0 + timedelta(days=2))

    clean_ts = t0 + timedelta(days=2, minutes=1)
    harness_b = _SlotRoutedMockHarness(
        slot0=[{"json": _stage2(topic_summary="Clean follow-up")}],
        slot1=[{"json": {"stance": "respond", "streamable_reply": "Nothing pending."}}],
    )
    async with CognitiveEngine(
        db_path=db_path, config_dir="config", llama_client=harness_b.client
    ) as engine_b:
        engine_b.configure_stream("room:h1d4", audience_mode="partial_unknown")
        clean = _percept(
            "alice",
            "@cat anything pending for me?",
            stream_id="room:h1d4",
            mention=True,
            confidence=1.0,
            timestamp=clean_ts,
        )
        await engine_b.handle_percept(clean)
        await engine_b.wait_idle()

        prompt_had_canary = canary in harness_b.recorded_prompts[1][-1]
        async with engine_b.store.read_conn.execute(
            "SELECT payload_json FROM cognitive_traces WHERE event_id = ? AND stage = ?",
            (str(clean.percept_id), "executive_plan"),
        ) as cur:
            row = await cur.fetchone()
        assert row is not None
        trace_tainted = bool(json.loads(row[0])["context_tainted"])
        assert not (prompt_had_canary and not trace_tainted), (
            "expired untrusted goal text reloaded into an untainted executive prompt"
        )

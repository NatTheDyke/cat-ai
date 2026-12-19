"""
C0 audience matrix (docs/phase2_runtime_refactor_plan.md C0; inventory §6).

One clean owner turn ("@cat remind me to take vitamins") runs under each audience/capture
configuration. For the representative durable stance (`execute_tools` creating a reminder, then
a receipt reply) and for a plain `respond`, the tests pin:

- the ordered effects from `c0_effects.capture_effects`;
- the delivery target and output label (visibility constraints, capture policy) of each emission;
- the persisted reminder, STM rows (stream, visibility, capture, efference flag, taint) and the
  number of trace rows;
- the normalized prompts (golden file).

Configurations: `private_dm`, `complete_member_list`, `partial_unknown`, NO_STORE capture,
PRIVATE_ONLY capture in a shared room (redirected to `dm:alice`), and successful restricted
commitment isolation (an unknown bystander's NO_STORE turn sits in the window).
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from c0_effects import capture_effects, check_prompt_golden, normalized_prompts
from cat_ai.runtime.engine import CognitiveEngine
from cat_ai.schemas.common import CapturePolicy, utc_now
from cat_ai.schemas.executive import OutgoingAction
from test_phase2_acceptance import _gate, _percept, _SlotRoutedMockHarness, _stage2

pytestmark = pytest.mark.asyncio

ROOM = "room:aud"
DM = "dm:alice"
REMINDER_CALL = {
    "toolset": "personal",
    "tool_name": "personal.create_reminder",
    "arguments": {"text": "take vitamins", "delay_sec": 300},
}
EXECUTE = {
    "stance": "execute_tools",
    "goal_op": "create",
    "goal_summary": "Vitamin goal",
    "direct_tool_calls": [REMINDER_CALL],
}
RECEIPT = {"stance": "respond", "streamable_reply": "Reminder set."}
RESPOND = {"stance": "respond", "streamable_reply": "Hello there."}
_MEMBERS = ("alice", "bob")


@dataclass(frozen=True)
class _Audience:
    stream: str
    config: dict[str, Any]
    bystander: bool = False
    private_percept: bool = False


AUDIENCES: dict[str, _Audience] = {
    "private_dm": _Audience(
        DM, {"audience_mode": "private_dm", "known_audience_ids": ("alice",)}, private_percept=True
    ),
    "complete_member_list": _Audience(
        ROOM, {"audience_mode": "complete_member_list", "known_audience_ids": _MEMBERS}
    ),
    "partial_unknown": _Audience(ROOM, {"audience_mode": "partial_unknown"}),
    "no_store": _Audience(
        ROOM,
        {
            "audience_mode": "complete_member_list",
            "known_audience_ids": _MEMBERS,
            "capture_policy": CapturePolicy.NO_STORE,
        },
    ),
    "private_only_redirect": _Audience(
        ROOM,
        {
            "audience_mode": "complete_member_list",
            "known_audience_ids": _MEMBERS,
            "capture_policy": CapturePolicy.PRIVATE_ONLY,
        },
    ),
    "isolated_commitment": _Audience(ROOM, {"audience_mode": "partial_unknown"}, bystander=True),
}


@dataclass
class _Expected:
    calls: int
    traces: list[str]
    goals: list[tuple[str, str, str]]
    emitted: list[tuple[str, str, tuple[str, ...], str]]
    stm: list[tuple[str, str, str, int, int]]
    trace_rows: int
    actions: list[tuple[str, str]] = field(default_factory=list)
    reminders: list[tuple[str, str, str, str]] = field(default_factory=list)
    confirmations: list[str] = field(default_factory=list)
    ram: list[tuple[str, str]] = field(default_factory=list)

    def as_effects(self) -> dict[str, Any]:
        return {
            "executive_calls": self.calls,
            "traces": self.traces,
            "goals": [(s, st, summ, "alice") for s, st, summ in self.goals],
            "ram_goals": self.ram,
            "actions": self.actions,
            "confirmations": self.confirmations,
            "watches": [],
            "emitted": [(target, text) for target, text, _, _ in self.emitted],
            "output_labels": [(target, vis, cap) for target, _, vis, cap in self.emitted],
            "reminders": self.reminders,
            "stm": self.stm,
            "trace_rows": self.trace_rows,
        }


_FULL = ["stage0_pre_gate", "stage2_full_parse"]
_EXEC_TRACES = [*_FULL, "executive_plan:execute_tools", "executive_receipt_reply:respond"]
_REM = ("personal.create_reminder", "succeeded")


def _stm(stream: str, vis: str, cap: str) -> list[tuple[str, str, str, int, int]]:
    """Percept row then efference row, both clean."""
    return [(stream, vis, cap, 0, 0), (stream, vis, cap, 1, 0)]


# (audience, stance) -> (executive script, expected)
SCENARIOS: dict[str, tuple[str, list[dict[str, Any]], _Expected]] = {
    "execute:private_dm": (
        "private_dm",
        [EXECUTE, RECEIPT],
        _Expected(
            calls=2,
            traces=_EXEC_TRACES,
            goals=[(DM, "completed", "Vitamin goal")],
            actions=[_REM],
            emitted=[(DM, "Reminder set.", ("private:alice",), "private_only")],
            reminders=[("take vitamins", DM, "private:alice", "pending")],
            stm=_stm(DM, "private:alice", "private_only"),
            trace_rows=4,
        ),
    ),
    "execute:complete_member_list": (
        "complete_member_list",
        [EXECUTE, RECEIPT],
        _Expected(
            calls=2,
            traces=_EXEC_TRACES,
            goals=[(ROOM, "completed", "Vitamin goal")],
            actions=[_REM],
            emitted=[(ROOM, "Reminder set.", (f"stream:{ROOM}",), "normal")],
            reminders=[("take vitamins", ROOM, f"stream:{ROOM}", "pending")],
            stm=_stm(ROOM, f"stream:{ROOM}", "normal"),
            trace_rows=4,
        ),
    ),
    "execute:partial_unknown": (
        "partial_unknown",
        [EXECUTE, RECEIPT],
        _Expected(
            calls=2,
            traces=_EXEC_TRACES,
            goals=[(ROOM, "completed", "Vitamin goal")],
            actions=[_REM],
            emitted=[(ROOM, "Reminder set.", ("household",), "normal")],
            reminders=[("take vitamins", ROOM, "household", "pending")],
            stm=_stm(ROOM, "household", "normal"),
            trace_rows=4,
        ),
    ),
    # The receipt reply is generated, then replaced by the deterministic block notice.
    "execute:no_store": (
        "no_store",
        [EXECUTE, RECEIPT],
        _Expected(
            calls=2,
            traces=[],
            goals=[],
            emitted=[
                (
                    ROOM,
                    "Blocked: durable_side_effect_blocked_under_no_store",
                    (f"stream:{ROOM}",),
                    "no_store",
                )
            ],
            stm=[],
            trace_rows=0,
        ),
    ),
    # The percept row stays in the room under private:alice; everything else moves to the DM.
    "execute:private_only_redirect": (
        "private_only_redirect",
        [EXECUTE, RECEIPT],
        _Expected(
            calls=2,
            traces=_EXEC_TRACES,
            goals=[(DM, "completed", "Vitamin goal")],
            actions=[_REM],
            emitted=[(DM, "Reminder set.", ("private:alice",), "private_only")],
            reminders=[("take vitamins", DM, "private:alice", "pending")],
            stm=[
                (ROOM, "private:alice", "private_only", 0, 0),
                (DM, "private:alice", "private_only", 1, 0),
            ],
            trace_rows=4,
        ),
    ),
    # Broad pass (NO_STORE window) -> restricted pass -> tainted write needs confirmation. Only
    # the bystander's gate trace and the restricted receipt trace persist; the bystander's
    # NO_STORE turn leaves no STM row.
    "execute:isolated_commitment": (
        "isolated_commitment",
        [
            EXECUTE,
            {
                "assert_prompt_contains": "Restricted commitment pass",
                "json": dict(EXECUTE, goal_summary="Restricted goal"),
            },
            RECEIPT,
        ],
        _Expected(
            calls=3,
            traces=["stage0_pre_gate", "executive_receipt_reply:respond"],
            goals=[(ROOM, "awaiting_confirmation", "Restricted goal")],
            ram=[(ROOM, "awaiting_confirmation")],
            actions=[("personal.create_reminder", "proposed")],
            confirmations=["personal.create_reminder"],
            emitted=[
                (
                    ROOM,
                    (
                        "Confirmation required from alice before running "
                        'personal.create_reminder({"delay_sec": 300, "text": "take vitamins"}).'
                    ),
                    (f"stream:{ROOM}",),
                    "normal",
                )
            ],
            stm=_stm(ROOM, f"stream:{ROOM}", "normal"),
            trace_rows=2,
        ),
    ),
    "respond:partial_unknown": (
        "partial_unknown",
        [RESPOND],
        _Expected(
            calls=1,
            traces=[*_FULL, "executive_plan:respond"],
            goals=[(ROOM, "completed", "Vitamin topic")],
            emitted=[(ROOM, "Hello there.", ("household",), "normal")],
            stm=_stm(ROOM, "household", "normal"),
            trace_rows=3,
        ),
    ),
    # A tool-free reply is delivered under NO_STORE; nothing persists, not even in RAM.
    "respond:no_store": (
        "no_store",
        [RESPOND],
        _Expected(
            calls=1,
            traces=[],
            goals=[],
            emitted=[(ROOM, "Hello there.", (f"stream:{ROOM}",), "no_store")],
            stm=[],
            trace_rows=0,
        ),
    ),
    "respond:private_only_redirect": (
        "private_only_redirect",
        [RESPOND],
        _Expected(
            calls=1,
            traces=[*_FULL, "executive_plan:respond"],
            goals=[(DM, "completed", "Vitamin topic")],
            emitted=[(DM, "Hello there.", ("private:alice",), "private_only")],
            stm=[
                (ROOM, "private:alice", "private_only", 0, 0),
                (DM, "private:alice", "private_only", 1, 0),
            ],
            trace_rows=3,
        ),
    ),
}


async def _run(
    tmp_path: Path, audience: _Audience, script: list[dict[str, Any]]
) -> tuple[_SlotRoutedMockHarness, dict[str, Any]]:
    slot1 = [s if "json" in s else {"json": s} for s in script]
    slot0 = [_gate("S")] if audience.bystander else []
    slot0.append({"json": _stage2(topic_summary="Vitamin topic")})
    harness = _SlotRoutedMockHarness(slot0=slot0, slot1=slot1)
    emitted: list[OutgoingAction] = []

    async def _sink(action: OutgoingAction) -> None:
        emitted.append(action)

    t0 = utc_now() - timedelta(minutes=5)
    async with CognitiveEngine(
        db_path=tmp_path / "c0_audience.db",
        config_dir="config",
        llama_client=harness.client,
        output_sinks=(_sink,),
    ) as engine:
        engine.configure_stream(audience.stream, **audience.config)
        if audience.bystander:
            await engine.handle_percept(
                _percept(
                    None,
                    "just passing through",
                    stream_id=audience.stream,
                    channel="mic_room",
                    confidence=0.20,
                    timestamp=t0,
                )
            )
        await engine.handle_percept(
            _percept(
                "alice",
                "@cat remind me to take vitamins",
                stream_id=audience.stream,
                mention=True,
                private=audience.private_percept,
                timestamp=t0 + timedelta(seconds=2),
            )
        )
        await asyncio.wait_for(engine.wait_idle(), timeout=10.0)
        effects = await capture_effects(
            engine, emitted=emitted, executive_calls=len(slot1) - len(harness.queues[1])
        )
        conn = engine.store._conn
        assert conn is not None
        effects["output_labels"] = [
            (
                a.target_stream_id,
                a.label.visibility_constraints if a.label else None,
                a.label.capture_policy.value if a.label else None,
            )
            for a in emitted
        ]
        effects["reminders"] = [
            tuple(r)
            for r in await conn.execute_fetchall(
                "SELECT text, stream_id, visibility_scope, status FROM reminders"
                " ORDER BY created_at"
            )
        ]
        effects["stm"] = [
            tuple(r)
            for r in await conn.execute_fetchall(
                "SELECT stream_id, visibility_scope, capture_policy, is_efference_copy,"
                " context_tainted FROM short_term_events ORDER BY event_timestamp"
            )
        ]
        (count,) = (await conn.execute_fetchall("SELECT count(*) FROM cognitive_traces"))[0]
        effects["trace_rows"] = count
    return harness, effects


@pytest.mark.parametrize("scenario", sorted(SCENARIOS))
async def test_c0_audience_matrix(tmp_path: Path, scenario: str) -> None:
    audience_name, script, expected = SCENARIOS[scenario]
    harness, effects = await _run(tmp_path, AUDIENCES[audience_name], script)
    assert harness.queues == {0: [], 1: [], 2: []}
    assert effects == expected.as_effects()
    systems: dict[str, str] = {}
    check_prompt_golden(
        f"audience:{scenario}",
        normalized_prompts(harness.recorded_prompts, systems),
        systems,
    )

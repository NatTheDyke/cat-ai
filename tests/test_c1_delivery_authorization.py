"""
C1 delivery-authorization contract (docs/phase2_runtime_refactor_plan.md §5.3, C1 exit).

`OutputCoordinator.emit()` captures a `DeliveryAuthorization` and re-validates it before every
adapter sink; `emit_stream_delta()` re-validates its stream registration before every stream
sink. Once a check fails, no later sink receives the content and no Efference Copy is recorded.
A sink that already received the content is not counted as retroactively revoked.

Engine-level regressions for L1-P3 and R-OUT1 live in `test_c0_known_defects.py`; the
audience-change variant of L1-P3 is at the end of this file.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from datetime import timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest

from cat_ai.memory.privacy import PrivacyManager
from cat_ai.memory.sqlite_store import SqliteCognitiveStore
from cat_ai.output.coordinator import OutputCoordinator
from cat_ai.runtime.engine import CognitiveEngine
from cat_ai.schemas.common import CapturePolicy, InformationLabel, utc_now
from cat_ai.schemas.executive import OutgoingAction
from cat_ai.state.world_state import WorldStateManager
from test_phase2_acceptance import _percept, _SlotRoutedMockHarness, _stage2

pytestmark = pytest.mark.asyncio

ROOM = "room:c1"


class _Rig:
    def __init__(self, store: SqliteCognitiveStore) -> None:
        self.store = store
        self.world = WorldStateManager(store)
        self.privacy = PrivacyManager(store)
        self.coord = OutputCoordinator(store=store, world_state=self.world, privacy=self.privacy)
        self.sit = self.world.configure_stream(
            ROOM, audience_mode="complete_member_list", known_audience_ids=("alice",)
        )
        self.received: dict[str, list[str]] = {"one": [], "two": []}

    def add_sinks(self, between: Callable[[], Awaitable[None]] | None = None) -> None:
        async def _one(action: OutgoingAction) -> None:
            self.received["one"].append(action.text or "")
            if between is not None:
                await between()

        async def _two(action: OutgoingAction) -> None:
            self.received["two"].append(action.text or "")

        self.coord.register_sink(_one)
        self.coord.register_sink(_two)

    async def emit(self, text: str, **overrides: Any) -> OutgoingAction | None:
        kwargs: dict[str, Any] = {
            "trace_id": uuid4(),
            "goal_id": uuid4(),
            "target_stream_id": ROOM,
            "text": text,
            "source_event_ids": ["ev_src"],
            "visibility_scope": f"stream:{ROOM}",
            "label": InformationLabel(
                visibility_constraints=(f"stream:{ROOM}",), source_ids=("ev_src",)
            ),
            "expected_audience_revision": self.sit.audience_revision,
            "allowed_scopes": (f"stream:{ROOM}", "household"),
        }
        kwargs.update(overrides)
        return await self.coord.emit(**kwargs)

    async def efference_rows(self) -> int:
        conn = self.store._conn
        assert conn is not None
        (count,) = (
            await conn.execute_fetchall(
                "SELECT count(*) FROM short_term_events WHERE is_efference_copy = 1"
            )
        )[0]
        return int(count)

    def window_efference(self) -> list[str]:
        return [
            t.content for t in self.world.get_recent_turns(ROOM, limit=8) if t.is_efference_copy
        ]


async def test_c1_authorized_delivery_reaches_all_sinks_and_records_efference(
    tmp_path: Path,
) -> None:
    async with SqliteCognitiveStore(tmp_path / "c1.db") as store:
        rig = _Rig(store)
        rig.add_sinks()
        action = await rig.emit("hello")
        assert action is not None and action.audience_revision == rig.sit.audience_revision
        assert rig.received == {"one": ["hello"], "two": ["hello"]}
        assert rig.window_efference() == ["hello"]
        assert await rig.efference_rows() == 1


@pytest.mark.parametrize("change", ["roster", "capture_policy", "purge", "abort"])
async def test_c1_change_between_sinks_blocks_later_sinks(tmp_path: Path, change: str) -> None:
    async with SqliteCognitiveStore(tmp_path / "c1.db") as store:
        rig = _Rig(store)
        abort = asyncio.Event()

        async def _between() -> None:
            if change == "roster":
                rig.world.configure_stream(ROOM, known_audience_ids=("alice", "bob"))
            elif change == "capture_policy":
                rig.world.configure_stream(ROOM, capture_policy=CapturePolicy.NO_STORE)
            elif change == "purge":
                rig.privacy.add_to_purge_fence({"ev_src"})
            else:
                abort.set()

        rig.add_sinks(between=_between)
        action = await rig.emit("secret", abort_event=abort)
        assert action is None
        # The first adapter already accepted it; that release is not recalled.
        assert rig.received == {"one": ["secret"], "two": []}
        assert rig.window_efference() == []
        assert await rig.efference_rows() == 0


@pytest.mark.parametrize("change", ["roster", "purge", "abort", "expired"])
async def test_c1_pre_dispatch_change_reaches_no_sink(tmp_path: Path, change: str) -> None:
    async with SqliteCognitiveStore(tmp_path / "c1.db") as store:
        rig = _Rig(store)
        rig.add_sinks()
        abort = asyncio.Event()
        overrides: dict[str, Any] = {"abort_event": abort}
        if change == "roster":
            rig.world.configure_stream(ROOM, known_audience_ids=("alice", "bob"))
        elif change == "purge":
            rig.privacy.add_to_purge_fence({"ev_src"})
        elif change == "abort":
            abort.set()
        else:
            overrides["label"] = InformationLabel(
                visibility_constraints=(f"stream:{ROOM}",),
                source_ids=("ev_src",),
                content_expires_at=utc_now() - timedelta(seconds=1),
            )
        assert await rig.emit("secret", **overrides) is None
        assert rig.received == {"one": [], "two": []}
        assert await rig.efference_rows() == 0


async def test_c1_label_expiring_between_sinks_blocks_later_sinks(tmp_path: Path) -> None:
    async with SqliteCognitiveStore(tmp_path / "c1.db") as store:
        rig = _Rig(store)

        async def _slow() -> None:
            await asyncio.sleep(0.25)

        rig.add_sinks(between=_slow)
        label = InformationLabel(
            visibility_constraints=(f"stream:{ROOM}",),
            source_ids=("ev_src",),
            content_expires_at=utc_now() + timedelta(seconds=0.1),
        )
        assert await rig.emit("short-lived", label=label) is None
        assert rig.received == {"one": ["short-lived"], "two": []}


async def test_c1_emit_without_expected_revision_binds_to_observed_revision(
    tmp_path: Path,
) -> None:
    async with SqliteCognitiveStore(tmp_path / "c1.db") as store:
        rig = _Rig(store)

        async def _between() -> None:
            rig.world.configure_stream(ROOM, known_audience_ids=("alice", "bob"))

        rig.add_sinks(between=_between)
        assert await rig.emit("secret", expected_audience_revision=None) is None
        assert rig.received == {"one": ["secret"], "two": []}


async def test_c1_stream_delta_revalidates_before_each_stream_sink(tmp_path: Path) -> None:
    async with SqliteCognitiveStore(tmp_path / "c1.db") as store:
        rig = _Rig(store)
        first: list[str] = []
        second: list[str] = []
        ends: list[bool] = []

        async def _one(_sid: str, delta: str) -> None:
            first.append(delta)
            if delta == "Bob joins ":
                rig.world.configure_stream(ROOM, known_audience_ids=("alice", "bob"))

        async def _two(_sid: str, delta: str) -> None:
            second.append(delta)

        async def _end(_sid: str, aborted: bool) -> None:
            ends.append(aborted)

        rig.coord.register_stream_sink(_one, on_end=_end)
        rig.coord.register_stream_sink(_two)
        token = uuid4()
        abort = rig.coord.begin_stream(
            ROOM,
            source_event_ids=["ev_src"],
            turn_token=token,
            audience_revision=rig.sit.audience_revision,
        )
        assert await rig.coord.emit_stream_delta(ROOM, "Hi ", turn_token=token) is True
        assert await rig.coord.emit_stream_delta(ROOM, "Bob joins ", turn_token=token) is False
        assert await rig.coord.emit_stream_delta(ROOM, "LEAK", turn_token=token) is False
        assert first == ["Hi ", "Bob joins "]
        assert second == ["Hi "]
        assert abort.is_set() and ends == [True]


async def test_c1_speech_stop_between_sinks_still_stops_chat(tmp_path: Path) -> None:
    """SpeechStop keeps its own playback semantics alongside the authorization re-check."""
    async with SqliteCognitiveStore(tmp_path / "c1.db") as store:
        rig = _Rig(store)

        stops = 0

        async def _between() -> None:
            nonlocal stops
            if stops == 0:
                stops += 1
                rig.coord.handle_speech_stop(ROOM)

        rig.add_sinks(between=_between)
        assert await rig.emit("spoken") is None
        assert rig.received == {"one": ["spoken"], "two": []}
        # A later, unrelated emit is not swallowed by the stale stop flag (Pass 3 M4).
        assert await rig.emit("next") is not None
        assert rig.received == {"one": ["spoken", "next"], "two": ["next"]}


async def test_c1_roster_change_during_receipt_trace_completes_goal_without_reply(
    tmp_path: Path,
) -> None:
    """
    L1-P3 variant: an audience change (not a cancel) lands during the receipt trace write. The
    tool already succeeded, so the goal still completes; the receipt reply is not sent.
    """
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
            {"json": {"stance": "respond", "streamable_reply": "C1_LATE_RECEIPT"}},
        ],
    )
    emitted: list[OutgoingAction] = []

    async def _sink(action: OutgoingAction) -> None:
        emitted.append(action)

    async with CognitiveEngine(
        db_path=tmp_path / "c1_receipt.db",
        config_dir="config",
        llama_client=harness.client,
        output_sinks=(_sink,),
    ) as engine:
        engine.configure_stream(
            ROOM, audience_mode="complete_member_list", known_audience_ids=("alice",)
        )
        orig_record_trace = engine.store.record_trace
        changed: list[bool] = []

        async def _record_trace_then_change(**kwargs: Any) -> str | None:
            result = await orig_record_trace(**kwargs)
            if kwargs.get("stage") == "executive_receipt_reply":
                await engine.update_stream_config(ROOM, known_audience_ids=("alice", "bob"))
                changed.append(True)
            return result

        engine.store.record_trace = _record_trace_then_change  # type: ignore[method-assign]
        await engine.handle_percept(
            _percept(
                "alice",
                "@cat set the living room to 70",
                stream_id=ROOM,
                mention=True,
                timestamp=utc_now() - timedelta(minutes=5),
            )
        )
        await engine.wait_idle()

        assert changed == [True]
        assert harness.queues[1] == []
        assert engine.home_mcp.thermostats["living_room"]["target_f"] == 70
        assert emitted == []
        conn = engine.store._conn
        assert conn is not None
        rows = await conn.execute_fetchall("SELECT status FROM goals")
        assert [tuple(r) for r in rows] == [("completed",)]

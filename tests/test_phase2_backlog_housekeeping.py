"""
Phase 2 housekeeping regressions for Pass 4 non-blocking backlog items
(docs/OUTSTANDING_ISSUES.md §§7–7.10).
"""

from __future__ import annotations

import asyncio
import sqlite3
from contextlib import closing
from datetime import timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest

from cat_ai.bus.event_bus import EventBus
from cat_ai.memory.sqlite_store import SqliteCognitiveStore
from cat_ai.runtime.engine import CognitiveEngine
from cat_ai.runtime.inference_queue import InferenceQueue
from cat_ai.runtime.turn_types import PerceptionResult
from cat_ai.schemas.common import (
    ActionState,
    CapturePolicy,
    InformationLabel,
    PermissionTier,
    utc_now,
)
from cat_ai.schemas.executive import ActionRecord, DirectToolCallSpec, OutgoingAction
from cat_ai.schemas.perception import IntentType, Percept, SourceHint
from cat_ai.schemas.state import WatchItem
from cat_ai.state.attention_agenda import AttentionAgendaManager
from cat_ai.workers import base as workers_base
from cat_ai.workers.base import SubmittedWorkerJob, WorkerRunner
from test_c0_foreground_guard_characterization import _FIRST, _continue
from test_c0_worker_reentry_characterization import ROOM as WK_ROOM
from test_c0_worker_reentry_characterization import _WorkerRig
from test_phase2_acceptance import _gate, _percept, _SlotRoutedMockHarness, _stage2

pytestmark = pytest.mark.asyncio

ROOM = "room:hk"
DM = "dm:alice"


def _label(
    *scopes: str,
    capture: CapturePolicy = CapturePolicy.NORMAL,
    provenance: str = "user_stated",
    tainted: bool = False,
    expires_at: Any = None,
    source_ids: tuple[str, ...] = (),
) -> InformationLabel:
    return InformationLabel(
        visibility_constraints=scopes or (f"stream:{ROOM}",),
        capture_policy=capture,
        provenance=provenance,  # type: ignore[arg-type]
        context_tainted=tainted,
        retention_class="derived",
        content_expires_at=expires_at,
        source_ids=source_ids,
    )


# ---------------------------------------------------------------------------
# 1. WorkerRunner._reported_drops bounded growth
# ---------------------------------------------------------------------------


async def test_worker_runner_reported_drops_is_bounded_and_deduplicates_recent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(workers_base, "_MAX_REPORTED_DROPS", 3)
    runner = WorkerRunner(bus=EventBus(), inference_queue=InferenceQueue())
    seen: list[Any] = []
    runner.set_drop_listener(lambda job: seen.append(job.job_id))

    def _job() -> SubmittedWorkerJob:
        return SubmittedWorkerJob(
            job_id=uuid4(),
            goal_id=uuid4(),
            goal_version=1,
            worker="coding",
            stream_id=ROOM,
            audience_revision=1,
            handoff_label=_label(f"stream:{ROOM}"),
            owner_person_id="alice",
            trace_id=uuid4(),
        )

    jobs = [_job() for _ in range(5)]
    for j in jobs:
        runner._report_dropped(j)
    # Re-reporting any of the 3 most recent jobs is suppressed (once-per-job semantics).
    for j in jobs[-3:]:
        runner._report_dropped(j)

    assert len(seen) == 5
    assert len(runner._reported_drops) == 3
    assert list(runner._reported_drops) == [j.job_id for j in jobs[-3:]]
    await runner.close()
    assert len(runner._reported_drops) == 0


# ---------------------------------------------------------------------------
# 2. PersonalMcpServer.delete_reminder denial does not leak owner person_id
# ---------------------------------------------------------------------------


async def test_delete_reminder_permission_denied_does_not_leak_owner_id(tmp_path: Path) -> None:
    async with CognitiveEngine(
        db_path=tmp_path / "rem_acl.db",
        config_dir="config",
        llama_client=_SlotRoutedMockHarness().client,
    ) as engine:
        created = await engine.personal_mcp.invoke(
            "personal.create_reminder",
            {"text": "Alice private med", "at": "in 1 hour"},
            caller_person_id="alice",
            stream_id=DM,
            visibility_scope="private:alice",
        )
        rid = created["reminder_id"]
        denied = await engine.personal_mcp.invoke(
            "personal.delete_reminder",
            {"reminder_id": rid},
            caller_person_id="bob",
            stream_id=ROOM,
            caller_is_owner=False,
        )
    assert denied["ok"] is False
    assert denied["reason"] == "permission_denied"
    assert "alice" not in denied["reason"]


# ---------------------------------------------------------------------------
# 3. Watch label expiry in AttentionAgendaManager.eligible_agenda & direct nudge
# ---------------------------------------------------------------------------


async def test_eligible_agenda_skips_watch_with_expired_label(tmp_path: Path) -> None:
    now = utc_now()
    async with SqliteCognitiveStore(tmp_path / "ag_exp.db") as store:
        agenda = AttentionAgendaManager(store)
        expired_watch = WatchItem(
            owner_person_id="alice",
            visibility_scope="household",
            delivery_policy="current_stream",
            description="tainted expired watch",
            match_hints=("expired",),
            expires_at=now + timedelta(days=5),
            label=_label(
                "household",
                provenance="external_untrusted",
                tainted=True,
                expires_at=now - timedelta(seconds=1),
            ),
        )
        live_watch = WatchItem(
            owner_person_id="alice",
            visibility_scope="household",
            delivery_policy="current_stream",
            description="tainted live watch",
            match_hints=("live",),
            expires_at=now + timedelta(days=5),
            label=_label(
                "household",
                provenance="external_untrusted",
                tainted=True,
                expires_at=now + timedelta(hours=1),
            ),
        )
        assert await agenda.add_watch_item(expired_watch, now=now) is not None
        assert await agenda.add_watch_item(live_watch, now=now) is not None

        async with CognitiveEngine(
            db_path=tmp_path / "sit.db",
            config_dir="config",
            llama_client=_SlotRoutedMockHarness().client,
        ) as eng:
            sit = eng.configure_stream(
                ROOM, audience_mode="complete_member_list", known_audience_ids=("alice",)
            )
        eligible = agenda.eligible_agenda(
            situation=sit,
            allowed_scopes=("household", f"stream:{ROOM}", "public"),
            now=now,
        )
    assert [w.watch_id for w in eligible.items] == [live_watch.watch_id]


async def test_direct_private_watch_nudge_skips_expired_watch_label(tmp_path: Path) -> None:
    now = utc_now()
    emitted: list[OutgoingAction] = []

    async def _sink(action: OutgoingAction) -> None:
        emitted.append(action)

    async with CognitiveEngine(
        db_path=tmp_path / "oob_exp.db",
        config_dir="config",
        llama_client=_SlotRoutedMockHarness().client,
        output_sinks=(_sink,),
    ) as engine:
        engine.configure_stream(DM, audience_mode="private_dm", known_audience_ids=("alice",))
        expired_w = WatchItem(
            owner_person_id="alice",
            visibility_scope="private:alice",
            delivery_policy="private_dm_only",
            description="EXPIRED_WATCH_TEXT",
            match_hints=("package",),
            label=_label(
                "private:alice",
                capture=CapturePolicy.PRIVATE_ONLY,
                provenance="external_untrusted",
                tainted=True,
                expires_at=now - timedelta(seconds=10),
            ),
        )
        live_w = WatchItem(
            owner_person_id="alice",
            visibility_scope="private:alice",
            delivery_policy="private_dm_only",
            description="LIVE_WATCH_TEXT",
            match_hints=("package",),
            label=_label(
                "private:alice",
                capture=CapturePolicy.PRIVATE_ONLY,
                provenance="user_stated",
                tainted=False,
            ),
        )
        trig = _percept("bob", "the package arrived", stream_id=ROOM, timestamp=now)
        trig_label = _label(f"stream:{ROOM}", source_ids=(str(trig.percept_id),))
        await engine._watch_lane.emit_out_of_band(
            percept=trig,
            event_id=str(trig.percept_id),
            is_ephemeral=False,
            percept_label=trig_label,
            private_by_owner={"alice": [expired_w, live_w]},
        )
    (nudge,) = [a for a in emitted if a.target_stream_id == DM]
    assert "LIVE_WATCH_TEXT" in (nudge.text or "")
    assert "EXPIRED_WATCH_TEXT" not in (nudge.text or "")


# ---------------------------------------------------------------------------
# 4. PrivateWatchLane: fired only when admitted/delivered + honors turn_abort
# ---------------------------------------------------------------------------


async def test_dropped_private_watch_is_not_marked_fired_on_ambient_or_out_of_band(
    tmp_path: Path,
) -> None:
    now = utc_now()
    h = _SlotRoutedMockHarness(
        slot0=[
            _gate("E"),
            {
                "json": _stage2(
                    target_kind="ambient",
                    intent="statement_of_fact",
                    matched_watch_indices=[0],
                )
            },
            {"json": _stage2(topic_summary="Package")},
        ],
        slot1=[{"json": {"stance": "respond", "streamable_reply": "Got it."}}],
    )
    async with CognitiveEngine(
        db_path=tmp_path / "drop_fire.db",
        config_dir="config",
        llama_client=h.client,
    ) as engine:
        engine.configure_stream(
            ROOM, audience_mode="complete_member_list", known_audience_ids=("alice", "bob")
        )
        engine.configure_stream(DM, audience_mode="private_dm", known_audience_ids=("alice",))
        # Watch also carries another channel's scope, so the DM bundle drops it (P4H-1).
        dropped_watch = WatchItem(
            owner_person_id="alice",
            visibility_scope="private:alice",
            delivery_policy="private_dm_only",
            description="channel-bound package watch",
            match_hints=("package",),
            label=_label(
                "private:alice",
                "stream:chan:other",
                capture=CapturePolicy.PRIVATE_ONLY,
            ),
        )
        assert await engine.agenda.add_watch_item(dropped_watch, now=now) is not None

        # Ambient path (handle_ambient drops the watch): cooldown must NOT be spent.
        await engine.handle_percept(
            _percept("bob", "the package is outside", stream_id=ROOM, timestamp=now)
        )
        assert engine.agenda._items[dropped_watch.watch_id].fired_at is None

        # Direct addressed path (emit_out_of_band drops the watch): cooldown still NOT spent.
        await engine.handle_percept(
            _percept(
                "bob",
                "@cat did the package arrive?",
                stream_id=ROOM,
                mention=True,
                timestamp=now + timedelta(seconds=5),
            )
        )
        assert engine.agenda._items[dropped_watch.watch_id].fired_at is None


async def test_private_watch_nudge_honors_turn_abort_event(tmp_path: Path) -> None:
    now = utc_now()
    emitted: list[OutgoingAction] = []

    async def _sink(action: OutgoingAction) -> None:
        emitted.append(action)

    h = _SlotRoutedMockHarness(
        slot1=[{"json": {"stance": "respond", "streamable_reply": "Heads up!"}}]
    )
    async with CognitiveEngine(
        db_path=tmp_path / "abort_nudge.db",
        config_dir="config",
        llama_client=h.client,
        output_sinks=(_sink,),
    ) as engine:
        engine.configure_stream(
            ROOM, audience_mode="complete_member_list", known_audience_ids=("alice", "bob")
        )
        engine.configure_stream(DM, audience_mode="private_dm", known_audience_ids=("alice",))
        watch = WatchItem(
            owner_person_id="alice",
            visibility_scope="private:alice",
            delivery_policy="private_dm_only",
            description="package arrived",
            match_hints=("package",),
            label=_label("private:alice", capture=CapturePolicy.PRIVATE_ONLY),
        )
        assert await engine.agenda.add_watch_item(watch, now=now) is not None

        trig = _percept("bob", "the package arrived", stream_id=ROOM, timestamp=now)
        trig_label = _label(f"stream:{ROOM}", source_ids=(str(trig.percept_id),))
        aborted = asyncio.Event()
        aborted.set()

        # Out-of-band nudge with aborted event must emit nothing and not mark fired.
        await engine._watch_lane.emit_out_of_band(
            percept=trig,
            event_id=str(trig.percept_id),
            is_ephemeral=False,
            percept_label=trig_label,
            private_by_owner={"alice": [watch]},
            turn_abort=aborted,
        )
        assert emitted == []
        assert engine.agenda._items[watch.watch_id].fired_at is None

        # Ambient nudge where abort fires during output.emit must not mark fired.
        sit = engine.world_state.get_situation(ROOM)
        ident = await engine.identity.resolve(trig.source, audience_mode=sit.audience_mode)
        late_abort = asyncio.Event()
        orig_emit = engine.output.emit

        async def _abort_on_emit(*args: Any, **kwargs: Any) -> OutgoingAction | None:
            assert kwargs.get("abort_event") is late_abort
            late_abort.set()
            return await orig_emit(*args, **kwargs)

        engine.output.emit = _abort_on_emit  # type: ignore[method-assign]
        res = await engine._watch_lane.handle_ambient(
            percept=trig,
            sit=sit,
            ident=ident,
            event_id=str(trig.percept_id),
            effective_capture=CapturePolicy.NORMAL,
            is_ephemeral=False,
            percept_label=trig_label,
            private_by_owner={"alice": [watch]},
            recent_admitted=(),
            recent_before_raw=(),
            allowed_scopes=(f"stream:{ROOM}", "household", "public"),
            parsed=engine.full_parser._fallback_parse("Package"),
            turn_abort=late_abort,
        )
        assert res is None
        assert emitted == []
        assert engine.agenda._items[watch.watch_id].fired_at is None


# ---------------------------------------------------------------------------
# 5. Watch label-source checks in load_from_store & perception mid-flight filter
# ---------------------------------------------------------------------------


async def test_watch_load_from_store_pending_eviction_checks_label_source_ids(
    tmp_path: Path,
) -> None:
    now = utc_now()
    async with SqliteCognitiveStore(tmp_path / "load_evict.db") as store:
        agenda = AttentionAgendaManager(store)
        watch = WatchItem(
            owner_person_id="alice",
            visibility_scope="household",
            delivery_policy="current_stream",
            description="derived from belief",
            match_hints=("belief",),
            label=_label("household", source_ids=("bel_purged_mid_load",)),
        )
        assert await agenda.add_watch_item(watch, now=now) is not None

        orig_list = store.list_watch_items

        async def _list_with_concurrent_evict() -> list[WatchItem]:
            items = await orig_list()
            # Simulate a concurrent purge hook firing while load_from_store holds self._lock.
            agenda.evict_ids({"bel_purged_mid_load"})
            return items

        store.list_watch_items = _list_with_concurrent_evict  # type: ignore[method-assign]
        await agenda.load_from_store(now=now)
        assert watch.watch_id not in agenda._items


async def test_perception_mid_flight_fence_filter_checks_watch_goal_and_label_sources(
    tmp_path: Path,
) -> None:
    now = utc_now()
    fenced_goal_id = uuid4()
    h = _SlotRoutedMockHarness(
        slot0=[{"json": _stage2(topic_summary="Check", matched_watch_indices=[0, 1, 2])}],
        slot1=[{"json": {"stance": "respond", "streamable_reply": "Okay."}}],
    )
    async with CognitiveEngine(
        db_path=tmp_path / "mid_fence.db",
        config_dir="config",
        llama_client=h.client,
    ) as engine:
        engine.configure_stream(
            ROOM, audience_mode="complete_member_list", known_audience_ids=("alice",)
        )
        w_goal = WatchItem(
            owner_person_id="alice",
            source_goal_id=fenced_goal_id,
            visibility_scope="household",
            delivery_policy="current_stream",
            description="watch via goal",
            match_hints=("package",),
            label=_label("household"),
        )
        w_label = WatchItem(
            owner_person_id="alice",
            visibility_scope="household",
            delivery_policy="current_stream",
            description="watch via label source",
            match_hints=("package",),
            label=_label("household", source_ids=("bel_fenced_mid_flight",)),
        )
        w_keep = WatchItem(
            owner_person_id="alice",
            visibility_scope="household",
            delivery_policy="current_stream",
            description="watch kept",
            match_hints=("package",),
            label=_label("household"),
        )
        assert await engine.agenda.add_watch_item(w_goal, now=now) is not None
        assert await engine.agenda.add_watch_item(w_label, now=now) is not None
        assert await engine.agenda.add_watch_item(w_keep, now=now) is not None

        # Fence right after perception's slot_session finishes (set_release_hint), so the
        # mid-flight filter at line 766 is what drops both `w_goal` (via source_goal_id)
        # and `w_label` (via label.source_ids) while keeping `w_keep`.
        orig_hint = engine.inference_queue.set_release_hint

        def _fence_after_slot(*args: Any, **kwargs: Any) -> Any:
            engine.privacy.add_to_purge_fence({str(fenced_goal_id), "bel_fenced_mid_flight"})
            return orig_hint(*args, **kwargs)

        engine.inference_queue.set_release_hint = _fence_after_slot  # type: ignore[method-assign]
        seen_perc: list[PerceptionResult] = []
        orig_first_pass = engine._executive_turn.first_pass

        async def _capture_perc(ctx: Any, perc: PerceptionResult, st: Any) -> Any:
            seen_perc.append(perc)
            return await orig_first_pass(ctx, perc, st)

        engine._executive_turn.first_pass = _capture_perc  # type: ignore[method-assign]
        await engine.handle_percept(
            _percept("alice", "@cat check the package", stream_id=ROOM, mention=True, timestamp=now)
        )
        assert len(seen_perc) == 1
        assert [w.watch_id for w in seen_perc[0].public_watches] == [w_keep.watch_id]
        assert engine.agenda._items[w_goal.watch_id].fired_at is None
        assert engine.agenda._items[w_label.watch_id].fired_at is None
        assert engine.agenda._items[w_keep.watch_id].fired_at is not None


# ---------------------------------------------------------------------------
# 6. stance_handlers: tool-free respond checks audience/abort before completing goal
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("interruption", ["audience", "abort"])
async def test_tool_free_respond_does_not_complete_goal_after_audience_change_or_abort(
    tmp_path: Path, interruption: str
) -> None:
    now = utc_now()
    h = _SlotRoutedMockHarness(
        slot0=[{"json": _stage2(topic_summary="Start")}, {"json": _stage2(topic_summary="Reply")}],
        slot1=[{"json": _FIRST}, {"json": _continue("g1")}],
    )
    emitted: list[OutgoingAction] = []

    async def _sink(action: OutgoingAction) -> None:
        emitted.append(action)

    async with CognitiveEngine(
        db_path=tmp_path / f"tf_{interruption}.db",
        config_dir="config",
        llama_client=h.client,
        output_sinks=(_sink,),
    ) as engine:
        engine.configure_stream(
            ROOM, audience_mode="complete_member_list", known_audience_ids=("alice",)
        )
        await engine.handle_percept(
            _percept("alice", "@cat start", stream_id=ROOM, mention=True, timestamp=now)
        )
        (goal,) = engine.goals.active_goals_for_stream(ROOM)

        orig_reply = engine._stances.reply_without_tools

        async def _interrupt_before_reply(ctx: Any, ex: Any, st: Any) -> Any:
            if interruption == "audience":
                # Bump audience_revision directly (without aborting turn_abort) to exercise
                # the explicit audience re-check before `_update_goal_status(..., "completed")`.
                engine.world_state.configure_stream(ROOM, known_audience_ids=("alice", "bob"))
            else:
                ctx.turn_abort.set()
            return await orig_reply(ctx, ex, st)

        engine._stances.reply_without_tools = _interrupt_before_reply  # type: ignore[method-assign]
        res = await engine.handle_percept(
            _percept(
                "alice",
                "@cat finish up",
                stream_id=ROOM,
                mention=True,
                timestamp=now + timedelta(seconds=3),
            )
        )
        stored = await engine.store.get_goal(goal.goal_id)
    assert res is None
    assert len(emitted) == 1  # only the first turn's clarify reply
    assert stored is not None and stored.status == "active"


# ---------------------------------------------------------------------------
# 7. goal_ops: continue branch enforces 0.80 identity confidence floor
# ---------------------------------------------------------------------------


async def test_goal_continue_enforces_080_identity_confidence_floor(tmp_path: Path) -> None:
    now = utc_now()
    h = _SlotRoutedMockHarness(
        slot0=[
            {"json": _stage2(topic_summary="Start")},
            {"json": _stage2(topic_summary="Continue")},
        ],
        slot1=[{"json": _FIRST}, {"json": _continue("g1")}],
    )
    async with CognitiveEngine(
        db_path=tmp_path / "cont_conf.db",
        config_dir="config",
        llama_client=h.client,
    ) as engine:
        engine.configure_stream(ROOM, audience_mode="partial_unknown")
        await engine.handle_percept(
            _percept("alice", "@cat start", stream_id=ROOM, mention=True, timestamp=now)
        )
        (alice_goal,) = engine.goals.active_goals_for_stream(ROOM)
        assert alice_goal.owner_person_id == "alice"

        # Low-confidence speaker claiming Alice's identity (< 0.80) must NOT continue Alice's goal.
        low_conf_percept = Percept(
            timestamp=now + timedelta(seconds=5),
            stream_id=ROOM,
            modality="text",
            source=SourceHint(
                channel="test",
                external_id="alice",
                display_name="Alice",
                confidence=0.65,
            ),
            content="@cat the kitchen",
            signals={"direct_mention": True},
        )
        await engine.handle_percept(low_conf_percept)
        stored_alice = await engine.store.get_goal(alice_goal.goal_id)
        async with engine.store.read_conn.execute(
            "SELECT goal_id, owner_person_id, status FROM goals"
        ) as cur:
            all_goals = list(await cur.fetchall())
    assert stored_alice is not None and stored_alice.status == "active"
    assert len(all_goals) == 2
    other_goals = [row for row in all_goals if row[0] != str(alice_goal.goal_id)]
    assert len(other_goals) == 1 and other_goals[0][1] is None


# ---------------------------------------------------------------------------
# 8. worker_reentry: withhold legacy goal's raw summary (D-B)
# ---------------------------------------------------------------------------


async def test_worker_reentry_withholds_legacy_goal_raw_summary(tmp_path: Path) -> None:
    rig = _WorkerRig(tmp_path, [{"stance": "respond", "streamable_reply": "Done."}])
    rig.pause_worker()

    async def _strip_label(engine: CognitiveEngine) -> None:
        (goal,) = engine.goals.active_goals_for_stream(WK_ROOM)
        async with engine.store.transaction() as conn:
            await conn.execute(
                "UPDATE goals SET label_json = NULL WHERE goal_id = ?", (str(goal.goal_id),)
            )
        engine.goals._goals[goal.goal_id] = goal.model_copy(update={"label": None})
        engine.goals._goal_labels.pop(goal.goal_id, None)

    await rig.run(while_paused=_strip_label)
    reentry_prompt = rig.harness.recorded_prompts[1][1]
    assert "C0 worker goal" not in reentry_prompt
    assert "(summary withheld: unlabelled goal)" in reentry_prompt


# ---------------------------------------------------------------------------
# 9. MCPRegistry approval checks confirmation's own label expiry
# ---------------------------------------------------------------------------


async def test_approval_rejects_expired_confirmation_own_label(tmp_path: Path) -> None:
    now = utc_now()
    async with CognitiveEngine(
        db_path=tmp_path / "conf_exp.db",
        config_dir="config",
        llama_client=_SlotRoutedMockHarness().client,
    ) as engine:
        sit = engine.configure_stream(
            ROOM, audience_mode="complete_member_list", known_audience_ids=("alice",)
        )
        goal = await engine.goals.create_goal(
            stream_id=ROOM,
            owner_person_id="alice",
            visibility_scope=f"stream:{ROOM}",
            visibility_constraints=(f"stream:{ROOM}",),
            audience_revision=sit.audience_revision,
            label=_label(f"stream:{ROOM}", expires_at=now + timedelta(days=5)),
            summary="Unlock door",
            now=now,
        )
        action = await engine.actions.propose(
            goal_id=goal.goal_id,
            goal_version=goal.goal_version,
            call=DirectToolCallSpec(
                toolset="home",
                tool_name="home.unlock_door",
                target_resource="home.lock:front",
                arguments={"door": "front"},
            ),
            reversible=False,
            now=now,
        )
        # Confirmation TTL is still open (+120s), but its own proposal label expired at +10s.
        conf = await engine.goals.register_confirmation(
            action=action,
            stream_id=ROOM,
            action_summary="home.unlock_door({'door': 'front'})",
            required_approver_ids=("alice",),
            reason="high_risk",
            ttl_sec=120,
            label=_label(
                f"stream:{ROOM}",
                tainted=True,
                provenance="external_untrusted",
                expires_at=now + timedelta(seconds=10),
            ),
            now=now,
        )
        outcome = await engine.mcp.execute_approved_confirmation(
            conf.confirmation_id,
            approver_person_id="alice",
            approver_is_owner=True,
            approver_confidence=1.0,
            approver_permission=PermissionTier.OWNER,
            allowed_scopes=(f"stream:{ROOM}", "household", "public"),
            expected_audience_revision=sit.audience_revision,
            effective_label=_label(f"stream:{ROOM}", expires_at=now + timedelta(days=5)),
            now=now + timedelta(seconds=30),
        )
        assert outcome is None
        assert engine.home_mcp.locks["front"]["locked"] is True


# ---------------------------------------------------------------------------
# 10. ControlLane ambiguous approval prompt labels pre-v7 conf with SQLite-only goal
# ---------------------------------------------------------------------------


async def test_ambiguous_approval_prompt_labels_pre_v7_confirmation_when_goal_only_in_store(
    tmp_path: Path,
) -> None:
    now = utc_now()
    emitted: list[OutgoingAction] = []

    async def _sink(action: OutgoingAction) -> None:
        emitted.append(action)

    db = tmp_path / "ambig_prev7.db"
    async with CognitiveEngine(
        db_path=db,
        config_dir="config",
        llama_client=_SlotRoutedMockHarness().client,
        output_sinks=(_sink,),
    ) as engine:
        sit = engine.configure_stream(
            ROOM, audience_mode="complete_member_list", known_audience_ids=("alice",)
        )
        goal = await engine.goals.create_goal(
            stream_id=ROOM,
            owner_person_id="alice",
            visibility_scope=f"stream:{ROOM}",
            visibility_constraints=(f"stream:{ROOM}",),
            audience_revision=sit.audience_revision,
            label=_label(f"stream:{ROOM}"),
            summary="Two door unlocks",
            now=now,
        )
        for door in ("front", "back"):
            act = ActionRecord(
                idempotency_key=f"k_{door}",
                goal_id=goal.goal_id,
                goal_version=goal.goal_version,
                toolset="home",
                tool_name="home.unlock_door",
                target_resource=f"home.lock:{door}",
                arguments={"door": door},
                state=ActionState.PROPOSED,
                created_at=now,
                updated_at=now,
            )
            assert await engine.store.upsert_action_record(act)
            await engine.goals.register_confirmation(
                action=act,
                stream_id=ROOM,
                action_summary=f"home.unlock_door({door})",
                required_approver_ids=("alice",),
                reason="high_risk",
                ttl_sec=120,
                label=None,  # pre-v7 confirmation with no stored label
                now=now,
            )
        # Drop the goal from GoalManager RAM cache so _emit_ambiguous_confirmation_prompt
        # has to load it from SQLite.
        engine.goals._goals.pop(goal.goal_id, None)

        percept = _percept("alice", "@cat yes", stream_id=ROOM, mention=True, timestamp=now)
        ident = await engine.identity.resolve(percept.source, audience_mode=sit.audience_mode)
        prompt = await engine._control._emit_ambiguous_confirmation_prompt(
            percept=percept,
            sit=sit,
            ident=ident,
            vis_scope=f"stream:{ROOM}",
            allowed_scopes=(f"stream:{ROOM}", "household", "public"),
            source_event_id=str(percept.percept_id),
            percept_label=_label(f"stream:{ROOM}", source_ids=(str(percept.percept_id),)),
        )
    assert prompt is not None and prompt.label is not None
    assert prompt.label.context_tainted is True
    assert prompt.label.provenance == "inferred"


# ---------------------------------------------------------------------------
# 11. PerceptionTurn copied public parse drops private-lane intent/target/entities
# ---------------------------------------------------------------------------


async def test_copied_public_parse_drops_private_lane_intent_target_and_entities(
    tmp_path: Path,
) -> None:
    now = utc_now()
    secret_entity = "SECRET_CLINIC_ENTITY"
    secret_target = "SECRET_TARGET_NAME"
    h = _SlotRoutedMockHarness(
        slot0=[
            _gate("E"),
            {
                "json": {
                    **_stage2(
                        target_kind="person",
                        intent="statement_of_fact",
                        complexity_hint="complex",
                        topic_summary=f"Private {secret_entity}",
                        memory_queries=[],
                        mentioned_entities=[secret_entity],
                        matched_watch_indices=[0],
                    ),
                    "target_name": secret_target,
                }
            },
        ],
        slot1=[{"json": {"stance": "respond", "streamable_reply": "Okay."}}],
    )
    async with CognitiveEngine(
        db_path=tmp_path / "pub_parse.db",
        config_dir="config",
        llama_client=h.client,
    ) as engine:
        engine.configure_stream(
            ROOM, audience_mode="complete_member_list", known_audience_ids=("alice", "bob")
        )
        engine.configure_stream(DM, audience_mode="private_dm", known_audience_ids=("alice",))
        # Both a public watch (so room turn proceeds to Executive) and a private watch
        # (so Stage 2 ran with private watches in view).
        pub_w = WatchItem(
            owner_person_id="bob",
            visibility_scope="household",
            delivery_policy="current_stream",
            description="weather update",
            match_hints=("rain",),
            label=_label("household"),
        )
        priv_w = WatchItem(
            owner_person_id="alice",
            visibility_scope="private:alice",
            delivery_policy="private_dm_only",
            description=f"private {secret_entity}",
            match_hints=("clinic",),
            label=_label("private:alice", capture=CapturePolicy.PRIVATE_ONLY),
        )
        assert await engine.agenda.add_watch_item(pub_w, now=now) is not None
        assert await engine.agenda.add_watch_item(priv_w, now=now) is not None

        seen_perc: list[PerceptionResult] = []
        orig_first_pass = engine._executive_turn.first_pass

        async def _capture(ctx: Any, perc: PerceptionResult, st: Any) -> Any:
            seen_perc.append(perc)
            return await orig_first_pass(ctx, perc, st)

        engine._executive_turn.first_pass = _capture  # type: ignore[method-assign]
        await engine.handle_percept(
            _percept("bob", "looks like rain today", stream_id=ROOM, timestamp=now)
        )
    assert len(seen_perc) == 1
    pub = seen_perc[0].public_parsed
    assert pub.target_name is None
    assert pub.mentioned_entities == ()
    assert pub.matched_watch_indices == ()
    assert pub.intent == IntentType.QUESTION
    assert pub.target_kind == "unknown"
    assert pub.complexity_hint == "trivial"
    assert secret_entity not in pub.topic_summary
    assert secret_target not in str(pub.model_dump())


# ---------------------------------------------------------------------------
# 12. RetentionSweep tombstones expired watch_items (expires_at <= now)
# ---------------------------------------------------------------------------


async def test_retention_sweep_tombstones_expired_watch_items_and_is_idempotent(
    tmp_path: Path,
) -> None:
    now = utc_now()
    canary = "CANARY_EXPIRED_WATCH_DESC"
    db = tmp_path / "sweep_watch.db"
    async with CognitiveEngine(
        db_path=db,
        config_dir="config",
        llama_client=_SlotRoutedMockHarness().client,
    ) as engine:
        expired_w = WatchItem(
            owner_person_id="alice",
            visibility_scope="household",
            delivery_policy="current_stream",
            description=f"expired {canary}",
            match_hints=("canary",),
            expires_at=now - timedelta(hours=1),
            label=_label("household"),
        )
        live_w = WatchItem(
            owner_person_id="alice",
            visibility_scope="household",
            delivery_policy="current_stream",
            description="still active watch",
            match_hints=("active",),
            expires_at=now + timedelta(hours=1),
            label=_label("household"),
        )
        assert (
            await engine.agenda.add_watch_item(expired_w, now=now - timedelta(hours=2)) is not None
        )
        assert await engine.agenda.add_watch_item(live_w, now=now - timedelta(hours=2)) is not None

        rep1 = await engine.privacy.sweep_expired_retention(now=now)
        assert rep1.watch_items_purged == 1
        assert rep1.wal_truncated is True
        assert expired_w.watch_id not in engine.agenda._items
        assert live_w.watch_id in engine.agenda._items

        # Second sweep at the same instant is a clean no-op.
        rep2 = await engine.privacy.sweep_expired_retention(now=now)
        assert rep2.watch_items_purged == 0

    with closing(sqlite3.connect(db)) as raw:
        row = raw.execute(
            "SELECT description, match_hints_json, label_json, tombstoned_at "
            "FROM watch_items WHERE watch_id = ?",
            (str(expired_w.watch_id),),
        ).fetchone()
    assert row is not None
    assert row[0] == "" and row[1] == "[]" and row[2] is None and row[3] is not None
    # Verify canary bytes are gone from the DB + WAL after checkpoint.
    raw_bytes = b"".join(
        p.read_bytes() for p in tmp_path.iterdir() if p.name.startswith("sweep_watch.db")
    )
    assert canary.encode() not in raw_bytes

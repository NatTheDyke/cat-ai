"""
Deterministic Pass 5 Regression Suite covering ALL 16 Pass 5 findings:
- CRITICAL-1..3 (Information flow, private watch isolation, cancel declassification)
- HIGH-1..7 (Live cancel abort, AI efference LTM retention, STM expiry vs surviving
  reminders/watches, failed safety-stub resource redaction, RAM-only efference purge
  cascade, MCP dispatch revalidation, ambiguous confirm & closed-channel reminder guards)
- MEDIUM-1..6 (Deferred forget-candidate RAM capture, ungrounded/2-char guest dependency
  hardening, default expiry & visibility fail-closed guards, mid-emit SpeechStop reminder
  safety, Slot 0/1 budget/quarantine degradation, isolated receipt trace context hygiene)
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import httpx
import pytest

from cat_ai.config import load_config
from cat_ai.memory.privacy import PrivacyManager
from cat_ai.memory.sqlite_store import SqliteCognitiveStore, StoredReminder
from cat_ai.observability.trace_store import CognitiveTraceStore
from cat_ai.runtime.engine import CognitiveEngine
from cat_ai.runtime.llama_client import LlamaServerClient
from cat_ai.schemas.common import (
    ActionState,
    CapturePolicy,
    ContextFragment,
    InformationLabel,
    Modality,
    PermissionTier,
    PolicyDecision,
    ReminderDeliveryState,
    utc_now,
)
from cat_ai.schemas.executive import (
    DirectToolCallSpec,
    ExecuteToolsOutput,
    OutgoingAction,
)
from cat_ai.schemas.perception import AttentionSignals, Percept, SourceHint
from cat_ai.schemas.state import SituationalState, WatchItem
from cat_ai.security.context_assembler import (
    FAIL_CLOSED_SCOPE,
    build_restricted_commitment_bundle,
)
from cat_ai.state.world_state import WindowTurn

pytestmark = pytest.mark.asyncio


def _stage2(
    *,
    target_kind: str = "self",
    intent: str = "direct_request",
    topic_summary: str = "Request",
    memory_queries: list[str] | None = None,
    mentioned_entities: list[str] | None = None,
    matched_watch_indices: list[int] | None = None,
) -> dict[str, Any]:
    return {
        "target_kind": target_kind,
        "intent": intent,
        "fact_worthiness": "none",
        "complexity_hint": "trivial",
        "topic_summary": topic_summary,
        "memory_queries": memory_queries or [],
        "mentioned_entities": mentioned_entities or [],
        "matched_watch_indices": matched_watch_indices or [],
    }


def _gate(letter: str) -> dict[str, Any]:
    others = [c for c in ("S", "N", "E") if c != letter]
    return {
        "content": letter,
        "top_logprobs": [
            {"token": letter, "logprob": -0.05},
            {"token": others[0], "logprob": -3.5},
            {"token": others[1], "logprob": -4.0},
        ],
    }


def _percept(
    speaker: str | None,
    text: str,
    *,
    stream_id: str = "room:living_room",
    channel: str = "cli_sim",
    display_name: str | None = None,
    confidence: float = 1.0,
    mention: bool = False,
    private: bool = False,
    timestamp: datetime | None = None,
    offset_sec: int = 0,
) -> Percept:
    return Percept(
        timestamp=(timestamp or utc_now()) + timedelta(seconds=offset_sec),
        stream_id=stream_id,
        modality=Modality.TEXT,
        source=SourceHint(
            channel=channel,
            external_id=speaker,
            display_name=display_name or (speaker.title() if speaker else "Unknown"),
            confidence=confidence,
        ),
        content=text,
        signals=AttentionSignals(
            direct_mention=mention,
            is_private_channel=private,
        ),
    )


def _mock_client(
    script: list[dict[str, Any]],
    *,
    slots_provider: Callable[[], list[dict[str, Any]]] | None = None,
    recorded_prompts: list[str] | None = None,
) -> LlamaServerClient:
    queue = list(script)

    async def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/slots":
            if slots_provider is not None:
                return httpx.Response(200, json=slots_provider())
            return httpx.Response(
                200,
                json=[
                    {"id": 0, "is_processing": False, "state": 0},
                    {"id": 1, "is_processing": False, "state": 0},
                    {"id": 2, "is_processing": False, "state": 0},
                ],
            )
        if path == "/tokenize":
            body_tok = json.loads(request.content.decode("utf-8"))
            txt = str(body_tok.get("content", ""))
            return httpx.Response(200, json={"tokens": list(range(max(len(txt) // 3, 1)))})

        body = json.loads(request.content.decode("utf-8"))
        if path == "/apply-template":
            rendered = json.dumps(body.get("messages", "")) + "\n<|im_start|>assistant\n"
            return httpx.Response(200, json={"prompt": rendered})
        if (
            path == "/v1/chat/completions"
            and body.get("stream")
            and body.get("chat_template_kwargs", {}).get("enable_thinking")
        ):
            sse = (
                'data: {"choices":[{"delta":{"reasoning_content":"thinking"},"finish_reason":null}]}\n\n'
                'data: {"choices":[{"delta":{"content":"{"},"finish_reason":null}]}\n\n'
                "data: [DONE]\n\n"
            )
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"}, content=sse.encode("utf-8")
            )

        if not queue:
            raise AssertionError(f"Unexpected extra LLM request ({path}): {body}")
        spec = queue.pop(0)
        full_prompt = json.dumps(body.get("messages", body.get("prompt", "")))
        if recorded_prompts is not None:
            recorded_prompts.append(full_prompt)
        if "before_return" in spec:
            await spec["before_return"]()
        if "assert_prompt_not_contains" in spec:
            banned = (
                [spec["assert_prompt_not_contains"]]
                if isinstance(spec["assert_prompt_not_contains"], str)
                else spec["assert_prompt_not_contains"]
            )
            for b in banned:
                assert b not in full_prompt, f"Banned string {b!r} leaked into prompt!"

        if "top_logprobs" in spec:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {"content": spec["content"]},
                            "logprobs": {"content": [{"top_logprobs": spec["top_logprobs"]}]},
                        }
                    ]
                },
            )
        payload_str = json.dumps(spec["json"])
        if path == "/completion":
            return httpx.Response(200, json={"content": payload_str})
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": payload_str}}]},
        )

    return LlamaServerClient(
        base_url="http://mock.local",
        transport=httpx.MockTransport(handler),
    )


def _raw_db_and_wal_bytes(db_path: Path) -> bytes:
    data = db_path.read_bytes() if db_path.exists() else b""
    wal = db_path.with_name(f"{db_path.name}-wal")
    if wal.exists():
        data += wal.read_bytes()
    return data


# ===========================================================================
# CRITICAL-1: NO_STORE Bystander Canary Absent from parsed_json & DB/WAL Bytes
# ===========================================================================


async def test_pass5_critical1_nostore_bystander_absent_from_parsed_json_and_raw_db_bytes(
    tmp_path: Path,
) -> None:
    canary = "CANARY_BYSTANDER_PARSED"
    db_path = tmp_path / "crit1.db"
    script = [
        _gate("S"),
        {"json": _stage2(topic_summary=f"Chat {canary}")},
        {"json": {"stance": "respond", "streamable_reply": "Hi Alice!"}},
    ]

    async with CognitiveEngine(
        db_path=db_path,
        config_dir="config",
        llama_client=_mock_client(script),
    ) as engine:
        engine.configure_stream("room:normal", audience_mode="partial_unknown")

        # Unknown bystander (NO_STORE, RAM-only)
        await engine.handle_percept(
            _percept(
                None,
                f"Passing by {canary}",
                stream_id="room:normal",
                channel="mic_room",
                confidence=0.20,
            )
        )
        # Subsequent owner turn sees bystander in Stage 2 history; mock echoes canary into topic_summary
        p_owner = _percept("alice", "@cat hi there", stream_id="room:normal", mention=True, offset_sec=2)
        out = await engine.handle_percept(p_owner)
        assert out is not None

        async with engine.store.read_conn.execute(
            "SELECT parsed_json FROM short_term_events WHERE event_id = ?",
            (str(p_owner.percept_id),),
        ) as cur:
            row = await cur.fetchone()
            assert row is not None and row[0] is None

        for sql in (
            "SELECT COUNT(*) FROM short_term_events WHERE raw_content LIKE ? OR parsed_json LIKE ?",
            "SELECT COUNT(*) FROM cognitive_traces WHERE payload_json LIKE ?",
        ):
            n = sql.count("?")
            async with engine.store.read_conn.execute(sql, [f"%{canary}%"] * n) as cur:
                assert (await cur.fetchone())[0] == 0

        assert canary.encode() not in _raw_db_and_wal_bytes(db_path)

    assert canary.encode() not in _raw_db_and_wal_bytes(db_path)


# ===========================================================================
# CRITICAL-2: Private Watch Lane Never Launders Another Speaker's private:<other>
# ===========================================================================


async def test_pass5_critical2_private_watch_never_launders_other_speakers_private_only(
    tmp_path: Path,
) -> None:
    bob_secret = "CANARY_BOB_PRIVATE_SECRET"
    bob_secret_direct = "CANARY_BOB_DIRECT_PRIVATE"
    db_path = tmp_path / "crit2.db"

    # Unit check on _owner_scoped_observation_label algebra first
    bob_priv_label = InformationLabel(
        visibility_constraints=("private:bob",),
        capture_policy=CapturePolicy.PRIVATE_ONLY,
        provenance="user_stated",
        context_tainted=False,
    )
    scoped_fail = CognitiveEngine._owner_scoped_observation_label(bob_priv_label, "alice")
    assert scoped_fail.visibility_constraints == (FAIL_CLOSED_SCOPE,)
    assert scoped_fail.capture_policy == CapturePolicy.NO_STORE

    conj_fail = CognitiveEngine._owner_scoped_observation_label(
        InformationLabel(
            visibility_constraints=("household", "private:bob"),
            capture_policy=CapturePolicy.PRIVATE_ONLY,
            provenance="user_stated",
            context_tainted=False,
        ),
        "alice",
    )
    assert conj_fail.visibility_constraints == (FAIL_CLOSED_SCOPE,)

    fc_fail = CognitiveEngine._owner_scoped_observation_label(
        InformationLabel(
            visibility_constraints=(FAIL_CLOSED_SCOPE,),
            capture_policy=CapturePolicy.NORMAL,
            provenance="user_stated",
            context_tainted=False,
        ),
        "alice",
    )
    assert fc_fail.visibility_constraints == (FAIL_CLOSED_SCOPE,)

    same_owner_ok = CognitiveEngine._owner_scoped_observation_label(bob_priv_label, "bob")
    assert same_owner_ok.visibility_constraints == ("private:bob",)

    # End-to-end PRIVATE_ONLY room: Alice's private watch MUST NOT receive Bob's utterance in dm:alice!
    emitted: list[OutgoingAction] = []

    async def _sink(act: OutgoingAction) -> None:
        emitted.append(act)

    script = [
        # 1. Ambient Bob utterance in PRIVATE_ONLY room -> Stage 1 returns S (Alice watch excluded!)
        _gate("S"),
        # 2. Direct Bob utterance in PRIVATE_ONLY room -> replies to dm:bob only, ZERO dm:alice nudge!
        {"json": _stage2(topic_summary="Bob private question")},
        {"json": {"stance": "respond", "streamable_reply": "Kept private for Bob."}},
    ]

    async with CognitiveEngine(
        db_path=db_path,
        config_dir="config",
        llama_client=_mock_client(script),
        output_sinks=(_sink,),
    ) as engine:
        engine.configure_stream(
            "room:priv", audience_mode="partial_unknown", capture_policy=CapturePolicy.PRIVATE_ONLY
        )
        engine.configure_stream("dm:alice", audience_mode="private_dm", known_audience_ids=("alice",))
        engine.configure_stream("dm:bob", audience_mode="private_dm", known_audience_ids=("bob",))

        await engine.agenda.add_watch_item(
            WatchItem(
                owner_person_id="alice",
                visibility_scope="private:alice",
                delivery_policy="private_dm_only",
                description="Notify Alice on secret keyword",
                match_hints=("secret",),
                priority="high",
            )
        )

        res_ambient = await engine.handle_percept(
            _percept("bob", f"My private secret {bob_secret}", stream_id="room:priv")
        )
        assert res_ambient is None
        assert all(a.target_stream_id != "dm:alice" for a in emitted)
        assert all(bob_secret not in (a.text or "") for a in emitted)

        res_direct = await engine.handle_percept(
            _percept("bob", f"@cat my secret {bob_secret_direct}", stream_id="room:priv", mention=True, offset_sec=2)
        )
        assert res_direct is not None and res_direct.target_stream_id == "dm:bob"
        assert all(a.target_stream_id != "dm:alice" for a in emitted)
        assert all(bob_secret_direct not in (a.text or "") for a in emitted)

        # Window fragment filter: private:bob turn in recent_admitted MUST NOT enter Alice's DM nudge bundle!
        prompts: list[str] = []
        engine.client = _mock_client(
            [{"json": {"stance": "respond", "streamable_reply": "Alice nudge only."}}],
            recorded_prompts=prompts,
        )
        engine.executive._client = engine.client
        alice_watch = WatchItem(
            owner_person_id="alice",
            visibility_scope="private:alice",
            delivery_policy="private_dm_only",
            description="Watch pizza",
            match_hints=("pizza",),
        )
        bob_priv_turn = WindowTurn(
            event_id="bob_priv_win_ev",
            stream_id="room:shared",
            speaker_person_id="bob",
            speaker_label="Bob",
            speaker_permission=PermissionTier.HOUSEHOLD,
            identity_confidence=1.0,
            content=f"Bob secret {bob_secret}",
            is_efference_copy=False,
            timestamp=utc_now(),
            label=bob_priv_label,
        )
        trig = _percept("bob", "Let's order pizza", stream_id="room:shared")
        trig_ident = await engine.identity.resolve(trig.source, audience_mode="partial_unknown")
        trig_lbl = InformationLabel(
            visibility_constraints=("household",),
            capture_policy=CapturePolicy.NORMAL,
            provenance="user_stated",
            context_tainted=False,
            source_ids=(str(trig.percept_id),),
        )
        await engine._handle_ambient_private_watches(
            percept=trig,
            sit=engine.world_state.get_situation("room:shared"),
            ident=trig_ident,
            event_id=str(trig.percept_id),
            effective_capture=CapturePolicy.NORMAL,
            is_ephemeral=False,
            percept_label=trig_lbl,
            private_by_owner={"alice": [alice_watch]},
            recent_admitted=(bob_priv_turn,),
            recent_before_raw=(bob_priv_turn,),
            allowed_scopes=("household", "public"),
            parsed=engine.full_parser._fallback_parse("Pizza"),
            turn_abort=asyncio.Event(),
        )
        assert prompts and bob_secret not in prompts[0]


# ===========================================================================
# CRITICAL-3: _handle_cancel_shortcut Never Declassifies private:<owner> Summary
# ===========================================================================


async def test_pass5_critical3_cancel_shortcut_never_declassifies_private_goal_summary(
    tmp_path: Path,
) -> None:
    canary = "CANARY_ALICE_SALARY_SECRET"
    db_path = tmp_path / "crit3.db"
    emitted: list[OutgoingAction] = []

    async def _sink(act: OutgoingAction) -> None:
        emitted.append(act)

    async with CognitiveEngine(
        db_path=db_path,
        config_dir="config",
        llama_client=_mock_client([]),
        output_sinks=(_sink,),
    ) as engine:
        engine.configure_stream(
            "discord:solo",
            audience_mode="complete_member_list",
            known_audience_ids=("alice",),
        )
        sit1 = engine.world_state.get_situation("discord:solo")
        priv_label = InformationLabel(
            visibility_constraints=("private:alice",),
            capture_policy=CapturePolicy.NORMAL,
            provenance="user_stated",
            context_tainted=False,
            source_ids=("ev_alice_priv",),
        )
        g_priv = await engine.goals.create_goal(
            stream_id="discord:solo",
            owner_person_id="alice",
            visibility_scope="private:alice",
            visibility_constraints=("private:alice",),
            audience_revision=sit1.audience_revision,
            label=priv_label,
            summary=canary,
        )
        outcome = await engine.mcp.execute_call(
            call=DirectToolCallSpec(
                toolset="home",
                tool_name="home.get_lights",
                arguments={"room": "living_room"},
            ),
            goal=g_priv,
            speaker_person_id="alice",
            speaker_permission=PermissionTier.OWNER,
            identity_confidence=1.0,
            context_tainted=False,
            allowed_scopes=("private:alice", "household", "stream:discord:solo", "public"),
            effective_label=priv_label,
            expected_audience_revision=sit1.audience_revision,
        )
        assert outcome.action.state == ActionState.SUCCEEDED

        # Guest Charlie joins discord:solo -> private:alice is NO LONGER permitted in discord:solo!
        await engine.update_stream_config("discord:solo", known_audience_ids=("alice", "charlie"))

        cancel_out = await engine.handle_percept(
            _percept("alice", "@cat cancel", stream_id="discord:solo", mention=True, offset_sec=5)
        )
        assert cancel_out is not None
        assert cancel_out.target_stream_id == "discord:solo"
        assert cancel_out.text == "Cancelled 1 goal(s)."
        assert canary not in (cancel_out.text or "")
        assert "home.get_lights" not in (cancel_out.text or "")
        assert cancel_out.label is not None
        assert cancel_out.label.visibility_constraints == ("stream:discord:solo",)

        # Goal truly cancelled in store
        refreshed = await engine.store.get_goal(g_priv.goal_id)
        assert refreshed is not None and refreshed.status == "cancelled"

        # Cancel efference copy in STM does NOT contain canary
        async with engine.store.read_conn.execute(
            "SELECT COUNT(*) FROM short_term_events WHERE raw_content LIKE ?",
            (f"%{canary}%",),
        ) as cur:
            assert (await cur.fetchone())[0] == 0


# ===========================================================================
# HIGH-1: Singular @cat cancel Aborts Live Executive HTTP Decode (Alice & Bob)
# ===========================================================================


async def test_pass5_high1_singular_cancel_aborts_live_executive_decode_alice_and_bob(
    tmp_path: Path,
) -> None:
    # Part A: Alice singular @cat cancel aborts live HTTP decode WITHOUT manual unblock!
    alice_entered = asyncio.Event()
    alice_never_set = asyncio.Event()

    async def _slow_alice() -> None:
        alice_entered.set()
        await alice_never_set.wait()

    script_alice = [
        {"json": _stage2(topic_summary="Alice slow decode")},
        {
            "before_return": _slow_alice,
            "json": {"stance": "respond", "streamable_reply": "Should never finish"},
        },
    ]

    async with CognitiveEngine(
        db_path=tmp_path / "high1_alice.db",
        config_dir="config",
        llama_client=_mock_client(script_alice),
    ) as engine:
        engine.configure_stream("room:living_room", audience_mode="partial_unknown")
        t_alice = await engine.submit_percept(
            _percept("alice", "@cat write a long report", mention=True)
        )
        await asyncio.wait_for(alice_entered.wait(), timeout=2.0)

        t_cancel = await engine.submit_percept(
            _percept("alice", "@cat cancel", mention=True, offset_sec=1)
        )
        cancel_out = await asyncio.wait_for(t_cancel, timeout=2.0)
        assert cancel_out is not None and "Cancelled" in (cancel_out.text or "")

        # MUST abort and finish on its own with ZERO manual release!
        res_alice = await asyncio.wait_for(t_alice, timeout=2.0)
        assert res_alice is None
        assert not alice_never_set.is_set()

    # Part B: Bob singular @cat cancel (with an active Bob goal!) aborts live HTTP decode WITHOUT manual unblock!
    bob_entered = asyncio.Event()
    bob_never_set = asyncio.Event()

    async def _slow_bob() -> None:
        bob_entered.set()
        await bob_never_set.wait()

    script_bob = [
        {"json": _stage2(topic_summary="Bob slow decode")},
        {
            "before_return": _slow_bob,
            "json": {"stance": "respond", "streamable_reply": "Should never finish"},
        },
    ]

    async with CognitiveEngine(
        db_path=tmp_path / "high1_bob.db",
        config_dir="config",
        llama_client=_mock_client(script_bob),
    ) as engine:
        engine.configure_stream("room:living_room", audience_mode="partial_unknown")
        sit = engine.world_state.get_situation("room:living_room")
        g_bob = await engine.goals.create_goal(
            stream_id="room:living_room",
            owner_person_id="bob",
            visibility_scope="household",
            audience_revision=sit.audience_revision,
            summary="Bob active task",
        )
        t_bob = await engine.submit_percept(
            _percept("bob", "@cat research something slow", mention=True)
        )
        await asyncio.wait_for(bob_entered.wait(), timeout=2.0)

        t_cancel_bob = await engine.submit_percept(
            _percept("bob", "@cat cancel", mention=True, offset_sec=1)
        )
        cancel_bob_out = await asyncio.wait_for(t_cancel_bob, timeout=2.0)
        assert cancel_bob_out is not None and "Cancelled" in (cancel_bob_out.text or "")

        res_bob = await asyncio.wait_for(t_bob, timeout=2.0)
        assert res_bob is None
        assert not bob_never_set.is_set()
        g_bob_after = await engine.store.get_goal(g_bob.goal_id)
        assert g_bob_after is not None and g_bob_after.status == "cancelled"

    # Part C: Bob's singular @cat cancel MUST NOT abort Alice's in-flight decode!
    alice2_entered = asyncio.Event()
    alice2_release = asyncio.Event()

    async def _slow_alice2() -> None:
        alice2_entered.set()
        await alice2_release.wait()

    script_rbac = [
        {"json": _stage2(topic_summary="Alice protected decode")},
        {
            "before_return": _slow_alice2,
            "json": {"stance": "respond", "streamable_reply": "Alice completed intact!"},
        },
        # Bob's unauthorized/unmatched singular @cat cancel falls through to Stage 2 (Slot 0) -> ObserveOnly
        {"json": _stage2(intent="cancel_interrupt", topic_summary="Bob cancel attempt")},
        {"json": {"stance": "observe_only"}},
    ]

    async with CognitiveEngine(
        db_path=tmp_path / "high1_rbac.db",
        config_dir="config",
        llama_client=_mock_client(script_rbac),
    ) as engine:
        engine.configure_stream("room:living_room", audience_mode="partial_unknown")
        t_alice2 = await engine.submit_percept(
            _percept("alice", "@cat do alice work", mention=True)
        )
        await asyncio.wait_for(alice2_entered.wait(), timeout=2.0)

        t_bob_try = asyncio.create_task(
            engine.submit_percept(_percept("bob", "@cat cancel", mention=True, offset_sec=1))
        )
        await asyncio.sleep(0.05)
        assert not t_alice2.done(), "Bob's singular cancel unlawfully aborted Alice's decode!"

        alice2_release.set()
        res_alice2 = await asyncio.wait_for(t_alice2, timeout=2.0)
        assert res_alice2 is not None and "Alice completed intact" in (res_alice2.text or "")
        bob_inner = await asyncio.wait_for(t_bob_try, timeout=2.0)
        await asyncio.wait_for(bob_inner, timeout=2.0)


# ===========================================================================
# HIGH-2: AI Efference Ancestors ("self") Do Not Truncate Approved LTM to 1 Day
# ===========================================================================


async def test_pass5_high2_ai_efference_ancestors_do_not_truncate_approved_ltm_to_1d(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "high2.db"
    sec_cfg = load_config("config").security
    t0 = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)

    async with SqliteCognitiveStore(db_path) as store:
        privacy = PrivacyManager(store, security_cfg=sec_cfg)
        await store.upsert_person(
            person_id="alice", display_name="Alice", permission_tier=PermissionTier.OWNER
        )
        await store.upsert_person(
            person_id="bob", display_name="Bob", permission_tier=PermissionTier.HOUSEHOLD
        )

        # Bob human turn -> AI efference ("self", is_efference_copy=True) -> 365d Household LTM
        await store.append_short_term_event(
            event_id="ev_bob_human",
            trace_id=str(uuid4()),
            stream_id="room:living_room",
            visibility_scope="household",
            speaker_person_id="bob",
            raw_content="Bob prefers oat milk",
            provenance="user_stated",
            event_timestamp=t0,
            retention_expires_at=t0 + timedelta(days=90),
        )
        await store.append_short_term_event(
            event_id="ev_bob_eff",
            trace_id=str(uuid4()),
            stream_id="room:living_room",
            visibility_scope="household",
            speaker_person_id="self",
            raw_content="Noted that Bob prefers oat milk!",
            provenance="self_output",
            is_efference_copy=True,
            event_timestamp=t0 + timedelta(seconds=1),
            retention_expires_at=t0 + timedelta(days=90),
        )
        await store.add_derivation_edge(
            parent_id="ev_bob_human",
            parent_kind="short_term_event",
            child_id="ev_bob_eff",
            child_kind="short_term_event",
            now=t0,
        )
        await store.upsert_ltm_episode(
            episode_summary_id="ep_bob_365d",
            stream_id="room:living_room",
            summary_text="Bob prefers oat milk in coffee",
            participant_ids=("bob",),
            visibility_scope="household",
            retention_class="approved_ltm",
            content_expires_at=t0 + timedelta(days=365),
            episode_start=t0,
            episode_end=t0,
            created_at=t0,
            source_event_ids=("ev_bob_human", "ev_bob_eff"),
        )
        await store.upsert_belief_assertion(
            assertion_id="b_bob_365d",
            subject_key="bob",
            predicate="milk_pref",
            object_value="oat_milk",
            visibility_scope="household",
            retention_class="approved_ltm",
            content_expires_at=t0 + timedelta(days=365),
            source_event_time=t0,
            source_event_ids=("ev_bob_eff",),
        )

        # Alice owner human turn -> AI efference ("self") -> Indefinite Owner LTM
        await store.append_short_term_event(
            event_id="ev_alice_human",
            trace_id=str(uuid4()),
            stream_id="dm:alice",
            visibility_scope="private:alice",
            speaker_person_id="alice",
            raw_content="Alice loves green tea",
            provenance="user_stated",
            event_timestamp=t0,
            retention_expires_at=None,
        )
        await store.append_short_term_event(
            event_id="ev_alice_eff",
            trace_id=str(uuid4()),
            stream_id="dm:alice",
            visibility_scope="private:alice",
            speaker_person_id="self",
            raw_content="Remembering Alice loves green tea.",
            provenance="self_output",
            is_efference_copy=True,
            event_timestamp=t0 + timedelta(seconds=1),
            retention_expires_at=None,
        )
        await store.add_derivation_edge(
            parent_id="ev_alice_human",
            parent_kind="short_term_event",
            child_id="ev_alice_eff",
            child_kind="short_term_event",
            now=t0,
        )
        await store.upsert_ltm_episode(
            episode_summary_id="ep_alice_indef",
            stream_id="dm:alice",
            summary_text="Alice loves green tea",
            participant_ids=("alice",),
            visibility_scope="private:alice",
            retention_class="approved_ltm",
            content_expires_at=None,
            episode_start=t0,
            episode_end=t0,
            created_at=t0,
            source_event_ids=("ev_alice_human", "ev_alice_eff"),
        )

        # Day 100 sweep -> Bob's raw STM & efference expire, BOTH Bob's 365d LTM & Alice's indefinite LTM SURVIVE!
        t100 = t0 + timedelta(days=100)
        rep100 = await privacy.sweep_expired_retention(now=t100)
        assert rep100.stm_purged == 2
        assert rep100.episodes_purged == 0
        assert rep100.beliefs_purged == 0
        assert {e.episode_summary_id for e in await store.list_ltm_episodes(now=t100)} == {
            "ep_bob_365d",
            "ep_alice_indef",
        }
        assert [b.assertion_id for b in await store.list_belief_assertions(now=t100)] == [
            "b_bob_365d"
        ]

        # Day 366 sweep -> Bob's 365d LTM expires, Alice's indefinite LTM STILL survives!
        t366 = t0 + timedelta(days=366)
        rep366 = await privacy.sweep_expired_retention(now=t366)
        assert rep366.episodes_purged == 1
        assert rep366.beliefs_purged == 1
        assert [e.episode_summary_id for e in await store.list_ltm_episodes(now=t366)] == [
            "ep_alice_indef"
        ]


# ===========================================================================
# HIGH-3: Day 91 Raw STM Expiry Preserves Household Reminder & Watch (Live + Restart + Forget)
# ===========================================================================


async def test_pass5_high3_raw_stm_expiry_preserves_household_reminder_and_watch_live_and_restart(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "high3.db"
    t0 = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
    ev_bob = str(uuid4())
    rem_live_id = "rem_bob_day120_live"
    rem_restart_id = "rem_bob_day120_restart"
    watch_canary = "CANARY_BOB_DAY120_DENTIST"
    rem_canary = "CANARY_BOB_DAY120_REFILL"

    delivered: list[OutgoingAction] = []

    async def _sink(act: OutgoingAction) -> None:
        delivered.append(act)

    script = [
        # Trigger watch item LIVE after Day 91 sweep!
        _gate("E"),
        {
            "json": _stage2(
                target_kind="person",
                intent="casual_chat",
                topic_summary="Dentist mention",
                matched_watch_indices=[0],
            )
        },
        {"json": {"stance": "respond", "streamable_reply": f"Watch matched: {watch_canary}"}},
    ]

    async with CognitiveEngine(
        db_path=db_path,
        config_dir="config",
        llama_client=_mock_client(script),
        output_sinks=(_sink,),
    ) as eng1:
        eng1.configure_stream("room:living_room", audience_mode="partial_unknown")

        # Seed Bob's 90d raw STM event + Day-120 reminders + Household WatchItem
        await eng1.store.append_short_term_event(
            event_id=ev_bob,
            trace_id=str(uuid4()),
            stream_id="room:living_room",
            visibility_scope="household",
            speaker_person_id="bob",
            raw_content="Bob raw note at T0",
            provenance="user_stated",
            event_timestamp=t0,
            retention_expires_at=t0 + timedelta(days=90),
        )
        for rid, txt in ((rem_live_id, rem_canary), (rem_restart_id, f"{rem_canary}_RESTART")):
            await eng1.store.upsert_reminder(
                StoredReminder(
                    reminder_id=rid,
                    goal_id=None,
                    source_event_id=ev_bob,
                    owner_person_id="bob",
                    stream_id="room:living_room",
                    visibility_scope="household",
                    text=txt,
                    due_at_utc=(t0 + timedelta(days=120)).isoformat(),
                    due_at_label="Day 120",
                    status=ReminderDeliveryState.PENDING.value,
                    created_at=t0.isoformat(),
                )
            )
            await eng1.store.add_derivation_edge(
                parent_id=ev_bob,
                parent_kind="short_term_event",
                child_id=rid,
                child_kind="reminder",
                now=t0,
            )

        bob_watch = WatchItem(
            source_event_id=UUID(ev_bob),
            owner_person_id="bob",
            visibility_scope="household",
            delivery_policy="current_stream",
            description=f"Remind about {watch_canary}",
            match_hints=("dentist",),
        )
        await eng1.agenda.add_watch_item(bob_watch, now=t0)

        # Day 91 retention sweep: raw STM expires -> source_anchor created, reminders & watch SURVIVE!
        rep91 = await eng1.privacy.sweep_expired_retention(now=t0 + timedelta(days=91))
        assert rep91.stm_purged == 1
        assert rep91.reminders_purged == 0
        assert rep91.watch_items_purged == 0
        assert await eng1.store.get_source_anchor(ev_bob) is not None

        # LIVE (before restart!): claim_reminder_due succeeds!
        claimed_live = await eng1.store.claim_reminder_due(
            rem_live_id,
            expected_statuses=(ReminderDeliveryState.PENDING.value,),
        )
        assert claimed_live is not None
        assert claimed_live.source_event_id is None

        # LIVE (before restart!): surviving WatchItem still triggers cleanly!
        watch_out = await eng1.handle_percept(
            _percept("alice", "Did we schedule the dentist appointment?", timestamp=t0 + timedelta(days=92))
        )
        assert watch_out is not None and watch_canary in (watch_out.text or "")

    # RESTART: second Day-120 reminder & watch item STILL claimable & active after fresh reopen!
    async with CognitiveEngine(
        db_path=db_path,
        config_dir="config",
        llama_client=_mock_client([]),
    ) as eng2:
        claimed_restart = await eng2.store.claim_reminder_due(
            rem_restart_id,
            expected_statuses=(ReminderDeliveryState.PENDING.value,),
        )
        assert claimed_restart is not None

        # Subsequent explicit forget by Bob via source_anchor wipes surviving reminders, watch & GCs anchor!
        roots = await eng2.privacy.resolve_forget_targets(
            queries=[rem_canary],
            actor_person_id="bob",
            actor_permission=PermissionTier.HOUSEHOLD,
            allowed_visibility_scopes=("household",),
        )
        assert ev_bob in roots
        rep_forget = await eng2.privacy.purge_events(roots, now=t0 + timedelta(days=125))
        assert rep_forget.reminders_purged >= 1
        assert rep_forget.watch_items_purged == 1
        assert rep_forget.anchors_removed == 1
        assert await eng2.store.get_source_anchor(ev_bob) is None
        assert await eng2.store.get_reminder(rem_restart_id) is None
        assert await eng2.store.list_watch_items() == []


# ===========================================================================
# HIGH-4: Failed Safety Stub Strips Arbitrary target_resource (0 Canary Bytes)
# ===========================================================================


async def test_pass5_high4_failed_action_stub_strips_unvalidated_target_resource(
    tmp_path: Path,
) -> None:
    canary_room = "secret_bunker_canary_98765"
    db_path = tmp_path / "high4.db"

    async with CognitiveEngine(
        db_path=db_path,
        config_dir="config",
        llama_client=_mock_client([]),
    ) as engine:
        engine.configure_stream("room:living_room", audience_mode="partial_unknown")
        sit = engine.world_state.get_situation("room:living_room")

        ev_fail = str(uuid4())
        ev_ok = str(uuid4())
        for eid, txt in ((ev_fail, f"Set {canary_room}"), (ev_ok, "Set living_room to 72")):
            await engine.store.append_short_term_event(
                event_id=eid,
                trace_id=str(uuid4()),
                stream_id="room:living_room",
                visibility_scope="household",
                speaker_person_id="alice",
                raw_content=txt,
                provenance="user_stated",
                event_timestamp=utc_now(),
            )

        g_fail = await engine.goals.create_goal(
            stream_id="room:living_room",
            owner_person_id="alice",
            visibility_scope="household",
            audience_revision=sit.audience_revision,
            summary="Fail thermostat",
            source_event_id=ev_fail,
        )
        out_fail = await engine.mcp.execute_call(
            call=DirectToolCallSpec(
                toolset="home",
                tool_name="home.set_thermostat",
                arguments={"room": canary_room, "target_f": 70},
            ),
            goal=g_fail,
            speaker_person_id="alice",
            speaker_permission=PermissionTier.OWNER,
            identity_confidence=1.0,
            context_tainted=False,
            source_event_id=ev_fail,
            expected_audience_revision=sit.audience_revision,
        )
        assert out_fail.action.state == ActionState.FAILED

        g_ok = await engine.goals.create_goal(
            stream_id="room:living_room",
            owner_person_id="alice",
            visibility_scope="household",
            audience_revision=sit.audience_revision,
            summary="OK thermostat",
            source_event_id=ev_ok,
        )
        out_ok = await engine.mcp.execute_call(
            call=DirectToolCallSpec(
                toolset="home",
                tool_name="home.set_thermostat",
                arguments={"room": "living_room", "target_f": 72},
            ),
            goal=g_ok,
            speaker_person_id="alice",
            speaker_permission=PermissionTier.OWNER,
            identity_confidence=1.0,
            context_tainted=False,
            source_event_id=ev_ok,
            expected_audience_revision=sit.audience_revision,
        )
        assert out_ok.action.state == ActionState.SUCCEEDED

        rep = await engine.privacy.purge_events([ev_fail, ev_ok])
        assert rep.actions_redacted_stubs == 2

        stub_fail = await engine.store.get_action_record(out_fail.action.action_id)
        stub_ok = await engine.store.get_action_record(out_ok.action.action_id)
        assert stub_fail is not None and stub_fail.target_resource is None
        assert stub_fail.arguments == {}
        assert stub_ok is not None and stub_ok.target_resource == "home.thermostat:living_room"
        assert stub_ok.arguments == {}
        assert canary_room.encode() not in _raw_db_and_wal_bytes(db_path)

    assert canary_room.encode() not in _raw_db_and_wal_bytes(db_path)


# ===========================================================================
# HIGH-5: RAM-Only NO_STORE Efference Quoting Persisted E1 Evicted on Purge
# ===========================================================================


async def test_pass5_high5_ram_only_nostore_efference_evicted_on_persisted_parent_purge(
    tmp_path: Path,
) -> None:
    canary = "CANARY_RAM_EFFERENCE_ESCAPE"
    db_path = tmp_path / "high5.db"
    script = [
        # 1. Unknown bystander (NO_STORE) in room -> Stage 1 S
        _gate("S"),
        # 2. Alice persists E1 (stream:room:living_room, persisted in STM!) while bystander sits in RAM
        {"json": _stage2(topic_summary="Alice secret")},
        {"json": {"stance": "respond", "streamable_reply": "Got it, Alice."}},
        # 3. Alice asks to repeat -> RAM-only NO_STORE efference inherits E1 in source_ids & quotes CANARY!
        {"json": _stage2(topic_summary="Repeat secret")},
        {"json": {"stance": "respond", "streamable_reply": f"You said {canary}!"}},
    ]

    async with CognitiveEngine(
        db_path=db_path,
        config_dir="config",
        llama_client=_mock_client(script),
    ) as engine:
        engine.configure_stream("room:living_room", audience_mode="partial_unknown")

        await engine.handle_percept(
            _percept(None, "Just walking through", channel="mic_room", confidence=0.20, offset_sec=0)
        )

        p_secret = _percept("alice", f"@cat my secret is {canary}", mention=True, offset_sec=1)
        await engine.handle_percept(p_secret)
        assert await engine.store.get_short_term_event(str(p_secret.percept_id)) is not None

        out_rep = await engine.handle_percept(
            _percept("alice", "@cat repeat my secret", mention=True, offset_sec=2)
        )
        assert out_rep is not None and canary in (out_rep.text or "")
        assert out_rep.label is not None
        assert out_rep.label.capture_policy == CapturePolicy.NO_STORE
        assert str(p_secret.percept_id) in out_rep.label.source_ids

        # Confirm RAM-only efference is present in RAM right before purge
        assert any(
            t.is_efference_copy and canary in t.content
            for t in engine.world_state.get_recent_turns("room:living_room")
        )

        # Purge E1 -> MUST cascade in RAM and evict the NO_STORE efference turn quoting E1!
        await engine.privacy.purge_events([str(p_secret.percept_id)])
        remaining = engine.world_state.get_recent_turns("room:living_room", limit=20)
        assert all(canary not in t.content for t in remaining)


# ===========================================================================
# HIGH-6: MCP Dispatch Denies Removed Member, Rev Drift, and Expired Labels
# ===========================================================================


async def test_pass5_high6_mcp_dispatch_denies_removed_member_rev_drift_and_expired_label(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "high6.db"

    async with CognitiveEngine(
        db_path=db_path,
        config_dir="config",
        llama_client=_mock_client([]),
    ) as engine:
        # (a) Mid-turn member removal from complete_member_list stream
        engine.configure_stream(
            "discord:ab",
            audience_mode="complete_member_list",
            known_audience_ids=("alice", "bob"),
        )
        sit_ab = engine.world_state.get_situation("discord:ab")
        g_bob = await engine.goals.create_goal(
            stream_id="discord:ab",
            owner_person_id="bob",
            visibility_scope="stream:discord:ab",
            audience_revision=sit_ab.audience_revision,
            summary="Bob toggle light",
        )
        await engine.update_stream_config("discord:ab", known_audience_ids=("alice",))
        orig_light = engine.home_mcp.lights["kitchen"]["on"]
        out_removed = await engine.mcp.execute_call(
            call=DirectToolCallSpec(
                toolset="home",
                tool_name="home.toggle_light",
                arguments={"room": "kitchen", "on": not orig_light},
            ),
            goal=g_bob,
            speaker_person_id="bob",
            speaker_permission=PermissionTier.HOUSEHOLD,
            identity_confidence=1.0,
            context_tainted=False,
        )
        assert out_removed.decision == PolicyDecision.DENY
        assert out_removed.action.state == ActionState.DENIED
        assert engine.home_mcp.lights["kitchen"]["on"] == orig_light

        # (b) audience_revision drift while speaker remains a member
        engine.configure_stream(
            "discord:ab2",
            audience_mode="complete_member_list",
            known_audience_ids=("alice", "bob"),
        )
        rev1 = engine.world_state.get_audience_revision("discord:ab2")
        g_bob2 = await engine.goals.create_goal(
            stream_id="discord:ab2",
            owner_person_id="bob",
            visibility_scope="stream:discord:ab2",
            audience_revision=rev1,
            summary="Bob rev drift light",
        )
        await engine.update_stream_config(
            "discord:ab2", known_audience_ids=("alice", "bob", "charlie")
        )
        out_drift = await engine.mcp.execute_call(
            call=DirectToolCallSpec(
                toolset="home",
                tool_name="home.toggle_light",
                arguments={"room": "kitchen", "on": not orig_light},
            ),
            goal=g_bob2,
            speaker_person_id="bob",
            speaker_permission=PermissionTier.HOUSEHOLD,
            identity_confidence=1.0,
            context_tainted=False,
            expected_audience_revision=rev1,
        )
        assert out_drift.decision == PolicyDecision.DENY
        assert out_drift.reason == "audience_revision_changed_before_dispatch"
        assert engine.home_mcp.lights["kitchen"]["on"] == orig_light

        # (c) Expired InformationLabel in execute_call
        engine.configure_stream("room:living_room", audience_mode="partial_unknown")
        sit_lr = engine.world_state.get_situation("room:living_room")
        g_exp = await engine.goals.create_goal(
            stream_id="room:living_room",
            owner_person_id="alice",
            visibility_scope="household",
            audience_revision=sit_lr.audience_revision,
            summary="Expired thermostat",
        )
        expired_lbl = InformationLabel(
            visibility_constraints=("household",),
            capture_policy=CapturePolicy.NORMAL,
            provenance="user_stated",
            context_tainted=False,
            content_expires_at=utc_now() - timedelta(days=1),
        )
        orig_temp = engine.home_mcp.thermostats["living_room"]["target_f"]
        out_exp = await engine.mcp.execute_call(
            call=DirectToolCallSpec(
                toolset="home",
                tool_name="home.set_thermostat",
                arguments={"room": "living_room", "target_f": 80},
            ),
            goal=g_exp,
            speaker_person_id="alice",
            speaker_permission=PermissionTier.OWNER,
            identity_confidence=1.0,
            context_tainted=False,
            effective_label=expired_lbl,
            expected_audience_revision=sit_lr.audience_revision,
        )
        assert out_exp.decision == PolicyDecision.DENY
        assert out_exp.reason == "information_label_expired"
        assert engine.home_mcp.thermostats["living_room"]["target_f"] == orig_temp

        # (d) Same 3 checks on execute_approved_confirmation (HIGH_RISK_WRITE unlock_door)
        engine.configure_stream(
            "discord:ab3",
            audience_mode="complete_member_list",
            known_audience_ids=("alice", "bob"),
        )
        rev_ab3 = engine.world_state.get_audience_revision("discord:ab3")
        g_conf = await engine.goals.create_goal(
            stream_id="discord:ab3",
            owner_person_id="alice",
            visibility_scope="stream:discord:ab3",
            audience_revision=rev_ab3,
            summary="Unlock front door",
        )
        req_out = await engine.mcp.execute_call(
            call=DirectToolCallSpec(
                toolset="home",
                tool_name="home.unlock_door",
                arguments={"door": "front"},
            ),
            goal=g_conf,
            speaker_person_id="alice",
            speaker_permission=PermissionTier.OWNER,
            identity_confidence=1.0,
            context_tainted=False,
            expected_audience_revision=rev_ab3,
        )
        assert req_out.pending_confirmation is not None
        cid = req_out.pending_confirmation.confirmation_id
        assert engine.home_mcp.locks["front"]["locked"] is True

        # 1) Expired label -> denied (returns None)
        assert (
            await engine.mcp.execute_approved_confirmation(
                cid,
                approver_person_id="alice",
                approver_is_owner=True,
                approver_confidence=1.0,
                approver_permission=PermissionTier.OWNER,
                expected_audience_revision=rev_ab3,
                effective_label=expired_lbl,
            )
            is None
        )
        assert engine.home_mcp.locks["front"]["locked"] is True

        # 2) audience_revision drift -> denied (returns None)
        await engine.update_stream_config("discord:ab3", known_audience_ids=("alice", "bob", "charlie"))
        assert (
            await engine.mcp.execute_approved_confirmation(
                cid,
                approver_person_id="alice",
                approver_is_owner=True,
                approver_confidence=1.0,
                approver_permission=PermissionTier.OWNER,
                expected_audience_revision=rev_ab3,
            )
            is None
        )
        assert engine.home_mcp.locks["front"]["locked"] is True

        # 3) Approver removed from channel -> denied even if expected_audience_revision matches new rev!
        await engine.update_stream_config("discord:ab3", known_audience_ids=("bob",))
        rev_after_remove = engine.world_state.get_audience_revision("discord:ab3")
        assert (
            await engine.mcp.execute_approved_confirmation(
                cid,
                approver_person_id="alice",
                approver_is_owner=True,
                approver_confidence=1.0,
                approver_permission=PermissionTier.OWNER,
                expected_audience_revision=rev_after_remove,
            )
            is None
        )
        assert engine.home_mcp.locks["front"]["locked"] is True


# ===========================================================================
# HIGH-7: Ambiguous Confirmation Filtering & Closed-Channel Reminder Redirect
# ===========================================================================


async def test_pass5_high7_ambiguous_confirmation_filter_and_closed_channel_reminder_redirect(
    tmp_path: Path,
) -> None:
    vault_canary = "secret_vault_door"
    rem_canary_1 = "CANARY_ALICE_CHAN_REM_REMOVED"
    rem_canary_2 = "CANARY_ALICE_CHAN_REM_GUEST"
    db_path = tmp_path / "high7.db"
    emitted: list[OutgoingAction] = []

    async def _sink(act: OutgoingAction) -> None:
        emitted.append(act)

    async with CognitiveEngine(
        db_path=db_path,
        config_dir="config",
        llama_client=_mock_client([]),
        output_sinks=(_sink,),
    ) as engine:
        engine.configure_stream("room:living_room", audience_mode="partial_unknown")
        sit_lr = engine.world_state.get_situation("room:living_room")

        # Part A1: Alice has a private:alice pending confirmation; Bob has 2 household pending confirmations
        priv_lbl = InformationLabel(
            visibility_constraints=("private:alice",),
            capture_policy=CapturePolicy.NORMAL,
            provenance="user_stated",
            context_tainted=False,
        )
        g_alice_priv = await engine.goals.create_goal(
            stream_id="room:living_room",
            owner_person_id="alice",
            visibility_scope="private:alice",
            visibility_constraints=("private:alice",),
            audience_revision=sit_lr.audience_revision,
            label=priv_lbl,
            summary="Alice secret vault",
        )
        act_alice = await engine.actions.propose(
            goal_id=g_alice_priv.goal_id,
            goal_version=g_alice_priv.goal_version,
            call=DirectToolCallSpec(
                toolset="home",
                tool_name="home.unlock_door",
                arguments={"door": vault_canary},
            ),
            reversible=True,
        )
        await engine.goals.register_confirmation(
            action=act_alice,
            stream_id="room:living_room",
            action_summary=f'home.unlock_door({{"door": "{vault_canary}"}})',
            required_approver_ids=("alice",),
            reason="high_risk_write",
            ttl_sec=120,
        )

        hh_lbl = InformationLabel(
            visibility_constraints=("household",),
            capture_policy=CapturePolicy.NORMAL,
            provenance="user_stated",
            context_tainted=False,
        )
        g_bob_hh = await engine.goals.create_goal(
            stream_id="room:living_room",
            owner_person_id="bob",
            visibility_scope="household",
            visibility_constraints=("household",),
            audience_revision=sit_lr.audience_revision,
            label=hh_lbl,
            summary="Bob lights",
        )
        for room in ("kitchen", "porch"):
            act_b = await engine.actions.propose(
                goal_id=g_bob_hh.goal_id,
                goal_version=g_bob_hh.goal_version,
                call=DirectToolCallSpec(
                    toolset="home",
                    tool_name="home.toggle_light",
                    arguments={"room": room, "on": True},
                ),
                reversible=True,
            )
            await engine.goals.register_confirmation(
                action=act_b,
                stream_id="room:living_room",
                action_summary=f'home.toggle_light({{"on": true, "room": "{room}"}})',
                required_approver_ids=("bob", "alice"),
                reason="tainted_context",
                ttl_sec=120,
            )

        out_bob = await engine.handle_percept(
            _percept("bob", "@cat yes", stream_id="room:living_room", mention=True)
        )
        assert out_bob is not None
        assert "Multiple confirmations" in (out_bob.text or "")
        assert "kitchen" in (out_bob.text or "") and "porch" in (out_bob.text or "")
        assert vault_canary not in (out_bob.text or "")
        assert "unlock_door" not in (out_bob.text or "")
        # Ambiguous confirmation prompt MUST NOT persist efference to SQLite!
        async with engine.store.read_conn.execute(
            "SELECT COUNT(*) FROM short_term_events WHERE is_efference_copy = 1 AND raw_content LIKE '%Multiple confirmations%'"
        ) as cur:
            assert (await cur.fetchone())[0] == 0

        # Part A2: When NO pending confirmation is visible to current audience -> generic prompt!
        engine.configure_stream(
            "discord:solo",
            audience_mode="complete_member_list",
            known_audience_ids=("alice",),
        )
        sit_solo = engine.world_state.get_situation("discord:solo")
        g_solo = await engine.goals.create_goal(
            stream_id="discord:solo",
            owner_person_id="alice",
            visibility_scope="private:alice",
            visibility_constraints=("private:alice",),
            audience_revision=sit_solo.audience_revision,
            label=priv_lbl,
            summary="Solo private actions",
        )
        for door in ("front", "back"):
            a_s = await engine.actions.propose(
                goal_id=g_solo.goal_id,
                goal_version=g_solo.goal_version,
                call=DirectToolCallSpec(
                    toolset="home",
                    tool_name="home.unlock_door",
                    arguments={"door": door},
                ),
                reversible=True,
            )
            await engine.goals.register_confirmation(
                action=a_s,
                stream_id="discord:solo",
                action_summary=f'home.unlock_door({{"door": "{door}_{vault_canary}"}})',
                required_approver_ids=("alice",),
                reason="high_risk_write",
                ttl_sec=120,
            )
        await engine.update_stream_config("discord:solo", known_audience_ids=("alice", "charlie"))
        out_generic = await engine.handle_percept(
            _percept("alice", "@cat yes", stream_id="discord:solo", mention=True, offset_sec=2)
        )
        assert out_generic is not None
        assert (
            out_generic.text
            == "You have multiple pending confirmations; please specify which one you mean."
        )
        assert vault_canary not in (out_generic.text or "")

        # Part B1: Closed-channel reminder when Alice is removed from discord:ab -> redirects to dm:alice!
        emitted.clear()
        engine.configure_stream(
            "discord:ab",
            audience_mode="complete_member_list",
            known_audience_ids=("alice", "bob"),
        )
        engine.configure_stream("dm:alice", audience_mode="private_dm", known_audience_ids=("alice",))
        r1 = await engine.personal_mcp.invoke(
            "personal.create_reminder",
            {"text": rem_canary_1, "delay_sec": 0.05},
            caller_person_id="alice",
            stream_id="discord:ab",
            visibility_scope="stream:discord:ab",
        )
        await engine.update_stream_config("discord:ab", known_audience_ids=("bob", "charlie"))
        task1 = engine.personal_mcp._timer_tasks.get(r1["reminder_id"])
        if task1 is not None:
            await asyncio.wait_for(task1, timeout=2.0)
        assert any(
            a.target_stream_id == "dm:alice" and rem_canary_1 in (a.text or "") for a in emitted
        )
        assert all(a.target_stream_id != "discord:ab" for a in emitted)

        # Part B2: Closed-channel reminder when guest Charlie joins discord:ab2 (Alice still member) -> redirects to dm:alice!
        emitted.clear()
        engine.configure_stream(
            "discord:ab2",
            audience_mode="complete_member_list",
            known_audience_ids=("alice", "bob"),
        )
        r2 = await engine.personal_mcp.invoke(
            "personal.create_reminder",
            {"text": rem_canary_2, "delay_sec": 0.05},
            caller_person_id="alice",
            stream_id="discord:ab2",
            visibility_scope="stream:discord:ab2",
        )
        await engine.update_stream_config(
            "discord:ab2", known_audience_ids=("alice", "bob", "charlie")
        )
        task2 = engine.personal_mcp._timer_tasks.get(r2["reminder_id"])
        if task2 is not None:
            await asyncio.wait_for(task2, timeout=2.0)
        assert any(
            a.target_stream_id == "dm:alice" and rem_canary_2 in (a.text or "") for a in emitted
        )
        assert all(a.target_stream_id != "discord:ab2" for a in emitted)


# ===========================================================================
# MEDIUM-1: Forget Candidates Do Not Linger in RAM After Stage 1 S or Abort
# ===========================================================================


async def test_pass5_medium1_forget_candidate_does_not_linger_in_ram_on_stage1_s_or_abort(
    tmp_path: Path,
) -> None:
    canary_s = "CANARY_FORGET_STAGE1_S"
    canary_abort = "CANARY_FORGET_STAGE2_ABORT"
    db_path = tmp_path / "med1.db"
    script = [
        _gate("S"),
        # 3rd percept (confirmed non-forget) -> Stage 2 direct_request + Executive respond
        {"json": _stage2(intent="direct_request", topic_summary="Buy eggs reminder")},
        {"json": {"stance": "respond", "streamable_reply": "I'll help you remember eggs!"}},
    ]

    async with CognitiveEngine(
        db_path=db_path,
        config_dir="config",
        llama_client=_mock_client(script),
    ) as engine:
        engine.configure_stream("room:living_room", audience_mode="partial_unknown")

        # 1. Forget candidate gets Stage 1 -> S -> MUST NOT linger in RAM or SQLite!
        res_s = await engine.handle_percept(_percept("bob", f"Hey Alice, forget {canary_s}"))
        assert res_s is None
        turns = engine.world_state.get_recent_turns("room:living_room", limit=20, include_expired=True)
        assert all(canary_s not in t.content for t in turns)

        # 2. Forget candidate hits all slots quarantined (Stage 2 abort/error) -> MUST NOT linger in RAM!
        for s_id in range(engine.inference_queue.parallel_slots):
            engine.inference_queue.quarantine_slot(s_id)
        res_q = await engine.handle_percept(
            _percept("bob", f"@cat erase {canary_abort}", mention=True, offset_sec=1)
        )
        for s_id in range(engine.inference_queue.parallel_slots):
            engine.inference_queue.clear_quarantine(s_id)
        assert res_q is None
        turns_after = engine.world_state.get_recent_turns(
            "room:living_room", limit=20, include_expired=True
        )
        assert all(canary_abort not in t.content for t in turns_after)

        # 3. Non-forget phrasing ("don't forget to buy eggs") confirmed by Stage 2 IS recorded normally!
        p_keep = _percept(
            "alice", "@cat don't forget to buy eggs", mention=True, offset_sec=2
        )
        res_keep = await engine.handle_percept(p_keep)
        assert res_keep is not None
        turns_keep = engine.world_state.get_recent_turns("room:living_room", limit=20)
        assert any("buy eggs" in t.content for t in turns_keep)
        assert await engine.store.get_short_term_event(str(p_keep.percept_id)) is not None


# ===========================================================================
# MEDIUM-2: 2-Char Numbers & Stopword/Target Guest Dependencies Not Dropped
# ===========================================================================


async def test_pass5_medium2_guest_2char_number_and_stopword_args_not_dropped(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "med2.db"
    now = utc_now()
    charlie_exp = now + timedelta(days=7)

    async with CognitiveEngine(
        db_path=db_path,
        config_dir="config",
        llama_client=_mock_client([]),
    ) as engine:
        engine.configure_stream("room:living_room", audience_mode="partial_unknown")
        sit = engine.world_state.get_situation("room:living_room")

        charlie_turn = WindowTurn(
            event_id="charlie_ev_85_back",
            stream_id="room:living_room",
            speaker_person_id="charlie",
            speaker_label="Charlie",
            speaker_permission=PermissionTier.GUEST,
            identity_confidence=1.0,
            content="I'm freezing, crank it to 85 and open the back door",
            is_efference_copy=False,
            timestamp=now,
            label=InformationLabel(
                visibility_constraints=("stream:room:living_room",),
                capture_policy=CapturePolicy.NORMAL,
                provenance="external_untrusted",
                context_tainted=True,
                retention_class="raw",
                content_expires_at=charlie_exp,
                source_ids=("charlie_ev_85_back",),
            ),
        )
        from cat_ai.schemas.common import ContextFragment

        alice_do_that = build_restricted_commitment_bundle(
            situation=sit,
            allowed_scopes=("stream:room:living_room", "public"),
            current_request=ContextFragment(
                fragment_id="alice_do_that_ev",
                kind="current_request",
                content="Alice: @cat okay do that",
                label=InformationLabel(
                    visibility_constraints=("stream:room:living_room",),
                    capture_policy=CapturePolicy.NORMAL,
                    provenance="user_stated",
                    context_tainted=False,
                    retention_class="raw",
                    content_expires_at=None,
                    source_ids=("alice_do_that_ev",),
                ),
            ),
            now=now,
        )
        broad_proposal = ExecuteToolsOutput(
            goal_summary="Adjust temperature",
            direct_tool_calls=(
                DirectToolCallSpec(
                    toolset="home",
                    tool_name="home.set_thermostat",
                    arguments={"room": "living_room", "target_f": 85},
                ),
                DirectToolCallSpec(
                    toolset="home",
                    tool_name="home.unlock_door",
                    arguments={"door": "back"},
                ),
            ),
        )
        resolved = engine._resolve_commitment_label(
            out=broad_proposal,
            commitment_bundle=alice_do_that,
            admitted_window_turns=(charlie_turn,),
            speaker_person_id="alice",
        )
        assert "charlie_ev_85_back" in resolved.source_ids
        assert resolved.context_tainted is True
        assert resolved.content_expires_at == charlie_exp

        # Indirect paraphrase with ZERO shared words still fails closed because args are ungrounded!
        charlie_paraphrase = dataclasses.replace(
            charlie_turn,
            event_id="charlie_ev_warm",
            content="Brrr make it cozier in here",
            label=charlie_turn.effective_label.model_copy(
                update={"source_ids": ("charlie_ev_warm",)}
            ),
        )
        resolved_para = engine._resolve_commitment_label(
            out=ExecuteToolsOutput(
                goal_summary="Heat room",
                direct_tool_calls=(
                    DirectToolCallSpec(
                        toolset="home",
                        tool_name="home.set_thermostat",
                        arguments={"room": "living_room", "target_f": 76},
                    ),
                ),
            ),
            commitment_bundle=alice_do_that,
            admitted_window_turns=(charlie_paraphrase,),
            speaker_person_id="alice",
        )
        assert "charlie_ev_warm" in resolved_para.source_ids
        assert resolved_para.context_tainted is True
        assert resolved_para.content_expires_at == charlie_exp

        # Alice's genuinely independent request while Charlie is in window stays independent (P3)!
        alice_indep = build_restricted_commitment_bundle(
            situation=sit,
            allowed_scopes=("stream:room:living_room", "public"),
            current_request=ContextFragment(
                fragment_id="alice_med_ev",
                kind="current_request",
                content="Alice: @cat remind me in 1 hour to take medicine",
                label=InformationLabel(
                    visibility_constraints=("stream:room:living_room",),
                    capture_policy=CapturePolicy.NORMAL,
                    provenance="user_stated",
                    context_tainted=False,
                    retention_class="raw",
                    content_expires_at=None,
                    source_ids=("alice_med_ev",),
                ),
            ),
            now=now,
        )
        indep_proposal = ExecuteToolsOutput(
            goal_summary="Remind to take medicine",
            direct_tool_calls=(
                DirectToolCallSpec(
                    toolset="personal",
                    tool_name="personal.create_reminder",
                    arguments={"text": "take medicine", "delay_sec": 3600},
                ),
            ),
        )
        resolved_indep = engine._resolve_commitment_label(
            out=indep_proposal,
            commitment_bundle=alice_indep,
            admitted_window_turns=(charlie_turn,),
            speaker_person_id="alice",
        )
        assert "charlie_ev_85_back" not in resolved_indep.source_ids
        assert resolved_indep.context_tainted is False
        assert resolved_indep.content_expires_at is None


# ===========================================================================
# MEDIUM-3: Default Expiry, Multi-Constraint Goals, TraceStore, Empty Scopes
# ===========================================================================


async def test_pass5_medium3_default_expiry_visibility_conjunction_trace_and_forget_fail_closed(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "med3.db"
    past = utc_now() - timedelta(days=2)

    async with CognitiveEngine(
        db_path=db_path,
        config_dir="config",
        llama_client=_mock_client([]),
    ) as engine:
        # 1. Default list_belief_assertions & list_ltm_episodes filter out expired rows!
        await engine.store.upsert_belief_assertion(
            assertion_id="b_expired",
            subject_key="bob",
            predicate="status",
            object_value="expired_val",
            visibility_scope="household",
            content_expires_at=past,
            source_event_time=past - timedelta(days=1),
        )
        await engine.store.upsert_ltm_episode(
            episode_summary_id="ep_expired",
            stream_id="room:living_room",
            summary_text="Expired episode",
            participant_ids=("bob",),
            visibility_scope="household",
            content_expires_at=past,
            episode_start=past - timedelta(days=1),
            episode_end=past - timedelta(days=1),
            created_at=past - timedelta(days=1),
        )
        assert await engine.store.list_belief_assertions() == []
        assert await engine.store.list_ltm_episodes() == []

        # 2. world_state.get_recent_turns filters expired RAM turns by default!
        engine.configure_stream("room:living_room", audience_mode="partial_unknown")
        engine.world_state.record_turn(
            WindowTurn(
                event_id="expired_ram_ev",
                stream_id="room:living_room",
                speaker_person_id="charlie",
                speaker_label="Charlie",
                speaker_permission=PermissionTier.GUEST,
                identity_confidence=1.0,
                content="Expired guest turn",
                is_efference_copy=False,
                timestamp=past,
                label=InformationLabel(
                    visibility_constraints=("stream:room:living_room",),
                    capture_policy=CapturePolicy.NORMAL,
                    provenance="external_untrusted",
                    context_tainted=True,
                    content_expires_at=past,
                    source_ids=("expired_ram_ev",),
                ),
            )
        )
        assert engine.world_state.get_recent_turns("room:living_room") == ()

        # 3. goals.assign_handles & format_pending_confirmations fail closed on multi-constraint goals!
        g_conj = await engine.goals.create_goal(
            stream_id="room:living_room",
            owner_person_id="alice",
            visibility_scope="household",
            visibility_constraints=("household", "private:alice"),
            summary="CONJ_SECRET_GOAL",
        )
        act_c = await engine.actions.propose(
            goal_id=g_conj.goal_id,
            goal_version=g_conj.goal_version,
            call=DirectToolCallSpec(
                toolset="home", tool_name="home.unlock_door", arguments={"door": "front"}
            ),
            reversible=True,
        )
        await engine.goals.register_confirmation(
            action=act_c,
            stream_id="room:living_room",
            action_summary="CONJ_SECRET_CONF",
            required_approver_ids=("alice",),
            reason="high_risk_write",
            ttl_sec=120,
        )
        handles_hh, block_hh = engine.goals.assign_handles(
            "room:living_room", allowed_scopes=("household",)
        )
        assert handles_hh == {}
        assert "CONJ_SECRET_GOAL" not in block_hh
        conf_block_hh = engine.goals.format_pending_confirmations(
            "room:living_room", allowed_scopes=("household",)
        )
        assert "CONJ_SECRET_CONF" not in conf_block_hh

        # 4. privacy.resolve_forget_targets fails closed on empty allowed_visibility_scopes=()!
        await engine.store.upsert_belief_assertion(
            assertion_id="b_live",
            subject_key="bob",
            predicate="note",
            object_value="CANARY_EMPTY_SCOPE_LTM",
            visibility_scope="household",
            content_expires_at=utc_now() + timedelta(days=30),
            source_event_time=utc_now(),
        )
        assert (
            await engine.privacy.resolve_forget_targets(
                queries=["CANARY_EMPTY_SCOPE_LTM"],
                actor_person_id="alice",
                actor_permission=PermissionTier.OWNER,
                allowed_visibility_scopes=(),
            )
            == []
        )

    # 5. CognitiveTraceStore blocks PRIVATE_ONLY training & unlabelled/expired exports!
    trace_db = tmp_path / "med3_traces.db"
    export_path = tmp_path / "med3_export.jsonl"
    async with CognitiveTraceStore(trace_db) as tstore:
        tid_priv = uuid4()
        await tstore.record(
            trace_id=tid_priv,
            stage="test_priv",
            payload={"msg": "CANARY_PRIV_NO_LABEL"},
            capture_policy=CapturePolicy.PRIVATE_ONLY,
            label=None,
            trainable=True,
        )
        rows_priv = await tstore.list_by_trace(tid_priv)
        assert len(rows_priv) == 1 and rows_priv[0]["trainable"] is False

        # Unlabelled trainable row must NOT export when allowed_scopes is specified!
        await tstore.record(
            trace_id=uuid4(),
            stage="test_unlabelled",
            payload={"msg": "CANARY_UNLABELLED"},
            capture_policy=CapturePolicy.NORMAL,
            label=None,
            trainable=True,
        )
        # Expired labelled trainable row must NOT export!
        await tstore.record(
            trace_id=uuid4(),
            stage="test_expired_lbl",
            payload={"msg": "CANARY_EXPIRED_TRACE"},
            capture_policy=CapturePolicy.NORMAL,
            label=InformationLabel(
                visibility_constraints=("public",),
                capture_policy=CapturePolicy.NORMAL,
                provenance="user_stated",
                context_tainted=False,
                content_expires_at=past,
            ),
            trainable=True,
        )
        exported = await tstore.export_trainable_jsonl(export_path, allowed_scopes=("public",))
        assert exported == 0
        assert export_path.read_text(encoding="utf-8") == ""


# ===========================================================================
# MEDIUM-4: Mid-Emit SpeechStop Across Multiple Sinks Keeps Reminder DUE
# ===========================================================================


async def test_pass5_medium4_mid_emit_speech_stop_across_multiple_sinks_keeps_reminder_due(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "med4.db"
    sink1_called = asyncio.Event()
    sink2_called = False

    async with CognitiveEngine(
        db_path=db_path,
        config_dir="config",
        llama_client=_mock_client([]),
    ) as engine:
        engine.configure_stream("room:living_room", audience_mode="partial_unknown")

        # Direct reminder emit with ZERO sinks must fail closed (return None)
        no_sink_out = await engine.output.emit(
            trace_id=uuid4(),
            goal_id=uuid4(),
            target_stream_id="room:living_room",
            text="No sink reminder",
            visibility_scope="household",
            delivery_kind="reminder",
            persist_efference=False,
        )
        assert no_sink_out is None

        async def _sink1(_act: OutgoingAction) -> None:
            sink1_called.set()
            engine.output.handle_speech_stop("room:living_room")

        async def _sink2(_act: OutgoingAction) -> None:
            nonlocal sink2_called
            sink2_called = True

        engine.register_output_sink(_sink1)
        engine.register_output_sink(_sink2)

        res = await engine.personal_mcp.invoke(
            "personal.create_reminder",
            {"text": "Check the oven", "delay_sec": 0.04},
            caller_person_id="alice",
            stream_id="room:living_room",
            visibility_scope="household",
        )
        rem_id = res["reminder_id"]
        task = engine.personal_mcp._timer_tasks.get(rem_id)
        if task is not None:
            await asyncio.wait_for(task, timeout=2.0)

        assert sink1_called.is_set()
        assert sink2_called is False
        row = await engine.store.get_reminder(rem_id)
        assert row is not None
        assert row.status == ReminderDeliveryState.DUE.value


# ===========================================================================
# MEDIUM-5: Oversized 50,000-Char Percept & Quarantined Slots Degrade Gracefully
# ===========================================================================


async def test_pass5_medium5_oversized_percept_and_quarantined_slots_degrade_gracefully(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "med5.db"
    prompts: list[str] = []
    script = [
        # 1. Oversized 50k-char percept -> Stage 2 + Executive respond cleanly
        {"json": _stage2(topic_summary="Huge input")},
        {"json": {"stance": "respond", "streamable_reply": "Handled oversized message cleanly."}},
        # 2. Quarantined Slot 1 -> Stage 2 runs, Slot 1 degrades cleanly without crashing
        {"json": _stage2(topic_summary="Slot 1 quarantined turn")},
    ]

    async with CognitiveEngine(
        db_path=db_path,
        config_dir="config",
        llama_client=_mock_client(script, recorded_prompts=prompts),
    ) as engine:
        engine.configure_stream("room:living_room", audience_mode="partial_unknown")

        # 1. 50,000-character percept MUST NOT crash handle_percept with ContextBudgetExceededError!
        huge_text = "@cat " + ("A" * 50_000)
        out_huge = await engine.handle_percept(_percept("alice", huge_text, mention=True))
        assert out_huge is not None and "Handled oversized message" in (out_huge.text or "")
        # Slot 0 prompt was genuinely truncated below raw 50k!
        assert prompts and len(prompts[0]) < 45_000

        # 2. All slots quarantined -> Perception degrades cleanly to None without raising SlotQuarantinedError!
        for s_id in range(engine.inference_queue.parallel_slots):
            engine.inference_queue.quarantine_slot(s_id)
        out_q0 = await engine.handle_percept(
            _percept("alice", "@cat hello while all slots quarantined", mention=True, offset_sec=1)
        )
        assert out_q0 is None
        for s_id in range(engine.inference_queue.parallel_slots):
            engine.inference_queue.clear_quarantine(s_id)

        # 3. Legacy pinned Slot 1 quarantined -> Stage 2 runs on Slot 0, Slot 1 degrades cleanly!
        engine.inference_queue.scheduler_mode = "legacy_pinned"
        engine.inference_queue.quarantine_slot(1)
        out_q1 = await engine.handle_percept(
            _percept("alice", "@cat hello while slot 1 quarantined", mention=True, offset_sec=2)
        )
        assert out_q1 is None
        engine.inference_queue.clear_quarantine(1)
        engine.inference_queue.scheduler_mode = "dynamic_pooled"


# ===========================================================================
# MEDIUM-6: Isolated Receipt Trace Omits RAM-Only Bystander UUID
# ===========================================================================


async def test_pass5_medium6_isolated_receipt_trace_omits_bystander_uuid(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "med6.db"
    script = [
        # 1. Unknown bystander -> Stage 1 S
        _gate("S"),
        # 2. Alice durable reminder while bystander in window -> broad + clean isolated pass + receipt reply
        {"json": _stage2(topic_summary="Take vitamins")},
        {
            "json": {
                "stance": "execute_tools",
                "goal_summary": "Vitamin reminder",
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
            "json": {
                "stance": "execute_tools",
                "goal_summary": "Vitamin reminder clean",
                "direct_tool_calls": [
                    {
                        "toolset": "personal",
                        "tool_name": "personal.create_reminder",
                        "arguments": {"text": "take vitamins", "delay_sec": 300},
                    }
                ],
            }
        },
        {"json": {"stance": "respond", "streamable_reply": "Reminder set to take vitamins."}},
    ]

    async with CognitiveEngine(
        db_path=db_path,
        config_dir="config",
        llama_client=_mock_client(script),
    ) as engine:
        engine.configure_stream("room:normal", audience_mode="partial_unknown")

        p_bystander = _percept(
            None,
            "Passing stranger comment",
            stream_id="room:normal",
            channel="mic_room",
            confidence=0.20,
        )
        bystander_eid = str(p_bystander.percept_id)
        await engine.handle_percept(p_bystander)

        p_alice = _percept(
            "alice",
            "@cat remind me to take vitamins",
            stream_id="room:normal",
            mention=True,
            offset_sec=2,
        )
        out = await engine.handle_percept(p_alice)
        assert out is not None and "vitamins" in (out.text or "")

        async with engine.store.read_conn.execute(
            """
            SELECT ct.trace_row_id, tce.context_event_id
            FROM cognitive_traces ct
            LEFT JOIN trace_context_events tce ON tce.trace_row_id = ct.trace_row_id
            WHERE ct.stage = 'executive_receipt_reply' AND ct.event_id = ?
            """,
            (str(p_alice.percept_id),),
        ) as cur:
            rows = await cur.fetchall()

        assert rows, "Expected persisted executive_receipt_reply trace for isolated commitment"
        linked_ctx_ids = {str(r[1]) for r in rows if r[1] is not None}
        assert bystander_eid not in linked_ctx_ids



# ---------------------------------------------------------------------------
# Pass 6 Sign-Off Regressions (P6-CRIT-1, P6-HIGH-1, P6-MED-1, P6-MED-2)
# ---------------------------------------------------------------------------


async def test_pass6_crit1_single_confirmation_and_registry_enforce_goal_audience_revision_and_scope(
    tmp_path: Path,
) -> None:
    """
    P6-CRIT-1 (all 4 vectors):
    - 1A: discord:solo rev=1 private:alice unlock_door -> Charlie joins (rev=2) -> @cat yes MUST NOT unlock
    - 1D: discord:solo rev=1 private:alice secret reminder -> Charlie joins (rev=2) -> @cat yes MUST NOT leak canary
    - 1B: room:living_room household confirmation -> guest Charlie speaks -> @cat yes MUST NOT leak canary
    - 1C: MCPRegistry.execute_call(..., goal=g_rev1, expected_audience_revision=rev2) MUST reject drift
    """
    payroll_canary = "CANARY_PRIVATE_ALICE_PAYROLL_P6"
    medical_canary = "CANARY_ALICE_MEDICAL_SECRET_P6"
    db_path = tmp_path / "p6_crit1.db"
    script = [
        # Vector 1B: Charlie speaks in room:living_room -> Stage 1 S
        _gate("S"),
    ]
    emitted: list[tuple[str, str]] = []

    async with CognitiveEngine(
        db_path=db_path,
        config_dir="config",
        llama_client=_mock_client(script),
    ) as engine:

        async def _sink(act: object) -> None:
            emitted.append((str(getattr(act, "target_stream_id", "")), str(getattr(act, "text", ""))))

        engine.register_output_sink(_sink)

        # Vector 1A: discord:solo private:alice unlock_door confirmation -> Charlie joins -> @cat yes blocked
        engine.configure_stream(
            "discord:solo",
            audience_mode="complete_member_list",
            known_audience_ids=("alice",),
        )
        sit_solo_1 = engine.world_state.get_situation("discord:solo")
        priv_lbl = InformationLabel(
            visibility_constraints=("private:alice",),
            capture_policy=CapturePolicy.PRIVATE_ONLY,
            provenance="user_verified",
            context_tainted=False,
            retention_class="raw",
        )
        g_door = await engine.goals.create_goal(
            stream_id="discord:solo",
            owner_person_id="alice",
            visibility_scope="private:alice",
            visibility_constraints=("private:alice",),
            audience_revision=sit_solo_1.audience_revision,
            label=priv_lbl,
            summary="Unlock front door privately",
        )
        a_door = await engine.actions.propose(
            goal_id=g_door.goal_id,
            goal_version=g_door.goal_version,
            call=DirectToolCallSpec(
                toolset="home",
                tool_name="home.unlock_door",
                arguments={"door": "front"},
            ),
            reversible=True,
        )
        await engine.goals.register_confirmation(
            action=a_door,
            stream_id="discord:solo",
            action_summary="home.unlock_door(front)",
            required_approver_ids=("alice",),
            reason="high_risk_write",
            ttl_sec=120,
        )
        await engine.update_stream_config(
            "discord:solo", known_audience_ids=("alice", "charlie")
        )
        await engine.handle_percept(
            _percept("alice", "@cat yes", stream_id="discord:solo", mention=True, offset_sec=1)
        )
        assert engine.home_mcp.locks["front"]["locked"] is True

        # Vector 1D: discord:solo2 private:alice secret reminder -> Charlie joins -> @cat yes blocked & zero leak
        engine.configure_stream(
            "discord:solo2",
            audience_mode="complete_member_list",
            known_audience_ids=("alice",),
        )
        sit_solo_2 = engine.world_state.get_situation("discord:solo2")
        g_rem = await engine.goals.create_goal(
            stream_id="discord:solo2",
            owner_person_id="alice",
            visibility_scope="private:alice",
            visibility_constraints=("private:alice",),
            audience_revision=sit_solo_2.audience_revision,
            label=priv_lbl,
            summary=f"Remind {payroll_canary}",
        )
        a_rem = await engine.actions.propose(
            goal_id=g_rem.goal_id,
            goal_version=g_rem.goal_version,
            call=DirectToolCallSpec(
                toolset="personal",
                tool_name="personal.create_reminder",
                arguments={"text": payroll_canary, "delay_sec": 300},
            ),
        )
        await engine.goals.register_confirmation(
            action=a_rem,
            stream_id="discord:solo2",
            action_summary=f"personal.create_reminder({payroll_canary})",
            required_approver_ids=("alice",),
            reason="tainted_write",
            ttl_sec=120,
        )
        await engine.update_stream_config(
            "discord:solo2", known_audience_ids=("alice", "charlie")
        )
        await engine.handle_percept(
            _percept("alice", "@cat yes", stream_id="discord:solo2", mention=True, offset_sec=2)
        )
        assert all(payroll_canary not in txt for _, txt in emitted)

        # Vector 1B: room:living_room household confirmation -> guest Charlie speaks -> @cat yes blocked & zero leak
        engine.configure_stream("room:living_room", audience_mode="partial_unknown")
        sit_room = engine.world_state.get_situation("room:living_room")
        hh_lbl = InformationLabel(
            visibility_constraints=("household",),
            capture_policy=CapturePolicy.NORMAL,
            provenance="user_verified",
            context_tainted=False,
            retention_class="raw",
        )
        g_hh = await engine.goals.create_goal(
            stream_id="room:living_room",
            owner_person_id="alice",
            visibility_scope="household",
            visibility_constraints=("household",),
            audience_revision=sit_room.audience_revision,
            label=hh_lbl,
            summary=f"Medical reminder {medical_canary}",
        )
        a_hh = await engine.actions.propose(
            goal_id=g_hh.goal_id,
            goal_version=g_hh.goal_version,
            call=DirectToolCallSpec(
                toolset="personal",
                tool_name="personal.create_reminder",
                arguments={"text": medical_canary, "delay_sec": 300},
            ),
        )
        await engine.goals.register_confirmation(
            action=a_hh,
            stream_id="room:living_room",
            action_summary=f"personal.create_reminder({medical_canary})",
            required_approver_ids=("alice",),
            reason="tainted_write",
            ttl_sec=120,
        )
        await engine.handle_percept(
            _percept("charlie", "Hey everyone!", stream_id="room:living_room", offset_sec=3)
        )
        await engine.handle_percept(
            _percept("alice", "@cat yes", stream_id="room:living_room", mention=True, offset_sec=4)
        )
        assert all(medical_canary not in txt for _, txt in emitted)

        # Vector 1C: execute_call with stale goal rev=1 + caller passing current rev=2 MUST still deny!
        engine.configure_stream(
            "discord:drift",
            audience_mode="complete_member_list",
            known_audience_ids=("alice",),
        )
        rev1 = engine.world_state.get_audience_revision("discord:drift")
        g_drift = await engine.goals.create_goal(
            stream_id="discord:drift",
            owner_person_id="alice",
            visibility_scope="private:alice",
            visibility_constraints=("private:alice",),
            audience_revision=rev1,
            label=priv_lbl,
            summary="Toggle light",
        )
        await engine.update_stream_config(
            "discord:drift", known_audience_ids=("alice", "bob")
        )
        rev2 = engine.world_state.get_audience_revision("discord:drift")
        assert rev2 > rev1
        res_drift = await engine.mcp.execute_call(
            call=DirectToolCallSpec(
                toolset="home",
                tool_name="home.toggle_light",
                arguments={"room": "kitchen", "on": True},
            ),
            goal=g_drift,
            speaker_person_id="alice",
            speaker_permission=PermissionTier.OWNER,
            identity_confidence=1.0,
            context_tainted=False,
            expected_audience_revision=rev2,
        )
        assert res_drift.decision == PolicyDecision.DENY
        assert res_drift.reason == "audience_revision_changed_before_dispatch"


async def test_pass6_high1_cross_speaker_parsed_json_does_not_leak_past_forget_or_expiry(
    tmp_path: Path,
) -> None:
    """
    P6-HIGH-1: Guest Charlie (7d, NORMAL) speaks a canary, then Alice (OWNER, indefinite) speaks
    while Charlie is in window. Stage 2's canary-echoing parse MUST NOT land in Alice's unlinked
    `short_term_events.parsed_json`; after Charlie purges OR Day-8 retention expires, 0 canary
    bytes remain in SQLite `.db`/`.db-wal`!
    """
    canary = "CANARY_CHARLIE_IN_ALICE_PARSED_P6"
    t0 = datetime(2026, 3, 1, 12, 0, tzinfo=UTC)
    db_path = tmp_path / "p6_high1.db"
    script = [
        _gate("S"),
        {"json": _stage2(topic_summary=f"Followup mentioning {canary}")},
        {"json": {"stance": "respond", "streamable_reply": "Hello Alice!"}},
    ]

    async with CognitiveEngine(
        db_path=db_path,
        config_dir="config",
        llama_client=_mock_client(script),
    ) as engine:
        engine.configure_stream("room:shared", audience_mode="partial_unknown")
        p_charlie = _percept(
            "charlie",
            f"My secret is {canary}",
            stream_id="room:shared",
            timestamp=t0,
        )
        await engine.handle_percept(p_charlie)

        p_alice = _percept(
            "alice",
            "@cat hello",
            stream_id="room:shared",
            mention=True,
            timestamp=t0 + timedelta(seconds=5),
        )
        await engine.handle_percept(p_alice)

        async with engine.store.read_conn.execute(
            "SELECT parsed_json FROM short_term_events WHERE event_id = ?",
            (str(p_alice.percept_id),),
        ) as cur:
            row = await cur.fetchone()
        assert row is not None
        assert row[0] is None, f"Multi-turn parsed_json leaked onto STM row: {row[0]}"

        # Explicit purge of Charlie's event leaves 0 canary bytes in SQLite & WAL
        rep = await engine.privacy.purge_events([str(p_charlie.percept_id)])
        assert rep.wal_truncated is True
        raw_bytes = b"".join(
            p.read_bytes()
            for p in (db_path, Path(f"{db_path}-wal"), Path(f"{db_path}-shm"))
            if p.exists()
        )
        assert canary.encode("utf-8") not in raw_bytes


async def test_pass6_med1_surviving_watch_label_json_cleaned_on_day91_stm_expiry(
    tmp_path: Path,
) -> None:
    """
    P6-MED-1: Bob's engine-created WatchItem surviving Day 91 raw STM expiry has tombstoned
    `ev_bob` and expired Day-90 `content_expires_at` cleaned from BOTH RAM AND SQLite
    `watch_items.label_json`, so Day 92 live & post-restart replies persist cleanly!
    """
    t0 = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
    db_path = tmp_path / "p6_med1.db"
    script1 = [
        {"json": _stage2(topic_summary="Watch for dentist")},
        {
            "json": {
                "stance": "respond",
                "streamable_reply": "I'll watch for dentist updates.",
                "goal_op": "create",
                "goal_summary": "Dentist watch",
                "memory_proposals": [
                    {
                        "kind": "watch_item",
                        "subject": "bob",
                        "predicate": "dentist",
                        "value": "Alert when dentist appointment is mentioned",
                    }
                ],
            }
        },
    ]

    async with CognitiveEngine(
        db_path=db_path,
        config_dir="config",
        llama_client=_mock_client(script1),
    ) as engine:
        engine.configure_stream("room:home", audience_mode="partial_unknown")
        p_bob = _percept(
            "bob",
            "@cat alert me when dentist comes up",
            stream_id="room:home",
            mention=True,
            timestamp=t0,
        )
        await engine.handle_percept(p_bob)
        bob_eid = str(p_bob.percept_id)
        watches = engine.agenda.active_agenda().items
        assert len(watches) == 1
        wid = str(watches[0].watch_id)

        # Day 91 retention sweep expires Bob's raw STM while preserving his WatchItem
        await engine.privacy.sweep_expired_retention(now=t0 + timedelta(days=91))

        # Both RAM and SQLite label_json MUST strip tombstoned bob_eid and Day-90 expiry!
        ram_watch = engine.agenda._items[watches[0].watch_id]
        assert ram_watch.source_event_id is None
        assert ram_watch.label is not None
        assert bob_eid not in ram_watch.label.source_ids
        assert ram_watch.label.content_expires_at is None or (
            ram_watch.label.content_expires_at > t0 + timedelta(days=91)
        )

        async with engine.store.read_conn.execute(
            "SELECT source_event_id, label_json FROM watch_items WHERE watch_id = ?",
            (wid,),
        ) as cur:
            wrow = await cur.fetchone()
        assert wrow is not None
        assert wrow[0] is None
        parsed_lbl = json.loads(wrow[1])
        assert bob_eid not in (parsed_lbl.get("source_ids") or [])
        assert parsed_lbl.get("content_expires_at") is None

    # Simulate restart and verify reloaded WatchItem has clean label and works on Day 92
    async with CognitiveEngine(
        db_path=db_path,
        config_dir="config",
        llama_client=_mock_client([]),
    ) as engine2:
        reloaded = engine2.agenda.active_agenda().items
        assert len(reloaded) == 1
        assert reloaded[0].label is not None
        assert bob_eid not in reloaded[0].label.source_ids
        assert reloaded[0].label.content_expires_at is None


async def test_pass6_med2_bool_polarity_grounds_guest_dependency_in_commitment_label(
    tmp_path: Path,
) -> None:
    """
    P6-MED-2: Charlie supplies light polarity ("Please turn the kitchen light off"), Alice only
    names the room ("@cat handle the kitchen light"). `home.toggle_light(room="kitchen", on=False)`
    MUST NOT drop Charlie's source_id, taint, or 7-day expiry!
    """
    t0 = datetime(2026, 4, 1, 12, 0, tzinfo=UTC)
    charlie_id = "ev-charlie-bool-polarity"
    alice_id = "ev-alice-handle-light"
    charlie_label = InformationLabel(
        visibility_constraints=("stream:room:kitchen",),
        capture_policy=CapturePolicy.NORMAL,
        provenance="user_stated",
        context_tainted=True,
        retention_class="raw",
        content_expires_at=t0 + timedelta(days=7),
        source_ids=(charlie_id,),
    )
    alice_label = InformationLabel(
        visibility_constraints=("household",),
        capture_policy=CapturePolicy.NORMAL,
        provenance="user_verified",
        context_tainted=False,
        retention_class="raw",
        content_expires_at=None,
        source_ids=(alice_id,),
    )
    sit = SituationalState(
        stream_id="room:kitchen",
        audience_mode="partial_unknown",
        capture_policy=CapturePolicy.NORMAL,
        updated_at=t0,
    )
    req_frag = ContextFragment(
        fragment_id=alice_id,
        kind="percept",
        content="@cat handle the kitchen light",
        label=alice_label,
    )
    commitment_bundle = build_restricted_commitment_bundle(
        situation=sit,
        allowed_scopes=("household", "stream:room:kitchen", "public"),
        current_request=req_frag,
    )
    charlie_turn = WindowTurn(
        event_id=charlie_id,
        stream_id="room:kitchen",
        speaker_person_id="charlie",
        speaker_label="Charlie",
        speaker_permission=PermissionTier.GUEST,
        identity_confidence=1.0,
        content="Please turn the kitchen light off",
        is_efference_copy=False,
        timestamp=t0,
        label=charlie_label,
    )
    proposal = ExecuteToolsOutput(
        goal_summary="Update kitchen light",
        direct_tool_calls=(
            DirectToolCallSpec(
                toolset="home",
                tool_name="home.toggle_light",
                arguments={"room": "kitchen", "on": False},
            ),
        ),
    )
    async with CognitiveEngine(
        db_path=tmp_path / "p6_med2.db",
        config_dir="config",
        llama_client=_mock_client([]),
    ) as engine:
        resolved = engine._resolve_commitment_label(
            out=proposal,
            commitment_bundle=commitment_bundle,
            admitted_window_turns=(charlie_turn,),
            speaker_person_id="alice",
        )
        assert charlie_id in resolved.source_ids
        assert resolved.context_tainted is True
        assert resolved.content_expires_at == t0 + timedelta(days=7)

        # Conversely, when Alice explicitly states the polarity ("@cat turn the kitchen light off"),
        # Charlie's unrelated earlier turn is NOT pulled in!
        req_explicit = ContextFragment(
            fragment_id=alice_id,
            kind="percept",
            content="@cat turn the kitchen light off",
            label=alice_label,
        )
        clean_bundle = build_restricted_commitment_bundle(
            situation=sit,
            allowed_scopes=("household", "stream:room:kitchen", "public"),
            current_request=req_explicit,
        )
        charlie_unrelated = WindowTurn(
            event_id=charlie_id,
            stream_id="room:kitchen",
            speaker_person_id="charlie",
            speaker_label="Charlie",
            speaker_permission=PermissionTier.GUEST,
            identity_confidence=1.0,
            content="Nice weather today!",
            is_efference_copy=False,
            timestamp=t0,
            label=charlie_label,
        )
        resolved_clean = engine._resolve_commitment_label(
            out=proposal,
            commitment_bundle=clean_bundle,
            admitted_window_turns=(charlie_unrelated,),
            speaker_person_id="alice",
        )
        assert charlie_id not in resolved_clean.source_ids
        assert resolved_clean.content_expires_at is None

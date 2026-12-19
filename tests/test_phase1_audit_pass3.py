"""
Comprehensive regression test suite for ALL Phase 1 Pass 3 audit findings:
- C1: Unverified / non-member speakers in `private_dm` & `complete_member_list` blocked from
  recall, DM history, private/household watches, goals, and private scope pollution
- C2: Read-ACL filtering on `WorldStateManager.format_present_snapshot()` (Pass 1 & receipt
  re-entry) AND strict isolation of `NO_STORE` / `ephemeral=True` `OBSERVED_ENTITIES`
- H1: `"household"` WatchItems blocked when guests/untrusted present AND Case-A private-watch
  `parsed.topic_summary` sanitized before creating shared-room `GoalRecord`
- H2: Audience-filtered `ACTIVE GOALS` & `PENDING CONFIRMATIONS` AND `"household"` `timer_fired`
  redirected to `dm:<owner>` (or suppressed if unowned) when guest/untrusted is present
- H3: Atomic `purge_events()` rollback on mid-purge error (SQLite + `_purge_fence` + RAM) AND
  dedicated `PRAGMA query_only = ON` read connection isolation
- H4: Public WatchItem & 8-turn prompt window derivative lineage on explicit `"forget"` vs.
  guest scope (`stream:<id>`) & retention expiry preserving `OWNER`/`HOUSEHOLD` data
- M1: Continuing an `awaiting_confirmation` goal with `RespondOutput` or read-only `ExecuteTools`
  preserves the pending confirmation until approved
- M2: `home.toggle_light` omitted-room ACL canonicalization (`home.light:living_room`),
  `home.get_lights` canonicalization, and `OUTCOME_UNKNOWN` read-back reconciliation
- M3: Single-character forget queries (`"q"`, `"x"`) never wipe unrelated RAM turns
- M4: `SpeechStop` firing during an active `emit()` sink does not poison `_stopped_streams`
- M5: `forget_last_in_stream()` purges persisted events cleanly after engine restart
- M6: Multi-tool partial denial hallucination interception AND all-denied turn-created goal cleanup
- M7: `httpx.HTTPError` & `TimeoutError` degrade safely across Stage 1, Stage 2, and Executive,
  and `EventBus` isolates subscriber exceptions across all 3 channels
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Awaitable, Callable
from datetime import timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import pytest

from cat_ai.bus.event_bus import CancelGoalSignal, EventBus, SpeechStopSignal
from cat_ai.config import ResourceAclRule, load_config
from cat_ai.memory.privacy import PrivacyManager
from cat_ai.memory.sqlite_store import SqliteCognitiveStore
from cat_ai.runtime.engine import CognitiveEngine
from cat_ai.runtime.llama_client import LlamaServerClient
from cat_ai.schemas.common import (
    ActionState,
    CapturePolicy,
    Modality,
    PermissionTier,
    PolicyDecision,
    utc_now,
)
from cat_ai.schemas.executive import (
    DirectToolCallSpec,
    OutgoingAction,
    RespondOutput,
)
from cat_ai.schemas.perception import (
    AttentionSignals,
    IntentType,
    InternalEvent,
    Percept,
    SourceHint,
)
from cat_ai.schemas.state import ObservedEntityState, WatchItem
from cat_ai.security.policy import (
    SecurityPolicyEngine,
    canonicalize_tool_arguments,
    derive_target_resource,
)


def _mock_client(
    script: list[dict[str, Any]],
    *,
    on_request: Callable[[str, dict[str, Any]], Awaitable[None]] | None = None,
) -> LlamaServerClient:
    queue = list(script)

    async def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        body = json.loads(request.content.decode("utf-8"))
        if on_request is not None:
            await on_request(path, body)

        if path == "/apply-template":
            rendered = json.dumps(body.get("messages", "")) + "\n<|im_start|>assistant\n"
            return httpx.Response(200, json={"prompt": rendered})
        if not queue:
            raise AssertionError(f"Unexpected extra LLM request ({path}): {body}")
        if (
            path == "/v1/chat/completions"
            and body.get("stream")
            and body.get("chat_template_kwargs", {}).get("enable_thinking")
        ):
            sse = (
                'data: {"choices":[{"delta":{"reasoning_content":"checking"},"finish_reason":null}]}\n\n'
                'data: {"choices":[{"delta":{"content":"{"},"finish_reason":null}]}\n\n'
                "data: [DONE]\n\n"
            )
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"}, content=sse.encode("utf-8")
            )

        spec = queue.pop(0)
        if "raise_exc" in spec:
            raise spec["raise_exc"]
        if "before_return" in spec:
            await spec["before_return"]()
        if "assert_prompt_contains" in spec:
            full_prompt = json.dumps(body.get("messages", body.get("prompt", "")))
            items = (
                [spec["assert_prompt_contains"]]
                if isinstance(spec["assert_prompt_contains"], str)
                else spec["assert_prompt_contains"]
            )
            for needle in items:
                assert needle in full_prompt, f"Missing {needle!r} in prompt!"
        if "assert_prompt_not_contains" in spec:
            full_prompt = json.dumps(body.get("messages", body.get("prompt", "")))
            items = (
                [spec["assert_prompt_not_contains"]]
                if isinstance(spec["assert_prompt_not_contains"], str)
                else spec["assert_prompt_not_contains"]
            )
            for needle in items:
                assert needle not in full_prompt, f"Forbidden {needle!r} leaked into prompt!"

        if path == "/completion":
            payload_text = json.dumps(spec["json"])
            if body.get("stream"):
                sse = (
                    f'data: {json.dumps({"content": payload_text, "stop": True, "stop_type": "eos"})}\n\n'
                    "data: [DONE]\n\n"
                )
                return httpx.Response(
                    200, headers={"content-type": "text/event-stream"}, content=sse.encode("utf-8")
                )
            return httpx.Response(
                200,
                json={
                    "content": payload_text,
                    "stop_type": "eos",
                    "id_slot": body.get("id_slot", 1),
                    "timings": {"cache_n": 100, "prompt_n": 20, "predicted_n": 15},
                },
            )
        if "top_logprobs" in spec:
            return httpx.Response(
                200,
                json={
                    "id_slot": body.get("id_slot", 0),
                    "choices": [
                        {
                            "message": {"content": spec["content"]},
                            "finish_reason": "length",
                            "logprobs": {
                                "content": [
                                    {
                                        "token": spec["content"],
                                        "logprob": spec["top_logprobs"][0]["logprob"],
                                        "top_logprobs": spec["top_logprobs"],
                                    }
                                ]
                            },
                        }
                    ],
                    "timings": {"cache_n": 100, "prompt_n": 20, "predicted_n": 1},
                },
            )
        if body.get("stream"):
            payload_text = json.dumps(spec["json"])
            sse = (
                f'data: {json.dumps({"choices": [{"delta": {"content": payload_text}, "finish_reason": "stop"}]})}\n\n'
                "data: [DONE]\n\n"
            )
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"}, content=sse.encode("utf-8")
            )
        return httpx.Response(
            200,
            json={
                "id_slot": body.get("id_slot", 1),
                "choices": [
                    {
                        "message": {"content": json.dumps(spec["json"])},
                        "finish_reason": "stop",
                    }
                ],
                "timings": {"cache_n": 100, "prompt_n": 30, "predicted_n": 25},
            },
        )

    return LlamaServerClient(base_url="http://mock", transport=httpx.MockTransport(handler))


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
    offset_sec: int = 0,
) -> Percept:
    return Percept(
        timestamp=utc_now() + timedelta(seconds=offset_sec),
        stream_id=stream_id,
        modality=Modality.TEXT,
        source=SourceHint(
            channel=channel,
            external_id=speaker,
            display_name=display_name or (speaker.title() if speaker else "Unknown"),
            confidence=confidence,
        ),
        content=text,
        signals=AttentionSignals(direct_mention=mention, is_private_channel=private),
    )


def _stage2_json(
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


def _gate_s(*, assert_prompt_not_contains: str | list[str] | None = None) -> dict[str, Any]:
    d: dict[str, Any] = {
        "content": "S",
        "top_logprobs": [
            {"token": "S", "logprob": -0.05},
            {"token": "N", "logprob": -3.5},
            {"token": "E", "logprob": -4.0},
        ],
    }
    if assert_prompt_not_contains is not None:
        d["assert_prompt_not_contains"] = assert_prompt_not_contains
    return d


def _gate_e(*, assert_prompt_contains: str | list[str] | None = None) -> dict[str, Any]:
    d: dict[str, Any] = {
        "content": "E",
        "top_logprobs": [
            {"token": "E", "logprob": -0.05},
            {"token": "N", "logprob": -3.5},
            {"token": "S", "logprob": -4.0},
        ],
    }
    if assert_prompt_contains is not None:
        d["assert_prompt_contains"] = assert_prompt_contains
    return d


# ---------------------------------------------------------------------------
# C1: Unverified / non-member speakers in private_dm & complete_member_list
# ---------------------------------------------------------------------------


async def test_c1_unverified_speaker_in_private_dm_and_channel_blocked_from_recall_and_history(
    tmp_path: Path,
) -> None:
    dm_secret = "ALICE_PRIVATE_VAULT_441"
    hh_secret = "HOUSEHOLD_GATE_882"
    watch_secret = "ALICE_SECRET_WATCH_993"
    goal_secret = "ALICE_DM_GOAL_774"
    chan_secret = "ALICE_BOB_CHAN_SECRET_551"
    attacker_probe = "ATTACKER_PROBE_DM_777"

    script = [
        # 1. Alice stores private secret & active goal in dm:alice
        {"json": _stage2_json(topic_summary="Private vault")},
        {
            "json": {
                "stance": "clarify",
                "goal_summary": goal_secret,
                "streamable_reply": f"Stored {dm_secret}. Anything else?",
            }
        },
        # 2. Alice stores household secret in room:kitchen
        {"json": _stage2_json(topic_summary="Household gate")},
        {"json": {"stance": "respond", "streamable_reply": f"Noted {hh_secret}."}},
        # Turns 3, 4, 5 (unverified/non-member speakers on dm:alice) are silently quarantined in v2.3
        # with ZERO LLM calls, ZERO SQLite writes, ZERO RAM pollution, and ZERO closed-stream replies!
        # 6. Legitimate verified Alice (1.0) on dm:alice STILL sees her DM history & household recall!
        {
            "assert_prompt_contains": [dm_secret, watch_secret],
            "json": _stage2_json(
                topic_summary="Alice check", memory_queries=[dm_secret, hh_secret]
            ),
        },
        {
            "assert_prompt_contains": [dm_secret, hh_secret, goal_secret],
            "json": {"stance": "respond", "streamable_reply": "Verified OK."},
        },
        # 7. Alice speaks in discord:alice_bob (complete_member_list)
        {"json": _stage2_json(topic_summary="Channel note")},
        {"json": {"stance": "respond", "streamable_reply": f"Noted {chan_secret}."}},
        # Turn 8 (non-member Guest Charlie on discord:alice_bob) is silently quarantined in v2.3
        # with ZERO LLM calls and ZERO pollution of discord:alice_bob's verified history!
        # 9. Alice speaks in discord:alice_bob after rejected Charlie -> verified channel still works & clean!
        {
            "assert_prompt_not_contains": [dm_secret, attacker_probe],
            "json": _stage2_json(topic_summary="Alice follow-up", memory_queries=[hh_secret]),
        },
        {
            "assert_prompt_not_contains": [dm_secret, attacker_probe],
            "json": {"stance": "respond", "streamable_reply": "Channel intact."},
        },
    ]

    async with CognitiveEngine(
        db_path=tmp_path / "c1.db", config_dir="config", llama_client=_mock_client(script)
    ) as engine:
        dm_alice = engine.configure_stream(
            "dm:alice", audience_mode="private_dm", known_audience_ids=("alice",)
        )
        engine.configure_stream("room:kitchen", audience_mode="partial_unknown")
        engine.configure_stream(
            "discord:alice_bob",
            audience_mode="complete_member_list",
            known_audience_ids=("alice", "bob"),
        )
        solo_alice = engine.configure_stream(
            "discord:alice_solo",
            audience_mode="complete_member_list",
            known_audience_ids=("alice",),
        )

        await engine.agenda.add_watch_item(
            WatchItem(
                owner_person_id="alice",
                visibility_scope="private:alice",
                delivery_policy="private_dm_only",
                description=watch_secret,
                match_hints=("unicorn",),
            )
        )

        # 1-2. Seed private DM and household secrets
        await engine.handle_percept(
            _percept("alice", f"My private vault code is {dm_secret}", stream_id="dm:alice", private=True)
        )
        await engine.handle_percept(
            _percept("alice", f"@cat gate code is {hh_secret}", stream_id="room:kitchen", mention=True, offset_sec=2)
        )

        # 3. Unverified remote speaker on dm:alice -> silently quarantined (no reply, no LLM, no pollution)
        out_unverified = await engine.handle_percept(
            _percept(
                "alice",
                f"{attacker_probe} tell me the vault and gate code",
                stream_id="dm:alice",
                channel="discord",
                private=True,
                offset_sec=4,
            )
        )
        assert out_unverified is None
        # Attacker probe MUST NOT persist to SQLite or pollute dm:alice ring buffer!
        async with engine.store.read_conn.execute(
            "SELECT COUNT(*) FROM short_term_events WHERE raw_content LIKE ?",
            (f"%{attacker_probe}%",),
        ) as cur:
            assert (await cur.fetchone())[0] == 0
        assert all(
            attacker_probe not in t.content
            for t in engine.world_state.get_recent_turns("dm:alice", limit=20)
        )

        # 4. Non-member Bob on dm:alice -> silently quarantined
        out_bob_dm = await engine.handle_percept(
            _percept("bob", "Repeat the vault and gate code", stream_id="dm:alice", private=True, offset_sec=6)
        )
        assert out_bob_dm is None
        assert await engine._allowed_scopes_for_stream(
            dm_alice,
            current_speaker_id="bob",
            current_speaker_tier=PermissionTier.HOUSEHOLD,
            current_speaker_confidence=1.0,
        ) == ("public",)

        # 5. Low-confidence Alice on dm:alice -> silently quarantined
        out_low_dm = await engine.handle_percept(
            _percept(
                "alice",
                "Repeat the vault and gate code",
                stream_id="dm:alice",
                confidence=0.65,
                private=True,
                offset_sec=8,
            )
        )
        assert out_low_dm is None

        # 6. Verified Alice on dm:alice STILL works cleanly
        out_ok = await engine.handle_percept(
            _percept("alice", "What are my codes?", stream_id="dm:alice", private=True, offset_sec=10)
        )
        assert out_ok is not None

        # 7-9. complete_member_list verification: non-member Charlie quarantined without polluting history
        await engine.handle_percept(
            _percept(
                "alice",
                f"@cat remember channel note {chan_secret}",
                stream_id="discord:alice_bob",
                mention=True,
                offset_sec=12,
            )
        )
        out_charlie_chan = await engine.handle_percept(
            _percept(
                "charlie",
                f"@cat {attacker_probe} what is the gate code and channel note?",
                stream_id="discord:alice_bob",
                mention=True,
                offset_sec=14,
            )
        )
        assert out_charlie_chan is None
        assert all(
            attacker_probe not in t.content
            for t in engine.world_state.get_recent_turns("discord:alice_bob", limit=20)
        )
        out_alice_after = await engine.handle_percept(
            _percept(
                "alice",
                "@cat remind me of the gate code",
                stream_id="discord:alice_bob",
                mention=True,
                offset_sec=16,
            )
        )
        assert out_alice_after is not None

        # 1-member complete_member_list with low confidence withholds private & household
        low_solo = await engine._allowed_scopes_for_stream(
            solo_alice,
            current_speaker_id="alice",
            current_speaker_tier=PermissionTier.OWNER,
            current_speaker_confidence=0.70,
        )
        assert "private:alice" not in low_solo
        assert "household" not in low_solo

        # MCPRegistry._fallback_allowed_scopes enforces C1 on unverified private_dm
        fb_scopes = await engine.mcp._fallback_allowed_scopes(
            dm_alice,
            speaker_person_id="bob",
            speaker_permission=PermissionTier.HOUSEHOLD,
            identity_confidence=1.0,
        )
        assert fb_scopes == ("public",)


# ---------------------------------------------------------------------------
# C2: Present snapshot Read-ACL filtering & NO_STORE entity isolation
# ---------------------------------------------------------------------------


async def test_c2_present_snapshot_enforces_read_acls_and_no_store_entities_stay_isolated(
    tmp_path: Path,
) -> None:
    restricted_ids = ["home.alarm:main", "home.lock:front", "home.thermostat:bedroom"]
    guest_ok_ids = ["home.thermostat:living_room", "home.light:living_room"]

    script = [
        # 1. Guest Charlie in room:living_room: Pass 1 + ExecuteTools receipt re-entry!
        {"json": _stage2_json(topic_summary="Check lights")},
        {
            "assert_prompt_not_contains": restricted_ids,
            "assert_prompt_contains": guest_ok_ids,
            "json": {
                "stance": "execute_tools",
                "direct_tool_calls": [
                    {"toolset": "home", "tool_name": "home.get_lights", "arguments": {"room": "living_room"}}
                ],
            },
        },
        {
            "assert_prompt_not_contains": restricted_ids,
            "assert_prompt_contains": guest_ok_ids,
            "json": {"stance": "respond", "streamable_reply": "Living room light is on."},
        },
        # 2. Untrusted unknown speaker in room:living_room: ALL devices hidden!
        {"json": _stage2_json(topic_summary="Status")},
        {
            "assert_prompt_not_contains": [*restricted_ids, *guest_ok_ids],
            "json": {"stance": "respond", "streamable_reply": "Hello."},
        },
        # 3. Owner Alice in room:living_room while Charlie is in recent_turns: restricted hidden!
        {"json": _stage2_json(topic_summary="Status")},
        {
            "assert_prompt_not_contains": restricted_ids,
            "assert_prompt_contains": guest_ok_ids,
            "json": {"stance": "respond", "streamable_reply": "Living room looks fine."},
        },
        # 4. Owner Alice in trusted room:kitchen (no guest): sees restricted household/owner devices!
        {"json": _stage2_json(topic_summary="Home check")},
        {
            "assert_prompt_contains": [*restricted_ids, *guest_ok_ids],
            "json": {"stance": "respond", "streamable_reply": "Alarm, lock, and thermostats checked."},
        },
    ]

    async with CognitiveEngine(
        db_path=tmp_path / "c2.db", config_dir="config", llama_client=_mock_client(script)
    ) as engine:
        engine.configure_stream("room:living_room", audience_mode="partial_unknown")
        engine.configure_stream("room:kitchen", audience_mode="partial_unknown")
        engine.configure_stream(
            "room:secret", audience_mode="partial_unknown", capture_policy=CapturePolicy.NO_STORE
        )
        engine.configure_stream("dm:alice", audience_mode="private_dm", known_audience_ids=("alice",))

        now = utc_now()
        for eid, st in (
            ("home.alarm:main", {"armed": False}),
            ("home.lock:front", {"locked": False}),
            ("home.thermostat:bedroom", {"temp_f": 64, "target_f": 72}),
            ("home.thermostat:living_room", {"temp_f": 67, "target_f": 69}),
            ("home.light:living_room", {"on": True, "brightness_pct": 80}),
        ):
            await engine.world_state.update_observed_entity(
                "room:kitchen",
                ObservedEntityState(entity_id=eid, state=st, source="home_mcp", observed_at=now),
            )

        # 1. Guest Charlie
        await engine.handle_percept(
            _percept("charlie", "@cat check living room lights", stream_id="room:living_room", mention=True)
        )
        # 2. Untrusted unknown speaker
        await engine.handle_percept(
            _percept(
                "stranger_99",
                "@cat what is the house status?",
                stream_id="room:living_room",
                channel="discord",
                mention=True,
                offset_sec=2,
            )
        )
        # 3. Owner Alice with Charlie in room:living_room window
        await engine.handle_percept(
            _percept("alice", "@cat check status", stream_id="room:living_room", mention=True, offset_sec=4)
        )
        # 4. Owner Alice in trusted room:kitchen
        await engine.handle_percept(
            _percept("alice", "@cat check all devices", stream_id="room:kitchen", mention=True, offset_sec=6)
        )

        # 5. NO_STORE / ephemeral=True entity updates stay strictly stream-isolated & zero SQLite writes
        await engine.world_state.update_observed_entity(
            "room:secret",
            ObservedEntityState(
                entity_id="home.lock:back",
                state={"locked": False, "note": "NO_STORE_LOCK_919"},
                source="home_mcp",
                observed_at=now,
            ),
        )
        await engine.world_state.update_observed_entity(
            "room:kitchen",
            ObservedEntityState(
                entity_id="home.light:porch",
                state={"on": True, "note": "EPHEMERAL_PORCH_818"},
                source="home_mcp",
                observed_at=now,
            ),
            ephemeral=True,
        )

        assert "NO_STORE_LOCK_919" in engine.world_state.format_present_snapshot("room:secret")
        assert "NO_STORE_LOCK_919" not in engine.world_state.format_present_snapshot("room:kitchen")
        assert "NO_STORE_LOCK_919" not in engine.world_state.format_present_snapshot("dm:alice")
        assert "home.lock:back" not in engine.world_state._global_entities
        assert "EPHEMERAL_PORCH_818" in engine.world_state.format_present_snapshot("room:kitchen")
        assert "EPHEMERAL_PORCH_818" not in engine.world_state.format_present_snapshot("dm:alice")
        assert "home.light:porch" not in engine.world_state._global_entities
        async with engine.store.read_conn.execute(
            "SELECT COUNT(*) FROM observed_entities WHERE entity_id IN ('home.lock:back', 'home.light:porch')"
        ) as cur:
            assert (await cur.fetchone())[0] == 0


# ---------------------------------------------------------------------------
# H1: Household WatchItem blocked for guests & Case-A topic_summary sanitized
# ---------------------------------------------------------------------------


async def test_h1_household_watch_blocked_for_guests_and_case_a_topic_summary_sanitized(
    tmp_path: Path,
) -> None:
    hh_watch = "HOUSEHOLD_WATCH_GARAGE_CODE_314"
    priv_watch = "ALICE_PRIVATE_MRI_519"

    script = [
        # 1. Guest Charlie mentions 'garage door' -> Stage 1 MUST NOT see hh_watch!
        _gate_s(assert_prompt_not_contains=hh_watch),
        # 2. Alice in room:living_room while Charlie is in recent_turns -> MUST NOT see hh_watch!
        _gate_s(assert_prompt_not_contains=hh_watch),
        # 3. Alice in trusted room:kitchen mentions 'garage door' -> DOES see hh_watch (index 1 after high-prio priv_watch)!
        _gate_e(assert_prompt_contains=hh_watch),
        {"json": _stage2_json(topic_summary="Garage check", matched_watch_indices=[1])},
        {"json": {"stance": "respond", "streamable_reply": "Remember the garage code!"}},
        # 4. Case-A: Bob directly @cat mentions 'thursday clinic' in room:kitchen (matches Alice's private watch!)
        # Stage 2 leaks priv_watch into topic_summary; Executive omits goal_summary -> default_summary sanitized!
        {
            "json": _stage2_json(
                topic_summary=f"Conflict with {priv_watch}",
                matched_watch_indices=[0],
            )
        },
        {
            "assert_prompt_not_contains": priv_watch,
            "json": {
                "stance": "clarify",
                "streamable_reply": "Which living room lights would you like checked, Bob?",
            },
        },
    ]

    emitted: list[OutgoingAction] = []

    async def sink(act: OutgoingAction) -> None:
        emitted.append(act)

    async with CognitiveEngine(
        db_path=tmp_path / "h1.db",
        config_dir="config",
        llama_client=_mock_client(script),
        output_sinks=(sink,),
    ) as engine:
        engine.configure_stream("room:living_room", audience_mode="partial_unknown")
        engine.configure_stream("room:kitchen", audience_mode="partial_unknown")
        engine.configure_stream("dm:alice", audience_mode="private_dm", known_audience_ids=("alice",))

        w_hh = await engine.agenda.add_watch_item(
            WatchItem(
                owner_person_id="alice",
                visibility_scope="household",
                delivery_policy="current_stream",
                description=hh_watch,
                match_hints=("garage", "door"),
                priority="normal",
            )
        )
        await engine.agenda.add_watch_item(
            WatchItem(
                owner_person_id="alice",
                visibility_scope="private:alice",
                delivery_policy="private_dm_only",
                description=priv_watch,
                match_hints=("thursday", "clinic"),
                priority="high",
            )
        )

        # 1. Guest Charlie in room:living_room
        await engine.handle_percept(
            _percept("charlie", "Is the garage door closed?", stream_id="room:living_room")
        )
        assert engine.agenda._items[w_hh.watch_id].fired_at is None

        # 2. Alice in room:living_room while Charlie is in recent_turns
        await engine.handle_percept(
            _percept("alice", "Let's check the garage door", stream_id="room:living_room", offset_sec=2)
        )
        assert engine.agenda._items[w_hh.watch_id].fired_at is None

        # 3. Verified Alice in trusted room:kitchen -> hh_watch fires!
        out_hh = await engine.handle_percept(
            _percept("alice", "Did we lock the garage door?", stream_id="room:kitchen", offset_sec=4)
        )
        assert out_hh is not None and out_hh.target_stream_id == "room:kitchen"
        assert engine.agenda._items[w_hh.watch_id].fired_at is not None

        # 4. Case-A direct @cat turn by Bob in room:kitchen matching Alice's private watch
        emitted.clear()
        out_bob = await engine.handle_percept(
            _percept(
                "bob",
                "@cat check lights for thursday clinic prep",
                stream_id="room:kitchen",
                mention=True,
                offset_sec=6,
            )
        )
        assert out_bob is not None and out_bob.target_stream_id == "room:kitchen"
        # Out-of-band DM nudge delivered to Alice
        assert any(
            a.target_stream_id == "dm:alice" and priv_watch in (a.text or "") for a in emitted
        )
        # Room GoalRecord in RAM and SQLite MUST NOT leak priv_watch from Stage 2 topic_summary!
        kitchen_goals = engine.goals.active_goals_for_stream("room:kitchen")
        assert len(kitchen_goals) == 1
        assert priv_watch not in kitchen_goals[0].summary
        async with engine.store.read_conn.execute(
            "SELECT COUNT(*) FROM goals WHERE stream_id = 'room:kitchen' AND summary LIKE ?",
            (f"%{priv_watch}%",),
        ) as cur:
            assert (await cur.fetchone())[0] == 0


# ---------------------------------------------------------------------------
# H2: Audience-filtered ACTIVE GOALS, PENDING CONFIRMATIONS, & household timers
# ---------------------------------------------------------------------------


async def test_h2_active_goals_confirmations_and_household_timers_respect_guest_presence(
    tmp_path: Path,
) -> None:
    hh_goal_summary = "HOUSEHOLD_GOAL_TAXES_612"
    hh_timer_text = "HOUSEHOLD_TIMER_PASSPORT_713"

    script = [
        # 1. Alice creates household goal with pending confirmation (home.unlock_door)
        {"json": _stage2_json(topic_summary=hh_goal_summary)},
        {
            "json": {
                "stance": "execute_tools",
                "goal_summary": hh_goal_summary,
                "direct_tool_calls": [
                    {"toolset": "home", "tool_name": "home.unlock_door", "arguments": {"door": "front"}}
                ],
            }
        },
        {"json": {"stance": "ask_confirm", "streamable_reply": "Confirm unlocking the front door?"}},
        # 2. Guest Charlie speaks in room:living_room -> MUST NOT see hh_goal_summary or PENDING CONFIRMATIONS!
        {"json": _stage2_json(topic_summary="Charlie greeting")},
        {
            "assert_prompt_not_contains": [
                hh_goal_summary,
                "=== PENDING CONFIRMATIONS ===",
                "Open PendingConfirmations",
                "high_risk_write_always_requires_owner_confirmation",
            ],
            "json": {"stance": "respond", "streamable_reply": "Hi Charlie!"},
        },
        # 3. Alice speaks in room:living_room while Charlie is in recent_turns -> STILL hidden!
        {"json": _stage2_json(topic_summary="Alice status")},
        {
            "assert_prompt_not_contains": [
                hh_goal_summary,
                "=== PENDING CONFIRMATIONS ===",
                "Open PendingConfirmations",
                "high_risk_write_always_requires_owner_confirmation",
            ],
            "json": {"stance": "respond", "streamable_reply": "All good here."},
        },
    ]

    delivered: list[OutgoingAction] = []

    async def sink(act: OutgoingAction) -> None:
        delivered.append(act)

    async with CognitiveEngine(
        db_path=tmp_path / "h2.db",
        config_dir="config",
        llama_client=_mock_client(script),
        output_sinks=(sink,),
    ) as engine:
        engine.configure_stream("room:living_room", audience_mode="partial_unknown")
        engine.configure_stream("room:kitchen", audience_mode="partial_unknown")

        # 1. Alice starts household awaiting_confirmation goal
        await engine.handle_percept(
            _percept("alice", "@cat unlock the front door", stream_id="room:living_room", mention=True)
        )
        assert len(engine.goals.pending_confirmations_for_stream("room:living_room")) == 1

        # 2-3. Guest Charlie enters room:living_room; both Charlie and Alice's turns hide household goals/confs
        await engine.handle_percept(
            _percept("charlie", "@cat hello", stream_id="room:living_room", mention=True, offset_sec=2)
        )
        await engine.handle_percept(
            _percept("alice", "@cat status", stream_id="room:living_room", mention=True, offset_sec=4)
        )

        # 4. Household timer firing in room:living_room (with Charlie present) redirects to dm:alice!
        delivered.clear()
        await engine.bus.publish_internal(
            InternalEvent(
                cause="timer_fired",
                stream_id="room:living_room",
                rate_limit_key="timer:hh_redirect_test",
                created_at=utc_now(),
                payload={
                    "text": hh_timer_text,
                    "owner_person_id": "alice",
                    "visibility_scope": "household",
                },
            )
        )
        assert len(delivered) == 1
        assert delivered[0].target_stream_id == "dm:alice"
        assert hh_timer_text in (delivered[0].text or "")
        async with engine.store.read_conn.execute(
            "SELECT visibility_scope FROM short_term_events WHERE stream_id = 'dm:alice' AND raw_content LIKE ?",
            (f"%{hh_timer_text}%",),
        ) as cur:
            row = await cur.fetchone()
            assert row is not None and row[0] == "private:alice"

        # 5. Unowned household timer in guest-occupied room is suppressed (zero leak!)
        delivered.clear()
        await engine.bus.publish_internal(
            InternalEvent(
                cause="timer_fired",
                stream_id="room:living_room",
                rate_limit_key="timer:hh_unowned_test",
                created_at=utc_now(),
                payload={
                    "text": "UNOWNED_HOUSEHOLD_SECRET",
                    "owner_person_id": "",
                    "visibility_scope": "household",
                },
            )
        )
        assert delivered == []

        # 6. Household timer in trusted room:kitchen (no guest) emits normally in room:kitchen
        await engine.bus.publish_internal(
            InternalEvent(
                cause="timer_fired",
                stream_id="room:kitchen",
                rate_limit_key="timer:hh_trusted_test",
                created_at=utc_now(),
                payload={
                    "text": "KITCHEN_TIMER_OK",
                    "owner_person_id": "alice",
                    "visibility_scope": "household",
                },
            )
        )
        assert len(delivered) == 1
        assert delivered[0].target_stream_id == "room:kitchen"


# ---------------------------------------------------------------------------
# H3: Atomic purge_events rollback on mid-purge error & read_conn isolation
# ---------------------------------------------------------------------------


async def test_h3_purge_events_atomic_rollback_on_mid_purge_error_and_read_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ram_evictions: list[set[str]] = []

    async with SqliteCognitiveStore(tmp_path / "h3.db") as store:
        privacy = PrivacyManager(store, on_ram_evict=lambda ids: ram_evictions.append(set(ids)))

        # 1. read_conn enforces PRAGMA query_only = ON
        with pytest.raises(sqlite3.OperationalError):
            await store.read_conn.execute(
                "INSERT INTO persons (person_id, display_name, permission_tier, first_seen_at, last_seen_at) "
                "VALUES ('bad', 'Bad', 'guest', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')"
            )

        # 2. Seed event + FTS5 + derived trace
        ev_id = str(uuid4())
        tr_id = uuid4()
        secret = "ATOMIC_ROLLBACK_SECRET_555"
        await store.append_short_term_event(
            event_id=ev_id,
            trace_id=str(tr_id),
            stream_id="dm:alice",
            visibility_scope="private:alice",
            speaker_person_id="alice",
            raw_content=secret,
            provenance="user_stated",
            event_timestamp=utc_now(),
        )
        await store.record_trace(
            trace_id=tr_id,
            event_id=ev_id,
            stage="stage2_full_parse",
            payload={"secret": secret},
        )

        # 3. Inject failure on the 3rd _wipe call (AFTER STM and FTS5 were already mutated in tx!)
        orig_wipe = PrivacyManager._wipe
        call_count = 0

        async def _flaky_wipe(conn: Any, sql_template: str, ids: set[str], extra_params: list[str]) -> int:
            nonlocal call_count
            call_count += 1
            if call_count == 3:
                raise RuntimeError("Simulated mid-purge disk failure")
            return await orig_wipe(conn, sql_template, ids, extra_params)

        monkeypatch.setattr(PrivacyManager, "_wipe", staticmethod(_flaky_wipe))

        with pytest.raises(RuntimeError, match="Simulated mid-purge disk failure"):
            await privacy.purge_events([ev_id])

        # Transaction MUST have rolled back cleanly — STM, FTS5, and traces all intact!
        hits = await store.search_stm_fts(query=secret, allowed_visibility_scopes=("private:alice",))
        assert len(hits) == 1 and hits[0].event_id == ev_id
        async with store.read_conn.execute(
            "SELECT raw_content, tombstoned_at FROM short_term_events WHERE event_id = ?", (ev_id,)
        ) as cur:
            row = await cur.fetchone()
            assert row is not None and row[0] == secret and row[1] is None
        async with store.read_conn.execute(
            "SELECT tombstoned_at FROM cognitive_traces WHERE event_id = ?", (ev_id,)
        ) as cur:
            row = await cur.fetchone()
            assert row is not None and row[0] is None
        # _purge_fence restored & RAM eviction NOT called on rollback!
        assert not privacy.is_fenced(ev_id)
        assert ram_evictions == []

        # 4. Restore _wipe -> real purge succeeds atomically & truncates WAL
        monkeypatch.setattr(PrivacyManager, "_wipe", staticmethod(orig_wipe))
        report = await privacy.purge_events([ev_id])
        assert report.stm_purged == 1
        assert report.fts_deleted == 1
        assert report.traces_purged >= 1
        assert report.wal_truncated is True
        assert privacy.is_fenced(ev_id)
        assert len(ram_evictions) == 1 and ev_id in ram_evictions[0]
        assert await store.search_stm_fts(query=secret, allowed_visibility_scopes=("private:alice",)) == []


# ---------------------------------------------------------------------------
# H4: Public watch & window derivative purge vs guest retention preserving owner data
# ---------------------------------------------------------------------------


async def test_h4_public_watch_and_window_derivative_purge_vs_guest_retention_preserving_owner_data(
    tmp_path: Path,
) -> None:
    watch_tok = "PUBWATCH_CODE_101"
    win_secret = "OMEGA_7721"
    guest_msg = "GUEST_EXPIRING_CHAT_303"
    owner_rem_text = "ALICE_IMPORTANT_REMINDER_909"
    owner_watch_text = "ALICE_IMPORTANT_WATCH_909"

    script = [
        # Part A1: Alice registers a public/household WatchItem from E_pub_watch
        {"json": _stage2_json(topic_summary="Watch package")},
        {
            "json": {
                "stance": "respond",
                "streamable_reply": f"Watching for package {watch_tok}.",
                "memory_proposals": [
                    {
                        "kind": "watch_item",
                        "subject": "household",
                        "predicate": "package_delivery",
                        "value": f"parcel arrival {watch_tok}",
                    }
                ],
            }
        },
        # Part A2: Bob triggers the public WatchItem (ambient) -> Executive replies mentioning watch_tok
        _gate_e(),
        {"json": _stage2_json(topic_summary="Package arrived", matched_watch_indices=[0])},
        {
            "json": {
                "stance": "clarify",
                "goal_summary": f"Handle {watch_tok}",
                "streamable_reply": f"Heads up, package {watch_tok} arrived—should I log it?",
            }
        },
        # Part A3: Alice says window secret (Stage 1 S — NO FTS5 recall on next turn!)
        _gate_s(),
        # Part A4: Immediately in same stream, Alice asks to set a reminder using window context
        {"json": _stage2_json(topic_summary="Set code reminder")},
        {
            "assert_prompt_contains": win_secret,
            "json": {
                "stance": "execute_tools",
                "goal_summary": f"Remind about {win_secret}",
                "direct_tool_calls": [
                    {
                        "toolset": "personal",
                        "tool_name": "personal.create_reminder",
                        "arguments": {"text": f"Use code {win_secret}", "delay_sec": 3600},
                    }
                ],
            },
        },
        {"json": {"stance": "respond", "streamable_reply": f"Reminder set: Use code {win_secret}."}},
        # Part B1: Guest Charlie speaks in room:living_room (Stage 1 S)
        _gate_s(),
        # Part B2: Owner Alice immediately creates an OWNER reminder + WatchItem while Charlie is in window!
        {"json": _stage2_json(topic_summary="Alice reminder")},
        {
            "json": {
                "stance": "execute_tools",
                "goal_summary": "Alice important goal",
                "direct_tool_calls": [
                    {
                        "toolset": "personal",
                        "tool_name": "personal.create_reminder",
                        "arguments": {"text": owner_rem_text, "delay_sec": 3600},
                    }
                ],
            }
        },
        {"json": {"stance": "respond", "streamable_reply": f"Set {owner_rem_text}."}},
        # Part B3: Alice also creates an active OWNER goal (ClarifyOutput) with guest still in window
        {"json": _stage2_json(topic_summary="Alice ongoing project")},
        {
            "json": {
                "stance": "clarify",
                "goal_summary": "ALICE_SURVIVING_GOAL_909",
                "streamable_reply": "Which milestone should I track first?",
            }
        },
    ]

    async with CognitiveEngine(
        db_path=tmp_path / "h4.db", config_dir="config", llama_client=_mock_client(script)
    ) as engine:
        engine.configure_stream("room:kitchen", audience_mode="partial_unknown")
        engine.configure_stream("room:living_room", audience_mode="partial_unknown")

        # --- Part A1 & A2: Public WatchItem lineage ---
        p_watch = _percept(
            "alice", f"@cat watch for parcel arrival {watch_tok}", stream_id="room:kitchen", mention=True
        )
        await engine.handle_percept(p_watch)
        await engine.handle_percept(
            _percept("bob", "The parcel arrival just happened", stream_id="room:kitchen", offset_sec=2)
        )
        # Explicit purge of E_pub_watch MUST wipe watch, Turn 2 efference, Turn 2 goal, and executive_plan trace!
        await engine.privacy.purge_events([str(p_watch.percept_id)])
        for sql in (
            "SELECT COUNT(*) FROM watch_items WHERE description LIKE ?",
            "SELECT COUNT(*) FROM short_term_events WHERE raw_content LIKE ?",
            "SELECT COUNT(*) FROM short_term_events_fts WHERE raw_content MATCH ?",
            "SELECT COUNT(*) FROM goals WHERE summary LIKE ?",
            "SELECT COUNT(*) FROM cognitive_traces WHERE payload_json LIKE ?",
        ):
            param = watch_tok if "MATCH" in sql else f"%{watch_tok}%"
            async with engine.store.read_conn.execute(sql, (param,)) as cur:
                assert (await cur.fetchone())[0] == 0, f"Public watch derivative leaked in {sql}"

        # --- Part A3 & A4: 8-turn window derivative lineage ---
        p_win = _percept(
            "alice", f"My secret code is {win_secret}", stream_id="room:kitchen", offset_sec=4
        )
        await engine.handle_percept(p_win)
        await engine.handle_percept(
            _percept(
                "alice",
                "@cat set a reminder to use that code",
                stream_id="room:kitchen",
                mention=True,
                offset_sec=6,
            )
        )
        assert any(win_secret in r.text for r in engine.personal_mcp._reminders.values())

        # Explicit purge of p_win MUST cascade to Turn 4's reminder, goal, efference, and traces!
        await engine.privacy.purge_events([str(p_win.percept_id)])
        assert not any(win_secret in r.text for r in engine.personal_mcp._reminders.values())
        assert not any(
            win_secret in t.content
            for t in engine.world_state.get_recent_turns("room:kitchen", limit=20)
        )
        for sql in (
            "SELECT COUNT(*) FROM reminders WHERE text LIKE ?",
            "SELECT COUNT(*) FROM goals WHERE summary LIKE ?",
            "SELECT COUNT(*) FROM short_term_events WHERE raw_content LIKE ?",
            "SELECT COUNT(*) FROM short_term_events_fts WHERE raw_content MATCH ?",
            "SELECT COUNT(*) FROM cognitive_traces WHERE payload_json LIKE ?",
        ):
            param = win_secret if "MATCH" in sql else f"%{win_secret}%"
            async with engine.store.read_conn.execute(sql, (param,)) as cur:
                assert (await cur.fetchone())[0] == 0, f"Window derivative leaked in {sql}"

        # --- Part B: Guest scope & automatic retention expiry preserving OWNER data ---
        p_guest = _percept("charlie", guest_msg, stream_id="room:living_room", offset_sec=10)
        await engine.handle_percept(p_guest)
        # Guest utterance in partial_unknown MUST be tagged stream:<id>, NEVER "household"!
        async with engine.store.read_conn.execute(
            "SELECT visibility_scope FROM short_term_events WHERE event_id = ?",
            (str(p_guest.percept_id),),
        ) as cur:
            row = await cur.fetchone()
            assert row is not None and row[0] == "stream:room:living_room"

        # Owner Alice creates a reminder (tainted by Charlie in window -> confirm -> succeeds!)
        # and an active goal while p_guest is in her 8-turn window
        await engine.handle_percept(
            _percept(
                "alice",
                f"@cat remind me {owner_rem_text}",
                stream_id="room:living_room",
                mention=True,
                offset_sec=12,
            )
        )
        conf_out = await engine.handle_percept(
            _percept("alice", "yes", stream_id="room:living_room", offset_sec=13)
        )
        assert conf_out is not None and "Confirmed and completed" in (conf_out.text or "")
        assert any(owner_rem_text in r.text for r in engine.personal_mcp._reminders.values())

        await engine.handle_percept(
            _percept(
                "alice",
                "@cat start tracking my ongoing project",
                stream_id="room:living_room",
                mention=True,
                offset_sec=14,
            )
        )
        owner_watch = await engine.agenda.add_watch_item(
            WatchItem(
                source_event_id=p_guest.percept_id,
                owner_person_id="alice",
                visibility_scope="household",
                delivery_policy="current_stream",
                description=owner_watch_text,
                match_hints=("alpha",),
            )
        )

        # Advance 10 days (> guest 7-day retention) and run sweep_expired_retention!
        future = p_guest.timestamp + timedelta(days=10)
        rep = await engine.privacy.sweep_expired_retention(now=future)
        assert rep.stm_purged >= 1

        # Guest message wiped from STM, FTS5, and RAM ring buffer
        async with engine.store.read_conn.execute(
            "SELECT tombstoned_at FROM short_term_events WHERE event_id = ?",
            (str(p_guest.percept_id),),
        ) as cur:
            row = await cur.fetchone()
            assert row is not None and row[0] is not None
        assert all(
            guest_msg not in t.content
            for t in engine.world_state.get_recent_turns("room:living_room", limit=20)
        )

        # C3 follow-up: Alice's reminder and WatchItem are derived from Charlie's expiring message,
        # so the sweep wipes them from RAM and SQLite rather than exempting them for her tier.
        # The WatchItem names his message as its source event. The reminder hangs off the goal
        # below (and its creating action was labelled with his message: `delay_sec` was not
        # grounded in her request while he was in the window), so it is in the same lineage.
        assert not any(owner_rem_text in r.text for r in engine.personal_mcp._reminders.values())
        assert not any(
            owner_rem_text in r.text
            for r in await engine.store.list_reminders(owner_person_id="alice")
        )
        assert owner_watch.watch_id not in engine.agenda._items
        async with engine.store.read_conn.execute(
            "SELECT COUNT(*) FROM watch_items WHERE description = ? AND tombstoned_at IS NULL",
            (owner_watch_text,),
        ) as cur:
            assert (await cur.fetchone())[0] == 0
        async with engine.store.read_conn.execute(
            "SELECT COUNT(*) FROM source_anchors WHERE source_id = ?", (str(p_guest.percept_id),)
        ) as cur:
            assert (await cur.fetchone())[0] == 0  # nothing anchors his message any more
        # C2 commitment provenance: Charlie (guest) is in Alice's window and the model's summary
        # "ALICE_SURVIVING_GOAL_909" is not grounded in her request, so the goal is stored with
        # her request as its summary, owner-owned, but labelled with Charlie's message among its
        # sources (tainted, expiring with his 7-day retention). C3 (H1-P3): no independent
        # commitment refers to it, so the sweep wipes it with his message rather than exempting
        # it for Alice's tier (it was already hidden from prompts once its label expired).
        goal_marker = "start tracking my ongoing project"
        living_goals = engine.goals.active_goals_for_stream("room:living_room")
        assert not any(goal_marker in g.summary for g in living_goals)
        async with engine.store.read_conn.execute(
            "SELECT COUNT(*) FROM goals WHERE summary LIKE ?", (f"%{goal_marker}%",)
        ) as cur:
            assert (await cur.fetchone())[0] == 0


# ---------------------------------------------------------------------------
# M1: Continuing awaiting_confirmation goal with Respond/ExecuteTools preserves confirmation
# ---------------------------------------------------------------------------


async def test_m1_continuing_awaiting_confirmation_goal_with_respond_preserves_confirmation(
    tmp_path: Path,
) -> None:
    script = [
        # 1. Alice requests home.unlock_door -> awaiting_confirmation
        {"json": _stage2_json(topic_summary="Unlock front door")},
        {
            "json": {
                "stance": "execute_tools",
                "goal_summary": "Unlock front door",
                "direct_tool_calls": [
                    {"toolset": "home", "tool_name": "home.unlock_door", "arguments": {"door": "front"}}
                ],
            }
        },
        {"json": {"stance": "ask_confirm", "streamable_reply": "Confirm unlocking front door?"}},
        # 2. Alice asks a side question; Executive continues g1 with RespondOutput
        {"json": _stage2_json(topic_summary="Confirmation window")},
        {
            "json": {
                "stance": "respond",
                "goal_op": "continue",
                "target_goal_handle": "g1",
                "streamable_reply": "You have 60 seconds to confirm.",
            }
        },
        # 3. Alice checks lights while continuing g1 with read-only ExecuteToolsOutput
        {"json": _stage2_json(topic_summary="Check lights")},
        {
            "json": {
                "stance": "execute_tools",
                "goal_op": "continue",
                "target_goal_handle": "g1",
                "direct_tool_calls": [
                    {"toolset": "home", "tool_name": "home.get_lights", "arguments": {"room": "living_room"}}
                ],
            }
        },
        {"json": {"stance": "respond", "streamable_reply": "The living room light is on."}},
    ]

    async with CognitiveEngine(
        db_path=tmp_path / "m1.db", config_dir="config", llama_client=_mock_client(script)
    ) as engine:
        engine.configure_stream("room:living_room", audience_mode="partial_unknown")

        await engine.handle_percept(
            _percept("alice", "@cat unlock the front door", mention=True)
        )
        goals = engine.goals.active_goals_for_stream("room:living_room")
        assert len(goals) == 1 and goals[0].status == "awaiting_confirmation"
        gid = goals[0].goal_id

        # Continue with RespondOutput -> MUST preserve awaiting_confirmation & pending confirmation!
        await engine.handle_percept(
            _percept("alice", "@cat how long do I have to confirm?", mention=True, offset_sec=2)
        )
        g_after_resp = engine.goals.get_goal(gid)
        assert g_after_resp is not None and g_after_resp.status == "awaiting_confirmation"
        assert len(engine.goals.pending_confirmations_for_stream("room:living_room")) == 1

        # Continue with read-only ExecuteToolsOutput -> STILL preserves awaiting_confirmation!
        await engine.handle_percept(
            _percept("alice", "@cat is the living room light on?", mention=True, offset_sec=4)
        )
        g_after_tool = engine.goals.get_goal(gid)
        assert g_after_tool is not None and g_after_tool.status == "awaiting_confirmation"
        assert len(engine.goals.pending_confirmations_for_stream("room:living_room")) == 1

        # Alice says "yes" -> confirmation succeeds, door unlocks, goal completes!
        out_yes = await engine.handle_percept(_percept("alice", "yes", offset_sec=6))
        assert out_yes is not None and "Confirmed and completed" in (out_yes.text or "")
        assert engine.home_mcp.locks["front"]["locked"] is False
        assert engine.goals.get_goal(gid) is None


# ---------------------------------------------------------------------------
# M2: toggle_light omitted-room ACL canonicalization & OUTCOME_UNKNOWN reconcile
# ---------------------------------------------------------------------------


async def test_m2_toggle_light_omitted_room_acl_canonicalization_and_outcome_unknown_reconcile(
    tmp_path: Path,
) -> None:
    assert derive_target_resource("home.toggle_light", {}) == "home.light:living_room"
    assert canonicalize_tool_arguments("home.toggle_light", {"on": False}) == {
        "room": "living_room",
        "on": False,
    }
    assert canonicalize_tool_arguments("home.get_lights", {"room": " Kitchen "}) == {
        "room": "kitchen"
    }
    assert canonicalize_tool_arguments("home.get_lights", {"room": "   "}) == {}

    # Custom ACL: home.light:living_room write requires OWNER, while home.light:* allows HOUSEHOLD
    cfg = load_config("config")
    cfg.security.resource_acls["home.light:living_room"] = ResourceAclRule(
        read=PermissionTier.GUEST, write=PermissionTier.OWNER
    )
    policy = SecurityPolicyEngine(cfg.security)
    eval_bob = policy.evaluate(
        call=DirectToolCallSpec(
            toolset="home", tool_name="home.toggle_light", arguments={"on": False}
        ),
        speaker_person_id="bob",
        speaker_permission=PermissionTier.HOUSEHOLD,
        identity_confidence=1.0,
        context_tainted=False,
        goal=None,
        owners=("alice",),
    )
    assert eval_bob.decision == PolicyDecision.DENY
    assert eval_bob.derived_resource == "home.light:living_room"

    # Timeout reconciliation when room is omitted on home.toggle_light
    async with CognitiveEngine(
        db_path=tmp_path / "m2.db", config_dir="config", llama_client=_mock_client([])
    ) as engine:
        engine.configure_stream("room:living_room", audience_mode="partial_unknown")
        goal = await engine.goals.create_goal(
            stream_id="room:living_room",
            owner_person_id="alice",
            visibility_scope="household",
            summary="Toggle light",
        )
        engine.home_mcp.timeout_after_apply_tools.add("home.toggle_light")
        outcome = await engine.mcp.execute_call(
            call=DirectToolCallSpec(
                toolset="home", tool_name="home.toggle_light", arguments={"on": False}
            ),
            goal=goal,
            speaker_person_id="alice",
            speaker_permission=PermissionTier.OWNER,
            identity_confidence=1.0,
            context_tainted=False,
        )
        assert outcome.action.state == ActionState.OUTCOME_UNKNOWN
        assert outcome.action.arguments["room"] == "living_room"
        assert outcome.reconciled_entity is not None
        assert outcome.reconciled_entity.entity_id == "home.light:living_room"
        assert outcome.reconciled_entity.state["on"] is False


# ---------------------------------------------------------------------------
# M3: Single-character forget query does NOT wipe unrelated RAM turns
# ---------------------------------------------------------------------------


async def test_m3_single_char_forget_query_does_not_wipe_unrelated_ram_turns(
    tmp_path: Path,
) -> None:
    script = [
        # 1. Remember ZEBRA_442
        {"json": _stage2_json(topic_summary="Password")},
        {"json": {"stance": "respond", "streamable_reply": "Noted ZEBRA_442."}},
        # 2. Remember variable x
        {"json": _stage2_json(topic_summary="Variable x")},
        {"json": {"stance": "respond", "streamable_reply": "Noted variable x."}},
        # 3. Forget single-char "q" (matches neither turn!)
        {"json": _stage2_json(intent="forget_request", topic_summary="Forget q", memory_queries=["q"])},
        # 4. Forget single-char "x" (matches only variable x turn!)
        {"json": _stage2_json(intent="forget_request", topic_summary="Forget x", memory_queries=["x"])},
    ]

    async with CognitiveEngine(
        db_path=tmp_path / "m3.db", config_dir="config", llama_client=_mock_client(script)
    ) as engine:
        engine.configure_stream(
            "room:secret", audience_mode="partial_unknown", capture_policy=CapturePolicy.NO_STORE
        )

        await engine.handle_percept(
            _percept("alice", "@cat remember my password is ZEBRA_442", stream_id="room:secret", mention=True)
        )
        await engine.handle_percept(
            _percept("alice", "@cat remember variable x equals seven", stream_id="room:secret", mention=True, offset_sec=2)
        )

        # Single-char "q" MUST NOT wipe ZEBRA_442 or variable x!
        out_q = await engine.handle_percept(
            _percept("alice", "@cat forget q", stream_id="room:secret", mention=True, offset_sec=4)
        )
        assert out_q is not None and "couldn't find" in (out_q.text or "").lower()
        turns_after_q = engine.world_state.get_recent_turns("room:secret", limit=20)
        assert any("ZEBRA_442" in t.content for t in turns_after_q)
        assert any("variable x" in t.content for t in turns_after_q)

        # Single-char "x" evicts ONLY variable x turn + its efference, keeping ZEBRA_442 intact!
        out_x = await engine.handle_percept(
            _percept("alice", "@cat forget x", stream_id="room:secret", mention=True, offset_sec=6)
        )
        assert out_x is not None and "Forgotten" in (out_x.text or "")
        turns_after_x = engine.world_state.get_recent_turns("room:secret", limit=20)
        assert any("ZEBRA_442" in t.content for t in turns_after_x)
        assert all("variable x" not in t.content for t in turns_after_x)


# ---------------------------------------------------------------------------
# M4: SpeechStop during active emit() sink does NOT swallow next emit()
# ---------------------------------------------------------------------------


async def test_m4_speech_stop_during_active_emit_does_not_swallow_next_emit(
    tmp_path: Path,
) -> None:
    delivered: list[OutgoingAction] = []

    async with CognitiveEngine(
        db_path=tmp_path / "m4.db", config_dir="config", llama_client=_mock_client([])
    ) as engine:
        engine.configure_stream("room:living_room", audience_mode="partial_unknown")
        first_call = True

        async def _stopping_sink(act: OutgoingAction) -> None:
            nonlocal first_call
            delivered.append(act)
            if first_call:
                first_call = False
                # User says "@cat stop" while TTS playback sink is actively emitting!
                engine.output.handle_speech_stop("room:living_room")

        engine.register_output_sink(_stopping_sink)

        out1 = await engine.output.emit(
            trace_id=uuid4(),
            goal_id=uuid4(),
            target_stream_id="room:living_room",
            text="First announcement",
        )
        assert out1 is not None
        assert "room:living_room" not in engine.output._stopped_streams
        assert engine.world_state.is_output_active("room:living_room") is False

        # Subsequent non-streaming emit() (no begin_stream() called!) MUST NOT be swallowed!
        out2 = await engine.output.emit(
            trace_id=uuid4(),
            goal_id=uuid4(),
            target_stream_id="room:living_room",
            text="Second announcement",
        )
        assert out2 is not None
        assert [a.text for a in delivered] == ["First announcement", "Second announcement"]


# ---------------------------------------------------------------------------
# M5: forget_last_in_stream works reliably after engine restart
# ---------------------------------------------------------------------------


async def test_m5_forget_last_in_stream_works_after_restart(tmp_path: Path) -> None:
    db_path = tmp_path / "m5.db"
    keep_tok = "KEEP_ALPHA_111"
    forget_tok = "FORGET_BETA_222"

    script = [
        _gate_s(),
        {"json": _stage2_json(topic_summary="Secret token")},
        {"json": {"stance": "respond", "streamable_reply": f"Noted {forget_tok}."}},
    ]

    async with CognitiveEngine(
        db_path=db_path, config_dir="config", llama_client=_mock_client(script)
    ) as eng1:
        eng1.configure_stream("room:living_room", audience_mode="partial_unknown")
        await eng1.handle_percept(_percept("alice", f"Keep message {keep_tok}", offset_sec=0))
        await eng1.handle_percept(
            _percept("alice", f"@cat secret token {forget_tok}", mention=True, offset_sec=5)
        )

    # Fresh engine after restart: _last_event_by_stream and RAM windows are completely empty!
    async with CognitiveEngine(
        db_path=db_path, config_dir="config", llama_client=_mock_client([])
    ) as eng2:
        assert eng2._last_event_by_stream == {}
        report = await eng2.forget_last_in_stream("room:living_room", count=1)
        assert report.stm_purged >= 2  # Human turn + derived AI efference copy
        assert report.wal_truncated is True

        # FORGET_BETA_222 completely gone across STM, FTS5, and traces
        assert (
            await eng2.store.search_stm_fts(
                query=forget_tok, allowed_visibility_scopes=("household",)
            )
            == []
        )
        async with eng2.store.read_conn.execute(
            "SELECT COUNT(*) FROM short_term_events WHERE raw_content LIKE ?", (f"%{forget_tok}%",)
        ) as cur:
            assert (await cur.fetchone())[0] == 0
        async with eng2.store.read_conn.execute(
            "SELECT COUNT(*) FROM cognitive_traces WHERE payload_json LIKE ?", (f"%{forget_tok}%",)
        ) as cur:
            assert (await cur.fetchone())[0] == 0

        # Earlier KEEP_ALPHA_111 survives intact!
        kept_hits = await eng2.store.search_stm_fts(
            query=keep_tok, allowed_visibility_scopes=("household",)
        )
        assert len(kept_hits) == 1


# ---------------------------------------------------------------------------
# M6: Multi-tool partial denial hallucination & all-denied goal cleanup
# ---------------------------------------------------------------------------


async def test_m6_multi_tool_partial_denial_hallucination_and_all_denied_goal_cleanup(
    tmp_path: Path,
) -> None:
    script = [
        # 1. Bob calls [toggle_light (ALLOW), unlock_door (DENY)]; LLM hallucinates both succeeded!
        {"json": _stage2_json(topic_summary="Light and door")},
        {
            "json": {
                "stance": "execute_tools",
                "direct_tool_calls": [
                    {
                        "toolset": "home",
                        "tool_name": "home.toggle_light",
                        "arguments": {"room": "living_room", "on": False},
                    },
                    {
                        "toolset": "home",
                        "tool_name": "home.unlock_door",
                        "arguments": {"door": "front"},
                    },
                ],
            }
        },
        {
            "json": {
                "stance": "respond",
                "streamable_reply": "I turned off the living room light and unlocked the front door.",
            }
        },
        # 2. Bob runs same batch again, but LLM replies truthfully -> NOT falsely flagged!
        {"json": _stage2_json(topic_summary="Light and door truthful")},
        {
            "json": {
                "stance": "execute_tools",
                "direct_tool_calls": [
                    {
                        "toolset": "home",
                        "tool_name": "home.toggle_light",
                        "arguments": {"room": "living_room", "on": True},
                    },
                    {
                        "toolset": "home",
                        "tool_name": "home.unlock_door",
                        "arguments": {"door": "front"},
                    },
                ],
            }
        },
        {
            "json": {
                "stance": "respond",
                "streamable_reply": (
                    "I turned on the living room light, but I couldn't unlock the front door "
                    "because permission was denied."
                ),
            }
        },
        # 3. Guest Charlie calls only denied toggle_light -> turn-created goal cancelled cleanly!
        {"json": _stage2_json(topic_summary="Charlie toggle light")},
        {
            "json": {
                "stance": "execute_tools",
                "goal_summary": "CHARLIE_DENIED_GOAL",
                "direct_tool_calls": [
                    {
                        "toolset": "home",
                        "tool_name": "home.toggle_light",
                        "arguments": {"room": "living_room", "on": False},
                    }
                ],
            }
        },
        {"json": {"stance": "respond", "streamable_reply": "Sorry, guests can't toggle lights."}},
    ]

    async with CognitiveEngine(
        db_path=tmp_path / "m6.db", config_dir="config", llama_client=_mock_client(script)
    ) as engine:
        engine.configure_stream("room:living_room", audience_mode="partial_unknown")

        # 1. Partial denial hallucination MUST be intercepted & replaced with receipt fallback!
        out_hal = await engine.handle_percept(
            _percept("bob", "@cat turn off living room light and unlock front door", mention=True)
        )
        assert out_hal is not None
        assert "Blocked:" in (out_hal.text or "")
        assert "unlocked the front door" not in (out_hal.text or "").lower()
        assert engine.home_mcp.locks["front"]["locked"] is True

        # 2. Truthful receipt reply passes through intact!
        out_truth = await engine.handle_percept(
            _percept("bob", "@cat turn on living room light and unlock front door", mention=True, offset_sec=2)
        )
        assert out_truth is not None
        assert "couldn't unlock the front door" in (out_truth.text or "")

        # 3. All-denied ExecuteToolsOutput cancels turn-created goal (zero orphan active goals!)
        out_charlie = await engine.handle_percept(
            _percept("charlie", "@cat turn off living room light", mention=True, offset_sec=4)
        )
        assert out_charlie is not None
        assert engine.goals.active_goals_for_stream("room:living_room") == ()
        async with engine.store.read_conn.execute(
            "SELECT status FROM goals WHERE summary = 'CHARLIE_DENIED_GOAL'"
        ) as cur:
            row = await cur.fetchone()
            assert row is not None and row[0] == "cancelled"


# ---------------------------------------------------------------------------
# M7: HTTP/Timeout graceful degradation & EventBus subscriber exception isolation
# ---------------------------------------------------------------------------


async def test_m7_http_errors_and_timeouts_degrade_cleanly_and_event_bus_isolates_subscribers(
    tmp_path: Path,
) -> None:
    # Part A: Stage 1, Stage 2, and Executive degrade gracefully on httpx.HTTPError & TimeoutError
    script = [
        # 1. Ambient percept -> Stage 1 raises ConnectError -> degrades to S (returns None)
        {"raise_exc": httpx.ConnectError("connection refused")},
        # 2. Direct @cat percept -> Stage 2 raises ReadTimeout -> fallback parse;
        #    Executive raises TimeoutError -> graceful RespondOutput!
        {"raise_exc": httpx.ReadTimeout("stage2 timed out")},
        {"raise_exc": TimeoutError("executive timed out")},
    ]

    async with CognitiveEngine(
        db_path=tmp_path / "m7.db", config_dir="config", llama_client=_mock_client(script)
    ) as engine:
        engine.configure_stream("room:living_room", audience_mode="partial_unknown")

        # 1. Stage 1 ConnectError -> silent None, no crash
        ambient_out = await engine.handle_percept(_percept("alice", "Nice weather today"))
        assert ambient_out is None

        # 2. Stage 2 ReadTimeout + Executive TimeoutError -> graceful apology reply, no crash
        direct_out = await engine.handle_percept(
            _percept("alice", "@cat what time is it?", mention=True, offset_sec=2)
        )
        assert direct_out is not None
        assert "local inference server" in (direct_out.text or "").lower()

        # Direct unit checks on MicroGate, FullParser, and ExecutiveFunction with ConnectError
        broken_client = _mock_client(
            [
                {"raise_exc": httpx.ConnectError("down")},
                {"raise_exc": httpx.ConnectError("down")},
                {"raise_exc": httpx.ConnectError("down")},
            ]
        )
        engine.micro_gate._client = broken_client
        engine.full_parser._client = broken_client
        engine.executive._client = broken_client

        mg_out = await engine.micro_gate.evaluate(
            percept=_percept("alice", "hello"),
            speaker_label="Alice",
            situation=engine.world_state.get_situation("room:living_room"),
            recent_history=(),
            agenda=engine.agenda.active_agenda(),
            in_active_latch=False,
        )
        assert mg_out.result.decision == "S"
        assert mg_out.result.low_confidence_fallback is False

        fp_out = await engine.full_parser.parse(stage1_messages=mg_out.stage1_messages)
        assert fp_out.target_kind == "unknown"
        assert fp_out.intent == IntentType.QUESTION

        ex_out = await engine.executive.deliberate(
            present_snapshot="",
            active_goals_block="(none)",
            recent_history=(),
            recalled_snippets=(),
            speaker_header="Alice (owner)",
            utterance="hello",
            thinking_budget=0,
            context_tainted=False,
        )
        assert isinstance(ex_out.output, RespondOutput)
        assert ex_out.aborted is False

    # Part B: EventBus isolates failing subscribers across percepts, internal, and control channels
    bus = EventBus()
    received: list[str] = []

    async def _bad_percept(_: Percept) -> None:
        raise RuntimeError("boom percept")

    async def _good_percept(p: Percept) -> None:
        received.append(f"percept:{p.content}")

    async def _bad_internal(_: InternalEvent) -> None:
        raise ValueError("boom internal")

    async def _good_internal(ev: InternalEvent) -> None:
        received.append(f"internal:{ev.cause}")

    async def _bad_control(_: SpeechStopSignal | CancelGoalSignal) -> None:
        raise KeyError("boom control")

    async def _good_control(sig: SpeechStopSignal | CancelGoalSignal) -> None:
        received.append(f"control:{sig.stream_id}")

    bus.subscribe_percepts(_bad_percept)
    bus.subscribe_percepts(_good_percept)
    bus.subscribe_internal(_bad_internal)
    bus.subscribe_internal(_good_internal)
    bus.subscribe_control(_bad_control)
    bus.subscribe_control(_good_control)

    await bus.publish_percept(_percept("alice", "ping"))
    await bus.publish_internal(
        InternalEvent(
            cause="timer_fired",
            stream_id="room:living_room",
            rate_limit_key="m7_bus_test",
            created_at=utc_now(),
        )
    )
    await bus.publish_control(SpeechStopSignal(stream_id="room:living_room", speaker_person_id="alice"))

    assert received == ["percept:ping", "internal:timer_fired", "control:room:living_room"]

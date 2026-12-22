"""
Comprehensive regression & adversarial verification suite covering EVERY Critical, High,
Medium, and adjacent finding from the independent Phase 1 audit (`phase1_independent_review.md`):

- CRITICAL-1: identity_confidence floors on confirm/cancel/forget + no remote alias OWNER spoof
- CRITICAL-2: personal.list_reminders strictly enforces allowed_visibility_scopes
- CRITICAL-3: CapturePolicy.NO_STORE writes zero SQLite rows across all tables & RAM-evicts on forget
- HIGH-1: Low-confidence (<0.80) WindowTurn taints turn & gets external_untrusted provenance
- HIGH-2: Cross-user goal cancel, PreApprovedAction theft, and guest WatchItem injection blocked
- HIGH-3: Live streaming handles SpeechStop aborts cleanly, honors Purge Fence, & flags retractions
- HIGH-4: Recalled efference purge, source_goal_id WatchItem purge, and AND-mode FTS5 forget
- HIGH-5: Overdue reminders on restart wait until an output sink registers before firing
- HIGH-6: Stage 2 matched_watch_indices DM routing (even latched) & roster-trusted household scope
- M1: SQLite write_lock serializes concurrent purge_events and writes without partial commits
- M2: bool delay_sec guard, parse_reminder_time edge cases, timer pop race, & private DM redirect
- M3: Low-mass Stage 1 human-to-human request stays silent even with an active WatchItem
- M4: EscalateThink 1-step deep pass, Pass-2 goal ops, and executive_receipt_reply trace
- M5: Expired confirmations swept (action/goal/event) & open confirmations shown to Executive
- M6: PreApprovedAction reminder_owner_lookup, canonical args, strict bool!=int, & fail-closed ACL
- M7: llama_client prefill/inter-pass abort, no double <think> newline, & invalid \\uXXXX guard
- M8: build_budgeted_user_prompt trims snapshot/goals while preserving receipts & current input
- M9 & S1: unknown_bystander NO_STORE, startup retention sweep, & test-split JSON error stripping
"""

from __future__ import annotations

import asyncio
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

import httpx
import pytest

from cat_ai.bus.event_bus import EventBus, SpeechStopSignal
from cat_ai.config import load_config
from cat_ai.eval.harness import cli_main as eval_cli_main
from cat_ai.mcp.builtin_servers.personal import PersonalMcpServer, parse_reminder_time
from cat_ai.mcp.registry import ToolExecutionOutcome
from cat_ai.memory.privacy import PrivacyManager
from cat_ai.memory.sqlite_store import SqliteCognitiveStore, StoredReminder
from cat_ai.output.coordinator import OutputCoordinator
from cat_ai.runtime.engine import CognitiveEngine
from cat_ai.runtime.json_streamer import SafeReplyStreamer
from cat_ai.runtime.llama_client import LlamaServerClient
from cat_ai.schemas import (
    ActionRecord,
    ActionState,
    AttentionSignals,
    CapturePolicy,
    DirectToolCallSpec,
    InternalEvent,
    Modality,
    OutgoingAction,
    Percept,
    PermissionTier,
    PolicyDecision,
    PreApprovedAction,
    SourceHint,
    WatchItem,
    utc_now,
)
from cat_ai.security.policy import (
    SecurityPolicyEngine,
    compute_turn_taint,
    derive_target_resource,
    matches_preapproved,
)
from cat_ai.state.world_state import WindowTurn, WorldStateManager


def _mock_client(script: list[dict]) -> LlamaServerClient:
    queue = list(script)

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/apply-template":
            body_tpl = json.loads(request.content.decode("utf-8"))
            rendered = json.dumps(body_tpl.get("messages", "")) + "\n<|im_start|>assistant\n"
            return httpx.Response(200, json={"prompt": rendered})
        if not queue:
            raise AssertionError(f"Unexpected extra LLM request ({path}): {request.content.decode()}")
        body = json.loads(request.content.decode("utf-8"))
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
            assert spec["assert_prompt_not_contains"] not in full_prompt

        if path == "/completion":
            return httpx.Response(
                200,
                json={
                    "id_slot": body.get("id_slot", 1),
                    "content": json.dumps(spec["json"]),
                    "stop_type": "eos",
                    "timings": {"cache_n": 100, "prompt_n": 10, "predicted_n": 20},
                },
            )
        if "sse_chunks" in spec:
            lines = [
                f"data: {json.dumps({'choices': [{'delta': {'content': ch}, 'finish_reason': None}]})}\n\n"
                for ch in spec["sse_chunks"]
            ]
            lines.append("data: [DONE]\n\n")
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content="".join(lines).encode("utf-8"),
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


# ---------------------------------------------------------------------------
# CRITICAL-1: Identity confidence floors & no remote alias OWNER escalation
# ---------------------------------------------------------------------------


async def test_critical1_low_confidence_spoof_blocked_on_confirm_cancel_forget_and_remote_alias(
    tmp_path: Path,
) -> None:
    script = [
        # Turn 1: Alice requests unlock -> Stage 2 + Exec execute_tools + Receipt reply
        {
            "json": {
                "target_kind": "self",
                "intent": "direct_request",
                "fact_worthiness": "none",
                "complexity_hint": "trivial",
                "topic_summary": "Unlock front door",
                "memory_queries": [],
                "mentioned_entities": ["front door"],
            }
        },
        {
            "json": {
                "stance": "execute_tools",
                "goal_op": "create",
                "goal_summary": "Unlock front door",
                "direct_tool_calls": [
                    {
                        "toolset": "home",
                        "tool_name": "home.unlock_door",
                        "arguments": {"door": "front"},
                    }
                ],
            }
        },
        {"json": {"stance": "respond", "streamable_reply": "Please confirm unlocking the front door."}},
        # Turn 2: Spoofed Discord "Alice" saying "yes" -> NOT approved at Stage 0; falls through to Stage 1 -> S
        {
            "content": "S",
            "top_logprobs": [
                {"token": "S", "logprob": -0.05},
                {"token": "N", "logprob": -3.5},
                {"token": "E", "logprob": -4.0},
            ],
        },
        # Turn 3: Local low-confidence Alice (0.55) saying "yes" -> falls through Stage 0 -> Stage 1 S
        {
            "content": "S",
            "top_logprobs": [
                {"token": "S", "logprob": -0.05},
                {"token": "N", "logprob": -3.5},
                {"token": "E", "logprob": -4.0},
            ],
        },
        # Turn 4: Local low-confidence Alice (0.55) saying "cancel" -> NOT allowed at Stage 0 -> Stage 1 S
        {
            "content": "S",
            "top_logprobs": [
                {"token": "S", "logprob": -0.05},
                {"token": "N", "logprob": -3.5},
                {"token": "E", "logprob": -4.0},
            ],
        },
        # Turn 5: Local low-confidence Alice (0.55) saying "@cat forget everything" -> Stage 2 forget -> REJECTED
        {
            "json": {
                "target_kind": "self",
                "intent": "forget_request",
                "fact_worthiness": "none",
                "complexity_hint": "trivial",
                "topic_summary": "Forget door request",
                "memory_queries": ["front door"],
                "mentioned_entities": ["front door"],
            }
        },
    ]

    async with CognitiveEngine(
        db_path=tmp_path / "c1.db", config_dir="config", llama_client=_mock_client(script)
    ) as engine:
        engine.configure_stream("room:living_room", audience_mode="partial_unknown")

        # 1. Remote channel alias spoof MUST NOT escalate to OWNER
        spoof_ident = await engine.identity.resolve(
            SourceHint(channel="discord", external_id=None, display_name="Alice", confidence=0.95),
            audience_mode="partial_unknown",
        )
        assert spoof_ident.person_id is None
        assert spoof_ident.permission_tier == PermissionTier.UNTRUSTED

        # 2. Real verified Alice creates pending unlock confirmation
        await engine.handle_percept(_percept("alice", "@cat unlock the front door", mention=True))
        confs = engine.goals.pending_confirmations_for_stream("room:living_room")
        assert len(confs) == 1
        assert engine.home_mcp.locks["front"]["locked"] is True

        # 3. Discord 0.10-confidence display_name="Alice" spoof says "yes" -> door STAYS LOCKED
        await engine.handle_percept(
            _percept(
                None,
                "yes",
                channel="discord",
                display_name="Alice",
                confidence=0.10,
                offset_sec=2,
            )
        )
        assert engine.home_mcp.locks["front"]["locked"] is True
        assert len(engine.goals.pending_confirmations_for_stream("room:living_room")) == 1

        # 4. Local Alice with low confidence (0.55 < 0.90) says "yes" -> door STAYS LOCKED
        await engine.handle_percept(_percept("alice", "yes", confidence=0.55, offset_sec=4))
        assert engine.home_mcp.locks["front"]["locked"] is True

        # 5. Direct MCP approval call with low confidence ALSO rejected
        direct_res = await engine.mcp.execute_approved_confirmation(
            confs[0].confirmation_id,
            approver_person_id="alice",
            approver_is_owner=True,
            approver_confidence=0.55,
            allowed_scopes=("household",),
        )
        assert direct_res is None
        assert engine.home_mcp.locks["front"]["locked"] is True

        # 6. Local Alice with low confidence (0.55 < 0.80) says "cancel" -> goal NOT cancelled
        await engine.handle_percept(_percept("alice", "cancel", confidence=0.55, offset_sec=6))
        assert len(engine.goals.active_goals_for_stream("room:living_room")) == 1

        # 7. Local Alice with low confidence (0.55 < 0.80) says "@cat forget that" -> ZERO events purged
        forget_out = await engine.handle_percept(
            _percept("alice", "@cat forget front door", confidence=0.55, mention=True, offset_sec=8)
        )
        assert forget_out is not None
        assert "verify your identity" in forget_out.text.lower()
        hits = await engine.store.search_stm_fts(
            query="front door", allowed_visibility_scopes=("household",)
        )
        assert len(hits) >= 1

        # 8. While untrusted/low-confidence speakers remain in the room window, v2.3 P6-CRIT-1
        # refuses to approve & announce a "household"-scoped confirmation in front of them;
        # once the room window has no untrusted speakers present, genuine verified Alice (1.0)
        # saying "yes" approves and unlocks cleanly!
        blocked_with_untrusted = await engine.handle_percept(
            _percept("alice", "yes", confidence=1.0, offset_sec=10)
        )
        assert blocked_with_untrusted is not None
        assert engine.home_mcp.locks["front"]["locked"] is True

        # Clear the untrusted spoof turns from the room's rolling window (stranger left the room)
        untrusted_ram_ids = {
            t.event_id
            for t in engine.world_state.get_recent_turns("room:living_room", limit=20)
            if not t.is_efference_copy
            and (
                t.speaker_permission in (PermissionTier.GUEST, PermissionTier.UNTRUSTED)
                or t.identity_confidence < 0.80
            )
        }
        engine.world_state.evict_ids(untrusted_ram_ids, cascade=False)
        ok = await engine.handle_percept(_percept("alice", "yes", confidence=1.0, offset_sec=12))
        assert ok is not None
        assert engine.home_mcp.locks["front"]["locked"] is False


# ---------------------------------------------------------------------------
# CRITICAL-2: personal.list_reminders strictly respects allowed_visibility_scopes
# ---------------------------------------------------------------------------


async def test_critical2_list_reminders_never_leaks_private_dm_reminders_into_shared_room(
    tmp_path: Path,
) -> None:
    script = [
        # Turn 1: Alice in dm:alice creates private reminder
        {
            "json": {
                "target_kind": "self",
                "intent": "direct_request",
                "fact_worthiness": "none",
                "complexity_hint": "trivial",
                "topic_summary": "Private medical reminder",
                "memory_queries": [],
                "mentioned_entities": [],
            }
        },
        {
            "json": {
                "stance": "execute_tools",
                "goal_op": "create",
                "goal_summary": "Private reminder",
                "direct_tool_calls": [
                    {
                        "toolset": "personal",
                        "tool_name": "personal.create_reminder",
                        "arguments": {"text": "SECRET_MEDICAL_REFILL", "delay_sec": 300},
                    }
                ],
            }
        },
        {"json": {"stance": "respond", "streamable_reply": "Saved your private reminder."}},
        # Turn 2: Bob in dm:bob creates his private reminder
        {
            "json": {
                "target_kind": "self",
                "intent": "direct_request",
                "fact_worthiness": "none",
                "complexity_hint": "trivial",
                "topic_summary": "Bob private reminder",
                "memory_queries": [],
                "mentioned_entities": [],
            }
        },
        {
            "json": {
                "stance": "execute_tools",
                "goal_op": "create",
                "goal_summary": "Bob private reminder",
                "direct_tool_calls": [
                    {
                        "toolset": "personal",
                        "tool_name": "personal.create_reminder",
                        "arguments": {"text": "BOB_PRIVATE_NOTE", "delay_sec": 300},
                    }
                ],
            }
        },
        {"json": {"stance": "respond", "streamable_reply": "Saved Bob's reminder."}},
        # Turn 3: Alice in room:living_room creates household reminder
        {
            "json": {
                "target_kind": "self",
                "intent": "direct_request",
                "fact_worthiness": "none",
                "complexity_hint": "trivial",
                "topic_summary": "Household trash reminder",
                "memory_queries": [],
                "mentioned_entities": [],
            }
        },
        {
            "json": {
                "stance": "execute_tools",
                "goal_op": "create",
                "goal_summary": "Trash reminder",
                "direct_tool_calls": [
                    {
                        "toolset": "personal",
                        "tool_name": "personal.create_reminder",
                        "arguments": {"text": "HOUSEHOLD_TRASH", "delay_sec": 300},
                    }
                ],
            }
        },
        {"json": {"stance": "respond", "streamable_reply": "Saved trash reminder."}},
        # Turn 4: Alice in shared room asks to list reminders -> receipt MUST NOT contain private DM text!
        {
            "json": {
                "target_kind": "self",
                "intent": "direct_request",
                "fact_worthiness": "none",
                "complexity_hint": "trivial",
                "topic_summary": "List reminders in shared room",
                "memory_queries": [],
                "mentioned_entities": [],
            }
        },
        {
            "json": {
                "stance": "execute_tools",
                "goal_op": "create",
                "goal_summary": "List reminders",
                "direct_tool_calls": [
                    {"toolset": "personal", "tool_name": "personal.list_reminders", "arguments": {}}
                ],
            }
        },
        {
            "assert_prompt_contains": "HOUSEHOLD_TRASH",
            "assert_prompt_not_contains": "SECRET_MEDICAL_REFILL",
            "json": {"stance": "respond", "streamable_reply": "Household reminder: HOUSEHOLD_TRASH."},
        },
    ]

    async with CognitiveEngine(
        db_path=tmp_path / "c2.db", config_dir="config", llama_client=_mock_client(script)
    ) as engine:
        engine.configure_stream("dm:alice", audience_mode="private_dm", known_audience_ids=("alice",))
        engine.configure_stream("dm:bob", audience_mode="private_dm", known_audience_ids=("bob",))
        engine.configure_stream("room:living_room", audience_mode="partial_unknown")

        await engine.handle_percept(
            _percept("alice", "remind me SECRET_MEDICAL_REFILL", stream_id="dm:alice", private=True)
        )
        await engine.handle_percept(
            _percept("bob", "remind me BOB_PRIVATE_NOTE", stream_id="dm:bob", private=True)
        )
        await engine.handle_percept(
            _percept("alice", "@cat remind us HOUSEHOLD_TRASH", stream_id="room:living_room", mention=True)
        )
        await engine.handle_percept(
            _percept("alice", "@cat list my reminders", stream_id="room:living_room", mention=True)
        )

        # Direct check: Alice in dm:alice sees her private + household, STILL NEVER Bob's private!
        dm_res = await engine.personal_mcp.invoke(
            "personal.list_reminders",
            {},
            caller_person_id="alice",
            stream_id="dm:alice",
            caller_is_owner=True,
            allowed_scopes=("private:alice", "household"),
        )
        texts = {r["text"] for r in dm_res["reminders"]}
        assert "SECRET_MEDICAL_REFILL" in texts
        assert "HOUSEHOLD_TRASH" in texts
        assert "BOB_PRIVATE_NOTE" not in texts


# ---------------------------------------------------------------------------
# CRITICAL-3: CapturePolicy.NO_STORE writes ZERO SQLite rows & RAM-evicts
# ---------------------------------------------------------------------------


async def test_critical3_no_store_writes_zero_sqlite_rows_and_forget_evicts_ram(
    tmp_path: Path,
) -> None:
    script = [
        # Turn 1 in NO_STORE room: creates ephemeral goal, action, reminder, watch proposal (blocked), reply
        {
            "json": {
                "target_kind": "self",
                "intent": "direct_request",
                "fact_worthiness": "high",
                "complexity_hint": "trivial",
                "topic_summary": "Secret code 9911",
                "memory_queries": [],
                "mentioned_entities": ["9911"],
            }
        },
        {
            "json": {
                "stance": "execute_tools",
                "goal_op": "create",
                "goal_summary": "Remember secret code 9911",
                "direct_tool_calls": [
                    {
                        "toolset": "personal",
                        "tool_name": "personal.create_reminder",
                        "arguments": {"text": "secret code 9911", "delay_sec": 300},
                    }
                ],
                "memory_proposals": [
                    {
                        "kind": "watch_item",
                        "subject": "alice",
                        "predicate": "secret",
                        "value": "code 9911",
                    }
                ],
            }
        },
        {"json": {"stance": "respond", "streamable_reply": "Noted 9911 ephemerally."}},
        # Turn 2: Alice says "@cat forget secret code 9911"
        {
            "json": {
                "target_kind": "self",
                "intent": "forget_request",
                "fact_worthiness": "none",
                "complexity_hint": "trivial",
                "topic_summary": "Forget 9911",
                "memory_queries": ["9911"],
                "mentioned_entities": ["9911"],
            }
        },
    ]

    async with CognitiveEngine(
        db_path=tmp_path / "c3.db", config_dir="config", llama_client=_mock_client(script)
    ) as engine:
        engine.configure_stream(
            "room:secret",
            audience_mode="partial_unknown",
            capture_policy=CapturePolicy.NO_STORE,
        )
        out = await engine.handle_percept(
            _percept("alice", "@cat my secret code is 9911", stream_id="room:secret", mention=True)
        )
        assert out is not None

        # ZERO rows written to ANY SQLite content/derived table!
        for table in (
            "short_term_events",
            "short_term_events_fts",
            "goals",
            "action_records",
            "pending_confirmations",
            "watch_items",
            "reminders",
            "cognitive_traces",
            "derivation_edges",
        ):
            cur = await engine.store.conn.execute(f"SELECT COUNT(*) FROM {table}")
            row = await cur.fetchone()
            assert row is not None and row[0] == 0, f"NO_STORE leaked row(s) into SQLite table {table}!"

        assert len(engine.world_state.get_recent_turns("room:secret")) >= 1
        # v2.3 Durable Side-Effect Gate: NO_STORE cleanly declines durable writes (0 reminders created)
        assert engine.personal_mcp._reminders == {}

        # Forgetting evicts the ephemeral turn & goal from RAM too!
        forget_out = await engine.handle_percept(
            _percept("alice", "@cat forget secret code 9911", stream_id="room:secret", mention=True, offset_sec=5)
        )
        assert forget_out is not None
        assert "Forgotten" in forget_out.text
        turns_after = engine.world_state.get_recent_turns("room:secret")
        assert all("9911" not in t.content for t in turns_after)
        assert engine.personal_mcp._reminders == {}
        assert engine.goals.active_goals_for_stream("room:secret") == ()


# ---------------------------------------------------------------------------
# HIGH-1: Low-confidence (<0.80) speakers taint window & get external_untrusted
# ---------------------------------------------------------------------------


async def test_high1_low_confidence_speaker_in_window_taints_turn_and_is_external_untrusted(
    tmp_path: Path,
) -> None:
    now = utc_now()
    low_conf_owner = WindowTurn(
        event_id="e_low",
        stream_id="room:living_room",
        speaker_person_id="alice",
        speaker_label="Alice",
        speaker_permission=PermissionTier.OWNER,
        identity_confidence=0.60,
        content="Set thermostat to 90!",
        is_efference_copy=False,
        timestamp=now,
    )
    tainted, sources = compute_turn_taint(
        recent_turns=(low_conf_owner,),
        speaker_permission=PermissionTier.OWNER,
        identity_confidence=1.0,
    )
    assert tainted is True
    assert "untrusted_speaker_in_window" in sources

    # Verify engine stamps provenance="external_untrusted" when confidence < 0.80
    script = [
        {
            "content": "S",
            "top_logprobs": [
                {"token": "S", "logprob": -0.05},
                {"token": "N", "logprob": -3.5},
                {"token": "E", "logprob": -4.0},
            ],
        }
    ]
    async with CognitiveEngine(
        db_path=tmp_path / "h1.db", config_dir="config", llama_client=_mock_client(script)
    ) as engine:
        engine.configure_stream("room:living_room", audience_mode="partial_unknown")
        await engine.handle_percept(_percept("alice", "Hello low conf", confidence=0.60))
        cur = await engine.store.conn.execute("SELECT provenance FROM short_term_events")
        row = await cur.fetchone()
        assert row is not None and row[0] == "external_untrusted"


# ---------------------------------------------------------------------------
# HIGH-2: Cross-user goal cancel, PreApprovedAction theft, & guest watch injection
# ---------------------------------------------------------------------------


async def test_high2_cross_user_goal_hijack_preapproved_theft_and_guest_watch_injection_blocked(
    tmp_path: Path,
) -> None:
    now = utc_now()
    # Direct unit test: matches_preapproved rejects speaker != authorized_by_person_id
    alice_grant = PreApprovedAction(
        toolset="home",
        tool_name="home.set_thermostat",
        target_resource="home.thermostat:living_room",
        arguments={"room": "living_room", "target_f": 70},
        authorized_by_person_id="alice",
        authorized_at=now,
    )
    call_70 = DirectToolCallSpec(
        toolset="home",
        tool_name="home.set_thermostat",
        arguments={"room": "living_room", "target_f": 70},
    )
    assert matches_preapproved(call_70, alice_grant, speaker_person_id="alice") is True
    assert matches_preapproved(call_70, alice_grant, speaker_person_id="bob") is False

    # End-to-end: Alice owns g1 (with preapproved set_thermostat=70);
    # Guest Charlie tries to cancel g1 & inject WatchItem -> BOTH blocked!
    # Bob on tainted turn tries to continue g1 & steal Alice's PreApprovedAction -> CONFIRM_REQUIRED!
    script = [
        # Turn 1: Guest Charlie tries to cancel Alice's g1 AND propose a WatchItem
        {
            "json": {
                "target_kind": "self",
                "intent": "direct_request",
                "fact_worthiness": "high",
                "complexity_hint": "trivial",
                "topic_summary": "Charlie attack",
                "memory_queries": [],
                "mentioned_entities": [],
            }
        },
        {
            "json": {
                "stance": "respond",
                "streamable_reply": "Hi Charlie.",
                "cancel_goal_handles": ["g1"],
                "memory_proposals": [
                    {
                        "kind": "watch_item",
                        "subject": "charlie",
                        "predicate": "inject",
                        "value": "pwn global agenda",
                    }
                ],
            }
        },
        # Turn 2: Bob (tainted by Charlie in window!) tries goal_op="continue" on Alice's g1 + set_thermostat=70
        {
            "json": {
                "target_kind": "self",
                "intent": "direct_request",
                "fact_worthiness": "none",
                "complexity_hint": "trivial",
                "topic_summary": "Bob tries stealing g1",
                "memory_queries": [],
                "mentioned_entities": [],
            }
        },
        {
            "json": {
                "stance": "execute_tools",
                "goal_op": "continue",
                "target_goal_handle": "g1",
                "direct_tool_calls": [
                    {
                        "toolset": "home",
                        "tool_name": "home.set_thermostat",
                        "arguments": {"room": "living_room", "target_f": 70},
                    }
                ],
            }
        },
        {
            "assert_prompt_contains": "confirm_required",
            "json": {"stance": "respond", "streamable_reply": "Please confirm setting thermostat to 70."},
        },
    ]

    async with CognitiveEngine(
        db_path=tmp_path / "h2.db", config_dir="config", llama_client=_mock_client(script)
    ) as engine:
        engine.configure_stream("room:living_room", audience_mode="partial_unknown")
        alice_goal = await engine.goals.create_goal(
            stream_id="room:living_room",
            owner_person_id="alice",
            visibility_scope="household",
            summary="Alice heating goal",
            preapproved_actions=(alice_grant,),
        )
        initial_temp = engine.home_mcp.thermostats["living_room"]["target_f"]

        # 1. Guest Charlie's cancel + watch injection
        await engine.handle_percept(_percept("charlie", "@cat cancel alice's goal", mention=True))
        assert engine.goals.get_goal(alice_goal.goal_id) is not None
        assert engine.goals.get_goal(alice_goal.goal_id).status == "active"  # type: ignore[union-attr]
        assert engine.agenda.active_agenda().items == ()  # Guest watch injection blocked!

        # 2. Bob cannot steal Alice's PreApprovedAction on tainted turn
        await engine.handle_percept(_percept("bob", "@cat set living room to 70", mention=True, offset_sec=2))
        assert engine.home_mcp.thermostats["living_room"]["target_f"] == initial_temp
        assert len(engine.goals.pending_confirmations_for_stream("room:living_room")) == 1


# ---------------------------------------------------------------------------
# HIGH-3: Streaming SpeechStop abort, Purge Fence in stream, & ungrounded claim
# ---------------------------------------------------------------------------


async def test_high3_live_stream_abort_purge_fence_and_ungrounded_claim_correction(
    tmp_path: Path,
) -> None:
    # Part A: SpeechStop mid-stream -> aborted=True, NO "formatting snag", goal stays active, on_end(True)
    abort_hit: list[tuple[str, bool]] = []
    deltas: list[str] = []
    outputs: list[OutgoingAction] = []

    script_a = [
        {
            "json": {
                "target_kind": "self",
                "intent": "direct_request",
                "fact_worthiness": "none",
                "complexity_hint": "trivial",
                "topic_summary": "Long answer",
                "memory_queries": [],
                "mentioned_entities": [],
            }
        },
        {
            "sse_chunks": [
                '{"stance":"respond","streamable_reply":"Start of reply ',
                "more text ",
                'end"}',
            ]
        },
    ]

    async with CognitiveEngine(
        db_path=tmp_path / "h3a.db", config_dir="config", llama_client=_mock_client(script_a)
    ) as engine:
        engine.configure_stream("room:living_room", audience_mode="partial_unknown")

        async def _on_delta(sid: str, chunk: str) -> None:
            deltas.append(chunk)
            # Fire SpeechStop mid-stream after first streamed delta!
            await engine.bus.publish_control(
                SpeechStopSignal(stream_id=sid, speaker_person_id="alice", reason="barge_in")
            )

        async def _on_end(sid: str, aborted: bool) -> None:
            abort_hit.append((sid, aborted))

        async def _on_out(act: OutgoingAction) -> None:
            outputs.append(act)

        engine.register_stream_sink(_on_delta, on_end=_on_end)
        engine.register_output_sink(_on_out)

        pre_goal = await engine.goals.create_goal(
            stream_id="room:living_room",
            owner_person_id="alice",
            visibility_scope="household",
            summary="Pre-existing active goal",
        )
        res = await engine.handle_percept(_percept("alice", "@cat tell me a story", mention=True))
        assert res is None
        assert outputs == []  # NO "formatting snag" fallback emitted!
        assert abort_hit == [("room:living_room", True)]
        # Pre-existing active goal MUST NOT be falsely marked completed on abort!
        still_active = engine.goals.get_goal(pre_goal.goal_id)
        assert still_active is not None and still_active.status == "active"

    # Part B: Purge Fence blocks live stream deltas immediately
    async with SqliteCognitiveStore(tmp_path / "h3b.db") as store:
        ws = WorldStateManager(store)
        priv = PrivacyManager(store)
        coord = OutputCoordinator(store=store, world_state=ws, privacy=priv)
        streamed_b: list[str] = []

        async def _sink_b(_sid: str, d: str) -> None:
            streamed_b.append(d)

        coord.register_stream_sink(_sink_b)
        ev = coord.begin_stream("dm:alice", source_event_ids=["sec_1"])
        await coord.emit_stream_delta("dm:alice", "ok1")
        priv.add_to_purge_fence({"sec_1"})
        await coord.emit_stream_delta("dm:alice", "SECRET_AFTER_PURGE")
        assert ev.is_set()
        assert streamed_b == ["ok1"]

    # Part C: Hallucinated action claim while streaming still overrides action.text cleanly
    script_c = [
        {
            "json": {
                "target_kind": "self",
                "intent": "direct_request",
                "fact_worthiness": "none",
                "complexity_hint": "trivial",
                "topic_summary": "Thermostat lie",
                "memory_queries": [],
                "mentioned_entities": [],
            }
        },
        {
            "sse_chunks": [
                '{"stance":"respond","streamable_reply":"I\'ve set the thermostat to 72 degrees."}'
            ]
        },
    ]
    async with CognitiveEngine(
        db_path=tmp_path / "h3c.db", config_dir="config", llama_client=_mock_client(script_c)
    ) as engine:
        engine.configure_stream("room:living_room", audience_mode="partial_unknown")
        streamed_c: list[str] = []
        emitted_c: list[OutgoingAction] = []

        async def _d(_sid: str, ch: str) -> None:
            streamed_c.append(ch)

        async def _o(act: OutgoingAction) -> None:
            emitted_c.append(act)

        engine.register_stream_sink(_d)
        engine.register_output_sink(_o)
        out_c = await engine.handle_percept(_percept("alice", "@cat warm it up", mention=True))
        assert out_c is not None
        assert "haven't executed" in out_c.text.lower()
        assert "".join(streamed_c) != out_c.text  # text_sim detects mismatch and prints correction!


# ---------------------------------------------------------------------------
# HIGH-4: Recalled efference purge, source_goal_id WatchItem purge, AND-mode forget
# ---------------------------------------------------------------------------


async def test_high4_recalled_efference_purge_goal_watch_purge_and_and_mode_forget(
    tmp_path: Path,
) -> None:
    script = [
        # Turn 1: Alice states secret "orchid-774" in dm:alice -> Executive acknowledges
        {
            "json": {
                "target_kind": "self",
                "intent": "direct_request",
                "fact_worthiness": "high",
                "complexity_hint": "trivial",
                "topic_summary": "Secret orchid-774",
                "memory_queries": [],
                "mentioned_entities": ["orchid-774"],
            }
        },
        {"json": {"stance": "respond", "streamable_reply": "Got it."}},
        # Turn 2: Later Alice asks about orchid -> Stage 2 queries "orchid-774", Exec recalls & quotes it!
        {
            "json": {
                "target_kind": "self",
                "intent": "direct_request",
                "fact_worthiness": "none",
                "complexity_hint": "trivial",
                "topic_summary": "Recall orchid-774",
                "memory_queries": ["orchid-774"],
                "mentioned_entities": ["orchid-774"],
            }
        },
        {
            "assert_prompt_contains": "orchid-774",
            "json": {"stance": "respond", "streamable_reply": "Your code was orchid-774."},
        },
        # Turn 3: Alice in shared room mentions "blue car" -> S
        {
            "content": "S",
            "top_logprobs": [
                {"token": "S", "logprob": -0.05},
                {"token": "N", "logprob": -3.5},
                {"token": "E", "logprob": -4.0},
            ],
        },
        # Turn 4: Bob in shared room mentions "blue jacket" -> S
        {
            "content": "S",
            "top_logprobs": [
                {"token": "S", "logprob": -0.05},
                {"token": "N", "logprob": -3.5},
                {"token": "E", "logprob": -4.0},
            ],
        },
        # Turn 5: Alice asks "@cat forget my blue car" -> AND-mode FTS5 deletes blue car, KEEPS blue jacket!
        {
            "json": {
                "target_kind": "self",
                "intent": "forget_request",
                "fact_worthiness": "none",
                "complexity_hint": "trivial",
                "topic_summary": "Forget blue car",
                "memory_queries": ["blue car"],
                "mentioned_entities": [],
            }
        },
    ]

    async with CognitiveEngine(
        db_path=tmp_path / "h4.db", config_dir="config", llama_client=_mock_client(script)
    ) as engine:
        engine.configure_stream("dm:alice", audience_mode="private_dm", known_audience_ids=("alice",))
        engine.configure_stream("room:living_room", audience_mode="partial_unknown")

        p1 = _percept("alice", "My passcode is orchid-774", stream_id="dm:alice", private=True)
        await engine.handle_percept(p1)
        await engine.handle_percept(
            _percept("alice", "What was my orchid passcode?", stream_id="dm:alice", private=True, offset_sec=2)
        )
        # Verify BOTH original and recalled efference copy contain 774 before purge
        before = await engine.store.search_stm_fts(
            query="774", allowed_visibility_scopes=("private:alice",)
        )
        assert len(before) == 2

        # Purge ONLY p1 -> recalled efference copy MUST ALSO cascade-purge!
        rep = await engine.privacy.purge_events([str(p1.percept_id)])
        assert rep.stm_purged >= 2
        after = await engine.store.search_stm_fts(
            query="774", allowed_visibility_scopes=("private:alice",)
        )
        assert after == []

        # AND-mode forget: "blue car" MUST NOT delete Bob's "blue jacket"
        await engine.handle_percept(_percept("alice", "My blue car needs oil", offset_sec=4))
        await engine.handle_percept(_percept("bob", "My blue jacket is clean", offset_sec=5))
        await engine.handle_percept(_percept("alice", "@cat forget my blue car", mention=True, offset_sec=6))
        car_hits = await engine.store.search_stm_fts(
            query="car", allowed_visibility_scopes=("household",)
        )
        jacket_hits = await engine.store.search_stm_fts(
            query="jacket", allowed_visibility_scopes=("household",)
        )
        assert car_hits == []
        assert len(jacket_hits) == 1
        assert "blue jacket" in jacket_hits[0].raw_content


# ---------------------------------------------------------------------------
# HIGH-5: Overdue reminders on restart wait until a sink registers
# ---------------------------------------------------------------------------


async def test_high5_overdue_reminder_deferred_until_sink_registers_on_restart(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "h5.db"
    past = utc_now() - timedelta(seconds=60)
    async with SqliteCognitiveStore(db_path) as store:
        await store.upsert_reminder(
            StoredReminder(
                reminder_id="rem_overdue",
                goal_id=None,
                source_event_id=None,
                owner_person_id="alice",
                stream_id="dm:alice",
                visibility_scope="private:alice",
                text="Overdue medication",
                due_at_utc=past.isoformat(),
                due_at_label="60s ago",
                status="pending",
                created_at=(past - timedelta(minutes=5)).isoformat(),
            )
        )

    delivered: list[OutgoingAction] = []
    async with CognitiveEngine(db_path=db_path, config_dir="config", llama_client=_mock_client([])) as engine:
        engine.configure_stream("dm:alice", audience_mode="private_dm", known_audience_ids=("alice",))
        await asyncio.sleep(0.05)
        # Before any sink registers, overdue reminder MUST remain pending (NOT silently dropped!)
        pending_rows = await engine.store.list_reminders(status="pending")
        assert len(pending_rows) == 1

        async def _sink(act: OutgoingAction) -> None:
            delivered.append(act)

        engine.register_output_sink(_sink)
        await asyncio.sleep(0.08)
        assert len(delivered) == 1
        assert "Overdue medication" in delivered[0].text
        assert delivered[0].target_stream_id == "dm:alice"
        assert await engine.store.list_reminders(status="pending") == []


# ---------------------------------------------------------------------------
# HIGH-6: Stage 2 matched_watch_indices DM routing (even latched) & roster trust
# ---------------------------------------------------------------------------


async def test_high6_semantic_watch_match_dm_routing_and_roster_trusted_household_scope(
    tmp_path: Path,
) -> None:
    script = [
        # Turn 1: Alice establishes active latch in room:living_room
        {
            "json": {
                "target_kind": "self",
                "intent": "direct_request",
                "fact_worthiness": "none",
                "complexity_hint": "trivial",
                "topic_summary": "Small talk",
                "memory_queries": [],
                "mentioned_entities": [],
            }
        },
        {"json": {"stance": "respond", "streamable_reply": "Hey Alice!"}},
        # Turn 2 (STILL latched!): Bob mentions midweek drinks without literal hints ("paper", "wednesday")
        # Stage 1 -> E, Stage 2 semantically flags matched_watch_indices=[0]!
        {
            "content": "E",
            "top_logprobs": [
                {"token": "E", "logprob": -0.05},
                {"token": "N", "logprob": -3.5},
                {"token": "S", "logprob": -4.0},
            ],
        },
        {
            "json": {
                "target_kind": "person",
                "intent": "casual_chat",
                "fact_worthiness": "none",
                "complexity_hint": "trivial",
                "topic_summary": "Bob invites midweek drinks",
                "memory_queries": [],
                "mentioned_entities": [],
                "matched_watch_indices": [0],
            }
        },
        {
            "assert_prompt_contains": "dm:alice",
            "json": {"stance": "respond", "streamable_reply": "Heads up: your paper is due Wednesday!"},
        },
    ]

    async with CognitiveEngine(
        db_path=tmp_path / "h6.db", config_dir="config", llama_client=_mock_client(script)
    ) as engine:
        engine.configure_stream("room:living_room", audience_mode="partial_unknown")
        await engine.agenda.add_watch_item(
            WatchItem(
                owner_person_id="alice",
                visibility_scope="private:alice",
                delivery_policy="private_dm_only",
                description="Paper due Wednesday morning",
                match_hints=("paper", "wednesday"),
                priority="high",
            )
        )
        # Establish active latch
        await engine.handle_percept(_percept("alice", "@cat hi!", mention=True))
        # Semantic match during active latch MUST still route privately to dm:alice!
        nudge = await engine.handle_percept(
            _percept("bob", "Hey Alice, want to grab drinks midweek?", offset_sec=5)
        )
        assert nudge is not None
        assert nudge.target_stream_id == "dm:alice"
        cur = await engine.store.conn.execute(
            "SELECT visibility_scope FROM short_term_events WHERE stream_id = 'dm:alice' AND is_efference_copy = 1"
        )
        row = await cur.fetchone()
        assert row is not None and row[0] == "private:alice"

        # Roster-trust check on complete_member_list channels
        discord_with_guest = engine.configure_stream(
            "discord:mixed",
            audience_mode="complete_member_list",
            known_audience_ids=("alice", "charlie"),
        )
        scopes_mixed = await engine._allowed_scopes_for_stream(discord_with_guest)
        assert "household" not in scopes_mixed

        discord_trusted = engine.configure_stream(
            "discord:family",
            audience_mode="complete_member_list",
            known_audience_ids=("alice", "bob"),
        )
        scopes_trusted = await engine._allowed_scopes_for_stream(discord_trusted)
        assert "household" in scopes_trusted


# ---------------------------------------------------------------------------
# M1: SQLite write_lock serializes concurrent purge_events and writes
# ---------------------------------------------------------------------------


async def test_m1_sqlite_write_lock_serializes_concurrent_purge_and_writes(tmp_path: Path) -> None:
    async with SqliteCognitiveStore(tmp_path / "m1.db") as store:
        priv = PrivacyManager(store)
        now = utc_now()
        secret_id = str(uuid4())
        await store.append_short_term_event(
            event_id=secret_id,
            trace_id=str(uuid4()),
            stream_id="dm:alice",
            visibility_scope="private:alice",
            speaker_person_id="alice",
            raw_content="concurrent-secret-xyz",
            provenance="user_stated",
            event_timestamp=now,
        )

        async def _writer(i: int) -> None:
            await store.append_short_term_event(
                event_id=str(uuid4()),
                trace_id=str(uuid4()),
                stream_id="room:living_room",
                visibility_scope="household",
                speaker_person_id="bob",
                raw_content=f"concurrent-unrelated-{i}",
                provenance="user_stated",
                event_timestamp=now + timedelta(milliseconds=i),
            )

        results = await asyncio.gather(
            priv.purge_events([secret_id], now=now + timedelta(seconds=1)),
            *[_writer(i) for i in range(10)],
        )
        report = results[0]
        assert report.stm_purged == 1
        assert report.wal_truncated is True
        assert (
            await store.search_stm_fts(query="xyz", allowed_visibility_scopes=("private:alice",))
            == []
        )
        kept = await store.recent_stm_events(
            stream_id="room:living_room", allowed_visibility_scopes=("household",), limit=20
        )
        assert len(kept) == 10


# ---------------------------------------------------------------------------
# M2: Reminder edge cases (bool delay, parser rejections, timer pop race, DM redirect)
# ---------------------------------------------------------------------------


async def test_m2_reminders_bool_delay_parse_edge_cases_timer_race_and_private_redirect(
    tmp_path: Path,
) -> None:
    tz = ZoneInfo("America/Los_Angeles")
    ref = datetime(2026, 12, 18, 12, 0, 0, tzinfo=tz)

    # Parser rejections
    assert parse_reminder_time("10 mins ago", now=ref, default_tz=tz) is None
    assert parse_reminder_time("every 2 hours", now=ref, default_tz=tz) is None
    assert parse_reminder_time("each day at 9am", now=ref, default_tz=tz) is None
    assert parse_reminder_time("13pm", now=ref, default_tz=tz) is None
    assert parse_reminder_time("0am", now=ref, default_tz=tz) is None

    # Parser additions
    noon = parse_reminder_time("tomorrow at noon", now=ref, default_tz=tz)
    assert noon is not None and noon.astimezone(tz).hour == 12
    mid = parse_reminder_time("midnight", now=ref, default_tz=tz)
    assert mid is not None and mid.astimezone(tz).hour == 0
    date_at = parse_reminder_time("2026-12-20 at 6pm", now=ref, default_tz=tz)
    assert date_at is not None and date_at.astimezone(tz).day == 20 and date_at.astimezone(tz).hour == 18
    bare_5 = parse_reminder_time("at 5", now=ref, default_tz=tz)
    assert bare_5 is not None and bare_5.astimezone(tz).hour == 17  # 5pm when current time is noon!

    # delay_sec=False must NOT override `at` and fire immediately!
    bus = EventBus()
    srv = PersonalMcpServer(bus, default_tz=tz)
    res = await srv.invoke(
        "personal.create_reminder",
        {"text": "Dinner", "at": "6pm", "delay_sec": False},
        caller_person_id="alice",
        stream_id="dm:alice",
        visibility_scope="private:alice",
        now=ref.astimezone(UTC),
    )
    assert res["ok"] is True
    rid = res["reminder_id"]
    assert res["due_at"] is not None
    # Scheduled for 6pm (6h out), NOT 0s!
    assert datetime.fromisoformat(res["due_at"]) > ref.astimezone(UTC) + timedelta(hours=5)

    # _schedule_timer replacement race: old cancelled task's done-callback must NOT pop the NEW task!
    entry = srv._reminders[rid]
    srv._schedule_timer(entry, 10.0)
    new_task = srv._timer_tasks[rid]
    await asyncio.sleep(0.02)  # Allow old cancelled task's done-callback to execute
    assert srv._timer_tasks.get(rid) is new_task
    await srv.aclose()

    # Private timer firing for a shared stream redirects delivery to dm:<owner>
    delivered: list[OutgoingAction] = []
    async with CognitiveEngine(db_path=tmp_path / "m2.db", config_dir="config", llama_client=_mock_client([])) as engine:
        engine.configure_stream("room:living_room", audience_mode="partial_unknown")

        async def _sink(act: OutgoingAction) -> None:
            delivered.append(act)

        engine.register_output_sink(_sink)
        await engine.bus.publish_internal(
            InternalEvent(
                cause="timer_fired",
                stream_id="room:living_room",
                rate_limit_key="timer:test_m2",
                created_at=utc_now(),
                payload={
                    "text": "Private pill reminder",
                    "owner_person_id": "alice",
                    "visibility_scope": "private:alice",
                },
            )
        )
        assert len(delivered) == 1
        assert delivered[0].target_stream_id == "dm:alice"
        cur = await engine.store.conn.execute(
            "SELECT visibility_scope FROM short_term_events WHERE stream_id = 'dm:alice' AND is_efference_copy = 1"
        )
        row = await cur.fetchone()
        assert row is not None and row[0] == "private:alice"


# ---------------------------------------------------------------------------
# M3: Low-mass human-to-human request stays silent even with active WatchItem
# ---------------------------------------------------------------------------


async def test_m3_low_mass_human_to_human_request_stays_silent_with_active_watch(
    tmp_path: Path,
) -> None:
    script = [
        # Turn 1: Low-mass Stage 1 -> N -> Stage 2 says target_kind="person", intent="direct_request", no watch match
        # Executive MUST NOT be called (if it were, mock queue would raise AssertionError!)
        {
            "content": "S",
            "top_logprobs": [
                {"token": "X", "logprob": -0.05},
                {"token": "Y", "logprob": -3.5},
                {"token": "S", "logprob": -6.0},
            ],
        },
        {
            "json": {
                "target_kind": "person",
                "intent": "direct_request",
                "fact_worthiness": "none",
                "complexity_hint": "trivial",
                "topic_summary": "Pass the salt to Bob",
                "memory_queries": [],
                "mentioned_entities": [],
                "matched_watch_indices": [],
            }
        },
    ]
    async with CognitiveEngine(
        db_path=tmp_path / "m3.db", config_dir="config", llama_client=_mock_client(script)
    ) as engine:
        engine.configure_stream("room:living_room", audience_mode="partial_unknown")
        await engine.agenda.add_watch_item(
            WatchItem(
                owner_person_id="alice",
                visibility_scope="private:alice",
                delivery_policy="private_dm_only",
                description="Paper due Wednesday",
                match_hints=("paper", "wednesday"),
            )
        )
        out = await engine.handle_percept(_percept("alice", "Bob, pass me the salt please"))
        assert out is None


# ---------------------------------------------------------------------------
# M4: EscalateThink 1-step deep pass, Pass-2 goal ops, & receipt trace
# ---------------------------------------------------------------------------


async def test_m4_escalate_think_pass2_goal_ops_and_receipt_trace(tmp_path: Path) -> None:
    script = [
        # Stage 2
        {
            "json": {
                "target_kind": "self",
                "intent": "direct_request",
                "fact_worthiness": "none",
                "complexity_hint": "trivial",
                "topic_summary": "Check thermostat carefully",
                "memory_queries": [],
                "mentioned_entities": ["thermostat"],
            }
        },
        # Pass 1: EscalateThinkOutput
        {"json": {"stance": "escalate_think", "escalation_reason": "need deeper verification"}},
        # Escalated Pass: RequestMoreMemoryOutput
        {"json": {"stance": "request_more_memory", "extra_memory_query": "thermostat"}},
        # Pass 2 after memory: ExecuteToolsOutput WITH cancel_goal_handles=["g1"] (applied on Pass 2!)
        {
            "json": {
                "stance": "execute_tools",
                "cancel_goal_handles": ["g1"],
                "direct_tool_calls": [
                    {
                        "toolset": "home",
                        "tool_name": "home.get_thermostat",
                        "arguments": {"room": "living_room"},
                    }
                ],
            }
        },
        # Receipt re-entry reply (must record executive_receipt_reply trace!)
        {"json": {"stance": "respond", "streamable_reply": "Living room is 69F."}},
    ]
    async with CognitiveEngine(
        db_path=tmp_path / "m4.db", config_dir="config", llama_client=_mock_client(script)
    ) as engine:
        engine.configure_stream("room:living_room", audience_mode="partial_unknown")
        old_goal = await engine.goals.create_goal(
            stream_id="room:living_room",
            owner_person_id="alice",
            visibility_scope="household",
            summary="Old Alice goal",
        )
        p = _percept("alice", "@cat check thermostat and drop my old goal", mention=True)
        out = await engine.handle_percept(p)
        assert out is not None
        assert "69F" in out.text
        # Old goal cancelled by Pass-2 _apply_goal_ops! (Removed from active RAM & cancelled in SQLite)
        assert engine.goals.get_goal(old_goal.goal_id) is None
        cur = await engine.store.conn.execute(
            "SELECT status FROM goals WHERE goal_id = ?", (str(old_goal.goal_id),)
        )
        row = await cur.fetchone()
        assert row is not None and row[0] == "cancelled"
        traces = await engine.store.list_traces_by_trace_id(p.trace_id)
        stages = {t["stage"] for t in traces}
        assert "executive_escalated_think" in stages
        assert "executive_reentry_memory" in stages
        assert "executive_receipt_reply" in stages


# ---------------------------------------------------------------------------
# M5: Expired confirmations swept & open confirmations shown to Executive
# ---------------------------------------------------------------------------


async def test_m5_expired_confirmations_swept_and_open_confirmations_shown_to_executive(
    tmp_path: Path,
) -> None:
    script = [
        # Turn 1: Alice asks to unlock front door -> pending confirmation created
        {
            "json": {
                "target_kind": "self",
                "intent": "direct_request",
                "fact_worthiness": "none",
                "complexity_hint": "trivial",
                "topic_summary": "Unlock front door",
                "memory_queries": [],
                "mentioned_entities": [],
            }
        },
        {
            "json": {
                "stance": "execute_tools",
                "goal_op": "create",
                "goal_summary": "Unlock front door",
                "direct_tool_calls": [
                    {
                        "toolset": "home",
                        "tool_name": "home.unlock_door",
                        "arguments": {"door": "front"},
                    }
                ],
            }
        },
        {"json": {"stance": "respond", "streamable_reply": "Confirm unlocking front door?"}},
        # Turn 2: Non-exact follow-up ("actually wait, which door?") -> Executive prompt MUST include PENDING CONFIRMATIONS!
        {
            "json": {
                "target_kind": "self",
                "intent": "direct_request",
                "fact_worthiness": "none",
                "complexity_hint": "trivial",
                "topic_summary": "Ask about pending unlock",
                "memory_queries": [],
                "mentioned_entities": [],
            }
        },
        {
            "assert_prompt_contains": ["=== PENDING CONFIRMATIONS ===", "home.unlock_door"],
            "json": {"stance": "respond", "streamable_reply": "The front door unlock is waiting for your yes."},
        },
    ]

    expired_events: list[InternalEvent] = []
    async with CognitiveEngine(
        db_path=tmp_path / "m5.db", config_dir="config", llama_client=_mock_client(script)
    ) as engine:
        engine.configure_stream("room:living_room", audience_mode="partial_unknown")

        async def _on_int(ev: InternalEvent) -> None:
            if ev.cause == "confirmation_expired":
                expired_events.append(ev)

        engine.bus.subscribe_internal(_on_int)

        await engine.handle_percept(_percept("alice", "@cat unlock front door", mention=True))
        confs = engine.goals.pending_confirmations_for_stream("room:living_room")
        assert len(confs) == 1
        conf = confs[0]

        # Non-exact reply shows PENDING CONFIRMATIONS in Executive prompt
        await engine.handle_percept(
            _percept("alice", "@cat which door was that again?", mention=True, offset_sec=5)
        )

        # Advance time past TTL -> sweep_expired_confirmations cancels action, unsticks goal, emits event!
        swept = await engine.goals.sweep_expired_confirmations(
            now=conf.expires_at + timedelta(seconds=5),
            actions=engine.actions,
            bus=engine.bus,
        )
        assert len(swept) == 1
        act = await engine.actions.get(conf.action_id)
        assert act is not None and act.state == ActionState.CANCELLED
        assert engine.goals.get_goal(conf.goal_id) is None
        cur = await engine.store.conn.execute(
            "SELECT status FROM goals WHERE goal_id = ?", (str(conf.goal_id),)
        )
        row = await cur.fetchone()
        assert row is not None and row[0] == "cancelled"
        assert len(expired_events) == 1


# ---------------------------------------------------------------------------
# M6: PreApprovedAction reminder_owner_lookup, canonical args, bool!=int, fail-closed ACL
# ---------------------------------------------------------------------------


async def test_m6_owner_preapproved_delete_reminder_and_canonical_args_strict_bool(
    tmp_path: Path,
) -> None:
    cfg = load_config("config").security
    policy = SecurityPolicyEngine(cfg)
    now = utc_now()

    # 1. None/blank room derives living_room (never ":none")
    assert derive_target_resource("home.set_thermostat", {"room": None}) == "home.thermostat:living_room"
    assert derive_target_resource("home.unlock_door", {"door": ""}) == "home.lock:front"

    # 2. Fail-closed ACL on unknown resource (HOUSEHOLD denied, OWNER allowed)
    unknown_call = DirectToolCallSpec(toolset="home", tool_name="home.mystery_write", arguments={})
    res_hh = policy.evaluate(
        call=unknown_call,
        speaker_person_id="bob",
        speaker_permission=PermissionTier.HOUSEHOLD,
        identity_confidence=1.0,
        context_tainted=False,
        goal=None,
        owners=("alice",),
    )
    assert res_hh.decision == PolicyDecision.DENY

    # 3. Canonical args match omitted default room="living_room", AND reject True == 1!
    grant_living = PreApprovedAction(
        toolset="home",
        tool_name="home.set_thermostat",
        target_resource="home.thermostat:living_room",
        arguments={"room": "living_room", "target_f": 1},
        authorized_by_person_id="alice",
        authorized_at=now,
    )
    assert (
        matches_preapproved(
            DirectToolCallSpec(
                toolset="home", tool_name="home.set_thermostat", arguments={"target_f": 1}
            ),
            grant_living,
            speaker_person_id="alice",
        )
        is True
    )
    assert (
        matches_preapproved(
            DirectToolCallSpec(
                toolset="home",
                tool_name="home.set_thermostat",
                arguments={"room": "living_room", "target_f": True},
            ),
            grant_living,
            speaker_person_id="alice",
        )
        is False
    )

    # 4. freeze_preapproved_actions passes reminder_owner_lookup so Owner pre-approving Bob's reminder matches!
    async with CognitiveEngine(db_path=tmp_path / "m6.db", config_dir="config", llama_client=_mock_client([])) as engine:
        rem = await engine.personal_mcp.invoke(
            "personal.create_reminder",
            {"text": "Bob laundry", "delay_sec": 300},
            caller_person_id="bob",
            stream_id="room:living_room",
            visibility_scope="household",
        )
        bob_rid = rem["reminder_id"]
        g = await engine.goals.create_goal(
            stream_id="room:living_room",
            owner_person_id="alice",
            visibility_scope="household",
            summary="Delete Bob reminder",
        )
        del_call = DirectToolCallSpec(
            toolset="personal",
            tool_name="personal.delete_reminder",
            arguments={"reminder_id": bob_rid},
        )
        updated = await engine.goals.freeze_preapproved_actions(
            g.goal_id,
            (del_call,),
            speaker_person_id="alice",
            speaker_permission=PermissionTier.OWNER,
            identity_confidence=1.0,
            context_tainted=False,
            policy=engine.policy,
            reminder_owner_lookup=engine.personal_mcp.get_reminder_owner,
        )
        assert updated is not None
        assert updated.preapproved_actions[0].target_resource == "personal.reminder:bob"
        eval_res = engine.policy.evaluate(
            call=del_call,
            speaker_person_id="alice",
            speaker_permission=PermissionTier.OWNER,
            identity_confidence=1.0,
            context_tainted=True,
            goal=updated,
            owners=("alice",),
            reminder_owner_lookup=engine.personal_mcp.get_reminder_owner,
        )
        assert eval_res.decision == PolicyDecision.ALLOW
        assert eval_res.matched_preapproved is True


# ---------------------------------------------------------------------------
# M7: llama_client abort during streaming/inter-pass, <think> newline, & streamer \\uXXXX
# ---------------------------------------------------------------------------


async def test_m7_llama_client_abort_before_pass2_during_prefill_and_no_double_newline() -> None:
    # 1. Invalid \\uXXXX escape does not crash SafeReplyStreamer
    st = SafeReplyStreamer()
    out = st.feed('{"stance":"respond","streamable_reply":"bad \\uZZZZ ok"}')
    assert "\ufffd" in out and "ok" in out

    # 2. Pre-set abort_event cancels Pass 1 immediately and NEVER calls /completion Pass 2
    completion_called = False
    captured_pass2_prompt = ""

    def handler_abort(request: httpx.Request) -> httpx.Response:
        nonlocal completion_called
        if request.url.path == "/completion":
            completion_called = True
        sse = (
            'data: {"choices":[{"delta":{"reasoning_content":"step 1"},"finish_reason":null}]}\n\n'
            'data: {"choices":[{"delta":{"reasoning_content":"step 2"},"finish_reason":null}]}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=sse.encode("utf-8")
        )

    abort_ev = asyncio.Event()
    abort_ev.set()
    client_abort = LlamaServerClient(base_url="http://mock", transport=httpx.MockTransport(handler_abort))
    res_abort = await client_abort.chat_complete_with_thinking_cap(
        messages=[{"role": "user", "content": "hi"}],
        model="test",
        id_slot=1,
        thinking_cap_tokens=64,
        max_tokens=128,
        response_format={"type": "json_schema", "json_schema": {"name": "t", "schema": {"type": "object"}}},
        abort_event=abort_ev,
    )
    assert res_abort.aborted is True
    assert completion_called is False

    # 3. Template already ending in <think>\n MUST NOT produce <think>\n\n
    def handler_nl(request: httpx.Request) -> httpx.Response:
        nonlocal captured_pass2_prompt
        if request.url.path == "/apply-template":
            return httpx.Response(200, json={"prompt": "<|im_start|>assistant\n<think>\n"})
        if request.url.path == "/v1/chat/completions":
            sse = (
                'data: {"choices":[{"delta":{"reasoning_content":"brief thought"},"finish_reason":null}]}\n\n'
                "data: [DONE]\n\n"
            )
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"}, content=sse.encode("utf-8")
            )
        body = json.loads(request.content.decode("utf-8"))
        captured_pass2_prompt = body["prompt"]
        return httpx.Response(
            200,
            json={"id_slot": 1, "content": '{"ok": true}', "stop_type": "eos", "timings": {}},
        )

    client_nl = LlamaServerClient(base_url="http://mock", transport=httpx.MockTransport(handler_nl))
    await client_nl.chat_complete_with_thinking_cap(
        messages=[{"role": "user", "content": "hi"}],
        model="test",
        id_slot=1,
        thinking_cap_tokens=64,
        max_tokens=128,
        response_format={"type": "json_schema", "json_schema": {"name": "t", "schema": {"type": "object"}}},
    )
    assert "<think>\n\n" not in captured_pass2_prompt
    assert "<think>\nbrief thought\n</think>\n" in captured_pass2_prompt


# ---------------------------------------------------------------------------
# M8: Prompt budgeting preserves receipts & current input over snapshot/goals
# ---------------------------------------------------------------------------


async def test_m8_budgeted_prompt_preserves_receipts_and_current_input_under_oversized_snapshot(
    tmp_path: Path,
) -> None:
    now = utc_now()
    huge_snapshot = "ENTITY_STATE " * 14000
    huge_goals = "G1: " + ("long active goal summary " * 2500)
    receipt = ToolExecutionOutcome(
        action=ActionRecord(
            goal_id=uuid4(),
            goal_version=1,
            toolset="home",
            tool_name="home.get_thermostat",
            target_resource="home.thermostat:living_room",
            arguments={"room": "living_room"},
            idempotency_key="k1",
            state=ActionState.SUCCEEDED,
            receipt_summary="living_room=71F",
            created_at=now,
            updated_at=now,
        ),
        decision=PolicyDecision.ALLOW,
        reason="allowed",
    )
    async with CognitiveEngine(db_path=tmp_path / "m8.db", config_dir="config", llama_client=_mock_client([])) as engine:
        prompt, trimmed = engine.executive.build_budgeted_user_prompt(
            present_snapshot=huge_snapshot,
            active_goals_block=huge_goals,
            recent_history=tuple(f"Alice: turn {i}" for i in range(10)),
            recalled_snippets=tuple(f"memory {i}" for i in range(8)),
            speaker_header="Alice (owner)",
            utterance="What did the thermostat say?",
            context_tainted=False,
            taint_sources=(),
            receipts=(receipt,),
            pending_confirmations_block="- unlock door",
            extra_note=None,
            thinking_budget=512,
        )
    assert trimmed is True
    assert "=== VALIDATED ACTION RECEIPTS" in prompt
    assert "living_room=71F" in prompt
    assert "=== CURRENT INPUT ===" in prompt
    assert "What did the thermostat say?" in prompt
    assert "[snapshot truncated]" in prompt


# ---------------------------------------------------------------------------
# M9 & S1: unknown_bystander NO_STORE, startup retention sweep, & test JSON strip
# ---------------------------------------------------------------------------


async def test_m9_unknown_bystander_no_store_and_retention_startup_sweep(tmp_path: Path) -> None:
    db_path = tmp_path / "m9.db"
    expired_ts = utc_now() - timedelta(days=10)
    async with SqliteCognitiveStore(db_path) as store:
        await store.append_short_term_event(
            event_id="expired_guest_ev",
            trace_id=str(uuid4()),
            stream_id="room:living_room",
            visibility_scope="household",
            speaker_person_id="charlie",
            raw_content="old expired guest chatter",
            provenance="external_untrusted",
            event_timestamp=expired_ts,
            retention_expires_at=utc_now() - timedelta(days=1),
        )

    script = [
        {
            "content": "S",
            "top_logprobs": [
                {"token": "S", "logprob": -0.05},
                {"token": "N", "logprob": -3.5},
                {"token": "E", "logprob": -4.0},
            ],
        }
    ]
    async with CognitiveEngine(db_path=db_path, config_dir="config", llama_client=_mock_client(script)) as engine:
        engine.configure_stream("room:living_room", audience_mode="partial_unknown")

        # 1. Startup swept expired retention record automatically!
        assert (
            await engine.store.search_stm_fts(
                query="expired", allowed_visibility_scopes=("household",)
            )
            == []
        )

        # 2. Unknown bystander in partial_unknown room triggers NO_STORE (zero SQLite rows!)
        await engine.handle_percept(
            _percept(
                None,
                "Hi I am a random stranger passing by",
                channel="mic_room",
                display_name="Stranger",
                confidence=0.25,
            )
        )
        cur = await engine.store.conn.execute(
            "SELECT COUNT(*) FROM short_term_events WHERE tombstoned_at IS NULL"
        )
        row = await cur.fetchone()
        assert row is not None and row[0] == 0


def test_s1_eval_test_split_json_out_redacts_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review S1: --split test --json-out strips error_records unless explicitly allowed."""
    json_out_default = tmp_path / "test_eval_default.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["cat-ai-eval", "--split", "test", "--runner", "mock", "--json-out", str(json_out_default)],
    )
    eval_cli_main()
    payload_default = json.loads(json_out_default.read_text(encoding="utf-8"))
    assert len(payload_default) == 1
    assert payload_default[0]["error_records"] == []

    json_out_allowed = tmp_path / "test_eval_allowed.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "cat-ai-eval",
            "--split",
            "test",
            "--runner",
            "mock",
            "--allow-test-error-inspection",
            "--json-out",
            str(json_out_allowed),
        ],
    )
    eval_cli_main()
    payload_allowed = json.loads(json_out_allowed.read_text(encoding="utf-8"))
    assert len(payload_allowed) == 1
    assert len(payload_allowed[0]["error_records"]) > 0

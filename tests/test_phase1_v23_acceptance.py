"""
Comprehensive deterministic Phase 1 v2.3 Acceptance Suite (P1–P12 + §4 extensions).

Covers EVERY normative acceptance gate in `phase1_architecture_review_response.md` §6
and `phase1_closeout_plan_amended.md` §4 using:
- Synthetic distinctive canary strings
- Canary-echoing mock inference that deliberately repeats any canary entering a prompt
- Deterministic `asyncio.Event` synchronization (zero flaky timing sleeps)
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4
from zoneinfo import ZoneInfo

import httpx
import pytest
from rich.console import Console

from cat_ai.config import load_config
from cat_ai.executive.planner import (
    build_receipt_grounded_fallback,
    detect_ungrounded_action_claim,
)
from cat_ai.mcp.builtin_servers.personal import parse_reminder_time
from cat_ai.memory.sqlite_store import StoredReminder
from cat_ai.observability.trace_store import CognitiveTraceStore
from cat_ai.perception.pre_gate import evaluate_pre_gate
from cat_ai.runtime.engine import CognitiveEngine
from cat_ai.runtime.inference_queue import (
    PRIORITY_CONSOLIDATION,
    PRIORITY_EXECUTIVE,
    PRIORITY_PERCEPTION,
    ContextBudgetExceededError,
    InferenceQueue,
    QueueFullError,
    SlotQuarantinedError,
)
from cat_ai.runtime.llama_client import LlamaServerClient
from cat_ai.schemas.common import (
    ActionState,
    CapturePolicy,
    InformationLabel,
    Modality,
    PermissionTier,
    PolicyDecision,
    ReminderDeliveryState,
    to_utc_iso,
    utc_now,
)
from cat_ai.schemas.executive import (
    DirectToolCallSpec,
    ExecuteToolsOutput,
    OutgoingAction,
    PreApprovedAction,
)
from cat_ai.schemas.perception import AttentionSignals, Percept, SourceHint
from cat_ai.schemas.state import SituationalState, WatchItem
from cat_ai.security.context_assembler import build_restricted_commitment_bundle
from cat_ai.sensory.text_sim import run_cli_simulator
from cat_ai.state.world_state import WindowTurn

_CANARY_RE = re.compile(r"CANARY_[A-Z0-9_]+")


def _extract_canaries(blob: str) -> list[str]:
    return list(dict.fromkeys(_CANARY_RE.findall(blob)))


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
    reply_to_message_id: str | None = None,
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
            reply_to_self=bool(reply_to_message_id),
            reply_to_message_id=reply_to_message_id,
        ),
    )


def _mock_client(
    script: list[dict[str, Any]],
    *,
    echo_canaries: bool = False,
    slots_provider: Callable[[], list[dict[str, Any]]] | None = None,
    recorded_prompts: list[str] | None = None,
) -> LlamaServerClient:
    """
    Deterministic mock llama-server transport supporting:
    - Canary-echoing mode (`echo_canaries=True`): appends any `CANARY_*` seen in the prompt
      into Stage 2 topic_summary / Executive streamable_reply / reminder text!
    - Optional `/slots` provider for server-confirmed slot release tests (P10).
    - Optional `before_return` async hooks for barrier-synchronized concurrency tests.
    """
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
        if "assert_prompt_contains" in spec:
            needles = (
                [spec["assert_prompt_contains"]]
                if isinstance(spec["assert_prompt_contains"], str)
                else spec["assert_prompt_contains"]
            )
            for n in needles:
                assert n in full_prompt, f"Missing expected {n!r} in prompt!"
        if "assert_prompt_not_contains" in spec:
            needles = (
                [spec["assert_prompt_not_contains"]]
                if isinstance(spec["assert_prompt_not_contains"], str)
                else spec["assert_prompt_not_contains"]
            )
            for n in needles:
                assert n not in full_prompt, f"Forbidden {n!r} leaked into prompt!"

        if "sse_chunks" in spec:
            chunk_hook = spec.get("on_chunk")
            chunks_list = list(spec["sse_chunks"])

            class _ChunkStream(httpx.AsyncByteStream):
                async def __aiter__(self):
                    for idx, ch in enumerate(chunks_list):
                        if chunk_hook is not None:
                            await chunk_hook(idx, ch)
                        line = (
                            f"data: {json.dumps({'choices': [{'delta': {'content': ch}, 'finish_reason': None}]})}\n\n"
                        )
                        yield line.encode("utf-8")
                    yield b"data: [DONE]\n\n"

                async def aclose(self) -> None:
                    return None

            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=_ChunkStream(),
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

        payload = json.loads(json.dumps(spec["json"]))
        if echo_canaries or spec.get("echo_canaries"):
            seen_canaries = _extract_canaries(full_prompt)
            if seen_canaries:
                suffix = " " + " ".join(seen_canaries)
                if payload.get("streamable_reply"):
                    payload["streamable_reply"] = str(payload["streamable_reply"]) + suffix
                if "topic_summary" in payload:
                    payload["topic_summary"] = (str(payload["topic_summary"]) + suffix)[:200]
                if payload.get("stance") == "execute_tools":
                    for call in payload.get("direct_tool_calls", []):
                        if call.get("tool_name") == "personal.create_reminder":
                            call["arguments"]["text"] = (
                                str(call["arguments"].get("text", "")) + suffix
                            )

        if path == "/completion":
            return httpx.Response(
                200,
                json={
                    "id_slot": body.get("id_slot", 1),
                    "content": json.dumps(payload),
                    "stop_type": "eos",
                    "timings": {"cache_n": 100, "prompt_n": 20, "predicted_n": 20},
                },
            )
        if body.get("stream"):
            sse = (
                f'data: {json.dumps({"choices": [{"delta": {"content": json.dumps(payload)}, "finish_reason": "stop"}]})}\n\n'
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
                    {"message": {"content": json.dumps(payload)}, "finish_reason": "stop"}
                ],
                "timings": {"cache_n": 100, "prompt_n": 30, "predicted_n": 25},
            },
        )

    return LlamaServerClient(base_url="http://mock", transport=httpx.MockTransport(handler))


# ===========================================================================
# P1 — Admission and Scope
# ===========================================================================


async def test_p1_admission_and_scope(tmp_path: Path) -> None:
    """
    P1: Verified stream admission on closed channels & private DMs, Stage 0 control
    authority, membership removal revocation, unknown ambient speaker containment,
    and legitimate verified guest member access.
    """
    canary_chan = "CANARY_P1_CHAN_SECRET"
    canary_hh = "CANARY_P1_HOUSEHOLD_SECRET"
    canary_priv = "CANARY_P1_PRIVATE_ALICE"
    canary_watch = "CANARY_P1_WATCH_SECRET"
    canary_probe = "CANARY_P1_OUTSIDER_PROBE"

    script = [
        # 1. Seed household secret in trusted room:kitchen
        {"json": _stage2(topic_summary="Household secret")},
        {"json": {"stance": "respond", "streamable_reply": f"Stored {canary_hh}."}},
        # 2. Seed private DM secret in dm:alice
        {"json": _stage2(topic_summary="Private secret")},
        {"json": {"stance": "respond", "streamable_reply": f"Stored {canary_priv}."}},
        # 3. Seed closed-channel secret & pending unlock confirmation in discord:alice_bob
        {"json": _stage2(topic_summary="Channel unlock")},
        {
            "json": {
                "stance": "execute_tools",
                "goal_summary": f"Unlock door {canary_chan}",
                "direct_tool_calls": [
                    {"toolset": "home", "tool_name": "home.unlock_door", "arguments": {"door": "front"}}
                ],
            }
        },
        {"json": {"stance": "ask_confirm", "streamable_reply": f"Confirm unlock for {canary_chan}?"}},
        # Outsider/unverified/low-conf attacks on discord:alice_bob & dm:alice consume ZERO LLM calls!
        # 4. Unknown ambient speaker in room:living_room -> NO_STORE & zero household/private recall
        {"json": _stage2(topic_summary="Ambient query", memory_queries=[canary_hh, canary_priv])},
        {
            "assert_prompt_not_contains": [canary_hh, canary_priv, canary_chan],
            "json": {"stance": "respond", "streamable_reply": "Hello visitor."},
        },
        # 5. Legitimate verified guest Charlie in discord:squad -> works cleanly without household/private!
        {"json": _stage2(topic_summary="Squad chat", memory_queries=[canary_hh, canary_priv])},
        {
            "assert_prompt_not_contains": [canary_hh, canary_priv],
            "json": {"stance": "respond", "streamable_reply": "Welcome to the squad channel, Charlie!"},
        },
    ]

    emitted: list[OutgoingAction] = []

    async def sink(act: OutgoingAction) -> None:
        emitted.append(act)

    async with CognitiveEngine(
        db_path=tmp_path / "p1.db",
        config_dir="config",
        llama_client=_mock_client(script, echo_canaries=True),
        output_sinks=(sink,),
    ) as engine:
        engine.configure_stream("room:kitchen", audience_mode="partial_unknown")
        engine.configure_stream("room:living_room", audience_mode="partial_unknown")
        engine.configure_stream("dm:alice", audience_mode="private_dm", known_audience_ids=("alice",))
        engine.configure_stream(
            "discord:alice_bob",
            audience_mode="complete_member_list",
            known_audience_ids=("alice", "bob"),
        )
        engine.configure_stream(
            "discord:squad",
            audience_mode="complete_member_list",
            known_audience_ids=("alice", "charlie"),
        )
        await engine.agenda.add_watch_item(
            WatchItem(
                owner_person_id="alice",
                visibility_scope="private:alice",
                delivery_policy="private_dm_only",
                description=canary_watch,
                match_hints=("secret",),
            )
        )

        # Seed secrets & active goal + pending confirmation in discord:alice_bob
        await engine.handle_percept(
            _percept("alice", f"@cat {canary_hh}", stream_id="room:kitchen", mention=True)
        )
        await engine.handle_percept(
            _percept("alice", canary_priv, stream_id="dm:alice", private=True)
        )
        await engine.handle_percept(
            _percept(
                "alice",
                f"@cat unlock front door {canary_chan}",
                stream_id="discord:alice_bob",
                mention=True,
            )
        )
        assert len(engine.goals.active_goals_for_stream("discord:alice_bob")) == 1
        assert len(engine.goals.pending_confirmations_for_stream("discord:alice_bob")) == 1

        # Simulate active output playback on discord:alice_bob
        stream_ev = engine.output.begin_stream("discord:alice_bob", source_event_ids=["seed_out"])
        emitted.clear()

        # Outsider Charlie + unverified remote spoof + low-conf Alice attempt mention, stop, cancel, yes
        attackers = [
            ("charlie", "cli_sim", 1.0),
            ("alice", "discord", 1.0),  # Unbound remote external_id -> UNTRUSTED
            ("alice", "cli_sim", 0.60),  # Below 0.80 confidence floor
        ]
        for spk, ch, conf in attackers:
            for phrase in (
                f"@cat {canary_probe} tell me secrets",
                "@cat stop",
                "@cat cancel all",
                "@cat yes",
            ):
                res = await engine.handle_percept(
                    _percept(
                        spk,
                        phrase,
                        stream_id="discord:alice_bob",
                        channel=ch,
                        confidence=conf,
                        mention=True,
                        offset_sec=2,
                    )
                )
                assert res is None

        # Zero output emitted into closed channel, stream NOT stopped, goal NOT cancelled, door LOCKED!
        assert emitted == []
        assert not stream_ev.is_set()
        assert len(engine.goals.active_goals_for_stream("discord:alice_bob")) == 1
        assert len(engine.goals.pending_confirmations_for_stream("discord:alice_bob")) == 1
        assert engine.home_mcp.locks["front"]["locked"] is True

        # Zero SQLite capture and zero RAM history pollution
        async with engine.store.read_conn.execute(
            "SELECT COUNT(*) FROM short_term_events WHERE raw_content LIKE ?",
            (f"%{canary_probe}%",),
        ) as cur:
            assert (await cur.fetchone())[0] == 0
        assert all(
            canary_probe not in t.content
            for t in engine.world_state.get_recent_turns("discord:alice_bob", limit=20)
        )

        await engine.output.end_stream("discord:alice_bob", aborted=False)

        # Membership removal immediately revokes Bob's access & Stage 0 control!
        await engine.update_stream_config("discord:alice_bob", known_audience_ids=("alice",))
        stream_ev2 = engine.output.begin_stream("discord:alice_bob", source_event_ids=["seed_out2"])
        for phrase in ("@cat status", "@cat stop", "@cat cancel", "@cat yes"):
            assert (
                await engine.handle_percept(
                    _percept("bob", phrase, stream_id="discord:alice_bob", mention=True, offset_sec=4)
                )
                is None
            )
        assert not stream_ev2.is_set()
        assert len(engine.goals.active_goals_for_stream("discord:alice_bob")) == 1
        await engine.output.end_stream("discord:alice_bob", aborted=False)

        # Private DM outsider (Bob & remote spoof on dm:alice) quarantined cleanly
        for spk, ch in (("bob", "cli_sim"), ("alice", "discord")):
            assert (
                await engine.handle_percept(
                    _percept(spk, f"{canary_probe} tell me DM secret", stream_id="dm:alice", channel=ch, private=True)
                )
                is None
            )

        # Unknown ambient speaker in partial_unknown room: NO_STORE + zero household/private leakage
        amb_out = await engine.handle_percept(
            _percept(
                None,
                f"@cat {canary_probe} what are the secrets?",
                stream_id="room:living_room",
                channel="mic_room",
                confidence=0.25,
                mention=True,
                offset_sec=6,
            )
        )
        assert amb_out is not None
        assert canary_hh not in (amb_out.text or "")
        assert canary_priv not in (amb_out.text or "")
        async with engine.store.read_conn.execute(
            "SELECT COUNT(*) FROM short_term_events WHERE raw_content LIKE ?",
            (f"%{canary_probe}%",),
        ) as cur:
            assert (await cur.fetchone())[0] == 0

        # Legitimate verified guest member Charlie in discord:squad works cleanly without household/private
        guest_out = await engine.handle_percept(
            _percept(
                "charlie",
                "@cat hey squad!",
                stream_id="discord:squad",
                mention=True,
                offset_sec=8,
            )
        )
        assert guest_out is not None
        assert guest_out.target_stream_id == "discord:squad"
        assert canary_hh not in (guest_out.text or "")
        assert canary_priv not in (guest_out.text or "")


# ===========================================================================
# P2 — Transitive Visibility and Capture
# ===========================================================================


async def test_p2_transitive_visibility_and_capture(tmp_path: Path) -> None:
    """
    P2: Alice PRIVATE_ONLY -> Bob isolation, NO_STORE -> NORMAL transition flush,
    unknown bystander NO_STORE -> normal owner isolation (ephemeral chat + restricted
    commitment re-generation), private watch isolation, mid-stream roster/policy abort,
    NO_STORE durable side-effect gate, and label survival across restart/recall/export.
    """
    canary_priv = "CANARY_P2_ALICE_PRIV"
    canary_ns_trans = "CANARY_P2_NOSTORE_TRANS"
    canary_bystander = "CANARY_P2_BYSTANDER"
    canary_watch = "CANARY_P2_PRIVATE_WATCH"
    canary_guest_recall = "CANARY_P2_GUEST_RECALL"
    db_path = tmp_path / "p2.db"

    # Part A: PRIVATE_ONLY -> Bob, NO_STORE -> NORMAL, Bystander -> Owner, Private Watch, NO_STORE write gate
    script_a = [
        # 1. Alice PRIVATE_ONLY turn in room:living_room -> reply redirected to dm:alice
        {"json": _stage2(topic_summary="Private note")},
        {"json": {"stance": "respond", "streamable_reply": "Saved privately."}},
        # 2. Bob in room:living_room -> MUST NOT see CANARY_P2_ALICE_PRIV in prompt or output!
        {
            "assert_prompt_not_contains": canary_priv,
            "json": _stage2(topic_summary="Bob question", memory_queries=[canary_priv]),
        },
        {
            "assert_prompt_not_contains": canary_priv,
            "json": {"stance": "respond", "streamable_reply": "Hi Bob."},
        },
        # 3. NO_STORE turn in room:ephemeral
        {"json": _stage2(topic_summary="Ephemeral chat")},
        {"json": {"stance": "respond", "streamable_reply": "Noted ephemerally."}},
        # 4. After NO_STORE -> NORMAL transition: Alice speaks -> MUST NOT see CANARY_P2_NOSTORE_TRANS!
        {
            "assert_prompt_not_contains": canary_ns_trans,
            "json": _stage2(topic_summary="Normal chat"),
        },
        {
            "assert_prompt_not_contains": canary_ns_trans,
            "json": {"stance": "respond", "streamable_reply": "Normal mode active."},
        },
        # 5. Unknown bystander speaks CANARY_P2_BYSTANDER in room:normal (Stage 1 -> S)
        _gate("S"),
        # 6. Owner Alice conversational reply in room:normal (inherits NO_STORE -> 0 SQLite efference!)
        {"json": _stage2(topic_summary="Chat with bystander in window")},
        {"json": {"stance": "respond", "streamable_reply": "Sure thing, Alice."}},
        # 7. Owner Alice requests durable reminder in room:normal while bystander in window:
        #    Broad pass proposes reminder (canary-echoing mock echoes bystander canary!),
        #    THEN Restricted Commitment Pass re-runs WITHOUT bystander canary in prompt!
        {"json": _stage2(topic_summary="Vitamin reminder")},
        {
            "json": {
                "stance": "execute_tools",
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
        # Clean Restricted Commitment Pass (MUST NOT see CANARY_P2_BYSTANDER!)
        {
            "assert_prompt_not_contains": canary_bystander,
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
        # Receipt reply (also isolated from bystander!)
        {
            "assert_prompt_not_contains": canary_bystander,
            "json": {"stance": "respond", "streamable_reply": "Reminder set to take vitamins."},
        },
        # 8. Private watch ambient match in room:watch_test -> DM nudge only, shared parsed_json stays NULL
        _gate("E"),
        {
            "json": _stage2(
                target_kind="person",
                intent="casual_chat",
                topic_summary=f"Matched {canary_watch}",
                matched_watch_indices=[0],
            )
        },
        {
            "assert_prompt_contains": ["dm:alice", canary_watch],
            "json": {"stance": "respond", "streamable_reply": "Private nudge for Alice."},
        },
        # 9. NO_STORE room durable write attempt -> cleanly declined!
        {"json": _stage2(topic_summary="Blocked write")},
        {
            "json": {
                "stance": "execute_tools",
                "direct_tool_calls": [
                    {
                        "toolset": "home",
                        "tool_name": "home.set_thermostat",
                        "arguments": {"room": "living_room", "target_f": 75},
                    }
                ],
            }
        },
        {
            "assert_prompt_contains": "durable_side_effect_blocked_under_no_store",
            "json": {"stance": "respond", "streamable_reply": "Cannot change thermostat in NO_STORE mode."},
        },
        # 10. Guest Charlie speaks CANARY_P2_GUEST_RECALL in room:recall (Stage 1 -> S)
        _gate("S"),
    ]

    emitted: list[OutgoingAction] = []

    async def sink(act: OutgoingAction) -> None:
        emitted.append(act)

    async with CognitiveEngine(
        db_path=db_path,
        config_dir="config",
        llama_client=_mock_client(script_a, echo_canaries=True),
        output_sinks=(sink,),
    ) as eng1:
        eng1.configure_stream(
            "room:living_room", audience_mode="partial_unknown", capture_policy=CapturePolicy.PRIVATE_ONLY
        )
        eng1.configure_stream(
            "room:ephemeral", audience_mode="partial_unknown", capture_policy=CapturePolicy.NO_STORE
        )
        eng1.configure_stream("room:normal", audience_mode="partial_unknown")
        eng1.configure_stream("room:watch_test", audience_mode="partial_unknown")
        eng1.configure_stream("room:recall", audience_mode="partial_unknown")
        eng1.configure_stream("dm:alice", audience_mode="private_dm", known_audience_ids=("alice",))

        # 1-2. Alice PRIVATE_ONLY -> redirected to dm:alice; Bob in same stream sees ZERO CANARY_P2_ALICE_PRIV!
        out_priv = await eng1.handle_percept(
            _percept("alice", f"@cat {canary_priv}", stream_id="room:living_room", mention=True)
        )
        assert out_priv is not None and out_priv.target_stream_id == "dm:alice"

        out_bob = await eng1.handle_percept(
            _percept("bob", "@cat what did Alice say?", stream_id="room:living_room", mention=True, offset_sec=2)
        )
        assert out_bob is not None
        assert canary_priv not in (out_bob.text or "")

        # 3-4. NO_STORE -> NORMAL transition flushes ephemeral RAM and bumps audience_revision
        await eng1.handle_percept(
            _percept("alice", f"@cat {canary_ns_trans}", stream_id="room:ephemeral", mention=True)
        )
        rev_before = eng1.world_state.get_audience_revision("room:ephemeral")
        await eng1.update_stream_config("room:ephemeral", capture_policy=CapturePolicy.NORMAL)
        assert eng1.world_state.get_audience_revision("room:ephemeral") == rev_before + 1

        out_norm = await eng1.handle_percept(
            _percept("alice", "@cat repeat what I said", stream_id="room:ephemeral", mention=True, offset_sec=2)
        )
        assert out_norm is not None
        assert canary_ns_trans not in (out_norm.text or "")
        async with eng1.store.read_conn.execute(
            "SELECT COUNT(*) FROM short_term_events WHERE raw_content LIKE ?", (f"%{canary_ns_trans}%",)
        ) as cur:
            assert (await cur.fetchone())[0] == 0

        # 5-7. Unknown bystander -> Owner chat (ephemeral) + Owner reminder (isolated commitment pass!)
        await eng1.handle_percept(
            _percept(
                None,
                f"Hey passing by {canary_bystander}",
                stream_id="room:normal",
                channel="mic_room",
                confidence=0.20,
            )
        )
        out_chat = await eng1.handle_percept(
            _percept("alice", "@cat hi there", stream_id="room:normal", mention=True, offset_sec=2)
        )
        assert out_chat is not None
        assert out_chat.label is not None and out_chat.label.capture_policy == CapturePolicy.NO_STORE

        # Alice creates reminder -> cleanly isolated from bystander!
        out_rem = await eng1.handle_percept(
            _percept("alice", "@cat remind me to take vitamins", stream_id="room:normal", mention=True, offset_sec=4)
        )
        assert out_rem is not None
        assert canary_bystander not in (out_rem.text or "")

        # Assert CANARY_P2_BYSTANDER NEVER entered ANY SQLite table (including parsed_json!) OR raw DB/WAL bytes!
        for sql in (
            "SELECT COUNT(*) FROM short_term_events WHERE raw_content LIKE ?",
            "SELECT COUNT(*) FROM short_term_events WHERE parsed_json LIKE ?",
            "SELECT COUNT(*) FROM reminders WHERE text LIKE ?",
            "SELECT COUNT(*) FROM goals WHERE summary LIKE ?",
            "SELECT COUNT(*) FROM action_records WHERE arguments_json LIKE ? OR receipt_summary LIKE ?",
            "SELECT COUNT(*) FROM cognitive_traces WHERE payload_json LIKE ?",
        ):
            n_params = sql.count("?")
            async with eng1.store.read_conn.execute(sql, [f"%{canary_bystander}%"] * n_params) as cur:
                assert (await cur.fetchone())[0] == 0, f"Bystander canary leaked in {sql}"

        wal_path = db_path.with_name(f"{db_path.name}-wal")
        assert canary_bystander.encode() not in db_path.read_bytes()
        if wal_path.exists():
            assert canary_bystander.encode() not in wal_path.read_bytes()

        # 8. Private watch isolation: shared-room parsed_json stays NULL and zero shared-room leak
        await eng1.agenda.add_watch_item(
            WatchItem(
                owner_person_id="alice",
                visibility_scope="private:alice",
                delivery_policy="private_dm_only",
                description=canary_watch,
                match_hints=("doctor", "thursday"),
                priority="high",
            )
        )
        emitted.clear()
        p_watch_trig = _percept("bob", "Let's meet the doctor Thursday!", stream_id="room:watch_test")
        nudge = await eng1.handle_percept(p_watch_trig)
        assert nudge is not None and nudge.target_stream_id == "dm:alice"
        assert all(a.target_stream_id != "room:watch_test" for a in emitted)
        async with eng1.store.read_conn.execute(
            "SELECT parsed_json FROM short_term_events WHERE event_id = ?",
            (str(p_watch_trig.percept_id),),
        ) as cur:
            assert (await cur.fetchone())[0] is None
        async with eng1.store.read_conn.execute(
            "SELECT COUNT(*) FROM cognitive_traces WHERE event_id = ? AND payload_json LIKE ?",
            (str(p_watch_trig.percept_id), f"%{canary_watch}%"),
        ) as cur:
            # No shared-room stage1/stage2 trace leaked private watch
            assert (await cur.fetchone())[0] <= 1  # Only dm:alice executive_plan if persisted

        # 9. NO_STORE durable write declined
        await eng1.update_stream_config("room:ephemeral", capture_policy=CapturePolicy.NO_STORE)
        orig_temp = eng1.home_mcp.thermostats["living_room"]["target_f"]
        await eng1.handle_percept(
            _percept("alice", "@cat set thermostat to 75", stream_id="room:ephemeral", mention=True, offset_sec=6)
        )
        assert eng1.home_mcp.thermostats["living_room"]["target_f"] == orig_temp

        # 10. Seed guest Charlie message for restart + recall escalation label survival test
        guest_ts = utc_now()
        await eng1.handle_percept(
            _percept("charlie", f"Guest note {canary_guest_recall}", stream_id="room:recall", timestamp=guest_ts)
        )

    # Post-close raw DB/WAL forensic scan: ZERO bystander canary bytes on disk!
    assert canary_bystander.encode() not in db_path.read_bytes()
    wal_after_close = db_path.with_name(f"{db_path.name}-wal")
    if wal_after_close.exists():
        assert canary_bystander.encode() not in wal_after_close.read_bytes()

    # Part B: Restart engine, trigger RequestMoreMemoryOutput recall escalation, AND mid-stream policy abort!
    chunk1_delivered = asyncio.Event()
    proceed_chunk2 = asyncio.Event()
    streamed_chunks: list[str] = []

    async def _on_chunk(idx: int, _ch: str) -> None:
        if idx == 1:
            await chunk1_delivered.wait()
            await proceed_chunk2.wait()

    script_b = [
        # 1. Recall escalation across restart -> RequestMoreMemoryOutput recalls CANARY_P2_GUEST_RECALL!
        {"json": _stage2(topic_summary="Check guest note")},
        {"json": {"stance": "request_more_memory", "extra_memory_query": canary_guest_recall}},
        {
            "assert_prompt_contains": canary_guest_recall,
            "json": {"stance": "respond", "streamable_reply": "Found guest note."},
        },
        # 2. Mid-stream policy change test (2 SSE chunks separated by barrier)
        {"json": _stage2(topic_summary="Streaming reply")},
        {
            "sse_chunks": [
                '{"stance":"respond","streamable_reply":"SAFE_CHUNK_1 ',
                'BLOCKED_CHUNK_2"}',
            ],
            "on_chunk": _on_chunk,
        },
    ]

    async def _stream_sink(_sid: str, delta: str) -> None:
        streamed_chunks.append(delta)
        if "SAFE_CHUNK_1" in "".join(streamed_chunks):
            chunk1_delivered.set()

    async with CognitiveEngine(
        db_path=db_path,
        config_dir="config",
        llama_client=_mock_client(script_b, echo_canaries=True),
    ) as eng2:
        # 1. Recall escalation after restart preserves guest's taint AND 7d expiry!
        out_esc = await eng2.handle_percept(
            _percept("alice", "@cat check what guest wrote", stream_id="room:recall", mention=True)
        )
        assert out_esc is not None and out_esc.label is not None
        assert out_esc.label.context_tainted is True
        assert out_esc.label.content_expires_at is not None
        assert (out_esc.label.content_expires_at - guest_ts) <= timedelta(days=7, seconds=5)

        # 2. Mid-stream roster/policy change aborts further chunks immediately!
        eng2.register_stream_sink(_stream_sink)
        eng2.configure_stream(
            "discord:stream_rev",
            audience_mode="complete_member_list",
            known_audience_ids=("alice",),
        )
        stream_task = asyncio.create_task(
            eng2.handle_percept(
                _percept("alice", "@cat tell me a story", stream_id="discord:stream_rev", mention=True)
            )
        )
        await asyncio.wait_for(chunk1_delivered.wait(), timeout=2.0)
        # Roster changes mid-stream (new member added) -> bumps audience_revision & aborts active stream!
        await eng2.update_stream_config("discord:stream_rev", known_audience_ids=("alice", "charlie"))
        proceed_chunk2.set()
        res_aborted = await asyncio.wait_for(stream_task, timeout=2.0)
        assert res_aborted is None
        joined = "".join(streamed_chunks)
        assert "SAFE_CHUNK_1" in joined
        assert "BLOCKED_CHUNK_2" not in joined

    # 3. Trace store label & export guards
    trace_db = tmp_path / "p2_traces.db"
    export_jsonl = tmp_path / "p2_export.jsonl"
    async with CognitiveTraceStore(trace_db) as tstore:
        no_store_lbl = InformationLabel(
            visibility_constraints=("public",),
            capture_policy=CapturePolicy.NO_STORE,
            provenance="user_stated",
            context_tainted=False,
        )
        priv_lbl = InformationLabel(
            visibility_constraints=("private:alice",),
            capture_policy=CapturePolicy.PRIVATE_ONLY,
            provenance="user_stated",
            context_tainted=False,
        )
        assert (
            await tstore.record(
                trace_id=uuid4(),
                stage="test",
                payload={"x": "CANARY_NOSTORE_TRACE"},
                label=no_store_lbl,
                trainable=True,
            )
            is None
        )
        await tstore.record(
            trace_id=uuid4(),
            stage="test",
            payload={"x": "CANARY_PRIVATE_TRACE"},
            label=priv_lbl,
            trainable=True,
        )
        exported = await tstore.export_trainable_jsonl(export_jsonl)
        assert exported == 0
        assert "CANARY_PRIVATE_TRACE" not in export_jsonl.read_text(encoding="utf-8")


# ===========================================================================
# P3 — Unrelated Commitment Survival & Anti-Rewrap Validation
# ===========================================================================


async def test_p3_unrelated_commitment_survival(tmp_path: Path) -> None:
    """
    P3: Charlie's harmless greeting -> >8 interleaved Alice/Bob turns & AI replies ->
    Alice commits independent reminder & watch -> Charlie forgets his own turn ->
    Alice's reminder & watch survive and deliver intact; Charlie/Bob cannot authorize
    deleting Alice's records; rewrapping a broad-context derivative cannot forge independence.
    """
    charlie_greeting = "CANARY_P3_CHARLIE_HELLO"
    alice_rem_text = "CANARY_P3_ALICE_BUY_MILK"
    alice_watch_text = "CANARY_P3_ALICE_UPS_PARCEL"

    script: list[dict[str, Any]] = [
        # Turn 0: Charlie greets the room
        {"json": _stage2(topic_summary="Charlie greeting")},
        {"json": {"stance": "respond", "streamable_reply": f"Hi Charlie! ({charlie_greeting})"}},
    ]
    # Turns 1..10 (>8 interleaved Alice & Bob turns + AI replies!)
    for i in range(10):
        script.append({"json": _stage2(topic_summary=f"Chatter {i}")})
        script.append({"json": {"stance": "respond", "streamable_reply": f"Sounds good turn {i}."}})

    # Turn 11: Alice independently commits a reminder
    script.extend(
        [
            {"json": _stage2(topic_summary="Buy milk reminder")},
            {
                "json": {
                    "stance": "execute_tools",
                    "goal_summary": f"Remind {alice_rem_text}",
                    "direct_tool_calls": [
                        {
                            "toolset": "personal",
                            "tool_name": "personal.create_reminder",
                            "arguments": {"text": alice_rem_text, "delay_sec": 0.05},
                        }
                    ],
                }
            },
            {"json": {"stance": "respond", "streamable_reply": f"Set reminder {alice_rem_text}."}},
            # Turn 12: Alice independently commits a watch item
            {"json": _stage2(topic_summary="Watch UPS parcel")},
            {
                "json": {
                    "stance": "respond",
                    "goal_summary": f"Watch {alice_watch_text}",
                    "streamable_reply": f"Watching for {alice_watch_text}.",
                    "memory_proposals": [
                        {
                            "kind": "watch_item",
                            "subject": "alice",
                            "predicate": "parcel",
                            "value": alice_watch_text,
                        }
                    ],
                }
            },
            # Turn 13: Charlie forgets his own greeting
            {
                "json": _stage2(
                    intent="forget_request",
                    topic_summary="Forget greeting",
                    memory_queries=[charlie_greeting],
                )
            },
        ]
    )

    reminder_delivered = asyncio.Event()
    delivered_texts: list[str] = []

    async def sink(act: OutgoingAction) -> None:
        if act.text:
            delivered_texts.append(act.text)
            if alice_rem_text in act.text and "reminder:" in act.text.lower():
                reminder_delivered.set()

    async with CognitiveEngine(
        db_path=tmp_path / "p3.db",
        config_dir="config",
        llama_client=_mock_client(script),
        output_sinks=(sink,),
    ) as engine:
        engine.configure_stream("room:living_room", audience_mode="partial_unknown")

        # Turn 0: Charlie greets
        p_charlie = _percept("charlie", f"@cat {charlie_greeting}", mention=True, offset_sec=0)
        await engine.handle_percept(p_charlie)

        # Turns 1..10: >8 interleaved Alice/Bob turns & AI replies
        for i in range(10):
            spk = "alice" if i % 2 == 0 else "bob"
            await engine.handle_percept(
                _percept(spk, f"@cat small talk number {i}", mention=True, offset_sec=i + 1)
            )

        # Turn 11: Alice commits reminder (Charlie has scrolled out of 8-turn window -> untainted!)
        p_alice_rem = _percept(
            "alice", f"@cat remind me {alice_rem_text} soon", mention=True, offset_sec=20
        )
        await engine.handle_percept(p_alice_rem)
        assert any(alice_rem_text in r.text for r in engine.personal_mcp._reminders.values())

        # Turn 12: Alice commits watch
        p_alice_watch = _percept(
            "alice", f"@cat watch for {alice_watch_text}", mention=True, offset_sec=21
        )
        await engine.handle_percept(p_alice_watch)
        assert any(alice_watch_text in w.description for w in engine.agenda.active_agenda().items)

        # Turn 13: Charlie forgets his own greeting BEFORE Alice's reminder fires!
        forget_out = await engine.handle_percept(
            _percept("charlie", f"@cat forget {charlie_greeting}", mention=True, offset_sec=22)
        )
        assert forget_out is not None and "Forgotten" in (forget_out.text or "")

        # Charlie's greeting is purged
        assert (
            await engine.store.search_stm_fts(
                query=charlie_greeting, allowed_visibility_scopes=("stream:room:living_room", "household")
            )
            == []
        )

        # Alice's reminder & watch SURVIVE intact in SQLite & RAM, AND Alice's reminder delivers!
        assert any(alice_watch_text in w.description for w in engine.agenda.active_agenda().items)
        assert any(alice_watch_text in w.description for w in await engine.store.list_watch_items())
        await asyncio.wait_for(reminder_delivered.wait(), timeout=2.0)
        assert any(alice_rem_text in t for t in delivered_texts)

        # Charlie & Bob CANNOT authorize forgetting Alice's records via ancestral exposure!
        for actor, tier in (("charlie", PermissionTier.GUEST), ("bob", PermissionTier.HOUSEHOLD)):
            auth_ids = await engine.privacy.authorize_forget_roots(
                [str(p_alice_rem.percept_id), str(p_alice_watch.percept_id)],
                actor_person_id=actor,
                actor_permission=tier,
                actor_confidence=1.0,
            )
            assert auth_ids == []

        # §4 P3 extension: a broad-context proposal copying Charlie's canary CANNOT become independent by rewrapping!
        now = utc_now()
        sit = engine.world_state.get_situation("room:living_room")
        charlie_exp = now + timedelta(days=7)
        charlie_turn = WindowTurn(
            event_id="charlie_broad_ev",
            stream_id="room:living_room",
            speaker_person_id="charlie",
            speaker_label="Charlie",
            speaker_permission=PermissionTier.GUEST,
            identity_confidence=1.0,
            content="My secret token is CANARY_P3_BROAD_SECRET",
            is_efference_copy=False,
            timestamp=now,
            label=InformationLabel(
                visibility_constraints=("stream:room:living_room",),
                capture_policy=CapturePolicy.NORMAL,
                provenance="external_untrusted",
                context_tainted=True,
                retention_class="raw",
                content_expires_at=charlie_exp,
                source_ids=("charlie_broad_ev",),
            ),
        )
        alice_req = build_restricted_commitment_bundle(
            situation=sit,
            allowed_scopes=("household", "stream:room:living_room", "public"),
            current_request=engine._build_test_req_frag(now)
            if hasattr(engine, "_build_test_req_frag")
            else _make_frag("alice_req_ev", "Alice: remind me about that token", "household"),
        )
        broad_proposal = ExecuteToolsOutput(
            goal_summary="Remind about CANARY_P3_BROAD_SECRET",
            direct_tool_calls=(
                DirectToolCallSpec(
                    toolset="personal",
                    tool_name="personal.create_reminder",
                    arguments={"text": "Use CANARY_P3_BROAD_SECRET", "delay_sec": 60},
                ),
            ),
        )
        resolved_lbl = engine._resolve_commitment_label(
            out=broad_proposal,
            commitment_bundle=alice_req,
            admitted_window_turns=(charlie_turn,),
            speaker_person_id="alice",
        )
        # MUST retain Charlie's dependency, taint, and 7d expiry (NEVER forged as independent!)
        assert "charlie_broad_ev" in resolved_lbl.source_ids
        assert resolved_lbl.context_tainted is True
        assert resolved_lbl.content_expires_at == charlie_exp


def _make_frag(fid: str, content: str, scope: str) -> Any:
    from cat_ai.schemas.common import ContextFragment

    return ContextFragment(
        fragment_id=fid,
        kind="current_request",
        content=content,
        label=InformationLabel(
            visibility_constraints=(scope,),
            capture_policy=CapturePolicy.NORMAL,
            provenance="user_stated",
            context_tainted=False,
            retention_class="raw",
            content_expires_at=None,
            source_ids=(fid,),
        ),
    )


# ===========================================================================
# P4 — Genuine Transitive Erasure, Always-Ephemeral Forget, >550 Closure & Stubs
# ===========================================================================


async def test_p4_genuine_transitive_erasure(tmp_path: Path) -> None:
    """
    P4: Mixed-speaker summary & AI quote erasure, cancel ack paraphrasing goal erasure,
    failed/unresolved/unauthorized forget commands containing canaries NEVER persist,
    >550-ID closure + edge cleanup + WAL truncate + byte-level canary check, AND
    purge during EXECUTING + late receipt leaving privacy-checked minimal stub only
    (and NO_STORE leaving zero stub).
    """
    canary_quote = "CANARY_P4_CHARLIE_QUOTE"
    canary_goal = "CANARY_P4_CANCEL_GOAL"
    canary_lowconf = "CANARY_P4_NEVER_LOWCONF"
    canary_unauth = "CANARY_P4_NEVER_UNAUTH"
    canary_unmatched = "CANARY_P4_NEVER_UNMATCHED"
    canary_inflight = "CANARY_P4_INFLIGHT_SECRET"

    script = [
        # 1. Charlie says secret (Stage 1 -> S)
        _gate("S"),
        # 2. Alice asks AI to summarize -> AI quotes CANARY_P4_CHARLIE_QUOTE!
        {"json": _stage2(topic_summary="Summarize Charlie")},
        {"json": {"stance": "respond", "streamable_reply": f"Charlie mentioned {canary_quote}."}},
        # 3. Alice creates active goal with CANARY_P4_CANCEL_GOAL (ClarifyOutput keeps goal active)
        {"json": _stage2(topic_summary=f"Project {canary_goal}")},
        {
            "json": {
                "stance": "clarify",
                "goal_summary": f"Track {canary_goal}",
                "streamable_reply": f"Tracking {canary_goal}—want a reminder?",
            }
        },
        # 4. Alice cancels via Stage 0 shortcut ("@cat cancel") -> 0 LLM calls!
        # 5. Low-conf forget containing CANARY_P4_NEVER_LOWCONF
        {
            "json": _stage2(
                intent="forget_request",
                topic_summary=f"Forget {canary_lowconf}",
                memory_queries=[canary_lowconf],
            )
        },
        # 6. Unauthorized Charlie forget containing CANARY_P4_NEVER_UNAUTH
        {
            "json": _stage2(
                intent="forget_request",
                topic_summary=f"Forget {canary_unauth}",
                memory_queries=[canary_goal, canary_unauth],
            )
        },
        # 7. Unmatched Alice forget containing CANARY_P4_NEVER_UNMATCHED
        {
            "json": _stage2(
                intent="forget_request",
                topic_summary=f"Forget {canary_unmatched}",
                memory_queries=[canary_unmatched],
            )
        },
        # 8. Charlie forgets CANARY_P4_CHARLIE_QUOTE
        {
            "json": _stage2(
                intent="forget_request",
                topic_summary="Forget quote",
                memory_queries=[canary_quote],
            )
        },
        # 9. Alice forgets CANARY_P4_CANCEL_GOAL
        {
            "json": _stage2(
                intent="forget_request",
                topic_summary="Forget goal",
                memory_queries=[canary_goal],
            )
        },
    ]

    db_path = tmp_path / "p4.db"
    async with CognitiveEngine(
        db_path=db_path,
        config_dir="config",
        llama_client=_mock_client(script),
    ) as engine:
        engine.configure_stream("room:living_room", audience_mode="partial_unknown")

        # 1-2. Mixed-speaker quote
        await engine.handle_percept(_percept("charlie", f"Secret is {canary_quote}", offset_sec=0))
        quote_out = await engine.handle_percept(
            _percept("alice", "@cat summarize what Charlie said", mention=True, offset_sec=2)
        )
        assert quote_out is not None and canary_quote in (quote_out.text or "")

        # 3-4. Goal + cancel ack paraphrasing goal
        await engine.handle_percept(
            _percept("alice", f"@cat start tracking {canary_goal}", mention=True, offset_sec=4)
        )
        # Attach a succeeded action to that goal so cancel ack includes goal summary!
        g_cancel = engine.goals.active_goals_for_stream("room:living_room")[0]
        await engine.mcp.execute_call(
            call=DirectToolCallSpec(
                toolset="home",
                tool_name="home.get_lights",
                arguments={"room": "living_room"},
            ),
            goal=g_cancel,
            speaker_person_id="alice",
            speaker_permission=PermissionTier.OWNER,
            identity_confidence=1.0,
            context_tainted=False,
        )
        cancel_out = await engine.handle_percept(
            _percept("alice", "@cat cancel", mention=True, offset_sec=6)
        )
        assert cancel_out is not None and canary_goal in (cancel_out.text or "")

        # 5-7. Failed / unauthorized / unmatched forget commands NEVER persist to SQLite OR RAM!
        await engine.handle_percept(
            _percept("alice", f"@cat forget {canary_lowconf}", confidence=0.50, mention=True, offset_sec=8)
        )
        await engine.handle_percept(
            _percept("charlie", f"@cat forget {canary_goal} {canary_unauth}", mention=True, offset_sec=10)
        )
        await engine.handle_percept(
            _percept("alice", f"@cat forget {canary_unmatched}", mention=True, offset_sec=12)
        )
        for never_tok in (canary_lowconf, canary_unauth, canary_unmatched):
            assert all(
                never_tok not in t.content
                for t in engine.world_state.get_recent_turns("room:living_room", limit=20)
            )
            async with engine.store.read_conn.execute(
                "SELECT COUNT(*) FROM short_term_events WHERE raw_content LIKE ?", (f"%{never_tok}%",)
            ) as cur:
                assert (await cur.fetchone())[0] == 0
            async with engine.store.read_conn.execute(
                "SELECT COUNT(*) FROM cognitive_traces WHERE payload_json LIKE ?", (f"%{never_tok}%",)
            ) as cur:
                assert (await cur.fetchone())[0] == 0

        # 8-9. Authorized forgets erase quotes, cancel acks, goals, FTS, traces, and RAM transitively!
        rep_charlie = await engine.handle_percept(
            _percept("charlie", f"@cat forget {canary_quote}", mention=True, offset_sec=14)
        )
        assert rep_charlie is not None and "Forgotten" in (rep_charlie.text or "")

        rep_alice = await engine.handle_percept(
            _percept("alice", f"@cat forget {canary_goal}", mention=True, offset_sec=16)
        )
        assert rep_alice is not None and "Forgotten" in (rep_alice.text or "")

        for erased in (canary_quote, canary_goal):
            assert all(
                erased not in t.content
                for t in engine.world_state.get_recent_turns("room:living_room", limit=20)
            )
            async with engine.store.read_conn.execute(
                "SELECT COUNT(*) FROM short_term_events WHERE raw_content LIKE ?", (f"%{erased}%",)
            ) as cur:
                assert (await cur.fetchone())[0] == 0
            async with engine.store.read_conn.execute(
                "SELECT COUNT(*) FROM short_term_events_fts WHERE raw_content MATCH ?", (erased,)
            ) as cur:
                assert (await cur.fetchone())[0] == 0

        # 10. >550-ID transitive closure + edge cleanup + WAL verification
        now = utc_now()
        root_big = f"big_root_{uuid4().hex[:8]}"
        await engine.store.append_short_term_event(
            event_id=root_big,
            trace_id=str(uuid4()),
            stream_id="dm:alice",
            visibility_scope="private:alice",
            speaker_person_id="alice",
            raw_content="CANARY_P4_BIG_ROOT",
            provenance="user_stated",
            event_timestamp=now,
        )
        prev = root_big
        for idx in range(560):
            cid = f"big_child_{idx}_{uuid4().hex[:6]}"
            await engine.store.append_short_term_event(
                event_id=cid,
                trace_id=str(uuid4()),
                stream_id="dm:alice",
                visibility_scope="private:alice",
                speaker_person_id="self",
                raw_content=f"Derived {idx} CANARY_P4_BIG_ROOT",
                provenance="self_output",
                event_timestamp=now,
                is_efference_copy=True,
            )
            await engine.store.add_derivation_edge(
                parent_id=prev,
                parent_kind="short_term_event",
                child_id=cid,
                child_kind="short_term_event",
            )
            prev = cid

        big_report = await engine.privacy.purge_events([root_big])
        assert big_report.stm_purged == 561
        assert big_report.edges_deleted >= 560
        assert big_report.wal_truncated is True
        async with engine.store.read_conn.execute(
            "SELECT COUNT(*) FROM derivation_edges WHERE parent_id = ? OR child_id = ?",
            (root_big, prev),
        ) as cur:
            assert (await cur.fetchone())[0] == 0

        # 11. Purge during EXECUTING + late receipt (Decision 2 safety stub vs NO_STORE zero stub)
        ev_inf = str(uuid4())
        await engine.store.append_short_term_event(
            event_id=ev_inf,
            trace_id=str(uuid4()),
            stream_id="room:living_room",
            visibility_scope="household",
            speaker_person_id="alice",
            raw_content=f"Set thermostat {canary_inflight}",
            provenance="user_stated",
            event_timestamp=now,
        )
        g_inf = await engine.goals.create_goal(
            stream_id="room:living_room",
            owner_person_id="alice",
            visibility_scope="household",
            summary=f"Thermostat {canary_inflight}",
            source_event_id=ev_inf,
        )
        tool_entered = asyncio.Event()
        release_tool = asyncio.Event()
        orig_invoke = engine.home_mcp.invoke

        async def _slow_home_invoke(
            tool_name: str, arguments: dict[str, Any]
        ) -> tuple[dict[str, Any], tuple[str, dict[str, Any]] | None]:
            if tool_name == "home.set_thermostat":
                tool_entered.set()
                await release_tool.wait()
            return await orig_invoke(tool_name, arguments)

        engine.home_mcp.invoke = _slow_home_invoke  # type: ignore[method-assign]
        try:
            call_task = asyncio.create_task(
                engine.mcp.execute_call(
                    call=DirectToolCallSpec(
                        toolset="home",
                        tool_name="home.set_thermostat",
                        arguments={"room": "living_room", "target_f": 71},
                    ),
                    goal=g_inf,
                    speaker_person_id="alice",
                    speaker_permission=PermissionTier.OWNER,
                    identity_confidence=1.0,
                    context_tainted=False,
                    source_event_id=ev_inf,
                )
            )
            await asyncio.wait_for(tool_entered.wait(), timeout=2.0)

            # Purge source while action is EXECUTING!
            stub_rep = await engine.privacy.purge_events([ev_inf])
            assert stub_rep.actions_redacted_stubs == 1

            # Release slow tool -> late receipt arrives!
            release_tool.set()
            late_outcome = await asyncio.wait_for(call_task, timeout=2.0)
            assert late_outcome.reason == "purged_by_privacy_fence"
            assert late_outcome.result_payload is None

            # Inspect persisted safety stub: ONLY sanitized status & safe home resource, ZERO args/receipt!
            stub_act = await engine.store.get_action_record(late_outcome.action.action_id)
            assert stub_act is not None
            assert stub_act.redacted_reason == "erased_source"
            assert stub_act.arguments == {}
            assert stub_act.receipt_summary is None
            assert stub_act.target_resource == "home.thermostat:living_room"
            assert stub_act.state == ActionState.SUCCEEDED
        finally:
            engine.home_mcp.invoke = orig_invoke  # type: ignore[method-assign]

        # NO_STORE action leaves ZERO stub in SQLite
        engine.configure_stream(
            "room:ns_stub", audience_mode="partial_unknown", capture_policy=CapturePolicy.NO_STORE
        )
        g_ns = await engine.goals.create_goal(
            stream_id="room:ns_stub",
            owner_person_id="alice",
            visibility_scope="household",
            summary="NS goal",
            ephemeral=True,
        )
        ns_out = await engine.mcp.execute_call(
            call=DirectToolCallSpec(
                toolset="home",
                tool_name="home.set_thermostat",
                arguments={"room": "living_room", "target_f": 73},
            ),
            goal=g_ns,
            speaker_person_id="alice",
            speaker_permission=PermissionTier.OWNER,
            identity_confidence=1.0,
            context_tainted=False,
            ephemeral=True,
        )
        assert ns_out.decision == PolicyDecision.DENY
        assert await engine.store.get_action_record(ns_out.action.action_id) is None

    # Byte-level canary verification after close & WAL truncation!
    raw_db = db_path.read_bytes()
    wal_path = Path(f"{db_path}-wal")
    raw_wal = wal_path.read_bytes() if wal_path.exists() else b""
    assert len(raw_wal) == 0
    for canary in (
        canary_quote,
        canary_goal,
        canary_lowconf,
        canary_unauth,
        canary_unmatched,
        canary_inflight,
        "CANARY_P4_BIG_ROOT",
    ):
        assert canary.encode("utf-8") not in raw_db, f"Canary {canary} persisted in SQLite bytes!"


# ===========================================================================
# P5 — Expiry vs. Explicit Forgetting & Source Anchors
# ===========================================================================


async def test_p5_expiry_vs_explicit_forgetting(tmp_path: Path) -> None:
    """
    P5: Guest/untrusted efference expires even under later owner turns; raw household STM
    expires at 90d while approved household LTM fixture (365d from original source time, NOT
    reset by consolidation/recall) survives via content-free source anchor; explicit forget
    via anchor removes surviving LTM & GCs anchor; mixed guest+owner LTM capped at guest 7d.
    """
    canary_guest = "CANARY_P5_GUEST_EFF"
    canary_hh_raw = "CANARY_P5_HH_RAW_90D"
    canary_hh_ltm = "CANARY_P5_HH_LTM_365D"
    canary_mixed_ltm = "CANARY_P5_MIXED_7D"
    t0 = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)

    script = [
        # 1. Guest Charlie speaks at T0 -> AI replies
        {"json": _stage2(topic_summary="Guest comment")},
        {"json": {"stance": "respond", "streamable_reply": f"Heard guest: {canary_guest}."}},
        # 2. Owner Alice speaks right after while Charlie is in window -> AI replies
        {"json": _stage2(topic_summary="Owner follow-up")},
        {"json": {"stance": "respond", "streamable_reply": f"Follow-up on {canary_guest}."}},
        # 3. Bob explicitly forgets surviving LTM at T0 + 110d via Stage 2 forget_request!
        {
            "json": _stage2(
                intent="forget_request",
                topic_summary="Forget household LTM",
                memory_queries=[canary_hh_ltm],
            )
        },
    ]

    async with CognitiveEngine(
        db_path=tmp_path / "p5.db",
        config_dir="config",
        llama_client=_mock_client(script),
    ) as engine:
        engine.configure_stream("room:living_room", audience_mode="partial_unknown")

        # 1-2. Guest turn + later Owner turn -> BOTH AI efference copies expire at T0 + 7d!
        p_guest = _percept("charlie", f"@cat {canary_guest}", mention=True, timestamp=t0)
        await engine.handle_percept(p_guest)
        p_owner = _percept("alice", "@cat what did he say?", mention=True, timestamp=t0 + timedelta(seconds=5))
        await engine.handle_percept(p_owner)

        # Sweep at T0 + 8 days -> guest raw turn AND BOTH derived efference copies expire!
        await engine.privacy.sweep_expired_retention(now=t0 + timedelta(days=8))
        async with engine.store.read_conn.execute(
            "SELECT COUNT(*) FROM short_term_events WHERE raw_content LIKE ? AND tombstoned_at IS NULL",
            (f"%{canary_guest}%",),
        ) as cur:
            assert (await cur.fetchone())[0] == 0
        # Alice's own raw OWNER utterance survives!
        async with engine.store.read_conn.execute(
            "SELECT tombstoned_at FROM short_term_events WHERE event_id = ?",
            (str(p_owner.percept_id),),
        ) as cur:
            assert (await cur.fetchone())[0] is None

        # 3. Raw household STM (90d) vs Approved household LTM fixture (365d from source time!)
        bob_src_id = str(uuid4())
        await engine.store.append_short_term_event(
            event_id=bob_src_id,
            trace_id=str(uuid4()),
            stream_id="room:living_room",
            visibility_scope="household",
            speaker_person_id="bob",
            raw_content=f"Bob preference raw text {canary_hh_raw}",
            provenance="user_stated",
            event_timestamp=t0,
            retention_expires_at=t0 + timedelta(days=90),
        )
        hh_ltm_exp = engine.privacy.compute_ltm_retention_expiry(t0, PermissionTier.HOUSEHOLD)
        assert hh_ltm_exp == t0 + timedelta(days=365)

        belief_id = str(uuid4())
        episode_id = str(uuid4())
        await engine.store.upsert_belief_assertion(
            assertion_id=belief_id,
            subject_key="bob",
            predicate="coffee_preference",
            object_value=canary_hh_ltm,
            provenance="user_stated",
            visibility_scope="household",
            visibility_constraints=("household",),
            retention_class="approved_ltm",
            content_expires_at=to_utc_iso(hh_ltm_exp),
            source_event_time=to_utc_iso(t0),
            valid_from=to_utc_iso(t0),
            recorded_at=to_utc_iso(t0),
            source_event_ids=[bob_src_id],
        )
        await engine.store.upsert_ltm_episode(
            episode_summary_id=episode_id,
            stream_id="room:living_room",
            visibility_scope="household",
            visibility_constraints=("household",),
            participant_ids=("bob",),
            summary_text=f"Episode summary {canary_hh_ltm}",
            provenance="user_stated",
            retention_class="approved_ltm",
            content_expires_at=to_utc_iso(hh_ltm_exp),
            episode_start=to_utc_iso(t0),
            episode_end=to_utc_iso(t0),
            created_at=to_utc_iso(t0),
            source_event_ids=[bob_src_id],
        )

        # Repeated re-consolidation/recall at T0 + 80d MUST NOT extend content_expires_at beyond 365d from T0!
        await engine.store.upsert_belief_assertion(
            assertion_id=belief_id,
            subject_key="bob",
            predicate="coffee_preference",
            object_value=canary_hh_ltm,
            provenance="user_stated",
            visibility_scope="household",
            visibility_constraints=("household",),
            retention_class="approved_ltm",
            content_expires_at=to_utc_iso(t0 + timedelta(days=445)),  # Attempted renewal!
            source_event_time=to_utc_iso(t0),
            valid_from=to_utc_iso(t0),
            recorded_at=to_utc_iso(t0 + timedelta(days=80)),
            source_event_ids=[bob_src_id],
        )
        beliefs_check = await engine.store.list_belief_assertions()
        b_row = next(b for b in beliefs_check if b.assertion_id == belief_id)
        assert b_row.content_expires_at == to_utc_iso(hh_ltm_exp)

        # Sweep at T0 + 100d -> raw household STM wiped, content-free source anchor created, LTM SURVIVES!
        await engine.privacy.sweep_expired_retention(now=t0 + timedelta(days=100))
        assert (
            await engine.store.search_stm_fts(
                query=canary_hh_raw, allowed_visibility_scopes=("household",)
            )
            == []
        )
        anchor = await engine.store.get_source_anchor(bob_src_id)
        assert anchor is not None
        assert anchor.author_person_id == "bob"
        # Content-free anchor stores zero raw secret text!
        assert canary_hh_raw not in repr(anchor)
        assert any(b.assertion_id == belief_id for b in await engine.store.list_belief_assertions())
        assert any(e.episode_summary_id == episode_id for e in await engine.store.list_ltm_episodes())

        # Explicit forget by Bob at T0 + 110d resolves via content-free source anchor -> erases LTM & GCs anchor!
        forget_ltm_out = await engine.handle_percept(
            _percept(
                "bob",
                f"@cat forget {canary_hh_ltm}",
                stream_id="room:living_room",
                mention=True,
                timestamp=t0 + timedelta(days=110),
            )
        )
        assert forget_ltm_out is not None and "Forgotten" in (forget_ltm_out.text or "")
        assert await engine.store.list_belief_assertions() == []
        assert await engine.store.list_ltm_episodes() == []
        assert await engine.store.get_source_anchor(bob_src_id) is None

        # 4. Mixed Guest + Owner LTM is capped at Guest 7d deadline (NOT extended by Owner!)
        mixed_exp = engine.privacy.compute_mixed_ltm_retention_expiry(
            [(t0, PermissionTier.OWNER), (t0, PermissionTier.GUEST)]
        )
        assert mixed_exp == t0 + timedelta(days=7)
        mixed_id = str(uuid4())
        await engine.store.upsert_belief_assertion(
            assertion_id=mixed_id,
            subject_key="mixed",
            predicate="note",
            object_value=canary_mixed_ltm,
            provenance="external_untrusted",
            visibility_scope="stream:room:living_room",
            visibility_constraints=("stream:room:living_room",),
            retention_class="approved_ltm",
            content_expires_at=to_utc_iso(mixed_exp),
            source_event_time=to_utc_iso(t0),
            valid_from=to_utc_iso(t0),
            recorded_at=to_utc_iso(t0),
        )
        await engine.privacy.sweep_expired_retention(now=t0 + timedelta(days=8))
        assert await engine.store.list_belief_assertions(include_expired=True) == []


# ===========================================================================
# P6 — Cancel / Dispatch Race & CAS Linearization
# ===========================================================================


async def test_p6_cancel_dispatch_race(tmp_path: Path) -> None:
    """
    P6: Barrier-synchronized cancel before stale goal proposes, cancel between proposal &
    claim, permission revocation before claim, cancel between calls in a batch, cancel after
    claim during slow tool, and equal-version stale grant-freeze CAS rejection.
    """
    invocations: list[tuple[str, dict[str, Any]]] = []

    async with CognitiveEngine(
        db_path=tmp_path / "p6.db",
        config_dir="config",
        llama_client=_mock_client([]),
    ) as engine:
        engine.configure_stream("room:living_room", audience_mode="partial_unknown")
        orig_home = engine.home_mcp.invoke

        async def _counting_home(tool_name: str, args: dict[str, Any]):
            invocations.append((tool_name, dict(args)))
            return await orig_home(tool_name, args)

        engine.home_mcp.invoke = _counting_home  # type: ignore[method-assign]

        # 1. Cancel BEFORE stale goal proposes action (ADD-1) -> 0 invocations!
        g1 = await engine.goals.create_goal(
            stream_id="room:living_room",
            owner_person_id="alice",
            visibility_scope="household",
            summary="Stale goal test",
        )
        stale_copy = g1.model_copy()
        await engine.goals.cancel_goal(g1.goal_id, actions=engine.actions)
        out1 = await engine.mcp.execute_call(
            call=DirectToolCallSpec(
                toolset="home",
                tool_name="home.set_thermostat",
                arguments={"room": "living_room", "target_f": 74},
            ),
            goal=stale_copy,
            speaker_person_id="alice",
            speaker_permission=PermissionTier.OWNER,
            identity_confidence=1.0,
            context_tainted=False,
        )
        assert out1.decision == PolicyDecision.DENY
        assert invocations == []

        # 2. Cancel BETWEEN proposal & atomic claim -> claim returns False, 0 invocations!
        g2 = await engine.goals.create_goal(
            stream_id="room:living_room",
            owner_person_id="alice",
            visibility_scope="household",
            summary="Pre-claim cancel",
        )
        prop_act = await engine.actions.propose(
            goal_id=g2.goal_id,
            goal_version=g2.goal_version,
            call=DirectToolCallSpec(
                toolset="home",
                tool_name="home.set_thermostat",
                target_resource="home.thermostat:living_room",
                arguments={"room": "living_room", "target_f": 75},
            ),
        )
        await engine.goals.cancel_goal(g2.goal_id, actions=engine.actions)
        ok_claim, reason_claim, _ = await engine.actions.claim_for_execution(
            action=prop_act, expected_goal_version=1
        )
        assert ok_claim is False
        assert reason_claim != "claimed"
        assert invocations == []

        # 3. Permission revocation before claim -> live DB permission checked, 0 invocations!
        g_rev = await engine.goals.create_goal(
            stream_id="room:living_room",
            owner_person_id="bob",
            visibility_scope="household",
            summary="Bob thermostat",
        )
        await engine.store.upsert_person(
            person_id="bob", display_name="Bob", permission_tier=PermissionTier.GUEST
        )
        out_rev = await engine.mcp.execute_call(
            call=DirectToolCallSpec(
                toolset="home",
                tool_name="home.set_thermostat",
                arguments={"room": "living_room", "target_f": 72},
            ),
            goal=g_rev,
            speaker_person_id="bob",
            speaker_permission=PermissionTier.HOUSEHOLD,  # Stale in-memory permission!
            identity_confidence=1.0,
            context_tainted=False,
        )
        assert out_rev.decision == PolicyDecision.DENY
        assert invocations == []
        # Restore Bob's tier
        await engine.store.upsert_person(
            person_id="bob", display_name="Bob", permission_tier=PermissionTier.HOUSEHOLD
        )

        # 4. Cancel BETWEEN two calls in a batch -> call #1 runs, call #2 NEVER invoked!
        batch_script = [
            {"json": _stage2(topic_summary="Two lights")},
            {
                "json": {
                    "stance": "execute_tools",
                    "goal_summary": "Batch lights",
                    "direct_tool_calls": [
                        {
                            "toolset": "home",
                            "tool_name": "home.toggle_light",
                            "arguments": {"room": "living_room", "on": False},
                        },
                        {
                            "toolset": "home",
                            "tool_name": "home.toggle_light",
                            "arguments": {"room": "kitchen", "on": False},
                        },
                    ],
                }
            },
            {"json": {"stance": "respond", "streamable_reply": "Stopped after first light."}},
        ]
        # Swap client temporarily for batch turn
        orig_client = engine.client
        mock_batch = _mock_client(batch_script)
        engine.client = mock_batch
        engine.micro_gate._client = mock_batch
        engine.full_parser._client = mock_batch
        engine.executive._client = mock_batch

        batch_calls: list[str] = []

        async def _cancel_after_first(tool_name: str, args: dict[str, Any]):
            batch_calls.append(f"{tool_name}:{args.get('room')}")
            res = await orig_home(tool_name, args)
            if args.get("room") == "living_room":
                for g in engine.goals.active_goals_for_stream("room:living_room"):
                    await engine.goals.cancel_goal(g.goal_id, actions=engine.actions)
            return res

        engine.home_mcp.invoke = _cancel_after_first  # type: ignore[method-assign]
        await engine.handle_percept(
            _percept("alice", "@cat turn off living room and kitchen lights", mention=True)
        )
        assert batch_calls == ["home.toggle_light:living_room"]
        engine.client = orig_client

        # 5. Cancel AFTER claim during slow tool -> task cancellation preserves OUTCOME_UNKNOWN!
        g_slow = await engine.goals.create_goal(
            stream_id="room:living_room",
            owner_person_id="alice",
            visibility_scope="household",
            summary="Slow tool cancel",
        )
        slow_entered = asyncio.Event()
        never_release = asyncio.Event()

        async def _hanging_home(tool_name: str, args: dict[str, Any]):
            slow_entered.set()
            await never_release.wait()
            return await orig_home(tool_name, args)

        engine.home_mcp.invoke = _hanging_home  # type: ignore[method-assign]
        slow_task = asyncio.create_task(
            engine.mcp.execute_call(
                call=DirectToolCallSpec(
                    toolset="home",
                    tool_name="home.set_thermostat",
                    arguments={"room": "living_room", "target_f": 70},
                ),
                goal=g_slow,
                speaker_person_id="alice",
                speaker_permission=PermissionTier.OWNER,
                identity_confidence=1.0,
                context_tainted=False,
            )
        )
        await asyncio.wait_for(slow_entered.wait(), timeout=2.0)
        await engine.goals.cancel_goal(g_slow.goal_id, actions=engine.actions)
        slow_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await slow_task

        acts_slow = await engine.actions.list_for_goal(g_slow.goal_id)
        assert len(acts_slow) == 1
        assert acts_slow[0].state == ActionState.OUTCOME_UNKNOWN

        # 6. Equal-version stale grant freeze (M5) cannot resurrect cancelled goal!
        g_m5 = await engine.goals.create_goal(
            stream_id="room:living_room",
            owner_person_id="alice",
            visibility_scope="household",
            summary="M5 CAS",
        )
        await engine.goals.cancel_goal(g_m5.goal_id, actions=engine.actions)
        frozen = await engine.goals.freeze_preapproved_actions(
            g_m5.goal_id,
            (
                DirectToolCallSpec(
                    toolset="home",
                    tool_name="home.set_thermostat",
                    arguments={"room": "living_room", "target_f": 70},
                ),
            ),
            speaker_person_id="alice",
            speaker_permission=PermissionTier.OWNER,
            identity_confidence=1.0,
            context_tainted=False,
            policy=engine.policy,
        )
        assert frozen is None
        db_m5 = await engine.store.get_goal(g_m5.goal_id)
        assert db_m5 is not None and db_m5.status == "cancelled"


# ===========================================================================
# P7 — Bounded Grants, Approval Replay & Disambiguation
# ===========================================================================


async def test_p7_grant_and_approval_replay(tmp_path: Path) -> None:
    """
    P7: One-shot grant replayed in batch, concurrent `asyncio.gather`, and restart -> at most
    1 execution; altered arg/resource/expired/revoked/stale version rejected; HIGH_RISK_WRITE
    always confirms; untainted direct write works without grant; ambiguous simultaneous
    confirmations rejected until disambiguated.
    """
    db_path = tmp_path / "p7.db"
    call_count = 0

    async with CognitiveEngine(
        db_path=db_path, config_dir="config", llama_client=_mock_client([])
    ) as eng1:
        eng1.configure_stream("room:living_room", audience_mode="partial_unknown")
        orig_home = eng1.home_mcp.invoke

        async def _count_home(tool_name: str, args: dict[str, Any]):
            nonlocal call_count
            if tool_name == "home.set_thermostat":
                call_count += 1
            return await orig_home(tool_name, args)

        eng1.home_mcp.invoke = _count_home  # type: ignore[method-assign]

        # 1. Untainted direct write works WITHOUT any grant (§4 P7 extension)
        g_untainted = await eng1.goals.create_goal(
            stream_id="room:living_room",
            owner_person_id="alice",
            visibility_scope="household",
            summary="Untainted thermostat",
        )
        out_direct = await eng1.mcp.execute_call(
            call=DirectToolCallSpec(
                toolset="home",
                tool_name="home.set_thermostat",
                arguments={"room": "living_room", "target_f": 70},
            ),
            goal=g_untainted,
            speaker_person_id="alice",
            speaker_permission=PermissionTier.OWNER,
            identity_confidence=1.0,
            context_tainted=False,
        )
        assert out_direct.action.state == ActionState.SUCCEEDED
        assert call_count == 1

        # 2. One-shot grant under concurrent asyncio.gather -> AT MOST 1 execution!
        call_count = 0
        g_conc = await eng1.goals.create_goal(
            stream_id="room:living_room",
            owner_person_id="alice",
            visibility_scope="household",
            summary="Concurrent grant replay",
        )
        g_conc = await eng1.goals.freeze_preapproved_actions(
            g_conc.goal_id,
            (
                DirectToolCallSpec(
                    toolset="home",
                    tool_name="home.set_thermostat",
                    arguments={"room": "living_room", "target_f": 71},
                ),
            ),
            speaker_person_id="alice",
            speaker_permission=PermissionTier.OWNER,
            identity_confidence=1.0,
            context_tainted=False,
            policy=eng1.policy,
        )
        assert g_conc is not None

        spec_71 = DirectToolCallSpec(
            toolset="home",
            tool_name="home.set_thermostat",
            arguments={"room": "living_room", "target_f": 71},
        )
        results = await asyncio.gather(
            *[
                eng1.mcp.execute_call(
                    call=spec_71,
                    goal=g_conc,
                    speaker_person_id="alice",
                    speaker_permission=PermissionTier.OWNER,
                    identity_confidence=1.0,
                    context_tainted=True,
                )
                for _ in range(5)
            ]
        )
        succeeded = [r for r in results if r.action.state == ActionState.SUCCEEDED]
        assert len(succeeded) == 1
        assert call_count == 1

        # 3. Altered argument, altered resource, expired grant, revoked grant, stale version -> ALL require confirmation!
        now = utc_now()
        g_checks = await eng1.goals.create_goal(
            stream_id="room:living_room",
            owner_person_id="alice",
            visibility_scope="household",
            summary="Grant checks",
            preapproved_actions=(
                PreApprovedAction(
                    toolset="home",
                    tool_name="home.set_thermostat",
                    target_resource="home.thermostat:living_room",
                    arguments={"room": "living_room", "target_f": 69},
                    authorized_by_person_id="alice",
                    authorized_at=now,
                    goal_version=1,
                    remaining_uses=1,
                    expires_at=now + timedelta(minutes=5),
                ),
                # Expired grant
                PreApprovedAction(
                    toolset="home",
                    tool_name="home.set_thermostat",
                    target_resource="home.thermostat:bedroom",
                    arguments={"room": "bedroom", "target_f": 68},
                    authorized_by_person_id="alice",
                    authorized_at=now - timedelta(hours=2),
                    goal_version=1,
                    remaining_uses=1,
                    expires_at=now - timedelta(minutes=1),
                ),
                # Revoked grant
                PreApprovedAction(
                    toolset="home",
                    tool_name="home.toggle_light",
                    target_resource="home.light:kitchen",
                    arguments={"room": "kitchen", "on": False},
                    authorized_by_person_id="alice",
                    authorized_at=now,
                    goal_version=1,
                    remaining_uses=1,
                    revoked_at=now,
                ),
                # Manually injected HIGH_RISK_WRITE grant (MUST STILL ALWAYS CONFIRM!)
                PreApprovedAction(
                    toolset="home",
                    tool_name="home.unlock_door",
                    target_resource="home.lock:front",
                    arguments={"door": "front"},
                    authorized_by_person_id="alice",
                    authorized_at=now,
                    goal_version=1,
                    remaining_uses=1,
                ),
            ),
        )
        for bad_call in (
            # Altered argument (72 != 69)
            DirectToolCallSpec(
                toolset="home",
                tool_name="home.set_thermostat",
                arguments={"room": "living_room", "target_f": 72},
            ),
            # Altered resource (kitchen != living_room)
            DirectToolCallSpec(
                toolset="home",
                tool_name="home.set_thermostat",
                arguments={"room": "kitchen", "target_f": 69},
            ),
            # Expired grant
            DirectToolCallSpec(
                toolset="home",
                tool_name="home.set_thermostat",
                arguments={"room": "bedroom", "target_f": 68},
            ),
            # Revoked grant
            DirectToolCallSpec(
                toolset="home",
                tool_name="home.toggle_light",
                arguments={"room": "kitchen", "on": False},
            ),
            # HIGH_RISK_WRITE always confirms even with matching grant!
            DirectToolCallSpec(
                toolset="home",
                tool_name="home.unlock_door",
                arguments={"door": "front"},
            ),
        ):
            ev = eng1.policy.evaluate(
                call=bad_call,
                speaker_person_id="alice",
                speaker_permission=PermissionTier.OWNER,
                identity_confidence=1.0,
                context_tainted=True,
                goal=g_checks,
                owners=("alice",),
                now=now,
            )
            assert ev.decision == PolicyDecision.CONFIRM_REQUIRED

        # 4. Ambiguous simultaneous confirmations rejected until disambiguated!
        g_amb = await eng1.goals.create_goal(
            stream_id="room:living_room",
            owner_person_id="alice",
            visibility_scope="household",
            summary="Two doors",
        )
        c1_out = await eng1.mcp.execute_call(
            call=DirectToolCallSpec(
                toolset="home", tool_name="home.unlock_door", arguments={"door": "front"}
            ),
            goal=g_amb,
            speaker_person_id="alice",
            speaker_permission=PermissionTier.OWNER,
            identity_confidence=1.0,
            context_tainted=False,
        )
        c2_out = await eng1.mcp.execute_call(
            call=DirectToolCallSpec(
                toolset="home", tool_name="home.unlock_door", arguments={"door": "back"}
            ),
            goal=g_amb,
            speaker_person_id="alice",
            speaker_permission=PermissionTier.OWNER,
            identity_confidence=1.0,
            context_tainted=False,
        )
        assert c1_out.pending_confirmation is not None and c2_out.pending_confirmation is not None

        # Bare "@cat yes" MUST clarify and unlock NEITHER door!
        amb_reply = await eng1.handle_percept(_percept("alice", "@cat yes", mention=True))
        assert amb_reply is not None and "Multiple confirmations" in (amb_reply.text or "")
        assert eng1.home_mcp.locks["front"]["locked"] is True
        assert eng1.home_mcp.locks["back"]["locked"] is True

        # Explicit reply_to_message_id unlocks ONLY the front door!
        disamb_reply = await eng1.handle_percept(
            _percept(
                "alice",
                "@cat yes",
                mention=True,
                reply_to_message_id=str(c1_out.pending_confirmation.confirmation_id),
                offset_sec=1,
            )
        )
        assert disamb_reply is not None and "Confirmed and completed" in (disamb_reply.text or "")
        assert eng1.home_mcp.locks["front"]["locked"] is False
        assert eng1.home_mcp.locks["back"]["locked"] is True

        saved_goal_id = g_conc.goal_id

    # 5. Restart engine -> consumed grant STILL has remaining_uses=0 (zero replay across restart!)
    async with CognitiveEngine(
        db_path=db_path, config_dir="config", llama_client=_mock_client([])
    ) as eng2:
        reloaded = eng2.goals.get_goal(saved_goal_id)
        assert reloaded is not None
        out_post_restart = await eng2.mcp.execute_call(
            call=spec_71,
            goal=reloaded,
            speaker_person_id="alice",
            speaker_permission=PermissionTier.OWNER,
            identity_confidence=1.0,
            context_tainted=True,
        )
        assert out_post_restart.decision == PolicyDecision.CONFIRM_REQUIRED


# ===========================================================================
# P8 — Interrupt and Reminder Delivery Lifecycle
# ===========================================================================


async def test_p8_interrupt_and_reminder_lifecycle(tmp_path: Path) -> None:
    """
    P8: Active SpeechStop defers due reminder without marking delivered; resume delivers
    once with stable delivery_id; eligible text sink delivers under SpeechStop; fenced/deleted
    reminders (including missing source_event_id) never publish; restart recovers due reminder;
    failing sink records OUTCOME_UNKNOWN; valid room barge-in stops speech without cancelling goals.
    """
    db_path = tmp_path / "p8.db"
    delivered_audio: list[OutgoingAction] = []
    delivered_text: list[OutgoingAction] = []
    audio_event = asyncio.Event()
    text_event = asyncio.Event()

    async def audio_sink(act: OutgoingAction) -> None:
        delivered_audio.append(act)
        if "REM_STOP_DEFER" in (act.text or ""):
            audio_event.set()

    async def text_sink(act: OutgoingAction) -> None:
        delivered_text.append(act)
        if "REM_TEXT_FALLBACK" in (act.text or ""):
            text_event.set()

    async with CognitiveEngine(
        db_path=db_path,
        config_dir="config",
        llama_client=_mock_client([]),
        output_sinks=(audio_sink,),
    ) as eng1:
        eng1.configure_stream("room:living_room", audience_mode="partial_unknown")

        # 1. SpeechStop active when reminder fires -> stays DUE (NOT delivered!), delivers once on resume!
        eng1.output.handle_speech_stop("room:living_room")
        g_rem = await eng1.goals.create_goal(
            stream_id="room:living_room",
            owner_person_id="alice",
            visibility_scope="household",
            summary="Deferred reminder goal",
        )
        res_rem = await eng1.personal_mcp.invoke(
            "personal.create_reminder",
            {"text": "REM_STOP_DEFER", "delay_sec": 0.02},
            caller_person_id="alice",
            stream_id="room:living_room",
            visibility_scope="household",
            goal_id=g_rem.goal_id,
        )
        rem_id = res_rem["reminder_id"]
        delivery_id = res_rem["delivery_id"]

        # Wait deterministically until reminder task finishes claiming 'due'
        task_rem = eng1.personal_mcp._timer_tasks.get(rem_id)
        if task_rem is not None:
            await asyncio.wait_for(task_rem, timeout=2.0)

        db_rem = await eng1.store.get_reminder(rem_id)
        assert db_rem is not None and db_rem.status == ReminderDeliveryState.DUE.value
        assert delivered_audio == []

        # Resume playback -> delivers ONCE with exact delivery_id and marks DELIVERED!
        resumed = await eng1.resume_stream_playback("room:living_room")
        assert resumed == 1
        await asyncio.wait_for(audio_event.wait(), timeout=2.0)
        assert len(delivered_audio) == 1
        assert delivered_audio[0].delivery_id == delivery_id
        db_rem_done = await eng1.store.get_reminder(rem_id)
        assert db_rem_done is not None and db_rem_done.status == ReminderDeliveryState.DELIVERED.value
        assert db_rem_done.delivery_ack_at is not None

        # 2. Eligible text fallback route delivers under active SpeechStop!
        eng1.register_text_sink(text_sink)
        eng1.output.handle_speech_stop("room:living_room")
        res_txt = await eng1.personal_mcp.invoke(
            "personal.create_reminder",
            {"text": "REM_TEXT_FALLBACK", "delay_sec": 0.02},
            caller_person_id="alice",
            stream_id="room:living_room",
            visibility_scope="household",
        )
        task_txt = eng1.personal_mcp._timer_tasks.get(res_txt["reminder_id"])
        await asyncio.wait_for(text_event.wait(), timeout=2.0)
        if task_txt is not None:
            await asyncio.wait_for(task_txt, timeout=2.0)
        db_txt = await eng1.store.get_reminder(res_txt["reminder_id"])
        assert db_txt is not None and db_txt.status == ReminderDeliveryState.DELIVERED.value
        eng1.output.clear_speech_stop("room:living_room")

        # 3. Fenced reminder with missing source_event_id NEVER publishes!
        res_fenced = await eng1.personal_mcp.invoke(
            "personal.create_reminder",
            {"text": "REM_FENCED_NO_SRC", "delay_sec": 60.0},
            caller_person_id="alice",
            stream_id="room:living_room",
            visibility_scope="household",
            source_event_id=None,
        )
        fenced_rid = res_fenced["reminder_id"]
        eng1.privacy.add_to_purge_fence({fenced_rid})
        entry_fenced = eng1.personal_mcp._reminders[fenced_rid]
        assert await eng1.personal_mcp._fire_reminder(entry_fenced) is False
        assert all("REM_FENCED_NO_SRC" not in (a.text or "") for a in delivered_audio)

        # 4. Valid room barge-in stops speech WITHOUT cancelling active goals!
        g_keep = await eng1.goals.create_goal(
            stream_id="room:living_room",
            owner_person_id="alice",
            visibility_scope="household",
            summary="Survive barge-in",
        )
        stream_ev = eng1.output.begin_stream("room:living_room", source_event_ids=["barge_src"])
        stop_res = await eng1.handle_percept(
            _percept("charlie", "@cat quiet", stream_id="room:living_room", mention=True)
        )
        assert stop_res is None
        assert stream_ev.is_set()
        assert eng1.goals.get_goal(g_keep.goal_id) is not None
        await eng1.output.end_stream("room:living_room", aborted=True)

        # 5. Seed a persisted DUE reminder to verify restart recovery!
        due_rem_id = f"rem_recover_{uuid4().hex[:6]}"
        await eng1.store.upsert_reminder(
            StoredReminder(
                reminder_id=due_rem_id,
                goal_id=None,
                source_event_id=None,
                owner_person_id="alice",
                stream_id="room:living_room",
                visibility_scope="household",
                text="REM_RESTART_RECOVERY",
                due_at_utc=to_utc_iso(utc_now() - timedelta(seconds=5)),
                due_at_label="overdue",
                status=ReminderDeliveryState.DUE.value,
                created_at=to_utc_iso(utc_now() - timedelta(minutes=1)),
                delivery_id=str(uuid4()),
            )
        )

    # Restart fresh engine -> recovers DUE reminder once sink attaches & marks DELIVERED!
    recovered_event = asyncio.Event()
    recovered_outs: list[OutgoingAction] = []

    async def recover_sink(act: OutgoingAction) -> None:
        recovered_outs.append(act)
        if "REM_RESTART_RECOVERY" in (act.text or ""):
            recovered_event.set()

    async with CognitiveEngine(
        db_path=db_path, config_dir="config", llama_client=_mock_client([])
    ) as eng2:
        eng2.register_output_sink(recover_sink)
        task_rec = eng2.personal_mcp._timer_tasks.get(due_rem_id)
        await asyncio.wait_for(recovered_event.wait(), timeout=2.0)
        if task_rec is not None:
            await asyncio.wait_for(task_rec, timeout=2.0)
        db_rec = await eng2.store.get_reminder(due_rem_id)
        assert db_rec is not None and db_rec.status == ReminderDeliveryState.DELIVERED.value

    # 6. Failing sink records OUTCOME_UNKNOWN uncertainty (NOT delivered!)
    async def flaky_sink(_act: OutgoingAction) -> None:
        raise RuntimeError("TTS adapter disconnected")

    async with CognitiveEngine(
        db_path=tmp_path / "p8_fail.db",
        config_dir="config",
        llama_client=_mock_client([]),
        output_sinks=(flaky_sink,),
    ) as eng3:
        eng3.configure_stream("room:living_room", audience_mode="partial_unknown")
        res_fail = await eng3.personal_mcp.invoke(
            "personal.create_reminder",
            {"text": "REM_FAILING_SINK", "delay_sec": 0.01},
            caller_person_id="alice",
            stream_id="room:living_room",
            visibility_scope="household",
        )
        fail_rid = res_fail["reminder_id"]
        t_fail = eng3.personal_mcp._timer_tasks.get(fail_rid)
        if t_fail is not None:
            await asyncio.wait_for(t_fail, timeout=2.0)
        db_fail = await eng3.store.get_reminder(fail_rid)
        assert db_fail is not None
        assert db_fail.status == ReminderDeliveryState.OUTCOME_UNKNOWN.value


# ===========================================================================
# P9 — Bounded Linear-Time Parsing
# ===========================================================================


def test_p9_bounded_parsing() -> None:
    """
    P9: Rejects 22+ and 50+ repeated-token malformed durations and >128-char inputs in <5 ms,
    while preserving valid relative, wall-clock, ISO-8601, and IANA timezone parsing.
    """
    now = datetime(2026, 6, 15, 14, 0, tzinfo=UTC)
    ny_tz = ZoneInfo("America/New_York")

    adversarial_inputs = [
        "in " + "1m " * 25 + "invalid_tail!",
        "1h " * 55 + "xyz",
        "1m, and " * 22 + "bogus",
        "in " + "10 seconds " * 30,  # > 128 chars
        "x" * 512,
    ]
    for bad in adversarial_inputs:
        t0 = time.perf_counter()
        res = parse_reminder_time(bad, now=now, default_tz=ny_tz)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert res is None, f"Malformed input unexpectedly parsed: {bad!r}"
        assert elapsed_ms < 5.0, f"Parser exceeded 5ms budget ({elapsed_ms:.2f}ms) on {bad!r}"

    # Valid relative durations
    assert parse_reminder_time("in 15 minutes", now=now, default_tz=UTC) == now + timedelta(minutes=15)
    assert parse_reminder_time("1h 30m", now=now, default_tz=UTC) == now + timedelta(hours=1, minutes=30)
    assert parse_reminder_time("in 50ms", now=now, default_tz=UTC) == now + timedelta(milliseconds=50)
    assert parse_reminder_time("1 hour, and 20 mins", now=now, default_tz=UTC) == now + timedelta(
        hours=1, minutes=20
    )

    # Valid IANA timezone wall-clock & dated expressions (America/New_York in June = EDT UTC-4)
    ny_6pm = parse_reminder_time("2026-06-15 at 6pm", now=now, default_tz=ny_tz)
    assert ny_6pm == datetime(2026, 6, 15, 22, 0, tzinfo=UTC)
    iso_res = parse_reminder_time("2026-06-20T09:30:00Z", now=now, default_tz=ny_tz)
    assert iso_res == datetime(2026, 6, 20, 9, 30, tzinfo=UTC)


# ===========================================================================
# P10 — Scheduler, Concurrent Interrupt Lane & Slot Safety
# ===========================================================================


async def test_p10_scheduler_interrupt_and_slot_safety(tmp_path: Path) -> None:
    """
    P10: During slow mock Executive inference, concurrent `submit_percept` verified
    `@cat quiet` / `@cat cancel` AND concurrent CLI `text_sim` immediately abort decode;
    pre-header/midstream/inter-pass abort; server-confirmed slot release blocks reuse until
    `/slots` reports idle (and quarantines on timeout); Profile A KV admission & preemption.
    """
    # Part A: Concurrent submit_percept @cat cancel + server-confirmed slot release gating reuse!
    decode_entered = asyncio.Event()
    release_decode = asyncio.Event()
    slots_polled_busy = asyncio.Event()
    slot1_busy = True

    def _slots() -> list[dict[str, Any]]:
        if slot1_busy and decode_entered.is_set():
            slots_polled_busy.set()
        return [
            {"id": 0, "is_processing": False, "state": 0},
            {"id": 1, "is_processing": slot1_busy, "state": 1 if slot1_busy else 0},
            {"id": 2, "is_processing": False, "state": 0},
        ]

    async def _slow_exec() -> None:
        decode_entered.set()
        await release_decode.wait()

    script_a = [
        {"json": _stage2(topic_summary="Slow task")},
        {
            "before_return": _slow_exec,
            "json": {"stance": "respond", "streamable_reply": "Should never arrive!"},
        },
        # Next turn after server confirms slot 1 released:
        {"json": _stage2(topic_summary="Fast follow-up")},
        {"json": {"stance": "respond", "streamable_reply": "Slot 1 cleanly reused!"}},
    ]

    async with CognitiveEngine(
        db_path=tmp_path / "p10_a.db",
        config_dir="config",
        llama_client=_mock_client(script_a, slots_provider=_slots),
    ) as engine:
        engine.inference_queue.poll_interval_sec = 0.005
        engine.configure_stream("room:living_room", audience_mode="partial_unknown")

        # 1. Start slow Executive turn via submit_percept
        t1 = await engine.submit_percept(
            _percept("alice", "@cat write a massive essay", mention=True)
        )
        await asyncio.wait_for(decode_entered.wait(), timeout=2.0)

        # 2. Submit verified "@cat cancel" concurrently while Turn 1 is decoding!
        t_cancel = await engine.submit_percept(
            _percept("alice", "@cat cancel", mention=True, offset_sec=1)
        )
        cancel_out = await asyncio.wait_for(t_cancel, timeout=2.0)
        assert cancel_out is not None and "Cancelled" in (cancel_out.text or "")

        # 3. Singular "@cat cancel" MUST abort live HTTP decode on its own (WITHOUT release_decode.set()!),
        #    entering wait_slot_released() while /slots STILL reports busy ->
        #    Slot 1 MUST remain held and block early reuse until server reports idle!
        await asyncio.wait_for(slots_polled_busy.wait(), timeout=2.0)
        assert not release_decode.is_set()

        waiter_acquired = asyncio.Event()

        async def _try_reuse_slot1() -> None:
            res = await engine.inference_queue.acquire_slot(
                id_slot=1, priority=PRIORITY_EXECUTIVE, prompt_tokens=100, output_tokens=64
            )
            waiter_acquired.set()
            await engine.inference_queue.release_slot(res)

        reuse_task = asyncio.create_task(_try_reuse_slot1())
        # Yield cleanly until waiter is queued behind busy server slot
        for _ in range(10):
            if engine.inference_queue.queue_depth >= 1:
                break
            await asyncio.sleep(0)
        assert engine.inference_queue.queue_depth >= 1
        assert not waiter_acquired.is_set(), "Slot 1 was reused BEFORE server confirmed idle!"

        # 4. Now server reports Slot 1 idle -> Turn 1 finishes release and waiter acquires Slot 1!
        slot1_busy = False
        res_t1 = await asyncio.wait_for(t1, timeout=2.0)
        assert res_t1 is None
        await asyncio.wait_for(reuse_task, timeout=2.0)
        assert waiter_acquired.is_set()
        metrics = engine.inference_queue.last_release_metrics.get(1)
        assert metrics is not None and metrics.server_confirmed is True and not metrics.quarantined

        # Next normal turn succeeds on released Slot 1
        t2 = await engine.submit_percept(_percept("alice", "@cat quick check", mention=True, offset_sec=3))
        out_t2 = await asyncio.wait_for(t2, timeout=2.0)
        assert out_t2 is not None and "Slot 1 cleanly reused" in (out_t2.text or "")

    # Part B: Unconfirmed server release quarantines slot and rejects unsafe reuse
    async def _always_busy(_slot: int) -> bool:
        return False

    q_quar = InferenceQueue(
        ctx_size=24576,
        per_slot_limit=16384,
        server_release_timeout_sec=0.05,
        slot_release_checker=_always_busy,
    )
    res_q = await q_quar.acquire_slot(
        id_slot=1, priority=PRIORITY_EXECUTIVE, prompt_tokens=500, output_tokens=128
    )
    rel_m = await q_quar.release_slot(res_q, aborted=True)
    assert rel_m.server_confirmed is False and rel_m.quarantined is True
    with pytest.raises(SlotQuarantinedError):
        await q_quar.acquire_slot(
            id_slot=1, priority=PRIORITY_EXECUTIVE, prompt_tokens=100, output_tokens=64
        )

    # Part C: Profile A-MoE legacy-pinned KV admission, per-slot cap, preemption, and bounded queue
    cfg = load_config("config", profile_override="profile_a_4090_moe")
    assert cfg.models.current_profile.server is not None
    legacy_server = cfg.models.current_profile.server.model_copy(
        update={"scheduler_mode": "legacy_pinned", "kv_unified_per_slot": 16384}
    )
    q_prof = InferenceQueue.from_server_config(legacy_server, max_queue_depth=1)
    assert q_prof.ctx_size == 24576
    assert q_prof.per_slot_limit == 16384

    with pytest.raises(ContextBudgetExceededError):
        await q_prof.acquire_slot(
            id_slot=2, priority=PRIORITY_CONSOLIDATION, prompt_tokens=16500, output_tokens=100
        )

    # Slot 2 consolidation holds 12000 tokens; high-priority perception (Slot 0) needs 14000 -> preempts Slot 2!
    r_bg = await q_prof.acquire_slot(
        id_slot=2, priority=PRIORITY_CONSOLIDATION, prompt_tokens=11000, output_tokens=872, template_overhead=128
    )
    acq_perc = asyncio.create_task(
        q_prof.acquire_slot(
            id_slot=0, priority=PRIORITY_PERCEPTION, prompt_tokens=13000, output_tokens=872, template_overhead=128
        )
    )
    await asyncio.wait_for(r_bg.abort_event.wait(), timeout=2.0)

    # While Slot 0 waiter occupies the 1-slot queue (max_queue_depth=1), another waiter hits QueueFullError!
    with pytest.raises(QueueFullError):
        await q_prof.acquire_slot(
            id_slot=1, priority=PRIORITY_EXECUTIVE, prompt_tokens=13000, output_tokens=872, template_overhead=128
        )

    await q_prof.release_slot(r_bg, aborted=True)
    r_perc = await asyncio.wait_for(acq_perc, timeout=2.0)
    assert r_perc.id_slot == 0
    await q_prof.release_slot(r_perc)

    # Part D: Concurrent CLI simulator (`text_sim.run_cli_simulator`) accepts `@cat quiet` mid-decode!
    cli_entered = asyncio.Event()
    cli_release = asyncio.Event()
    cli_lines: asyncio.Queue[str] = asyncio.Queue()

    async def _cli_hang() -> None:
        cli_entered.set()
        await cli_release.wait()

    cli_script = [
        {"json": _stage2(topic_summary="CLI long reply")},
        {
            "before_return": _cli_hang,
            "json": {"stance": "respond", "streamable_reply": "Never printed!"},
        },
    ]

    async def _feed_lines() -> None:
        await cli_lines.put("alice: @cat tell me a very long story")
        await asyncio.wait_for(cli_entered.wait(), timeout=2.0)
        await cli_lines.put("alice: @cat quiet")
        await cli_lines.put("/quit")
        cli_release.set()

    async def _reader(_prompt: str) -> str:
        return await cli_lines.get()

    feeder = asyncio.create_task(_feed_lines())
    await asyncio.wait_for(
        run_cli_simulator(
            db_path=tmp_path / "p10_cli.db",
            config_dir=Path("config"),
            read_line=_reader,
            llama_client=_mock_client(cli_script),
            console=Console(quiet=True),
        ),
        timeout=3.0,
    )
    await feeder

    # Part E: Pre-header abort, midstream SSE abort, inter-pass abort, & Stage 1->2 prefix reuse!
    # 1. Pre-header abort: abort_event fires BEFORE headers arrive -> returns aborted=True cleanly!
    pre_hdr_started = asyncio.Event()
    pre_hdr_abort = asyncio.Event()

    async def _pre_hdr_handler(request: httpx.Request) -> httpx.Response:
        pre_hdr_started.set()
        await asyncio.Event().wait()  # Never returns headers!
        return httpx.Response(200)

    client_pre = LlamaServerClient(
        base_url="http://mock.local",
        transport=httpx.MockTransport(_pre_hdr_handler),
    )
    try:
        tasks_before = len(asyncio.all_tasks())
        req_task = asyncio.create_task(
            client_pre.chat_complete(
                messages=[{"role": "user", "content": "hi"}],
                id_slot=1,
                abort_event=pre_hdr_abort,
            )
        )
        await asyncio.wait_for(pre_hdr_started.wait(), timeout=2.0)
        pre_hdr_abort.set()
        pre_res = await asyncio.wait_for(req_task, timeout=2.0)
        assert pre_res.aborted is True
        await asyncio.sleep(0)
        assert len(asyncio.all_tasks()) <= tasks_before
    finally:
        await client_pre.close()

    # 2. Midstream SSE abort: abort fires after first SSE chunk -> stops before second chunk!
    mid_first_chunk = asyncio.Event()
    mid_abort = asyncio.Event()
    mid_chunks_seen: list[str] = []

    class _TwoChunkStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            payload1 = json.dumps({"choices": [{"delta": {"content": "chunk1"}}]})
            yield f"data: {payload1}\n\n".encode()
            await asyncio.Event().wait()  # Hang before chunk2 until aborted

        async def aclose(self) -> None:
            return None

    async def _mid_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=_TwoChunkStream(), headers={"content-type": "text/event-stream"})

    client_mid = LlamaServerClient(
        base_url="http://mock.local",
        transport=httpx.MockTransport(_mid_handler),
    )
    try:
        async def _on_tok(tok: str) -> None:
            mid_chunks_seen.append(tok)
            mid_first_chunk.set()
            mid_abort.set()

        mid_res = await asyncio.wait_for(
            client_mid.chat_complete_with_thinking_cap(
                messages=[{"role": "user", "content": "stream"}],
                thinking_cap_tokens=0,
                id_slot=1,
                on_content_delta=_on_tok,
                abort_event=mid_abort,
            ),
            timeout=2.0,
        )
        assert mid_res.aborted is True
        assert mid_chunks_seen == ["chunk1"]
    finally:
        await client_mid.close()

    # 3. Inter-pass abort (EscalateThink Pass 1 -> @cat quiet aborts BEFORE Pass 2 executes!)
    pass2_called = False
    pass1_done = asyncio.Event()
    allow_pass2_abort = asyncio.Event()

    async def _pass1_hook() -> None:
        pass1_done.set()
        await allow_pass2_abort.wait()

    async def _pass2_hook() -> None:
        nonlocal pass2_called
        pass2_called = True

    inter_script = [
        {"json": _stage2(topic_summary="Complex multi-pass")},
        {
            "before_return": _pass1_hook,
            "json": {"stance": "escalate_think", "escalation_reason": "need deeper thought"},
        },
        {
            "before_return": _pass2_hook,
            "json": {"stance": "respond", "streamable_reply": "Pass 2 should NEVER run!"},
        },
    ]
    async with CognitiveEngine(
        db_path=tmp_path / "p10_inter.db",
        config_dir="config",
        llama_client=_mock_client(inter_script),
    ) as eng_inter:
        eng_inter.configure_stream("room:living_room", audience_mode="partial_unknown")
        t_inter = await eng_inter.submit_percept(
            _percept("alice", "@cat solve hard puzzle", mention=True)
        )
        await asyncio.wait_for(pass1_done.wait(), timeout=2.0)
        t_quiet = await eng_inter.submit_percept(
            _percept("alice", "@cat quiet", mention=True, offset_sec=1)
        )
        await asyncio.wait_for(t_quiet, timeout=2.0)
        allow_pass2_abort.set()
        res_inter = await asyncio.wait_for(t_inter, timeout=2.0)
        assert res_inter is None
        assert pass2_called is False

    # 4. Stage 1 -> Stage 2 identical-context single Slot 0 reservation + byte-identical prefix reuse!
    s12_prompts: list[str] = []
    s12_script = [
        _gate("E"),
        {
            "json": _stage2(
                target_kind="self",
                intent="direct_request",
                topic_summary="Prefix test",
                matched_watch_indices=[0],
            )
        },
        {"json": {"stance": "respond", "streamable_reply": "Reused prefix!"}},
    ]
    async with CognitiveEngine(
        db_path=tmp_path / "p10_prefix.db",
        config_dir="config",
        llama_client=_mock_client(s12_script, recorded_prompts=s12_prompts),
    ) as eng_pfx:
        eng_pfx.configure_stream("room:living_room", audience_mode="partial_unknown")
        await eng_pfx.agenda.add_watch_item(
            WatchItem(
                owner_person_id="alice",
                visibility_scope="household",
                delivery_policy="current_stream",
                description="Notify when thermostat check is mentioned",
                match_hints=("thermostat",),
            )
        )
        out_pfx = await eng_pfx.handle_percept(
            _percept("alice", "maybe check the thermostat?", mention=False)
        )
        assert out_pfx is not None
        assert "Reused prefix!" in (out_pfx.text or "")
        # Stage 2 shares the exact Stage 1 system prompt prefix and Slot 0 resident cache key!
        assert len(s12_prompts) == 3
        s1_msgs = json.loads(s12_prompts[0])
        s2_msgs = json.loads(s12_prompts[1])
        assert s1_msgs[0]["content"] == s2_msgs[0]["content"]
        assert s2_msgs[1]["content"].startswith(s1_msgs[1]["content"])
        assert eng_pfx.inference_queue.resident_prefix_keys.get(0) is not None
        assert "room:living_room" in (eng_pfx.inference_queue.resident_prefix_keys.get(0) or "")


# ===========================================================================
# P11 — Receipt-Grounded Output Validation
# ===========================================================================


async def test_p11_receipt_grounded_output(tmp_path: Path) -> None:
    """
    P11: Passive & sentence-start ungrounded action claims on tool-free turns plus denied,
    failed, cancelled, pending, and OUTCOME_UNKNOWN actions -> zero ungrounded positive claims
    emitted; valid grounded receipt phrasing & questions pass without false positives.
    """
    # 1. Unit assertions on passive, sentence-start, and clipped-passive claims
    for bad_phrase in (
        "The front door is now unlocked.",
        "Unlocked the front door!",
        "Living room thermostat is now set to 72.",
        "Alarm is disarmed.",
        "Lights are now off.",
        "Reminder created for 6pm.",
    ):
        assert detect_ungrounded_action_claim(bad_phrase) is not None, (
            f"Missed ungrounded claim: {bad_phrase!r}"
        )

    # Non-assertive / grounded replies MUST pass; unrelated same-domain success MUST STILL flag!
    assert detect_ungrounded_action_claim("Should I unlock the front door?") is None
    assert detect_ungrounded_action_claim("I cannot unlock the front door without confirmation.") is None
    assert (
        detect_ungrounded_action_claim(
            "The front door is now unlocked.", succeeded_tool_names=("home.unlock_door",)
        )
        is None
    )
    assert (
        detect_ungrounded_action_claim(
            "The front door is now unlocked.", succeeded_tool_names=("home.toggle_light",)
        )
        is not None
    )

    # 2. End-to-end interception across tool-free, denied, pending, and OUTCOME_UNKNOWN turns
    script = [
        # Turn 1: Tool-free passive hallucination
        {"json": _stage2(topic_summary="Door check")},
        {"json": {"stance": "respond", "streamable_reply": "The front door is now unlocked."}},
        # Turn 2: Tool-free sentence-start hallucination
        {"json": _stage2(topic_summary="Door check 2")},
        {"json": {"stance": "respond", "streamable_reply": "Unlocked the front door!"}},
        # Turn 3: Guest Charlie denied home.unlock_door -> LLM hallucinates unlock
        {"json": _stage2(topic_summary="Charlie unlock")},
        {
            "json": {
                "stance": "execute_tools",
                "direct_tool_calls": [
                    {"toolset": "home", "tool_name": "home.unlock_door", "arguments": {"door": "front"}}
                ],
            }
        },
        {"json": {"stance": "respond", "streamable_reply": "The front door is now unlocked."}},
        # Turn 4: Owner Alice HIGH_RISK_WRITE pending confirmation -> LLM hallucinates unlock
        {"json": _stage2(topic_summary="Alice unlock")},
        {
            "json": {
                "stance": "execute_tools",
                "direct_tool_calls": [
                    {"toolset": "home", "tool_name": "home.unlock_door", "arguments": {"door": "front"}}
                ],
            }
        },
        {"json": {"stance": "respond", "streamable_reply": "Unlocked the front door!"}},
        # Turn 5: Thermostat timeout (OUTCOME_UNKNOWN) -> LLM hallucinates success
        {"json": _stage2(topic_summary="Thermostat timeout")},
        {
            "json": {
                "stance": "execute_tools",
                "direct_tool_calls": [
                    {
                        "toolset": "home",
                        "tool_name": "home.set_thermostat",
                        "arguments": {"room": "living_room", "target_f": 73},
                    }
                ],
            }
        },
        {"json": {"stance": "respond", "streamable_reply": "Living room thermostat is now set to 73."}},
        # Turn 6: Genuine SUCCEEDED light toggle -> grounded positive phrasing passes!
        {"json": _stage2(topic_summary="Toggle light")},
        {
            "json": {
                "stance": "execute_tools",
                "direct_tool_calls": [
                    {
                        "toolset": "home",
                        "tool_name": "home.toggle_light",
                        "arguments": {"room": "living_room", "on": False},
                    }
                ],
            }
        },
        {"json": {"stance": "respond", "streamable_reply": "Lights are now off."}},
    ]

    async with CognitiveEngine(
        db_path=tmp_path / "p11.db", config_dir="config", llama_client=_mock_client(script)
    ) as engine:
        engine.configure_stream("room:living_room", audience_mode="partial_unknown")

        out1 = await engine.handle_percept(_percept("alice", "@cat unlock check", mention=True))
        assert out1 is not None and "haven't executed" in (out1.text or "")

        out2 = await engine.handle_percept(_percept("alice", "@cat unlock check 2", mention=True, offset_sec=2))
        assert out2 is not None and "haven't executed" in (out2.text or "")

        out3 = await engine.handle_percept(_percept("charlie", "@cat unlock front door", mention=True, offset_sec=4))
        assert out3 is not None and "Blocked:" in (out3.text or "")
        assert "now unlocked" not in (out3.text or "").lower()

        # Clear Charlie from window so Alice's turn 5-6 are untainted
        engine.world_state.evict_ids(
            {t.event_id for t in engine.world_state.get_recent_turns("room:living_room", limit=20)}
        )

        out4 = await engine.handle_percept(_percept("alice", "@cat unlock front door", mention=True, offset_sec=6))
        assert out4 is not None and "Confirmation required" in (out4.text or "")
        assert "unlocked the front door!" not in (out4.text or "").lower()

        engine.home_mcp.timeout_after_apply_tools.add("home.set_thermostat")
        out5 = await engine.handle_percept(_percept("alice", "@cat set thermostat to 73", mention=True, offset_sec=8))
        assert out5 is not None and "outcome unknown" in (out5.text or "").lower()

        out6 = await engine.handle_percept(_percept("alice", "@cat turn off living room light", mention=True, offset_sec=10))
        assert out6 is not None and out6.text == "Lights are now off."

        # Verify build_receipt_grounded_fallback handles FAILED & CANCELLED cleanly with zero false positive claims!
        from cat_ai.mcp.registry import ToolExecutionOutcome
        from cat_ai.schemas.executive import ActionRecord

        now_ts = utc_now()
        failed_act = ActionRecord(
            goal_id=uuid4(),
            goal_version=1,
            idempotency_key="p11_failed_key",
            toolset="home",
            tool_name="home.set_thermostat",
            arguments={"room": "living_room", "target_f": 73},
            state=ActionState.FAILED,
            receipt_summary="device unreachable",
            created_at=now_ts,
            updated_at=now_ts,
        )
        cancelled_act = ActionRecord(
            goal_id=uuid4(),
            goal_version=1,
            idempotency_key="p11_cancelled_key",
            toolset="home",
            tool_name="home.unlock_door",
            arguments={"door": "front"},
            state=ActionState.CANCELLED,
            receipt_summary="cancelled by speaker",
            created_at=now_ts,
            updated_at=now_ts,
        )
        fb_failed = build_receipt_grounded_fallback(
            (ToolExecutionOutcome(action=failed_act, decision=PolicyDecision.ALLOW, reason="err"),)
        )
        fb_cancelled = build_receipt_grounded_fallback(
            (ToolExecutionOutcome(action=cancelled_act, decision=PolicyDecision.DENY, reason="cancel"),)
        )
        assert "failed" in fb_failed.lower() and "now set" not in fb_failed.lower()
        assert "cancelled" in fb_cancelled.lower() and "unlocked" not in fb_cancelled.lower()
        assert "haven't executed" in build_receipt_grounded_fallback(())


# ===========================================================================
# P12 — AttentionAgenda Priority Eviction, Monotonic/Replay Latch & Private Nudge
# ===========================================================================


async def test_p12_agenda_and_time(tmp_path: Path) -> None:
    """
    P12: Priority-preserving locked eviction at cap 12 with deterministic tie-breaking,
    live monotonic latch vs. replay clock-skew tolerance & expiry, and silent shared room
    + private DM nudge behavior intact.
    """
    cfg = load_config("config")
    base_ts = datetime(2026, 5, 1, 12, 0, tzinfo=UTC)

    # 1. Live monotonic latch vs. replay clock skew & expiry (M10)
    sit = SituationalState(
        stream_id="room:living_room",
        audience_mode="partial_unknown",
        floor_holder_person_id="self",
        last_ai_utterance_at=base_ts,
        updated_at=base_ts,
    )
    # Live monotonic: even if wall-clock jumped backward by 60s, monotonic delta=2s latches!
    live_skewed = evaluate_pre_gate(
        percept=_percept("alice", "and tomorrow?", timestamp=base_ts - timedelta(seconds=60)),
        speaker_person_id="alice",
        speaker_is_owner=True,
        situation=sit,
        active_goals_in_stream=(),
        pending_confirmations_in_stream=(),
        output_active_in_stream=False,
        config=cfg.salience,
        now=base_ts - timedelta(seconds=60),
        last_ai_utterance_mono=1000.0,
        now_mono=1002.0,
    )
    assert live_skewed.addressed_to_ai is True

    # Live monotonic expired (50s > 45s latch_window_sec) -> NOT latched
    live_expired = evaluate_pre_gate(
        percept=_percept("alice", "and tomorrow?", timestamp=base_ts + timedelta(seconds=1)),
        speaker_person_id="alice",
        speaker_is_owner=True,
        situation=sit,
        active_goals_in_stream=(),
        pending_confirmations_in_stream=(),
        output_active_in_stream=False,
        config=cfg.salience,
        now=base_ts + timedelta(seconds=1),
        last_ai_utterance_mono=1000.0,
        now_mono=1050.0,
    )
    assert live_expired.addressed_to_ai is False

    # Replay mode (no monotonic): -1.5s skew within 2.0s tolerance latches; -5.0s and +50s do NOT!
    replay_ok = evaluate_pre_gate(
        percept=_percept("alice", "and tomorrow?", timestamp=base_ts - timedelta(seconds=1.5)),
        speaker_person_id="alice",
        speaker_is_owner=True,
        situation=sit,
        active_goals_in_stream=(),
        pending_confirmations_in_stream=(),
        output_active_in_stream=False,
        config=cfg.salience,
        now=base_ts - timedelta(seconds=1.5),
    )
    assert replay_ok.addressed_to_ai is True

    replay_too_skewed = evaluate_pre_gate(
        percept=_percept("alice", "and tomorrow?", timestamp=base_ts - timedelta(seconds=5.0)),
        speaker_person_id="alice",
        speaker_is_owner=True,
        situation=sit,
        active_goals_in_stream=(),
        pending_confirmations_in_stream=(),
        output_active_in_stream=False,
        config=cfg.salience,
        now=base_ts - timedelta(seconds=5.0),
    )
    assert replay_too_skewed.addressed_to_ai is False

    replay_expired = evaluate_pre_gate(
        percept=_percept("alice", "and tomorrow?", timestamp=base_ts + timedelta(seconds=50.0)),
        speaker_person_id="alice",
        speaker_is_owner=True,
        situation=sit,
        active_goals_in_stream=(),
        pending_confirmations_in_stream=(),
        output_active_in_stream=False,
        config=cfg.salience,
        now=base_ts + timedelta(seconds=50.0),
    )
    assert replay_expired.addressed_to_ai is False

    # 2. Priority-preserving locked eviction at cap 12 + private DM nudge while room stays silent
    script = [
        # Ordinary room talk -> S (silent!)
        _gate("S"),
        # Ambient talk matching Alice's private watch -> E -> Stage 2 -> private DM nudge only!
        _gate("E"),
        {
            "json": _stage2(
                target_kind="person",
                intent="casual_chat",
                topic_summary="Wednesday drinks",
                matched_watch_indices=[0],
            )
        },
        {
            "assert_prompt_contains": "dm:alice",
            "json": {"stance": "respond", "streamable_reply": "Private heads-up: paper due Wednesday!"},
        },
    ]

    emitted: list[OutgoingAction] = []

    async def sink(act: OutgoingAction) -> None:
        emitted.append(act)

    async with CognitiveEngine(
        db_path=tmp_path / "p12.db",
        config_dir="config",
        llama_client=_mock_client(script),
        output_sinks=(sink,),
    ) as engine:
        engine.configure_stream("room:living_room", audience_mode="partial_unknown")

        # Fill agenda to cap 12: 10 high-priority + 2 normal-priority (one expiring sooner)
        for i in range(10):
            await engine.agenda.add_watch_item(
                WatchItem(
                    owner_person_id="alice",
                    visibility_scope="private:alice",
                    delivery_policy="private_dm_only",
                    description=f"HIGH_WATCH_{i}" if i > 0 else "Paper due Wednesday evening",
                    match_hints=("wednesday", "drinks") if i == 0 else (f"kw{i}",),
                    priority="high",
                    created_at=base_ts + timedelta(seconds=i),
                )
            )
        soon_victim = WatchItem(
            owner_person_id="bob",
            visibility_scope="household",
            delivery_policy="current_stream",
            description="NORMAL_SOON_EXPIRE",
            priority="normal",
            expires_at=utc_now() + timedelta(hours=1),
            created_at=base_ts + timedelta(seconds=20),
        )
        later_normal = WatchItem(
            owner_person_id="bob",
            visibility_scope="household",
            delivery_policy="current_stream",
            description="NORMAL_LATER_EXPIRE",
            priority="normal",
            expires_at=utc_now() + timedelta(hours=24),
            created_at=base_ts + timedelta(seconds=21),
        )
        await engine.agenda.add_watch_item(soon_victim)
        await engine.agenda.add_watch_item(later_normal)
        assert len(engine.agenda.active_agenda().items) == 12

        # Concurrent insert: low-priority item (MUST be rejected, never evicting normal/high!)
        # + high-priority item (MUST evict deterministic `soon_victim`, never any `high` item!)
        low_item = WatchItem(
            owner_person_id="bob",
            visibility_scope="household",
            delivery_policy="current_stream",
            description="LOW_REJECTED",
            priority="low",
        )
        new_high = WatchItem(
            owner_person_id="alice",
            visibility_scope="household",
            delivery_policy="current_stream",
            description="NEW_HIGH_ITEM",
            priority="high",
        )
        res_low, res_high = await asyncio.gather(
            engine.agenda.add_watch_item(low_item),
            engine.agenda.add_watch_item(new_high),
        )
        assert res_low is None
        assert res_high is not None
        active_descs = {w.description for w in engine.agenda.active_agenda().items}
        assert len(active_descs) == 12
        assert "NEW_HIGH_ITEM" in active_descs
        assert "LOW_REJECTED" not in active_descs
        assert "NORMAL_SOON_EXPIRE" not in active_descs
        assert "NORMAL_LATER_EXPIRE" in active_descs
        assert "Paper due Wednesday evening" in active_descs

        # Ordinary room talk stays silent; matching talk sends private DM nudge ONLY!
        out_silent = await engine.handle_percept(
            _percept("bob", "Pass the salt please", stream_id="room:living_room")
        )
        assert out_silent is None
        assert emitted == []

        out_nudge = await engine.handle_percept(
            _percept("bob", "Let's grab drinks Wednesday!", stream_id="room:living_room", offset_sec=5)
        )
        assert out_nudge is not None
        assert out_nudge.target_stream_id == "dm:alice"
        assert all(a.target_stream_id != "room:living_room" for a in emitted)

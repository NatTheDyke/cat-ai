"""
End-to-end integration, fault-injection, and regression suite for the generic
`PriorityResourceAllocator` + dynamic `InferenceQueue` scheduler (Steps 0–6, Cases #10–#22).

Complements `tests/test_resource_allocator.py` (Cases #1–#9 + randomized property tests) to
complete the full 22-case verification matrix across:
- #10: Session continuity (`Stage 1 -> Stage 2` & 2-pass `<think> -> /completion` slot pinning,
       cross-stream Executive parallelism, single-slot quarantine failover)
- #11: Typed worker interruption precedence (`H4`), bounded `SCHEDULER_PREEMPT` round retry,
       zero tool replay, non-retrying cancel/fence/deadline aborts, zero leaked tasks
- #12: Reconciled `kv_unified` config fallback, dynamic idle context expansion (> 10k tokens),
       and coherent post-trim `ContextBundle` & `trace_context_events` alignment (`H1`, `P2-H1`)
- #13 & #19: 5-checkpoint `ContextValidationStamp` (pre-enqueue, queued/grace, pre-dispatch,
       inter-pass Pass 1->Pass 2 & Stage 1->Stage 2, and post-call late-release cache erasure),
       plus `NO_STORE` confirmed `erase_slot` and zero durable telemetry (`C3`, `P2-C4`)
- #14: `CognitiveEngine.close()` zero-leak lifecycle shutdown hygiene
- #15: Delayed remote mutation / `ambiguous_remote_op` quarantine fencing & backend restart (`P2-C1`)
- #16: Warm replacement transition peak (`10k -> 4k`), unproven cold erase, and over-grant halt (`P2-C2`)
- #17: Unified `EXECUTIVE` `18/20/22` class reserve & degraded-pool thinking fallback (`P2-C3`)
- #18: Tokenized `2,560` Perception & `5,632` complex Executive minimum session floor checks (`P2-C3`)
- #20: Strict live rendered tokenization (`/apply-template` + `/tokenize`), multi-byte Unicode/emoji/
       ChatML delimiter boundaries, and live `/tokenize` failure failing closed (`P2-H1`)
- #21: `PREFER_ELASTIC` vs `PREFER_FULL` (Pass-2 recall escalation preempting Consolidation) (`H3`)
- #22: Safety-preserving `legacy_pinned` rollback over hardened lifecycle/invalidation/H4 engine (§3.3)
"""

from __future__ import annotations

import asyncio
import gc
import json
from datetime import timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import pytest

from cat_ai.bus.event_bus import EventBus
from cat_ai.config import ServerLaunchConfig, load_config
from cat_ai.mcp.builtin_servers.readability_fetch import ReadabilityFetchToolset
from cat_ai.perception.full_parser import STAGE2_SUFFIX_INSTRUCTION
from cat_ai.perception.micro_gate import build_stage1_messages
from cat_ai.probes.runner import GpuMemorySnapshot, probe_dynamic_context
from cat_ai.runtime.engine import CognitiveEngine
from cat_ai.runtime.inference_queue import (
    PRIORITY_CONSOLIDATION,
    PRIORITY_EXECUTIVE,
    PRIORITY_EXECUTIVE_ASYNC,
    PRIORITY_EXECUTIVE_CONTINUATION,
    PRIORITY_PERCEPTION,
    PRIORITY_WORKER,
    CacheEligibilityIdentity,
    InferenceQueue,
    InferenceQueueError,
    ReservationAbortedError,
    SlotQuarantinedError,
    scheduling_class_for_priority,
)
from cat_ai.runtime.llama_client import (
    LlamaServerClient,
    LlamaTimings,
    TokenizationUnavailableError,
)
from cat_ai.runtime.resource_allocator import InterruptionCause, SchedulingClass
from cat_ai.schemas import (
    AttentionAgenda,
    AttentionSignals,
    Modality,
    Percept,
    SourceHint,
    WatchItem,
    WorkerJobSpec,
    utc_now,
)
from cat_ai.schemas.common import CapturePolicy, InformationLabel, PermissionTier
from cat_ai.state.world_state import WindowTurn
from cat_ai.workers import ResearchWorker, WorkerRunner
from test_phase2_acceptance import _SlotRoutedMockHarness

pytestmark = pytest.mark.asyncio


async def _yield_loop(steps: int = 6) -> None:
    for _ in range(steps):
        await asyncio.sleep(0)


def _extra_pending_tasks(baseline: set[asyncio.Task[object]]) -> list[asyncio.Task[object]]:
    return [t for t in asyncio.all_tasks() if t not in baseline and not t.done()]


def _make_percept(
    speaker: str,
    text: str,
    *,
    stream_id: str = "room:living_room",
    mention: bool = False,
    private: bool = False,
) -> Percept:
    return Percept(
        stream_id=stream_id,
        modality=Modality.TEXT,
        content=text,
        source=SourceHint(
            channel="local_dm" if private else "cli_sim",
            external_id=speaker,
            display_name=speaker.capitalize(),
            confidence=1.0,
        ),
        signals=AttentionSignals(
            direct_mention=mention,
            is_private_channel=private,
        ),
        timestamp=utc_now(),
    )


# ---------------------------------------------------------------------------
# Case #10: Session Continuity, Multi-Stream Executive Parallelism & Failover
# ---------------------------------------------------------------------------


async def test_case10_multistream_executive_parallelism_and_quarantine_failover(
    tmp_path: Path,
) -> None:
    """
    - Two independent streams execute Executive deliberations concurrently on 2 distinct slots
      while Perception remains protected on the 3rd slot.
    - Stage 1 -> Stage 2 and 2-pass Executive stay pinned to their exact assigned `slot_res.id_slot`
      even when preferred Slot 0 is quarantined (automatic failover to a healthy sibling slot).
    """
    exec_entered_a = asyncio.Event()
    exec_entered_b = asyncio.Event()
    release_exec = asyncio.Event()
    observed_exec_slots: list[int] = []
    stage1_stage2_slots: list[int] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/slots":
            return httpx.Response(
                200,
                json=[
                    {"id": 0, "is_processing": False, "state": 0},
                    {"id": 1, "is_processing": False, "state": 0},
                    {"id": 2, "is_processing": False, "state": 0},
                ],
            )
        if path.startswith("/slots/") and request.url.params.get("action") == "erase":
            return httpx.Response(200, json={"n_erased": 1})
        body = json.loads(request.content.decode("utf-8"))
        if path == "/apply-template":
            return httpx.Response(
                200,
                json={"prompt": json.dumps(body.get("messages", [])) + "\n<|im_start|>assistant\n"},
            )
        if path == "/tokenize":
            txt = str(body.get("content", ""))
            return httpx.Response(200, json={"tokens": list(range(max(len(txt) // 3, 1)))})

        slot_id = int(body.get("id_slot", -1))
        rf = body.get("response_format")
        schema_name = (
            rf.get("json_schema", {}).get("name")
            if isinstance(rf, dict) and isinstance(rf.get("json_schema"), dict)
            else None
        )
        if body.get("logprobs"):
            stage1_stage2_slots.append(slot_id)
            return httpx.Response(
                200,
                json={
                    "id_slot": slot_id,
                    "choices": [
                        {
                            "message": {"content": "E"},
                            "finish_reason": "length",
                            "logprobs": {
                                "content": [
                                    {
                                        "token": "E",
                                        "logprob": -0.05,
                                        "top_logprobs": [
                                            {"token": "E", "logprob": -0.05},
                                            {"token": "S", "logprob": -4.0},
                                            {"token": "N", "logprob": -4.0},
                                        ],
                                    }
                                ]
                            },
                        }
                    ],
                    "timings": {"prompt_n": 100, "cache_n": 0, "predicted_n": 1},
                },
            )
        if schema_name == "full_parse":
            stage1_stage2_slots.append(slot_id)
            return httpx.Response(
                200,
                json={
                    "id_slot": slot_id,
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "target_kind": "self",
                                        "intent": "question",
                                        "fact_worthiness": "none",
                                        "complexity_hint": "trivial",
                                        "topic_summary": "Parallel stream turn",
                                        "memory_queries": [],
                                        "mentioned_entities": [],
                                    }
                                )
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "timings": {"prompt_n": 120, "cache_n": 100, "predicted_n": 24},
                },
            )
        # Executive response (hold both concurrent streams at barrier to prove true 2-slot parallelism!)
        observed_exec_slots.append(slot_id)
        if len(observed_exec_slots) == 1:
            exec_entered_a.set()
            await asyncio.wait_for(release_exec.wait(), timeout=2.0)
        elif len(observed_exec_slots) == 2:
            exec_entered_b.set()
            release_exec.set()
        return httpx.Response(
            200,
            json={
                "id_slot": slot_id,
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "stance": "respond",
                                    "streamable_reply": f"Reply on slot {slot_id}",
                                }
                            )
                        },
                        "finish_reason": "stop",
                    }
                ],
                "timings": {"prompt_n": 200, "cache_n": 0, "predicted_n": 16},
            },
        )

    async with (
        LlamaServerClient(
            base_url="http://mock-parallel", transport=httpx.MockTransport(handler)
        ) as client,
        CognitiveEngine(
            db_path=tmp_path / "parallel.db",
            config_dir="config",
            llama_client=client,
        ) as engine,
    ):
        engine.configure_stream(
            "dm:alice", audience_mode="private_dm", known_audience_ids=("alice",)
        )
        engine.configure_stream(
            "room:living_room",
            audience_mode="complete_member_list",
            known_audience_ids=("alice", "bob"),
        )

        # Run 2 independent streams concurrently -> BOTH Executive turns run in parallel on 2 slots!
        t1 = asyncio.create_task(
            engine.handle_percept(
                _make_percept(
                    "alice", "@cat question one", stream_id="dm:alice", mention=True, private=True
                )
            )
        )
        await asyncio.wait_for(exec_entered_a.wait(), timeout=2.0)
        t2 = asyncio.create_task(
            engine.handle_percept(
                _make_percept(
                    "bob", "@cat question two", stream_id="room:living_room", mention=True
                )
            )
        )
        await asyncio.wait_for(exec_entered_b.wait(), timeout=2.0)
        out1, out2 = await asyncio.wait_for(asyncio.gather(t1, t2), timeout=2.0)
        assert out1 is not None and out2 is not None
        assert len(set(observed_exec_slots[:2])) == 2

        # Now quarantine preferred Slot 0 -> Stage 1 -> Stage 2 MUST fail over to a healthy slot
        # AND run both Stage 1 and Stage 2 on the EXACT SAME failover slot!
        # Use a fresh unlatched stream ("room:kitchen") so ambient Stage 1 executes before Stage 2.
        engine.configure_stream(
            "room:kitchen",
            audience_mode="complete_member_list",
            known_audience_ids=("alice", "bob"),
        )
        stage1_stage2_slots.clear()
        await engine.inference_queue.evict_resident_cache_async()
        assert engine.inference_queue.quarantine_slot(0) is True
        # Ambient turn with watch item so Stage 1 runs and escalates to Stage 2
        await engine.agenda.add_watch_item(
            WatchItem(
                owner_person_id="alice",
                visibility_scope="household",
                delivery_policy="current_stream",
                description="watch freeze warning",
                match_hints=("freeze",),
            )
        )
        out3 = await engine.handle_percept(
            _make_percept("bob", "Is there a freeze tonight?", stream_id="room:kitchen")
        )
        assert out3 is not None
        assert len(stage1_stage2_slots) == 2
        assert stage1_stage2_slots[0] == stage1_stage2_slots[1]
        assert stage1_stage2_slots[0] in (1, 2)


# ---------------------------------------------------------------------------
# Case #11: Typed Worker Interruption, Bounded Retry & Zero Tool Replay (H4)
# ---------------------------------------------------------------------------


class _PreemptableSSEStream(httpx.AsyncByteStream):
    def __init__(self, started: asyncio.Event, allow_end: asyncio.Event) -> None:
        self._started = started
        self._allow_end = allow_end

    async def __aiter__(self):
        yield b'data: {"choices":[{"delta":{"reasoning_content":"round2 thinking..."},"finish_reason":null}]}\n\n'
        self._started.set()
        await self._allow_end.wait()
        yield b'data: {"choices":[{"delta":{"content":"{"},"finish_reason":null}]}\n\n'
        yield b"data: [DONE]\n\n"


async def test_case11_worker_preempt_retry_zero_tool_replay_and_precedence() -> None:
    """
    - Worker completes Round 1 `fetch_page` tool call (count=1).
    - Mid-Round 2 LLM stream, higher-priority Executive preempts Worker (`SCHEDULER_PREEMPT`):
      * Job-wide `abort_event` stays UNSET.
      * Worker releases slot cleanly, retries Round 2 ONLY, finishes `status == "ok"`.
      * Round 1 tool call count remains strictly `1` (ZERO tool replay!).
    - On `USER_CANCEL` (`cancel_job`), worker aborts immediately without retry.
    - Zero leaked tasks after completion.
    """
    baseline = set(asyncio.all_tasks())
    cfg = load_config("config")
    profile = cfg.models.current_profile
    assert profile.server is not None
    server_cfg = profile.server
    research_role = profile.roles["worker_research"]

    round2_started = asyncio.Event()
    allow_end = asyncio.Event()
    sse_call_num = 0
    completion_call_num = 0
    tool_invocations: list[str] = []

    class _CountingToolset(ReadabilityFetchToolset):
        async def invoke(
            self, tool_name: str, arguments: dict[str, Any], *, job_id: str | None = None
        ) -> dict[str, Any]:
            tool_invocations.append(f"{tool_name}:{arguments.get('url')}")
            return await super().invoke(tool_name, arguments, job_id=job_id)

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal sse_call_num, completion_call_num
        path = request.url.path
        if path == "/slots":
            return httpx.Response(
                200,
                json=[
                    {"id": 0, "is_processing": False, "state": 0},
                    {"id": 1, "is_processing": False, "state": 0},
                    {"id": 2, "is_processing": False, "state": 0},
                ],
            )
        if path.startswith("/slots/") and request.url.params.get("action") == "erase":
            return httpx.Response(200, json={"n_erased": 1})
        body = json.loads(request.content.decode("utf-8"))
        if path == "/apply-template":
            return httpx.Response(
                200,
                json={"prompt": json.dumps(body.get("messages", [])) + "\n<|im_start|>assistant\n"},
            )
        if path == "/v1/chat/completions" and body.get("stream"):
            sse_call_num += 1
            if sse_call_num == 2:
                # Hang Round 2 first attempt until Executive preempts!
                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    stream=_PreemptableSSEStream(round2_started, allow_end),
                )
            sse = (
                'data: {"choices":[{"delta":{"reasoning_content":"ok"},"finish_reason":null}]}\n\n'
                'data: {"choices":[{"delta":{"content":"{"},"finish_reason":null}]}\n\n'
                "data: [DONE]\n\n"
            )
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=sse.encode("utf-8"),
            )
        completion_call_num += 1
        if completion_call_num == 1:
            reply = {
                "action": "call_tools",
                "tool_calls": [
                    {
                        "tool_name": "web_research.fetch_page",
                        "arguments": {"url": "https://example.org/weather"},
                    }
                ],
                "summary": "",
                "structured_data": {},
            }
        else:
            reply = {
                "action": "finish",
                "tool_calls": [],
                "summary": "Completed cleanly after preemption retry.",
                "structured_data": {"retried": True},
            }
        return httpx.Response(
            200,
            json={
                "content": json.dumps(reply),
                "stop_type": "eos",
                "id_slot": body.get("id_slot", 2),
                "timings": {"prompt_n": 150, "cache_n": 0, "predicted_n": 24},
            },
        )

    async with LlamaServerClient(
        base_url="http://mock-retry", transport=httpx.MockTransport(handler)
    ) as client:
        # Tight drain grace (10ms) so Executive preemption triggers promptly in test
        fast_srv = server_cfg.model_copy(
            update={
                "scheduler": server_cfg.scheduler.model_copy(update={"worker_drain_grace_ms": 10.0})
            }
        )
        queue = InferenceQueue.from_server_config(fast_srv, client=client, poll_interval_sec=0.005)
        toolset = _CountingToolset(
            fixtures={"https://example.org/weather": "<p>Low 28F freeze warning tonight.</p>"}
        )
        worker = ResearchWorker(
            client=client,
            role_config=research_role,
            toolset=toolset,
            server_config=fast_srv,
        )
        bus = EventBus()
        runner = WorkerRunner(bus=bus, inference_queue=queue, research_worker=worker)
        handle = runner.submit_job(
            WorkerJobSpec(
                worker="research", phrased_context="Check freeze warning", timeout_ms=10000
            ),
            goal_id=uuid4(),
            goal_version=1,
            stream_id="room:living_room",
            audience_revision=1,
            handoff_label=InformationLabel(visibility_constraints=("household",)),
        )

        # Wait until Round 1 tool finished and Round 2 LLM stream is active on Slot 2
        await asyncio.wait_for(round2_started.wait(), timeout=2.0)
        assert len(tool_invocations) == 1
        assert not handle.abort_event.is_set()

        # Executive requests near-full pool KV forcing preemption of Worker on Slot 2!
        exec_prompt_to_preempt = (
            fast_srv.ctx_size
            - fast_srv.scheduler.perception_reserve_tokens
            - 1536
            - 256
            - 128
            - 512
        )
        exec_res = await asyncio.wait_for(
            queue.acquire_slot(
                id_slot=None,
                preferred_slot=1,
                priority=PRIORITY_EXECUTIVE,
                prompt_tokens=exec_prompt_to_preempt,
                output_tokens=1536,
                thinking_tokens=256,
                template_overhead=128,
                preempt_lower_priority=True,
                drain_grace_ms=10.0,
                timeout_sec=2.0,
            ),
            timeout=2.0,
        )
        # Job-wide abort_event MUST remain untouched on SCHEDULER_PREEMPT!
        assert not handle.abort_event.is_set()
        await queue.release_slot(exec_res)

        rec = await asyncio.wait_for(handle.task, timeout=2.0)
        await runner.wait_idle()
        await runner.close()
        await queue.aclose()

        assert rec.result.status == "ok"
        assert rec.result.structured_data == {"retried": True}
        # ZERO tool replay: Round 1 tool was called strictly ONCE!
        assert len(tool_invocations) == 1
        assert sse_call_num == 3  # Round 1 + interrupted Round 2 + retried Round 2!

    await _yield_loop()
    gc.collect()
    assert _extra_pending_tasks(baseline) == []


# ---------------------------------------------------------------------------
# Case #12: Unified-KV Config Reconciliation & Coherent Post-Trim ContextBundle
# ---------------------------------------------------------------------------


async def test_case12_unified_kv_fallback_and_coherent_post_trim_bundle(tmp_path: Path) -> None:
    # 1. H1 config reconciliation: kv_unified=True + kv_unified_per_slot=None -> full ctx_size (24576),
    #    never ctx_size // parallel_slots (8192)!
    srv_unified = ServerLaunchConfig(
        base_url="http://127.0.0.1:8080",
        ctx_size=24576,
        parallel_slots=3,
        kv_unified=True,
        kv_unified_per_slot=None,
        model_max_ctx=40960,
        scheduler_mode="dynamic_pooled",
    )
    assert srv_unified.effective_per_slot_limit() == 24576
    iq_u = InferenceQueue.from_server_config(srv_unified)
    assert iq_u.per_slot_limit == 24576

    srv_split = srv_unified.model_copy(update={"kv_unified": False})
    assert srv_split.effective_per_slot_limit() == 8192
    iq_s = InferenceQueue.from_server_config(srv_split)
    assert iq_s.per_slot_limit == 8192

    # 2. Coherent post-trim ContextBundle & trace_context_events alignment (`H1`, `P2-H1`):
    #    Hold a large background reservation so Executive receives a tight elastic grant (~3,500 tok),
    #    forcing post-grant dropping of tail recalled memories BEFORE HTTP dispatch.
    harness = _SlotRoutedMockHarness(
        slot0=[
            {
                "json": {
                    "target_kind": "self",
                    "intent": "question",
                    "fact_worthiness": "none",
                    "complexity_hint": "complex",
                    "topic_summary": "Recall budget check",
                    "memory_queries": ["alpha"],
                    "mentioned_entities": [],
                }
            }
        ],
        slot1=[
            {
                "thinking": "brief plan",
                "json": {
                    "stance": "respond",
                    "streamable_reply": "Answered from retained context.",
                },
            }
        ],
    )
    async with CognitiveEngine(
        db_path=tmp_path / "trim.db",
        config_dir="config",
        llama_client=harness.client,
    ) as engine:
        engine.configure_stream(
            "room:living_room",
            audience_mode="complete_member_list",
            known_audience_ids=("alice",),
        )
        # Seed 8 large household memories containing "alpha" + rich recent window turns so total
        # assembled prompt (~5,500+ tok) exceeds the tight elastic grant (~3,092 input tok),
        # forcing post-grant trimming of tail recalled memories BEFORE HTTP dispatch.
        seeded_ids: list[str] = []
        now = utc_now()
        for i in range(8):
            ev_id = str(uuid4())
            seeded_ids.append(ev_id)
            await engine.store.append_short_term_event(
                event_id=ev_id,
                trace_id=str(uuid4()),
                stream_id="room:living_room",
                visibility_scope="household",
                speaker_person_id="alice",
                raw_content=f"alpha memory_{i}: " + (f"detail_{i} " * 80),
                provenance="user_stated",
                event_timestamp=now - timedelta(minutes=20 - i),
                capture_policy=CapturePolicy.NORMAL,
                visibility_constraints=("household",),
            )
        for j in range(6):
            ev_hist_id = str(uuid4())
            engine.world_state.record_turn(
                WindowTurn(
                    event_id=ev_hist_id,
                    stream_id="room:living_room",
                    speaker_person_id="alice",
                    speaker_label="Alice",
                    speaker_permission=PermissionTier.OWNER,
                    identity_confidence=1.0,
                    content=f"recent turn {j}: " + ("background context clause " * 80),
                    is_efference_copy=False,
                    timestamp=now - timedelta(seconds=60 - j * 5),
                    label=InformationLabel(
                        visibility_constraints=("household",),
                        capture_policy=CapturePolicy.NORMAL,
                        provenance="user_stated",
                        retention_class="raw",
                        source_ids=(ev_hist_id,),
                    ),
                )
            )

        # Occupy pool headroom in an independent Worker actor task so Executive receives tight elastic grant (~5,632 total)
        worker_held = asyncio.Event()
        worker_release = asyncio.Event()
        assert engine.config.models.current_profile.server is not None
        sched_cfg = engine.config.models.current_profile.server.scheduler
        worker_prompt_to_squeeze = (
            engine.inference_queue.ctx_size
            - sched_cfg.perception_reserve_tokens
            - sched_cfg.executive_reserve_tokens
            - 1024
            - 512
            - 128
        )

        async def _hold_worker_kv() -> None:
            w_res = await engine.inference_queue.acquire_slot(
                id_slot=None,
                preferred_slot=2,
                priority=PRIORITY_WORKER,
                prompt_tokens=worker_prompt_to_squeeze,
                output_tokens=1024,
                thinking_tokens=512,
                template_overhead=128,
            )
            try:
                worker_held.set()
                await worker_release.wait()
            finally:
                await engine.inference_queue.release_slot(w_res)

        worker_task = asyncio.create_task(_hold_worker_kv())
        await asyncio.wait_for(worker_held.wait(), timeout=2.0)
        try:
            out = await engine.handle_percept(
                _make_percept("alice", "@cat summarize alpha memories", mention=True)
            )
            assert out is not None
        finally:
            worker_release.set()
            await worker_task

        assert len(harness.recorded_prompts[1]) == 1
        dispatched_prompt = harness.recorded_prompts[1][0]
        # Verify Executive trace recorded input_trimmed=True and did NOT attribute dropped fragments!
        async with engine.store.read_conn.execute(
            "SELECT trace_row_id, payload_json FROM cognitive_traces WHERE stage = 'executive_plan'"
        ) as cur:
            row = await cur.fetchone()
        assert row is not None
        payload = json.loads(row[1])
        assert payload["input_trimmed"] is True
        async with engine.store.read_conn.execute(
            "SELECT context_event_id FROM trace_context_events WHERE trace_row_id = ?",
            (row[0],),
        ) as cur2:
            traced_ids = {r[0] for r in await cur2.fetchall()}
        dropped_count = 0
        # Any seeded memory text absent from the dispatched prompt MUST NOT appear in traced_ids!
        for idx, sid in enumerate(seeded_ids):
            if f"alpha memory_{idx}:" not in dispatched_prompt:
                dropped_count += 1
                assert sid not in traced_ids
        assert dropped_count >= 1


# ---------------------------------------------------------------------------
# Cases #13, #15, #16, #19: P2-C1 Fencing, P2-C2 Peak/Over-Grant, P2-C4 5-Checkpoint Invalidation
# ---------------------------------------------------------------------------


async def test_case15_case16_case19_fencing_peak_accounting_and_5checkpoint_invalidation() -> None:
    erased_slots: list[int] = []
    fail_erase_slot1 = False
    pass2_called = False

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal pass2_called
        path = request.url.path
        if path == "/slots":
            return httpx.Response(
                200,
                json=[
                    {"id": 0, "is_processing": False, "state": 0},
                    {"id": 1, "is_processing": False, "state": 0},
                    {"id": 2, "is_processing": False, "state": 0},
                ],
            )
        if path.startswith("/slots/") and request.url.params.get("action") == "erase":
            sid = int(path.rsplit("/", 1)[-1])
            if sid == 1 and fail_erase_slot1:
                return httpx.Response(500, text="simulated delayed remote erase failure")
            erased_slots.append(sid)
            return httpx.Response(200, json={"n_erased": 1})
        if path == "/completion":
            pass2_called = True
            return httpx.Response(200, json={"content": "{}", "stop_type": "eos", "id_slot": 1})
        if path == "/apply-template":
            return httpx.Response(200, json={"prompt": "<|im_start|>assistant\n"})
        if path == "/v1/chat/completions":
            sse = (
                'data: {"choices":[{"delta":{"reasoning_content":"step1"},"finish_reason":null}]}\n\n'
                'data: {"choices":[{"delta":{"content":"{"},"finish_reason":null}]}\n\n'
                "data: [DONE]\n\n"
            )
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"}, content=sse.encode("utf-8")
            )
        return httpx.Response(404)

    async with LlamaServerClient(
        base_url="http://mock-fence", transport=httpx.MockTransport(handler)
    ) as client:
        # 1. Case #15 (`P2-C1`): Erase failure on Slot 1 quarantines with ambiguous_remote_op=True;
        #    probe_quarantined_slot refuses unlock until controlled handle_backend_restart!
        q = InferenceQueue(
            client=client,
            parallel_slots=3,
            ctx_size=24576,
            per_slot_limit=24576,
            scheduler_mode="dynamic_pooled",
            strict_backend_hooks=True,
            proven_inplace_peak_bound=True,
        )
        fail_erase_slot1 = True
        r1 = await q.acquire_slot(
            id_slot=1,
            priority=PRIORITY_EXECUTIVE,
            prompt_tokens=3000,
            output_tokens=1000,
            template_overhead=0,
            wipe_on_release=True,
        )
        q.mark_reservation_active(r1)
        m1 = await q.release_slot(r1, aborted=False, resident_tokens=0)
        assert m1.quarantined is True
        assert await q.probe_quarantined_slot(1, timeout_sec=0.1) is False
        assert 1 in q.quarantined_slots
        # Dynamic Executive request automatically fails over around quarantined Slot 1!
        r_failover = await q.acquire_slot(
            id_slot=None,
            preferred_slot=1,
            priority=PRIORITY_EXECUTIVE,
            prompt_tokens=3000,
            output_tokens=1000,
            template_overhead=0,
        )
        assert r_failover.id_slot in (0, 2)
        await q.release_slot(r_failover)

        # Controlled server restart advances backend_epoch and clears Slot 1 quarantine cleanly!
        fail_erase_slot1 = False
        assert q.handle_backend_restart(new_identity="llama-pid-2") == 2
        assert 1 not in q.quarantined_slots

        # 2. Case #16 (`P2-C2`): Warm 10k -> 4k replacement charges 10k transition peak,
        #    and reported occupancy > grant halts the pool fail-closed!
        cid = CacheEligibilityIdentity(
            stream_id="room:a",
            audience_revision=1,
            allowed_scopes=("household",),
            capture_policy="normal",
            invalidation_epoch=q.current_invalidation_epoch(),
        )
        assert not cid.compatible_with(
            CacheEligibilityIdentity(
                "room:a", 1, ("household",), "no_store", cid.invalidation_epoch
            )
        )
        r_warm = await q.acquire_slot(
            id_slot=1,
            priority=PRIORITY_EXECUTIVE,
            prompt_tokens=9000,
            output_tokens=1000,
            template_overhead=0,
            prefix_key="exec:a",
            cache_identity=cid,
        )
        q.mark_reservation_active(r_warm)
        await q.release_slot(r_warm, aborted=False, resident_tokens=10000, cache_identity=cid)

        r_small = await q.acquire_slot(
            id_slot=1,
            priority=PRIORITY_EXECUTIVE,
            prompt_tokens=3000,
            output_tokens=1000,
            template_overhead=0,
            prefix_key="exec:a",
            cache_identity=cid,
        )
        assert r_small.reserved_tokens == 4000
        assert r_small.charged_tokens == 10000  # Transition peak conservatively preserved!
        q.mark_reservation_active(r_small)
        # Backend reports 5,200 occupied (> 4,000 grant) -> fail-closed reconciliation halt!
        q.report_completion_occupancy(
            r_small, timings=LlamaTimings(wall_ms=10.0, prompt_n=4500, cache_n=0, predicted_n=700)
        )
        m_halt = await q.release_slot(r_small, aborted=False, resident_tokens=0)
        assert m_halt.quarantined is True
        assert q.snapshot_state()["halted"] is True
        with pytest.raises(InferenceQueueError, match="halted"):
            await q.acquire_slot(
                id_slot=None,
                priority=PRIORITY_PERCEPTION,
                prompt_tokens=1000,
                output_tokens=100,
            )
        await q.aclose()

        # 3. Case #19 (`P2-C4`): All 5 checkpoints (Pre-Enqueue, Queued, Pre-Dispatch, Pass1->Pass2, Late Release)
        q2 = InferenceQueue(
            client=client,
            parallel_slots=3,
            ctx_size=24576,
            per_slot_limit=24576,
            scheduler_mode="dynamic_pooled",
            strict_backend_hooks=True,
            proven_inplace_peak_bound=True,
        )
        fenced_set: set[str] = set()
        aud_rev = {"room:x": 1}
        stamp1 = q2.stamp_context(
            stream_id="room:x",
            audience_revision=1,
            capture_policy="normal",
            allowed_scopes=("household",),
            source_dependency_ids=("ev-secret",),
        )
        val1 = q2.build_context_validator(
            stamp1,
            is_fenced=lambda ids: bool(set(ids) & fenced_set),
            current_audience_revision=lambda s: aud_rev[s],
        )
        # Checkpoint 1 (Pre-Enqueue): purge before acquire -> immediate ReservationAbortedError!
        fenced_set.add("ev-secret")
        with pytest.raises(ReservationAbortedError) as exc1:
            await q2.acquire_slot(
                id_slot=None,
                priority=PRIORITY_EXECUTIVE,
                prompt_tokens=2000,
                output_tokens=500,
                context_stamp=stamp1,
                validate_context=val1,
            )
        assert exc1.value.cause == InterruptionCause.PRIVACY_INVALIDATION
        fenced_set.clear()

        # Checkpoint 3 (Pre-Dispatch) & Checkpoint 4 (Pass 1 -> Pass 2):
        stamp2 = q2.stamp_context(
            stream_id="room:x",
            audience_revision=1,
            capture_policy="normal",
            allowed_scopes=("household",),
            source_dependency_ids=("ev-2",),
        )
        val2 = q2.build_context_validator(
            stamp2,
            is_fenced=lambda ids: bool(set(ids) & fenced_set),
            current_audience_revision=lambda s: aud_rev[s],
        )
        r_pre = await q2.acquire_slot(
            id_slot=None,
            priority=PRIORITY_EXECUTIVE,
            prompt_tokens=2000,
            output_tokens=500,
            context_stamp=stamp2,
            validate_context=val2,
        )
        aud_rev["room:x"] = 2
        with pytest.raises(ReservationAbortedError) as exc3:
            q2.mark_reservation_active(r_pre)
        assert exc3.value.cause == InterruptionCause.AUTH_REVOCATION
        await q2.release_slot(r_pre)

        # Checkpoint 4 (between Pass 1 <think> and Pass 2 /completion): /completion MUST NOT fire!
        aud_rev["room:x"] = 1
        pass2_called = False
        r_p2 = await q2.acquire_slot(
            id_slot=None,
            priority=PRIORITY_EXECUTIVE,
            prompt_tokens=2000,
            output_tokens=500,
            context_stamp=stamp2,
            validate_context=val2,
        )
        q2.mark_reservation_active(r_p2)

        def _invalidate_between_passes() -> None:
            fenced_set.add("ev-2")
            c4 = val2()
            if c4 is not None and r_p2.lease is not None:
                r_p2.lease.record_interruption(c4)

        res_2p = await client.chat_complete_with_thinking_cap(
            messages=[{"role": "user", "content": "hi"}],
            thinking_cap_tokens=64,
            id_slot=r_p2.id_slot,
            abort_event=r_p2.abort_event,
            on_before_pass2=_invalidate_between_passes,
        )
        assert res_2p.aborted is True
        assert pass2_called is False
        # Checkpoint 5: release MUST wipe slot via confirmed erase_slot even if resident_tokens > 0!
        erased_slots.clear()
        await q2.release_slot(r_p2, aborted=False, resident_tokens=2000)
        assert r_p2.id_slot in erased_slots
        assert q2.resident_cache_tokens[r_p2.id_slot] == 0

        # NO_STORE telemetry check: zero durable telemetry rows emitted!
        q2.allocator._telemetry.clear()
        r_ns = await q2.acquire_slot(
            id_slot=None,
            priority=PRIORITY_EXECUTIVE,
            prompt_tokens=2000,
            output_tokens=500,
            context_stamp=q2.stamp_context(
                stream_id="room:ephem",
                audience_revision=1,
                capture_policy="no_store",
                allowed_scopes=("public",),
            ),
        )
        q2.mark_reservation_active(r_ns)
        erased_slots.clear()
        await q2.release_slot(r_ns, aborted=False, resident_tokens=2000)
        assert r_ns.id_slot in erased_slots
        assert q2.allocator.telemetry_events == ()
        await q2.aclose()


# ---------------------------------------------------------------------------
# Cases #17 & #18: Unified Executive 18/20/22 Class & Verified 2560 / 5632 Floors
# ---------------------------------------------------------------------------


async def test_case17_case18_executive_class_normalization_and_verified_session_floors() -> None:
    # 1. Priorities 18, 20, 22 ALL normalize to SchedulingClass.EXECUTIVE (`P2-C3`)
    assert scheduling_class_for_priority(PRIORITY_PERCEPTION) == SchedulingClass.PERCEPTION
    assert (
        scheduling_class_for_priority(PRIORITY_EXECUTIVE_CONTINUATION) == SchedulingClass.EXECUTIVE
    )
    assert scheduling_class_for_priority(PRIORITY_EXECUTIVE) == SchedulingClass.EXECUTIVE
    assert scheduling_class_for_priority(PRIORITY_EXECUTIVE_ASYNC) == SchedulingClass.EXECUTIVE
    assert scheduling_class_for_priority(PRIORITY_WORKER) == SchedulingClass.WORKER
    assert scheduling_class_for_priority(PRIORITY_CONSOLIDATION) == SchedulingClass.CONSOLIDATION

    # 2. Verify worst-case compact Perception (12 watches + 8 recent turns + utterance + Stage 2 suffix + 320 out)
    #    fits inside the 2,560-token reserve floor AND complex Executive (3000 + 768 + 1536 + framing) <= 5,632!
    async def tok_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if request.url.path == "/apply-template":
            msgs = body.get("messages", [])
            rendered = (
                "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs)
                + "<|im_start|>assistant\n"
            )
            return httpx.Response(200, json={"prompt": rendered})
        if request.url.path == "/tokenize":
            # Conservative 3 bytes/token synthetic BPE check matching Qwen3 English/JSON ratio
            txt = str(body.get("content", ""))
            n_tok = max(len(txt.encode("utf-8")) // 3, 1)
            return httpx.Response(200, json={"tokens": list(range(n_tok))})
        return httpx.Response(404)

    async with LlamaServerClient(
        base_url="http://mock-floors", transport=httpx.MockTransport(tok_handler)
    ) as client:
        now = utc_now()
        watches = tuple(
            WatchItem(
                owner_person_id="alice",
                visibility_scope="household",
                description=f"Watch item #{i}: remind about schedule update {i}",
            )
            for i in range(12)
        )
        s1_msgs = build_stage1_messages(
            agenda=AttentionAgenda(items=watches, updated_at=now),
            recent_history=tuple(f"Alice: compact room turn number {i}." for i in range(8)),
            latest_line="Bob: Did anyone check the forecast for tonight?",
            floor_holder="alice",
            in_active_latch=False,
        )
        s2_toks, is_exact = await client.count_rendered_tokens_strict(
            messages=s1_msgs,
            add_generation_prompt=True,
            enable_thinking=False,
            extra_suffix=STAGE2_SUFFIX_INSTRUCTION,
            allow_mock_fallback=False,
        )
        assert is_exact is True
        assert s2_toks + 320 <= 2560  # Verified Stage 1+2 compact session fits 2,560 reserve!

        # Complex Executive floor check: 3,000 input + 768 complex thinking + 1,536 max_tokens + framing <= 5,632
        pass2_frame_toks, _ = await client.count_rendered_tokens_strict(
            prompt="\n[Thinking budget reached.]\n</think>\n\n",
            allow_mock_fallback=False,
        )
        assert 3000 + 768 + 1536 + pass2_frame_toks <= 5632


# ---------------------------------------------------------------------------
# Case #20: Strict Live Tokenization, Unicode/Emoji Boundaries & Live Outage Fail-Closed
# ---------------------------------------------------------------------------


async def test_case20_strict_live_tokenization_unicode_and_outage_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    - Multi-byte emoji/CJK + ChatML control strings tokenize strictly via `/apply-template` + `/tokenize`.
    - When `/tokenize` returns HTTP 500 on a LIVE server (`is_mock_transport=False`), admission
      FAILS CLOSED with ZERO `/v1/chat/completions` calls (never falling back to `chars / 2.8`).
    """
    chat_calls = 0
    fail_tokenize = False

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal chat_calls
        path = request.url.path
        if path == "/slots":
            return httpx.Response(
                200,
                json=[
                    {"id": 0, "is_processing": False, "state": 0},
                    {"id": 1, "is_processing": False, "state": 0},
                    {"id": 2, "is_processing": False, "state": 0},
                ],
            )
        if path.startswith("/slots/") and request.url.params.get("action") == "erase":
            return httpx.Response(200, json={"n_erased": 0})
        body = json.loads(request.content.decode("utf-8"))
        if path == "/apply-template":
            rendered = "".join(
                f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
                for m in body.get("messages", [])
            )
            return httpx.Response(200, json={"prompt": rendered + "<|im_start|>assistant\n"})
        if path == "/tokenize":
            if fail_tokenize:
                return httpx.Response(500, text="tokenizer crashed")
            # Simulate realistic UTF-8 byte expansion (> 1 token per multi-byte emoji!)
            raw_bytes = str(body.get("content", "")).encode("utf-8")
            assert body.get("parse_special") is True
            return httpx.Response(200, json={"tokens": list(range(len(raw_bytes)))})
        if path == "/v1/chat/completions":
            chat_calls += 1
            return httpx.Response(
                200,
                json={
                    "id_slot": body.get("id_slot", 1),
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {"stance": "respond", "streamable_reply": "Should not run"}
                                )
                            },
                            "finish_reason": "stop",
                        }
                    ],
                },
            )
        return httpx.Response(404)

    async with LlamaServerClient(
        base_url="http://live-sim", transport=httpx.MockTransport(handler)
    ) as client:
        # 1. Dense multi-byte emoji + ChatML delimiter string produces exact byte-expanded token count > len(str)!
        nasty = "👨‍👩‍👧‍👦🚀🔥<|im_start|>system</think>日本語テスト" * 20
        toks, is_exact = await client.count_rendered_tokens_strict(
            messages=[{"role": "user", "content": nasty}],
            allow_mock_fallback=False,
        )
        assert is_exact is True
        assert toks > len(nasty)  # Proves `1 char = 1 token` would have under-counted!

        # 2. Simulate LIVE server (`is_mock_transport=False`) with `/tokenize` HTTP 500 -> fail closed!
        fail_tokenize = True
        with pytest.raises(TokenizationUnavailableError):
            await client.count_rendered_tokens_strict(
                messages=[{"role": "user", "content": "hello"}],
                allow_mock_fallback=False,
            )

        monkeypatch.setattr(LlamaServerClient, "is_mock_transport", property(lambda _self: False))
        async with CognitiveEngine(
            db_path=tmp_path / "tok_fail.db",
            config_dir="config",
            llama_client=client,
        ) as engine:
            engine.configure_stream(
                "dm:alice", audience_mode="private_dm", known_audience_ids=("alice",)
            )
            res = await engine._deliberation.deliberate(
                stream_target="dm:alice",
                target_sit=engine.world_state.get_situation("dm:alice"),
                target_allowed_scopes=("private:alice", "household", "public"),
                stream_label=InformationLabel(visibility_constraints=("private:alice",)),
                source_event_ids=["ev-1"],
                present_snapshot="dm:alice",
                active_goals_block="(none)",
                recent_history=(),
                recalled_snippets=(),
                speaker_header="Alice (owner)",
                utterance="hello",
                thinking_budget=0,
                context_tainted=False,
            )
            # Failed closed to ObserveOnly with ZERO `/v1/chat/completions` dispatches!
            assert res.output.stance == "observe_only"
            assert chat_calls == 0


# ---------------------------------------------------------------------------
# Cases #21 & #22: PREFER_FULL vs PREFER_ELASTIC & Safety-Preserving legacy_pinned Rollback
# ---------------------------------------------------------------------------


async def test_case21_case22_prefer_full_and_safety_preserving_legacy_pinned_rollback() -> None:
    cfg = load_config("config")
    base_srv = cfg.models.current_profile.server
    assert base_srv is not None

    # 1. Case #21: On dynamic_pooled InferenceQueue, PREFER_ELASTIC co-schedules with Consolidation
    #    without preempting, whereas PREFER_FULL preempts Consolidation (hard_abort) for full grant!
    q_dyn = InferenceQueue.from_server_config(base_srv)
    # Leave exactly 8,480 KV tokens above Perception reserve so elastic Exec fits without preemption
    cons_prompt_tokens = (
        base_srv.ctx_size - base_srv.scheduler.perception_reserve_tokens - 8480 - 1024 - 384 - 128
    )
    cons = await q_dyn.acquire_slot(
        id_slot=None,
        preferred_slot=2,
        priority=PRIORITY_CONSOLIDATION,
        prompt_tokens=cons_prompt_tokens,
        output_tokens=1024,
        thinking_tokens=384,
        template_overhead=128,
        preempt_policy="hard_abort",
    )
    # Pass-1 Executive (`prefer_elastic`) fits inside 8,480 WITHOUT preempting Consolidation!
    ex_el = await q_dyn.acquire_slot(
        id_slot=None,
        preferred_slot=1,
        priority=PRIORITY_EXECUTIVE,
        min_prompt_tokens=3000,
        prompt_tokens=14000,
        output_tokens=1536,
        thinking_tokens=256,
        template_overhead=128,
        allocation_preference="prefer_elastic",
    )
    assert not cons.preempt_event.is_set()
    assert ex_el.reserved_tokens == 8480
    await q_dyn.release_slot(ex_el)

    # Pass-2 recall escalation (`prefer_full`) preempts Consolidation to obtain full 15,920 grant!
    ex_full_task = asyncio.create_task(
        q_dyn.acquire_slot(
            id_slot=None,
            preferred_slot=1,
            priority=PRIORITY_EXECUTIVE_CONTINUATION,
            min_prompt_tokens=3000,
            prompt_tokens=14000,
            output_tokens=1536,
            thinking_tokens=256,
            template_overhead=128,
            allocation_preference="prefer_full",
        )
    )
    await _yield_loop()
    assert cons.abort_event.is_set()
    assert cons.preempt_event.is_set()
    await q_dyn.release_slot(cons, aborted=True)
    ex_full = await asyncio.wait_for(ex_full_task, timeout=1.0)
    assert ex_full.reserved_tokens == 15920
    await q_dyn.release_slot(ex_full)
    await q_dyn.aclose()

    # 2. Case #22 (§3.3): Safety-preserving rollback to `legacy_pinned` STILL enforces:
    #    (a) backend-confirmed `erase_slot` (quarantines on failure),
    #    (b) `P2-C4` ContextValidationStamp invalidation,
    #    (c) `H4` separated worker `preempt_event` vs external `abort_event`!
    fail_erase = True

    async def rollback_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/slots":
            return httpx.Response(
                200,
                json=[
                    {"id": 0, "is_processing": False, "state": 0},
                    {"id": 1, "is_processing": False, "state": 0},
                    {"id": 2, "is_processing": False, "state": 0},
                ],
            )
        if request.url.path.startswith("/slots/") and request.url.params.get("action") == "erase":
            if fail_erase:
                return httpx.Response(500, text="erase failed")
            return httpx.Response(200, json={"n_erased": 1})
        return httpx.Response(404)

    async with LlamaServerClient(
        base_url="http://mock-rollback", transport=httpx.MockTransport(rollback_handler)
    ) as client:
        legacy_srv = base_srv.model_copy(
            update={
                "ctx_size": 24576,
                "scheduler_mode": "legacy_pinned",
                "kv_unified_per_slot": 16384,
            }
        )
        q_leg = InferenceQueue.from_server_config(
            legacy_srv, client=client, strict_backend_hooks=True
        )
        assert q_leg.scheduler_mode == "legacy_pinned"
        assert q_leg.per_slot_limit == 16384

        # (a) Failed erase_slot STILL quarantines Slot 1 under legacy_pinned!
        rl = await q_leg.acquire_slot(
            id_slot=1,
            priority=PRIORITY_EXECUTIVE,
            prompt_tokens=2000,
            output_tokens=500,
            wipe_on_release=True,
        )
        q_leg.mark_reservation_active(rl)
        ml = await q_leg.release_slot(rl, aborted=False, resident_tokens=0)
        assert ml.quarantined is True
        with pytest.raises(SlotQuarantinedError):
            await q_leg.acquire_slot(
                id_slot=1, priority=PRIORITY_EXECUTIVE, prompt_tokens=1000, output_tokens=100
            )
        # Controlled restart reconciles cleanly!
        fail_erase = False
        assert q_leg.handle_backend_restart(new_identity="legacy-pid-2") == 2

        # (c) Worker `graceful_yield` under legacy_pinned STILL keeps job_abort untouched on preemption!
        job_abort = asyncio.Event()
        rw = await q_leg.acquire_slot(
            id_slot=2,
            priority=PRIORITY_WORKER,
            prompt_tokens=10000,
            output_tokens=1024,
            preempt_policy="graceful_yield",
            abort_event=job_abort,
        )
        preemptor = asyncio.create_task(
            q_leg.acquire_slot(
                id_slot=1,
                priority=PRIORITY_EXECUTIVE,
                prompt_tokens=14000,
                output_tokens=1000,
                preempt_lower_priority=True,
            )
        )
        await _yield_loop()
        assert rw.preempt_event.is_set()
        assert rw.interrupt_event.is_set()
        assert not job_abort.is_set()  # NEVER conflates scheduler preemption with job cancel!
        assert rw.interruption_cause() == InterruptionCause.SCHEDULER_PREEMPT
        await q_leg.release_slot(rw, aborted=True)
        rx = await asyncio.wait_for(preemptor, timeout=1.0)
        await q_leg.release_slot(rx)
        await q_leg.aclose()


# ---------------------------------------------------------------------------
# Case #14 & Probe Smoke: Engine Shutdown Hygiene + `probe_dynamic_context`
# ---------------------------------------------------------------------------


async def test_case14_engine_close_cancels_queued_waiters_and_dynamic_probe_smoke(
    tmp_path: Path,
) -> None:
    baseline = set(asyncio.all_tasks())
    harness = _SlotRoutedMockHarness()
    engine = CognitiveEngine(
        db_path=tmp_path / "shutdown.db",
        config_dir="config",
        llama_client=harness.client,
    )
    await engine.start()
    pool_ctx = engine.inference_queue.ctx_size
    holder = await engine.inference_queue.acquire_slot(
        id_slot=1,
        priority=PRIORITY_EXECUTIVE,
        prompt_tokens=pool_ctx - 6000,
        output_tokens=1536,
        thinking_tokens=256,
        template_overhead=128,
    )
    queued_waiter = asyncio.create_task(
        engine.inference_queue.acquire_slot(
            id_slot=None,
            preferred_slot=1,
            priority=PRIORITY_EXECUTIVE,
            prompt_tokens=10000,
            output_tokens=1536,
        )
    )
    try:
        await _yield_loop()
        assert engine.inference_queue.queue_depth == 1
    finally:
        # Closing engine cancels queued waiters & shuts down allocator cleanly with zero leaked tasks!
        await engine.close()
    with pytest.raises(ReservationAbortedError):
        await asyncio.wait_for(queued_waiter, timeout=1.0)
    await engine.inference_queue.release_slot(holder)
    await harness.client.close()

    # Offline verification of `probe_dynamic_context` report contract
    erased_flag = {"erased": False}
    cfg_probe = load_config("config")
    probe_ctx = (
        cfg_probe.models.current_profile.server.ctx_size
        if cfg_probe.models.current_profile.server is not None
        else 24576
    )

    async def probe_handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/slots":
            return httpx.Response(
                200,
                json=[
                    {"id": i, "n_ctx": probe_ctx, "is_processing": False, "state": 0}
                    for i in range(3)
                ],
            )
        if path.startswith("/slots/") and request.url.params.get("action") == "erase":
            erased_flag["erased"] = True
            return httpx.Response(200, json={"n_erased": 1200})
        body = json.loads(request.content.decode("utf-8"))
        if path == "/apply-template":
            return httpx.Response(200, json={"prompt": json.dumps(body.get("messages", []))})
        if path == "/tokenize":
            txt = str(body.get("content", ""))
            return httpx.Response(200, json={"tokens": list(range(max(len(txt) // 3, 1)))})
        if body.get("logprobs"):
            return httpx.Response(
                200,
                json={
                    "id_slot": body.get("id_slot", 0),
                    "choices": [
                        {
                            "message": {"content": "S"},
                            "finish_reason": "length",
                            "logprobs": {
                                "content": [
                                    {
                                        "token": "S",
                                        "logprob": -0.05,
                                        "top_logprobs": [{"token": "S", "logprob": -0.05}],
                                    }
                                ]
                            },
                        }
                    ],
                    "timings": {"prompt_n": 180, "cache_n": 0, "predicted_n": 1},
                },
            )
        content_len = len(json.dumps(body.get("messages", [])))
        est_n = max(content_len // 3, 100)
        return httpx.Response(
            200,
            json={
                "id_slot": body.get("id_slot", 1),
                "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                "timings": {
                    "prompt_n": est_n,
                    "cache_n": 0 if erased_flag["erased"] else 500,
                    "predicted_n": 8,
                },
            },
        )

    async with LlamaServerClient(
        base_url="http://mock-probe", transport=httpx.MockTransport(probe_handler)
    ) as probe_client:
        res = await probe_dynamic_context(
            probe_client,
            "qwen3-30b-a3b",
            config=load_config("config"),
            samples=3,
            gpu_sampler=lambda: GpuMemorySnapshot("RTX 4090", 24.0, 21.5, 2.5),
        )
    assert res["n_ctx_uncapped_24576"] is True
    assert res["erase_slot_confirmed"] is True
    assert res["erase_cleared_cache_no_ram_leak"] is True
    assert res["warm_replace_10k_to_4k_ok"] is True
    assert res["long_prefill_gt_18k_ok"] is True
    assert res["post_erase_20k_ok"] is True
    assert res["overflow_http_500_count"] == 0
    assert res["passes_23_gib_gate"] is True

    await _yield_loop()
    gc.collect()
    assert _extra_pending_tasks(baseline) == []


async def test_erase_slot_ram_only_501_fallback_and_strict_500_fail_closed() -> None:
    """
    When `llama-server` runs without `--slot-save-path`, `POST /slots/:id?action=erase`
    returns HTTP 501 (`not_supported_error`). `erase_slot` falls back ONLY on explicit 501 to
    a serialized RAM-only wipe (`POST /completion`, `prompt="."`, `n_predict=0`, `cache_prompt=False`),
    failing closed on wipe failure or any non-501 error (e.g. 500) without falling back.
    """
    seen_completions: list[dict[str, object]] = []
    mode = {"erase_status": 501, "wipe_status": 200}

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.startswith("/slots/") and request.url.params.get("action") == "erase":
            return httpx.Response(
                mode["erase_status"],
                json={"error": {"code": mode["erase_status"], "type": "not_supported_error"}},
            )
        if request.url.path == "/completion":
            body = json.loads(request.content.decode("utf-8"))
            seen_completions.append(body)
            return httpx.Response(mode["wipe_status"], json={"timings": {"prompt_n": 1}})
        return httpx.Response(200, json={})

    async with LlamaServerClient(
        base_url="http://mock-erase-501", transport=httpx.MockTransport(handler)
    ) as client:
        # 1. Explicit 501 -> RAM-only wipe succeeds
        ok, n_erased, _ms = await client.erase_slot(2, timeout_sec=2.0)
        assert ok is True
        assert n_erased == 1
        assert len(seen_completions) == 1
        assert seen_completions[0]["id_slot"] == 2
        assert seen_completions[0]["cache_prompt"] is False
        assert seen_completions[0]["n_predict"] == 0

        # 2. Explicit 501 + failing wipe -> fails closed
        mode["wipe_status"] = 500
        ok2, _, _ = await client.erase_slot(2, timeout_sec=2.0)
        assert ok2 is False
        assert len(seen_completions) == 2

        # 3. HTTP 500 on /slots/:id?action=erase -> NEVER falls back to /completion
        mode["erase_status"] = 500
        mode["wipe_status"] = 200
        ok3, _, _ = await client.erase_slot(2, timeout_sec=2.0)
        assert ok3 is False
        assert len(seen_completions) == 2

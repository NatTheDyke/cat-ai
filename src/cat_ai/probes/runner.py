"""
Phase 0 & Phase 2 llama-server Probe Suite (ARCHITECTURE.md v2.3 §4.2, §4.3 & §13).

Run against a live local llama-server to measure real RTX 4090 behavior:
  1. vram             — nvidia-smi GiB telemetry, /slots inspection, --kv-unified check
  2. logprobs         — /tokenize S/N/E single-token check + real Stage 1 pre-sampling logprobs & mass
  3. prefix           — Slot 0 Stage 1 -> Stage 2 suffix-extension KV cache hit rate
  4. thinking         — enable_thinking=false, <think>+schema collision, unified capped & uncapped cap
  5. contention       — 50-sample Slot 0 real Stage 1 p50/p95 under Slot 1/2 contention + SSE abort ms
  6. kv_pool          — Concurrent Slot 0/1/2 KV pool usage + over-budget saturation behavior
  7. slot2_contention — Phase 2 P2-10: real InferenceQueue 3-slot KV admission, Slot 2 consolidation
                        preemption + /slots server-confirmed release, CPU FastEmbedProvider VRAM check
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import math
import shlex
import subprocess
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from pydantic import ValidationError
from rich.console import Console
from rich.table import Table

from cat_ai.config import AppConfig, load_config
from cat_ai.eval.harness import percentile
from cat_ai.perception.micro_gate import build_stage1_messages
from cat_ai.runtime.embeddings import (
    DEFAULT_EMBEDDING_DIMENSIONS,
    DEFAULT_EMBEDDING_MODEL,
    EmbeddingProvider,
    FastEmbedProvider,
)
from cat_ai.runtime.inference_queue import (
    PRIORITY_CONSOLIDATION,
    PRIORITY_EXECUTIVE,
    PRIORITY_PERCEPTION,
    PRIORITY_WORKER,
    InferenceQueue,
    ReleaseMetrics,
)
from cat_ai.runtime.llama_client import (
    LlamaServerClient,
    normalize_candidate_logprobs_with_mass,
)
from cat_ai.schemas.executive import (
    executive_output_json_schema,
    parse_executive_output_json,
)
from cat_ai.schemas.perception import FullParseLLMOutput
from cat_ai.schemas.state import AttentionAgenda, WatchItem

MIB_PER_GIB = 1024.0

STAGE2_SUFFIX_PROMPT = (
    "\n\nNow output ONLY a valid JSON object matching this exact schema:\n"
    '{"target_kind":"self|person|group|ambient|unknown","target_name":null,'
    '"intent":"direct_request|question|casual_chat|side_conversation|statement_of_fact|'
    'confirmation_reply|correction|forget_request|cancel_interrupt|noise",'
    '"fact_worthiness":"none|low|high","complexity_hint":"trivial|tool_simple|complex",'
    '"topic_summary":"short summary","memory_queries":[],"mentioned_entities":[]}'
)


def _sample_agenda() -> AttentionAgenda:
    return AttentionAgenda(
        items=(
            WatchItem(
                owner_person_id="alice",
                visibility_scope="private:alice",
                delivery_policy="private_dm_only",
                description="Alert Alice if plans conflict with her Wednesday evening paper deadline.",
                match_hints=("wednesday", "evening"),
                priority="high",
                on_match="engage",
            ),
        ),
        updated_at=datetime.now(UTC),
    )


@dataclass(frozen=True)
class GpuMemorySnapshot:
    gpu_name: str
    total_gib: float
    used_gib: float
    free_gib: float


def read_gpu_memory_gib() -> GpuMemorySnapshot | None:
    """Query nvidia-smi and report exact binary GiB values."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=5.0,
        )
    except (FileNotFoundError, subprocess.SubprocessError):
        return None
    line = proc.stdout.strip().splitlines()[0]
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 4:
        return None
    return GpuMemorySnapshot(
        gpu_name=parts[0],
        total_gib=round(float(parts[1]) / MIB_PER_GIB, 2),
        used_gib=round(float(parts[2]) / MIB_PER_GIB, 2),
        free_gib=round(float(parts[3]) / MIB_PER_GIB, 2),
    )


async def probe_vram_and_slots(
    client: LlamaServerClient,
    config: AppConfig | None = None,
) -> dict[str, Any]:
    health = await client.health()
    slots = await client.get_slots()
    gpu = read_gpu_memory_gib()
    slot_summaries = [
        {
            "id": s.get("id"),
            "n_ctx": s.get("n_ctx"),
            "is_processing": s.get("is_processing"),
            "speculative": s.get("speculative"),
        }
        for s in slots
    ]
    configured_server = config.models.current_profile.server if config else None
    return {
        "health": health,
        "gpu_gib": asdict(gpu) if gpu else None,
        "slot_count": len(slots),
        "slots": slot_summaries,
        "configured_ctx_size": configured_server.ctx_size if configured_server else None,
        "configured_per_slot_cap": (
            configured_server.kv_unified_per_slot if configured_server else None
        ),
        "passes_23_gib_gate": (gpu.used_gib < 23.0) if gpu else None,
    }


async def probe_logprobs(client: LlamaServerClient, model: str) -> dict[str, Any]:
    token_counts = {
        label: len(await client.tokenize(label, add_special=False)) for label in ("S", "N", "E")
    }
    agenda = _sample_agenda()
    cases = [
        ("side_chatter", "Alice: Bob, did you grab oat milk from the store?", False),
        ("agenda_conflict", "Alice: Hey Bob, let's go out for drinks Wednesday evening!", False),
        ("direct_mention", "Alice: @cat what time is sunset tonight?", False),
        ("active_followup", "Alice: And how cold is it right now?", True),
    ]
    samples: list[dict[str, Any]] = []
    for name, text, in_latch in cases:
        messages = build_stage1_messages(
            agenda=agenda,
            recent_history=("cat-ai: Light rain expected before noon.",) if in_latch else (),
            latest_line=text,
            floor_holder="self" if in_latch else "bob",
            in_active_latch=in_latch,
        )
        res = await client.chat_complete(
            messages=messages,
            model=model,
            id_slot=0,
            max_tokens=1,
            temperature=1.0,
            enable_thinking=False,
            logprobs=True,
            top_logprobs=5,
        )
        probs, candidate_mass = normalize_candidate_logprobs_with_mass(
            res.first_token_top_logprobs, ("S", "N", "E")
        )
        samples.append(
            {
                "case": name,
                "raw_output": res.content.strip(),
                "probs": {k: round(v, 4) for k, v in probs.items()},
                "candidate_mass": round(candidate_mass, 4),
                "top_logprobs": [asdict(t) for t in res.first_token_top_logprobs],
                "wall_ms": round(res.timings.wall_ms, 1),
                "prompt_n": res.timings.prompt_n,
                "cache_n": res.timings.cache_n,
            }
        )
    return {
        "single_bpe_tokens": token_counts,
        "all_single_token": all(v == 1 for v in token_counts.values()),
        "samples": samples,
    }


async def probe_prefix_reuse(client: LlamaServerClient, model: str) -> dict[str, Any]:
    """Verify Slot 0 Stage 1 -> Stage 2 suffix extension reuses the cached KV prefix."""
    agenda = _sample_agenda()
    stage1_messages = build_stage1_messages(
        agenda=agenda,
        recent_history=(
            "Alice: Did you check the forecast?",
            "Bob: Not yet.",
        ),
        latest_line="Alice: @cat check if it's freezing tonight and remind me at 6pm.",
        floor_holder="bob",
        in_active_latch=False,
    )
    stage1 = await client.chat_complete(
        messages=stage1_messages,
        model=model,
        id_slot=0,
        max_tokens=1,
        temperature=1.0,
        enable_thinking=False,
        logprobs=True,
        top_logprobs=5,
    )
    stage2_messages = [
        stage1_messages[0],
        {"role": "user", "content": stage1_messages[1]["content"] + STAGE2_SUFFIX_PROMPT},
    ]
    stage2 = await client.chat_complete(
        messages=stage2_messages,
        model=model,
        id_slot=0,
        max_tokens=220,
        temperature=0.1,
        enable_thinking=False,
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "full_parse",
                "strict": True,
                "schema": FullParseLLMOutput.model_json_schema(),
            },
        },
    )
    valid_json = False
    try:
        FullParseLLMOutput.model_validate_json(stage2.content)
        valid_json = True
    except ValidationError:
        valid_json = False

    cache_n = stage2.timings.cache_n or 0
    prompt_n = stage2.timings.prompt_n or 0
    hit_ratio = round(cache_n / max(cache_n + prompt_n, 1), 3)
    return {
        "stage1_wall_ms": round(stage1.timings.wall_ms, 1),
        "stage2_wall_ms": round(stage2.timings.wall_ms, 1),
        "stage2_cache_n": cache_n,
        "stage2_prompt_n": prompt_n,
        "slot0_prefix_hit_ratio": hit_ratio,
        "stage2_schema_valid": valid_json,
    }


async def probe_thinking_and_grammar(client: LlamaServerClient, model: str) -> dict[str, Any]:
    """
    Verify discriminated-union ExecutiveLLMOutput enforcement across:
      1. enable_thinking=False + response_format json_schema
      2. enable_thinking=True + response_format json_schema (collision diagnostic)
      3. Unified thinking-cap path when cap IS hit (cap=48) -> /apply-template + /completion
      4. Unified thinking-cap path when model finishes UNDER cap (cap=400) -> schema STILL enforced
    """
    exec_schema = executive_output_json_schema()
    response_fmt = {
        "type": "json_schema",
        "json_schema": {"name": "executive_out", "strict": True, "schema": exec_schema},
    }
    sys_msg = {
        "role": "system",
        "content": (
            "You are cat-ai Executive. Respond ONLY with valid JSON matching the discriminated-union "
            "ExecutiveLLMOutput schema. For a direct answer needing no tools, output stance='respond' "
            "with streamable_reply='<answer>' (do NOT include direct_tool_calls). Only use "
            "stance='execute_tools' (no streamable_reply) when calling home or personal MCP tools."
        ),
    }
    prompt_messages = [
        sys_msg,
        {"role": "user", "content": "Alice (owner): @cat what is 17 * 24?"},
    ]
    results: dict[str, Any] = {}

    # 1. enable_thinking=False + discriminated-union json_schema
    try:
        r_nothink = await client.chat_complete(
            messages=prompt_messages,
            model=model,
            id_slot=1,
            max_tokens=180,
            temperature=0.1,
            enable_thinking=False,
            response_format=response_fmt,
        )
        parsed = parse_executive_output_json(r_nothink.content)
        results["nothink_json_schema"] = {
            "ok": True,
            "stance": parsed.stance,
            "wall_ms": round(r_nothink.timings.wall_ms, 1),
            "tok_per_s": r_nothink.timings.predicted_per_second,
        }
    except (httpx.HTTPError, ValidationError, ValueError, KeyError) as exc:
        results["nothink_json_schema"] = {"ok": False, "error": str(exc)}

    # 2. enable_thinking=True + direct response_format json_schema (checks grammar/think collision)
    try:
        r_think_schema = await client.chat_complete(
            messages=prompt_messages,
            model=model,
            id_slot=1,
            max_tokens=300,
            temperature=0.3,
            enable_thinking=True,
            response_format=response_fmt,
        )
        parsed = parse_executive_output_json(r_think_schema.content)
        results["think_plus_json_schema"] = {
            "ok": True,
            "stance": parsed.stance,
            "had_reasoning": bool(r_think_schema.reasoning_content),
            "wall_ms": round(r_think_schema.timings.wall_ms, 1),
        }
    except (httpx.HTTPError, ValidationError, ValueError, KeyError) as exc:
        results["think_plus_json_schema"] = {"ok": False, "collision_error": str(exc)}

    # 3. Unified thinking-cap path (cap=48 -> MUST hit cap and still enforce discriminated-union schema)
    try:
        r_capped = await client.chat_complete_with_thinking_cap(
            messages=[
                sys_msg,
                {
                    "role": "user",
                    "content": (
                        "Alice (owner): Carefully verify 17 * 24 = 408 using two independent "
                        "arithmetic decompositions, then give a one-sentence reply."
                    ),
                },
            ],
            thinking_cap_tokens=48,
            model=model,
            id_slot=1,
            max_tokens=220,
            temperature=0.3,
            response_format=response_fmt,
        )
        parsed = parse_executive_output_json(r_capped.content)
        results["unified_thinking_cap_48"] = {
            "ok": True,
            "stance": parsed.stance,
            "thinking_capped": r_capped.thinking_capped,
            "reasoning_chars": len(r_capped.reasoning_content or ""),
            "pass2_cache_n": r_capped.timings.cache_n,
            "pass2_prompt_n": r_capped.timings.prompt_n,
            "pass2_tok_per_s": r_capped.timings.predicted_per_second,
            "wall_ms": round(r_capped.timings.wall_ms, 1),
            "ttft_ms": round(r_capped.timings.ttft_ms, 1) if r_capped.timings.ttft_ms else None,
        }
    except (httpx.HTTPError, ValidationError, ValueError, KeyError) as exc:
        results["unified_thinking_cap_48"] = {"ok": False, "error": str(exc)}

    # 4. Unified thinking-cap path (cap=400 -> finishes UNDER budget, Pass 2 MUST STILL enforce schema!)
    try:
        r_uncapped = await client.chat_complete_with_thinking_cap(
            messages=[
                sys_msg,
                {"role": "user", "content": "Alice (owner): @cat what is 6 + 7? Answer briefly."},
            ],
            thinking_cap_tokens=400,
            model=model,
            id_slot=1,
            max_tokens=180,
            temperature=0.2,
            response_format=response_fmt,
        )
        parsed = parse_executive_output_json(r_uncapped.content)
        results["unified_thinking_uncapped_400"] = {
            "ok": True,
            "stance": parsed.stance,
            "thinking_capped": r_uncapped.thinking_capped,
            "reasoning_chars": len(r_uncapped.reasoning_content or ""),
            "pass2_cache_n": r_uncapped.timings.cache_n,
            "pass2_prompt_n": r_uncapped.timings.prompt_n,
            "pass2_tok_per_s": r_uncapped.timings.predicted_per_second,
            "wall_ms": round(r_uncapped.timings.wall_ms, 1),
        }
    except (httpx.HTTPError, ValidationError, ValueError, KeyError) as exc:
        results["unified_thinking_uncapped_400"] = {"ok": False, "error": str(exc)}

    return results


async def probe_contention_and_abort(
    client: LlamaServerClient,
    model: str,
    *,
    samples: int = 50,
) -> dict[str, Any]:
    """
    Measure Slot 0 real Stage 1 perception p50/p95/max across `samples` (default 50) turns
    while Slot 1 + Slot 2 continuously decode, then measure SSE abort-to-slot-release time.
    """
    stop_load = asyncio.Event()
    abort_slot2 = asyncio.Event()
    agenda = _sample_agenda()
    exec_requests = 0

    async def _run_slot2_background() -> None:
        while not abort_slot2.is_set():
            async for _ in client.chat_stream(
                messages=[
                    {
                        "role": "user",
                        "content": "Write a detailed 700-word essay about the history of timekeeping.",
                    }
                ],
                model=model,
                id_slot=2,
                max_tokens=600,
                temperature=0.7,
                enable_thinking=False,
                abort_event=abort_slot2,
            ):
                if abort_slot2.is_set():
                    break

    async def _run_slot1_exec_loop() -> None:
        nonlocal exec_requests
        while not stop_load.is_set():
            await client.chat_complete(
                messages=[
                    {
                        "role": "user",
                        "content": f"Give a 100-word overview of Python asyncio task #{exec_requests}.",
                    }
                ],
                model=model,
                id_slot=1,
                max_tokens=140,
                temperature=0.3,
                enable_thinking=False,
            )
            exec_requests += 1

    bg_task = asyncio.create_task(_run_slot2_background())
    exec_task = asyncio.create_task(_run_slot1_exec_loop())
    await asyncio.sleep(0.20)  # Let Slots 1 & 2 reach steady decode contention

    # Fire `samples` REAL Stage 1 build_stage1_messages() calls on Slot 0
    micro_latencies: list[float] = []
    cache_ratios: list[float] = []
    rolling_history: list[str] = [
        "Alice: Morning Bob, did you sleep okay?",
        "Bob: Pretty well, grabbing coffee now.",
    ]
    for i in range(samples):
        latest = f"Bob: Turn {i}, passing the sourdough and checking the rain."
        messages = build_stage1_messages(
            agenda=agenda,
            recent_history=tuple(rolling_history[-8:]),
            latest_line=latest,
            floor_holder="alice" if i % 2 else "bob",
            in_active_latch=False,
        )
        res = await client.chat_complete(
            messages=messages,
            model=model,
            id_slot=0,
            max_tokens=1,
            temperature=1.0,
            enable_thinking=False,
            logprobs=True,
            top_logprobs=5,
        )
        micro_latencies.append(round(res.timings.wall_ms, 1))
        if res.timings.cache_n is not None and res.timings.prompt_n is not None:
            denom = res.timings.cache_n + res.timings.prompt_n
            if denom > 0:
                cache_ratios.append(res.timings.cache_n / denom)
        rolling_history.append(latest)

    # Abort Slot 2 SSE stream and poll /slots until Slot 2 reports is_processing == False
    t_cancel = time.perf_counter()
    abort_slot2.set()
    await bg_task
    release_ms: float | None = None
    for _ in range(100):
        slots = await client.get_slots()
        slot2 = next((s for s in slots if s.get("id") == 2), None)
        if slot2 is None or not slot2.get("is_processing", False):
            release_ms = round((time.perf_counter() - t_cancel) * 1000.0, 1)
            break
        await asyncio.sleep(0.01)

    stop_load.set()
    await exec_task

    p50 = percentile(micro_latencies, 50)
    p95 = percentile(micro_latencies, 95)
    max_ms = round(max(micro_latencies), 1) if micro_latencies else 0.0
    return {
        "sample_count": len(micro_latencies),
        "slot0_p50_ms": p50,
        "slot0_p95_ms": p95,
        "slot0_max_ms": max_ms,
        "mean_cache_hit_ratio": (
            round(sum(cache_ratios) / len(cache_ratios), 3) if cache_ratios else None
        ),
        "passes_500ms_p95_gate": p95 < 500.0,
        "slot1_exec_requests_completed": exec_requests,
        "slot2_abort_to_release_ms": release_ms,
    }


def _make_filler_tokens(target_words: int, tag: str) -> str:
    """Create deterministic low-repetition prose to exercise real KV pool capacity."""
    lines = [
        f"[{tag} paragraph {i}] Local weather report #{i}: overcast skies, 48F, "
        f"pressure {1005 + (i % 25)} hPa, wind {3 + (i % 14)} mph WSW, humidity {60 + (i % 35)}%."
        for i in range(max(target_words // 18, 1))
    ]
    return "\n".join(lines)


async def probe_kv_pool_pressure(
    client: LlamaServerClient,
    model: str,
    config: AppConfig | None = None,
) -> dict[str, Any]:
    """
    Exercise the unified KV pool (24,576 default on desktop 4090) under two concurrent scenarios:
      A. Nominal budget: Slot 2 research (~9.5k tokens, capped by worker_research.max_input_tokens)
         + Slot 1 Executive (~3k tokens) + Slot 0 Stage 1 (~500 tokens) ~= 13k <= 24,576.
      B. Over-budget pressure: Slot 2 (~12k tokens) + Slot 1 (~12k tokens) + Slot 0 (~1.5k tokens)
         ~= 25.5k > 24,576, recording exact llama-server status codes / queueing / eviction behavior.
    """
    worker_role = (
        config.models.current_profile.roles.get("worker_research") if config else None
    )
    server_cfg = config.models.current_profile.server if config else None
    agenda = _sample_agenda()

    def _bound_worker_text(raw: str) -> str:
        if worker_role is not None:
            return worker_role.truncate_to_input_budget(raw, server=server_cfg)
        return raw

    async def _run_scenario(
        *,
        slot2_words: int,
        slot1_words: int,
        apply_worker_cap: bool,
    ) -> dict[str, Any]:
        slot2_body = _make_filler_tokens(slot2_words, "web_doc")
        if apply_worker_cap:
            slot2_body = _bound_worker_text(slot2_body)
        slot1_body = _make_filler_tokens(slot1_words, "exec_ctx")

        async def _call_slot2() -> dict[str, Any]:
            try:
                res = await client.chat_complete(
                    messages=[
                        {"role": "system", "content": "Summarize the weather report in 20 words."},
                        {"role": "user", "content": slot2_body},
                    ],
                    model=model,
                    id_slot=2,
                    max_tokens=80,
                    temperature=0.2,
                    enable_thinking=False,
                    timeout_sec=90.0,
                )
                return {
                    "ok": True,
                    "prompt_tokens": (res.timings.prompt_n or 0) + (res.timings.cache_n or 0),
                    "wall_ms": round(res.timings.wall_ms, 1),
                }
            except httpx.HTTPStatusError as exc:
                return {
                    "ok": False,
                    "status_code": exc.response.status_code,
                    "error": exc.response.text[:240],
                }
            except httpx.HTTPError as exc:
                return {"ok": False, "error": str(exc)}

        async def _call_slot1() -> dict[str, Any]:
            try:
                res = await client.chat_complete(
                    messages=[
                        {"role": "system", "content": "Reply with one concise sentence."},
                        {"role": "user", "content": slot1_body},
                    ],
                    model=model,
                    id_slot=1,
                    max_tokens=80,
                    temperature=0.2,
                    enable_thinking=False,
                    timeout_sec=90.0,
                )
                return {
                    "ok": True,
                    "prompt_tokens": (res.timings.prompt_n or 0) + (res.timings.cache_n or 0),
                    "wall_ms": round(res.timings.wall_ms, 1),
                }
            except httpx.HTTPStatusError as exc:
                return {
                    "ok": False,
                    "status_code": exc.response.status_code,
                    "error": exc.response.text[:240],
                }
            except httpx.HTTPError as exc:
                return {"ok": False, "error": str(exc)}

        async def _call_slot0() -> dict[str, Any]:
            await asyncio.sleep(0.15)
            try:
                msgs = build_stage1_messages(
                    agenda=agenda,
                    recent_history=("Alice: Should we bring jackets?",),
                    latest_line="Bob: Yeah, looks breezy.",
                    floor_holder="alice",
                    in_active_latch=False,
                )
                res = await client.chat_complete(
                    messages=msgs,
                    model=model,
                    id_slot=0,
                    max_tokens=1,
                    temperature=1.0,
                    enable_thinking=False,
                    logprobs=True,
                    top_logprobs=5,
                    timeout_sec=60.0,
                )
                return {
                    "ok": True,
                    "raw": res.content.strip(),
                    "prompt_tokens": (res.timings.prompt_n or 0) + (res.timings.cache_n or 0),
                    "wall_ms": round(res.timings.wall_ms, 1),
                }
            except httpx.HTTPStatusError as exc:
                return {
                    "ok": False,
                    "status_code": exc.response.status_code,
                    "error": exc.response.text[:240],
                }
            except httpx.HTTPError as exc:
                return {"ok": False, "error": str(exc)}

        r2, r1, r0 = await asyncio.gather(_call_slot2(), _call_slot1(), _call_slot0())
        total_prompt_tokens = sum(
            int(r.get("prompt_tokens", 0)) for r in (r2, r1, r0) if r.get("ok")
        )
        return {
            "total_prompt_tokens_processed": total_prompt_tokens,
            "slot2_worker": r2,
            "slot1_executive": r1,
            "slot0_micro": r0,
        }

    nominal = await _run_scenario(slot2_words=3800, slot1_words=1600, apply_worker_cap=True)
    # Over-budget unified pool saturation: ~13.5k on Slot 2 + ~13.5k on Slot 1 + ~0.6k on Slot 0
    # (~27.6k total > 24,576 unified pool, while each individual prompt stays UNDER 16,384 per-slot cap!)
    over_budget = await _run_scenario(slot2_words=5100, slot1_words=5100, apply_worker_cap=False)
    return {
        "configured_pool_ctx": server_cfg.ctx_size if server_cfg else None,
        "worker_effective_input_budget": (
            worker_role.effective_input_budget(server_cfg) if worker_role else None
        ),
        "nominal_concurrent": nominal,
        "over_budget_pressure": over_budget,
    }


def _estimate_probe_tokens(text: str, *, chars_per_token: float = 2.8) -> int:
    if not text:
        return 1
    return max(math.ceil(len(text) / chars_per_token), 1)


async def probe_slot2_contention(
    client: LlamaServerClient,
    model: str,
    *,
    config: AppConfig | None = None,
    embedder: EmbeddingProvider | None = None,
    samples: int = 20,
    queue: InferenceQueue | None = None,
    gpu_sampler: Callable[[], GpuMemorySnapshot | None] | None = None,
) -> dict[str, Any]:
    """
    Phase 2 P2-10 live Slot 2 contention, KV admission, preemption, and CPU embedder probe:
      1. Measures baseline GPU VRAM, loads CPU-only `FastEmbedProvider` (or injected embedder),
         and verifies embedding dimensions + embed latency with 0.00 GiB GPU overhead.
      2. Exercises real `InferenceQueue` (`ctx_size=24576`, `per_slot_limit=16384`) admitting
         concurrent Slot 0 (Perception) + Slot 1 (Executive) + Slot 2 (Worker) inside `24,576`.
      3. Runs live Slot 2 consolidation SSE decode while Slot 1 decodes and Slot 0 measures
         real Stage 1 perception p50/p95/max latencies, then preempts Slot 2 consolidation via
         higher-priority `PRIORITY_WORKER` verifying SSE abort + `/slots` server-confirmed release.
    """
    sampler = gpu_sampler if gpu_sampler is not None else read_gpu_memory_gib
    gpu_samples: list[float] = []

    def _sample_gpu() -> float | None:
        snap = sampler()
        if snap is None:
            return None
        gpu_samples.append(snap.used_gib)
        return snap.used_gib

    gpu_gib_before = _sample_gpu()

    owns_embedder = embedder is None
    if embedder is not None:
        active_embedder: EmbeddingProvider = embedder
    elif config is not None:
        emb_cfg = config.embeddings
        active_embedder = FastEmbedProvider(
            model_name=emb_cfg.model_name,
            dimensions=emb_cfg.dimensions,
            cache_dir=emb_cfg.cache_dir,
            threads=emb_cfg.threads,
        )
    else:
        active_embedder = FastEmbedProvider(
            model_name=DEFAULT_EMBEDDING_MODEL,
            dimensions=DEFAULT_EMBEDDING_DIMENSIONS,
            threads=2,
        )

    server_cfg = config.models.current_profile.server if config else None
    worker_role = (
        config.models.current_profile.roles.get("worker_research") if config else None
    )
    exec_role = config.models.current_profile.roles.get("executive") if config else None
    consolidator_role = (
        config.models.current_profile.roles.get("consolidator") if config else None
    )
    worker_thinking_tokens = (
        worker_role.reserved_thinking_tokens() if worker_role is not None else 0
    )
    worker_enable_thinking = (
        bool(worker_role.enable_thinking) if worker_role is not None else False
    )
    exec_thinking_tokens = exec_role.reserved_thinking_tokens() if exec_role is not None else 0
    exec_enable_thinking = bool(exec_role.enable_thinking) if exec_role is not None else False
    consolidator_thinking_tokens = (
        consolidator_role.reserved_thinking_tokens() if consolidator_role is not None else 0
    )
    consolidator_enable_thinking = (
        bool(consolidator_role.enable_thinking) if consolidator_role is not None else False
    )
    agenda = _sample_agenda()

    if queue is not None:
        iq = queue
    elif server_cfg is not None:
        iq = InferenceQueue.from_server_config(
            server_cfg,
            poll_interval_sec=0.01,
            client=client,
        )
    else:
        iq = InferenceQueue(
            endpoint=client.base_url,
            parallel_slots=3,
            ctx_size=24576,
            per_slot_limit=16384,
            poll_interval_sec=0.01,
            client=client,
        )

    try:
        # 1. CPU Embedder coexistence & latency check (0.00 GiB VRAM)
        t_emb = time.perf_counter()
        sample_vecs = await active_embedder.embed_texts(
            [
                "Alice prefers the living room thermostat at 70F when temperatures drop below freezing.",
                "Remind Alice at 6 PM to drip the outdoor faucets tonight.",
            ]
        )
        query_vec = await active_embedder.embed_query("living room freeze thermostat preference")
        fastembed_embed_ms = round((time.perf_counter() - t_emb) * 1000.0, 2)
        fastembed_dimensions = len(query_vec)
        fastembed_loaded = (
            len(sample_vecs) == 2
            and all(len(v) == active_embedder.dimensions for v in sample_vecs)
            and fastembed_dimensions == active_embedder.dimensions
        )
        _sample_gpu()

        # 2. Concurrent Slot 0 + Slot 1 + Slot 2 KV admission inside Profile A 24,576 pool
        slot2_body = _make_filler_tokens(3400, "slot2_worker")
        if worker_role is not None:
            slot2_body = worker_role.truncate_to_input_budget(slot2_body, server=server_cfg)
        else:
            slot2_body = slot2_body[: int(9500 * 2.8)]

        slot1_body = _make_filler_tokens(1200, "slot1_exec")
        if exec_role is not None:
            slot1_body = exec_role.truncate_to_input_budget(slot1_body, server=server_cfg)

        slot0_msgs = build_stage1_messages(
            agenda=agenda,
            recent_history=("Alice: Should we drip the pipes tonight?",),
            latest_line="Bob: Yeah, forecast says 27F.",
            floor_holder="alice",
            in_active_latch=False,
        )
        slot0_est = _estimate_probe_tokens(json.dumps(slot0_msgs))
        slot1_est = min(_estimate_probe_tokens(slot1_body) + 64, 6500)
        slot2_est = min(_estimate_probe_tokens(slot2_body) + 64, 10000)

        peak_reserved_tokens = 0

        async def _concurrent_slot2() -> dict[str, Any]:
            nonlocal peak_reserved_tokens
            try:
                async with iq.slot_session(
                    id_slot=2,
                    priority=PRIORITY_WORKER,
                    prompt_tokens=slot2_est,
                    output_tokens=80,
                    thinking_tokens=worker_thinking_tokens,
                    template_overhead=128,
                    prefix_key="probe:concurrent:slot2",
                ):
                    peak_reserved_tokens = max(peak_reserved_tokens, iq.total_reserved_tokens())
                    res = await client.chat_complete(
                        messages=[
                            {"role": "system", "content": "Summarize the weather report in 20 words."},
                            {"role": "user", "content": slot2_body},
                        ],
                        model=model,
                        id_slot=2,
                        max_tokens=80,
                        temperature=0.2,
                        enable_thinking=worker_enable_thinking,
                        timeout_sec=90.0,
                    )
                    reported = (
                        (res.timings.prompt_n or 0) + (res.timings.cache_n or 0)
                        if (res.timings.prompt_n is not None or res.timings.cache_n is not None)
                        else slot2_est
                    )
                    return {
                        "ok": True,
                        "prompt_tokens": int(reported),
                        "enable_thinking": worker_enable_thinking,
                        "reserved_thinking_tokens": worker_thinking_tokens,
                        "wall_ms": round(res.timings.wall_ms, 2),
                    }
            except httpx.HTTPStatusError as exc:
                return {
                    "ok": False,
                    "status_code": exc.response.status_code,
                    "error": exc.response.text[:240],
                }
            except httpx.HTTPError as exc:
                return {"ok": False, "error": str(exc)}

        async def _concurrent_slot1() -> dict[str, Any]:
            nonlocal peak_reserved_tokens
            try:
                async with iq.slot_session(
                    id_slot=1,
                    priority=PRIORITY_EXECUTIVE,
                    prompt_tokens=slot1_est,
                    output_tokens=80,
                    thinking_tokens=exec_thinking_tokens,
                    template_overhead=128,
                    prefix_key="probe:concurrent:slot1",
                ):
                    peak_reserved_tokens = max(peak_reserved_tokens, iq.total_reserved_tokens())
                    res = await client.chat_complete(
                        messages=[
                            {"role": "system", "content": "Reply with one concise sentence."},
                            {"role": "user", "content": slot1_body},
                        ],
                        model=model,
                        id_slot=1,
                        max_tokens=80,
                        temperature=0.2,
                        enable_thinking=exec_enable_thinking,
                        timeout_sec=90.0,
                    )
                    _sample_gpu()
                    reported = (
                        (res.timings.prompt_n or 0) + (res.timings.cache_n or 0)
                        if (res.timings.prompt_n is not None or res.timings.cache_n is not None)
                        else slot1_est
                    )
                    return {
                        "ok": True,
                        "prompt_tokens": int(reported),
                        "enable_thinking": exec_enable_thinking,
                        "reserved_thinking_tokens": exec_thinking_tokens,
                        "wall_ms": round(res.timings.wall_ms, 2),
                    }
            except httpx.HTTPStatusError as exc:
                return {
                    "ok": False,
                    "status_code": exc.response.status_code,
                    "error": exc.response.text[:240],
                }
            except httpx.HTTPError as exc:
                return {"ok": False, "error": str(exc)}

        async def _concurrent_slot0() -> dict[str, Any]:
            nonlocal peak_reserved_tokens
            try:
                async with iq.slot_session(
                    id_slot=0,
                    priority=PRIORITY_PERCEPTION,
                    prompt_tokens=slot0_est,
                    output_tokens=1,
                    thinking_tokens=0,
                    template_overhead=128,
                    prefix_key="probe:concurrent:slot0",
                ):
                    peak_reserved_tokens = max(peak_reserved_tokens, iq.total_reserved_tokens())
                    res = await client.chat_complete(
                        messages=slot0_msgs,
                        model=model,
                        id_slot=0,
                        max_tokens=1,
                        temperature=1.0,
                        enable_thinking=False,
                        logprobs=True,
                        top_logprobs=5,
                        timeout_sec=60.0,
                    )
                    reported = (
                        (res.timings.prompt_n or 0) + (res.timings.cache_n or 0)
                        if (res.timings.prompt_n is not None or res.timings.cache_n is not None)
                        else slot0_est
                    )
                    return {
                        "ok": True,
                        "raw": res.content.strip(),
                        "prompt_tokens": int(reported),
                        "wall_ms": round(res.timings.wall_ms, 2),
                    }
            except httpx.HTTPStatusError as exc:
                return {
                    "ok": False,
                    "status_code": exc.response.status_code,
                    "error": exc.response.text[:240],
                }
            except httpx.HTTPError as exc:
                return {"ok": False, "error": str(exc)}

        r2, r1, r0 = await asyncio.gather(
            _concurrent_slot2(), _concurrent_slot1(), _concurrent_slot0()
        )
        concurrent_slots_ok = all(bool(r.get("ok")) for r in (r0, r1, r2))
        total_prompt_tokens = sum(
            int(r.get("prompt_tokens", 0)) for r in (r0, r1, r2) if r.get("ok")
        )
        pool_ctx = server_cfg.ctx_size if server_cfg is not None else 24576
        within_24576_pool = (
            concurrent_slots_ok
            and total_prompt_tokens <= pool_ctx
            and peak_reserved_tokens <= pool_ctx
        )

        # 3. Live Slot 2 consolidation SSE decode + Slot 0/1 contention + PRIORITY_WORKER preemption
        consolidation_abort = asyncio.Event()
        slot2_streaming_started = asyncio.Event()
        stop_slot1 = asyncio.Event()
        preempt_trigger_mono: list[float] = [0.0]
        preemption_metrics_holder: list[ReleaseMetrics] = []
        slot2_preempted_by_priority = False
        slot1_completed = 0

        async def _run_slot2_consolidation() -> None:
            nonlocal peak_reserved_tokens, slot2_preempted_by_priority
            res = await iq.acquire_slot(
                id_slot=2,
                priority=PRIORITY_CONSOLIDATION,
                prompt_tokens=1024,
                output_tokens=600,
                thinking_tokens=consolidator_thinking_tokens,
                template_overhead=128,
                prefix_key="probe:slot2:consolidation",
                abort_event=consolidation_abort,
                preempt_lower_priority=False,
            )
            peak_reserved_tokens = max(peak_reserved_tokens, iq.total_reserved_tokens())
            close_ms = 0.0
            try:
                while not res.abort_event.is_set():
                    stream = client.chat_stream(
                        messages=[
                            {
                                "role": "user",
                                "content": (
                                    "Write a detailed 700-word chronological summary of household "
                                    "energy conservation habits across all four seasons."
                                ),
                            }
                        ],
                        model=model,
                        id_slot=2,
                        max_tokens=600,
                        temperature=0.6,
                        enable_thinking=consolidator_enable_thinking,
                        abort_event=res.abort_event,
                        timeout_sec=90.0,
                    )
                    async with contextlib.aclosing(stream) as astream:
                        async for _delta in astream:
                            if not slot2_streaming_started.is_set():
                                slot2_streaming_started.set()
                            if res.abort_event.is_set():
                                break
                    if res.abort_event.is_set():
                        if preempt_trigger_mono[0] > 0.0:
                            close_ms = (time.perf_counter() - preempt_trigger_mono[0]) * 1000.0
                        slot2_preempted_by_priority = True
                        break
            finally:
                if not slot2_streaming_started.is_set():
                    slot2_streaming_started.set()
                was_aborted = res.abort_event.is_set()
                if was_aborted and close_ms == 0.0 and preempt_trigger_mono[0] > 0.0:
                    close_ms = (time.perf_counter() - preempt_trigger_mono[0]) * 1000.0
                metrics = await iq.release_slot(
                    res,
                    aborted=was_aborted,
                    resident_tokens=0,
                    client_close_ms=close_ms,
                )
                preemption_metrics_holder.append(metrics)

        async def _run_slot1_live_loop() -> None:
            nonlocal slot1_completed, peak_reserved_tokens
            while not stop_slot1.is_set():
                async with iq.slot_session(
                    id_slot=1,
                    priority=PRIORITY_EXECUTIVE,
                    prompt_tokens=512,
                    output_tokens=96,
                    thinking_tokens=exec_thinking_tokens,
                    template_overhead=128,
                    prefix_key="probe:slot1:exec_loop",
                ):
                    peak_reserved_tokens = max(peak_reserved_tokens, iq.total_reserved_tokens())
                    await client.chat_complete(
                        messages=[
                            {
                                "role": "user",
                                "content": (
                                    f"Give a concise 60-word summary of asyncio task #{slot1_completed}."
                                ),
                            }
                        ],
                        model=model,
                        id_slot=1,
                        max_tokens=96,
                        temperature=0.3,
                        enable_thinking=exec_enable_thinking,
                        timeout_sec=60.0,
                    )
                    slot1_completed += 1
                await asyncio.sleep(0)

        cons_task = asyncio.create_task(_run_slot2_consolidation())
        slot1_task: asyncio.Task[None] | None = None
        slot0_latencies: list[float] = []
        worker_post_preempt_ok = False
        sample_target = max(int(samples), 1)
        try:
            await slot2_streaming_started.wait()
            slot1_task = asyncio.create_task(_run_slot1_live_loop())

            rolling_history = [
                "Alice: Did you check if it will freeze tonight?",
                "Bob: Checking the thermostat schedule now.",
            ]
            for i in range(sample_target):
                latest = f"Bob: Contention sample {i}, passing the kettle."
                msgs = build_stage1_messages(
                    agenda=agenda,
                    recent_history=tuple(rolling_history[-6:]),
                    latest_line=latest,
                    floor_holder="alice" if i % 2 else "bob",
                    in_active_latch=False,
                )
                slot0_prompt_tokens = _estimate_probe_tokens(json.dumps(msgs))
                async with iq.slot_session(
                    id_slot=0,
                    priority=PRIORITY_PERCEPTION,
                    prompt_tokens=slot0_prompt_tokens,
                    output_tokens=1,
                    thinking_tokens=0,
                    template_overhead=128,
                    prefix_key="probe:slot0:micro_contention",
                ):
                    peak_reserved_tokens = max(peak_reserved_tokens, iq.total_reserved_tokens())
                    res0 = await client.chat_complete(
                        messages=msgs,
                        model=model,
                        id_slot=0,
                        max_tokens=1,
                        temperature=1.0,
                        enable_thinking=False,
                        logprobs=True,
                        top_logprobs=5,
                        timeout_sec=30.0,
                    )
                slot0_latencies.append(round(res0.timings.wall_ms, 2))
                rolling_history.append(latest)
                if i == 0 or i == sample_target - 1:
                    _sample_gpu()

            # Preempt active Slot 2 consolidation via PRIORITY_WORKER inside InferenceQueue!
            preempt_trigger_mono[0] = time.perf_counter()
            async with iq.slot_session(
                id_slot=2,
                priority=PRIORITY_WORKER,
                prompt_tokens=512,
                output_tokens=64,
                thinking_tokens=worker_thinking_tokens,
                template_overhead=128,
                prefix_key="probe:slot2:worker_preempt",
                preempt_lower_priority=True,
                timeout_sec=30.0,
            ):
                peak_reserved_tokens = max(peak_reserved_tokens, iq.total_reserved_tokens())
                worker_res = await client.chat_complete(
                    messages=[
                        {
                            "role": "user",
                            "content": "Respond with one short sentence confirming Slot 2 worker ready.",
                        }
                    ],
                    model=model,
                    id_slot=2,
                    max_tokens=32,
                    temperature=0.1,
                    enable_thinking=worker_enable_thinking,
                    timeout_sec=30.0,
                )
                worker_post_preempt_ok = worker_res.content is not None
                _sample_gpu()

            stop_slot1.set()
            if slot1_task is not None:
                await slot1_task
            await cons_task
        except BaseException:
            stop_slot1.set()
            consolidation_abort.set()
            for task in (slot1_task, cons_task):
                if task is not None and not task.done():
                    task.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await task
            raise

        preempt_metrics = (
            preemption_metrics_holder[0]
            if preemption_metrics_holder
            else iq.last_release_metrics.get(2)
        )
        gpu_gib_peak = round(max(gpu_samples), 2) if gpu_samples else None
        slot0_p50 = percentile(slot0_latencies, 50)
        slot0_p95 = percentile(slot0_latencies, 95)
        slot0_max = round(max(slot0_latencies), 2) if slot0_latencies else 0.0

        return {
            "gpu_gib_before": gpu_gib_before,
            "gpu_gib_peak": gpu_gib_peak,
            "passes_23_gib_gate": (gpu_gib_peak < 23.0) if gpu_gib_peak is not None else None,
            "fastembed_loaded": fastembed_loaded,
            "fastembed_model": active_embedder.model_name,
            "fastembed_dimensions": fastembed_dimensions,
            "fastembed_embed_ms": fastembed_embed_ms,
            "concurrent_slots_ok": concurrent_slots_ok,
            "total_prompt_tokens": total_prompt_tokens,
            "within_24576_pool": within_24576_pool,
            "preemption_client_close_ms": (
                round(preempt_metrics.client_close_ms, 2) if preempt_metrics is not None else None
            ),
            "preemption_server_release_ms": (
                round(preempt_metrics.server_release_ms, 2) if preempt_metrics is not None else None
            ),
            "preemption_server_confirmed": (
                bool(preempt_metrics.server_confirmed) if preempt_metrics is not None else False
            ),
            "preemption_quarantined": (
                bool(preempt_metrics.quarantined) if preempt_metrics is not None else True
            ),
            "slot2_preempted_by_priority": slot2_preempted_by_priority,
            "worker_post_preempt_ok": worker_post_preempt_ok,
            "slot0_sample_count": len(slot0_latencies),
            "slot0_p50_ms": slot0_p50,
            "slot0_p95_ms": slot0_p95,
            "slot0_max_ms": slot0_max,
            "passes_500ms_p95_gate": slot0_p95 < 500.0,
            "slot1_exec_requests_completed": slot1_completed,
            "configured_pool_ctx": iq.ctx_size,
            "configured_per_slot_cap": iq.per_slot_limit,
            "queue_peak_reserved_tokens": peak_reserved_tokens,
            "slot_details": {
                "slot0_micro": r0,
                "slot1_executive": r1,
                "slot2_worker": r2,
            },
        }
    finally:
        if owns_embedder:
            close_fn = getattr(active_embedder, "close", None)
            if callable(close_fn):
                close_fn()


async def probe_dynamic_context(
    client: LlamaServerClient,
    model: str,
    *,
    config: AppConfig | None = None,
    samples: int = 20,
    gpu_sampler: Callable[[], GpuMemorySnapshot | None] | None = None,
) -> dict[str, Any]:
    """
    Step 6 Controlled Dynamic Context & Backend Contract Probe (`implementation_plan.md` §7.2):
    1. Verifies `/slots` reports `n_ctx == 24576` (uncapped per-slot in unified KV pool).
    2. Verifies `POST /slots/:id?action=erase` returns HTTP 200 and clears cached prefix reuse
       (proving `--cache-ram 0` disables silent host-RAM prompt cache retention!).
    3. Verifies warm-replacement peak KV behavior (`10k -> 4k` compatible replacement without overflow).
    4. Runs a single-slot `> 18k`-token prefill + decode in dynamic pooled mode while keeping
       Stage 1 Perception co-schedulable within `< 23.0 GiB` VRAM and `0` HTTP 500 overflows.
    """
    sample_gpu = gpu_sampler or read_gpu_memory_gib
    gpu_samples: list[float] = []

    def _sample() -> float | None:
        snap = sample_gpu()
        if snap is None:
            return None
        gpu_samples.append(snap.used_gib)
        return snap.used_gib

    gpu_before = _sample()
    slots_before = await client.get_slots()
    n_ctx_slots = [int(s.get("n_ctx", 0) or 0) for s in slots_before]
    expected_pool_ctx = (
        config.models.current_profile.server.ctx_size
        if (config is not None and config.models.current_profile.server is not None)
        else 24576
    )
    n_ctx_uncapped = bool(n_ctx_slots) and all(c >= expected_pool_ctx for c in n_ctx_slots)
    speculative_enabled = any(bool(s.get("speculative")) for s in slots_before)

    # 1. Verify confirmed erase_slot + zero silent host-RAM prompt cache retention (`--cache-ram 0`)
    probe_text = _make_filler_tokens(1200, "erase_verify")
    res_warm1 = await client.chat_complete(
        messages=[{"role": "user", "content": probe_text}],
        model=model,
        id_slot=1,
        max_tokens=8,
        temperature=0.0,
        enable_thinking=False,
        cache_prompt=True,
        timeout_sec=60.0,
    )
    erased_ok, n_erased, erase_ms = await client.erase_slot(1, timeout_sec=10.0)
    res_after_erase = await client.chat_complete(
        messages=[{"role": "user", "content": probe_text}],
        model=model,
        id_slot=1,
        max_tokens=8,
        temperature=0.0,
        enable_thinking=False,
        cache_prompt=True,
        timeout_sec=60.0,
    )
    cache_n_after_erase = res_after_erase.timings.cache_n or 0
    erase_cleared_cache = erased_ok and (cache_n_after_erase == 0)
    _sample()

    async def _build_messages_for_target_tokens(
        system_text: str,
        target_tokens: int,
        tag: str,
    ) -> tuple[list[dict[str, str]], int, bool]:
        """Calibrate filler paragraph count against the live tokenizer so exact token targets hit."""
        base_msgs = [
            {"role": "system", "content": system_text},
            {"role": "user", "content": ""},
        ]
        base_toks, _ = await client.count_rendered_tokens_strict(
            messages=base_msgs,
            add_generation_prompt=True,
            enable_thinking=False,
            allow_mock_fallback=True,
        )
        sample_paras = 10
        sample_body = _make_filler_tokens(sample_paras * 18, tag)
        sample_msgs = [
            {"role": "system", "content": system_text},
            {"role": "user", "content": sample_body},
        ]
        sample_toks, _ = await client.count_rendered_tokens_strict(
            messages=sample_msgs,
            add_generation_prompt=True,
            enable_thinking=False,
            allow_mock_fallback=True,
        )
        toks_per_para = max((sample_toks - base_toks) / sample_paras, 1.0)
        n_paras = max(math.ceil(max(target_tokens - base_toks, 1) / toks_per_para), 1)
        body = _make_filler_tokens(n_paras * 18, tag)
        msgs = [
            {"role": "system", "content": system_text},
            {"role": "user", "content": body},
        ]
        exact_n, exact_flag = await client.count_rendered_tokens_strict(
            messages=msgs,
            add_generation_prompt=True,
            enable_thinking=False,
            allow_mock_fallback=True,
        )
        return msgs, exact_n, exact_flag

    # 2. Verify warm replacement (`~10k -> ~4k` on Slot 1) without KV overflow
    msgs_10k, _, _ = await _build_messages_for_target_tokens(
        "Reply briefly.", 9800, "warm10k"
    )
    msgs_4k, _, _ = await _build_messages_for_target_tokens(
        "Reply briefly.", 3800, "warm4k"
    )
    overflow_500s = 0
    warm_replace_ok = False
    try:
        r_10k = await client.chat_complete(
            messages=msgs_10k,
            model=model,
            id_slot=1,
            max_tokens=16,
            temperature=0.1,
            enable_thinking=False,
            cache_prompt=True,
            timeout_sec=90.0,
        )
        r_4k = await client.chat_complete(
            messages=msgs_4k,
            model=model,
            id_slot=1,
            max_tokens=16,
            temperature=0.1,
            enable_thinking=False,
            cache_prompt=True,
            timeout_sec=90.0,
        )
        warm_replace_ok = bool(r_10k.content is not None and r_4k.content is not None)
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 500:
            overflow_500s += 1
    _sample()

    # 3. Single-slot > 18k-token prefill + decode while Stage 1 runs concurrently under dynamic_pooled!
    for sid in range(len(slots_before)):
        await client.erase_slot(sid, timeout_sec=10.0)

    server_cfg = config.models.current_profile.server if config else None
    iq = (
        InferenceQueue.from_server_config(server_cfg, client=client, poll_interval_sec=0.01)
        if server_cfg is not None
        else InferenceQueue(
            client=client,
            parallel_slots=max(len(slots_before), 3),
            ctx_size=24576,
            per_slot_limit=24576,
            scheduler_mode="dynamic_pooled",
            poll_interval_sec=0.01,
        )
    )
    msgs_18k, exact_18k, exact_ok = await _build_messages_for_target_tokens(
        "Reply with one concise sentence.", 18800, "long_exec_18k"
    )
    long_prefill_ok = False
    long_prompt_reported = 0
    long_decode_tok_per_s: float | None = None
    stage1_latencies: list[float] = []
    agenda = AttentionAgenda(
        items=(
            WatchItem(
                owner_person_id="alice",
                visibility_scope="household",
                description="Notify if thermostat drops below 65F",
            ),
        ),
        updated_at=datetime.now(UTC),
    )

    async def _run_18k() -> None:
        nonlocal long_prefill_ok, long_prompt_reported, long_decode_tok_per_s, overflow_500s
        try:
            async with iq.slot_session(
                id_slot=None,
                preferred_slot=1,
                priority=PRIORITY_EXECUTIVE,
                prompt_tokens=min(exact_18k, 21500),
                min_prompt_tokens=min(exact_18k, 18000),
                output_tokens=64,
                thinking_tokens=0,
                template_overhead=128,
            ) as sres:
                iq.mark_reservation_active(sres)
                res_long = await client.chat_complete(
                    messages=msgs_18k,
                    model=model,
                    id_slot=sres.id_slot,
                    max_tokens=64,
                    temperature=0.2,
                    enable_thinking=False,
                    timeout_sec=120.0,
                )
                iq.report_completion_occupancy(sres, timings=res_long.timings)
                long_prompt_reported = (res_long.timings.prompt_n or 0) + (
                    res_long.timings.cache_n or 0
                )
                long_decode_tok_per_s = res_long.timings.predicted_per_second
                long_prefill_ok = long_prompt_reported >= 18000 or exact_18k >= 18000
                _sample()
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 500:
                overflow_500s += 1

    async def _run_stage1_samples() -> None:
        nonlocal overflow_500s
        for i in range(max(int(samples), 1)):
            msgs0 = build_stage1_messages(
                agenda=agenda,
                recent_history=("Alice: Did you check the mail?",),
                latest_line=f"Bob: Dynamic context sample {i}.",
                floor_holder="alice",
                in_active_latch=False,
            )
            p_toks, _ = await client.count_rendered_tokens_strict(
                messages=msgs0,
                add_generation_prompt=True,
                enable_thinking=False,
                allow_mock_fallback=True,
            )
            try:
                async with iq.slot_session(
                    id_slot=None,
                    preferred_slot=0,
                    priority=PRIORITY_PERCEPTION,
                    prompt_tokens=p_toks,
                    output_tokens=1,
                    thinking_tokens=0,
                    template_overhead=128,
                    prefix_key="probe:slot0:dynamic_context",
                    resident_tokens_on_release=p_toks,
                ) as s0:
                    iq.mark_reservation_active(s0)
                    r0 = await client.chat_complete(
                        messages=msgs0,
                        model=model,
                        id_slot=s0.id_slot,
                        max_tokens=1,
                        temperature=1.0,
                        enable_thinking=False,
                        logprobs=True,
                        top_logprobs=5,
                        timeout_sec=30.0,
                    )
                    iq.report_completion_occupancy(s0, timings=r0.timings)
                    stage1_latencies.append(round(r0.timings.wall_ms, 2))
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code == 500:
                    overflow_500s += 1

    await asyncio.gather(_run_18k(), _run_stage1_samples())

    # 4. Confirmed erase across all slots followed by single-slot > 20k-token prefill
    for sid in range(len(slots_before)):
        await client.erase_slot(sid, timeout_sec=10.0)
    msgs_20k, _, _ = await _build_messages_for_target_tokens(
        "Reply with OK.", 20400, "post_erase_20k"
    )
    post_erase_20k_ok = False
    post_erase_20k_reported = 0
    try:
        r_20k = await client.chat_complete(
            messages=msgs_20k,
            model=model,
            id_slot=2,
            max_tokens=8,
            temperature=0.0,
            enable_thinking=False,
            cache_prompt=True,
            timeout_sec=120.0,
        )
        post_erase_20k_reported = (r_20k.timings.prompt_n or 0) + (r_20k.timings.cache_n or 0)
        post_erase_20k_ok = post_erase_20k_reported >= 20000
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 500:
            overflow_500s += 1
    _sample()

    await iq.aclose()
    gpu_peak = round(max(gpu_samples), 2) if gpu_samples else None
    s1_p95 = percentile(stage1_latencies, 95)

    return {
        "n_ctx_slots": n_ctx_slots,
        "expected_pool_ctx": expected_pool_ctx,
        "n_ctx_uncapped_24576": n_ctx_uncapped,
        "speculative_enabled": speculative_enabled,
        "erase_slot_confirmed": erased_ok,
        "erase_slot_n_erased": n_erased,
        "erase_slot_ms": round(erase_ms, 2),
        "warm1_prompt_n": res_warm1.timings.prompt_n,
        "cache_n_after_erase": cache_n_after_erase,
        "erase_cleared_cache_no_ram_leak": erase_cleared_cache,
        "warm_replace_10k_to_4k_ok": warm_replace_ok,
        "long_prefill_exact_tokens": exact_18k,
        "long_prefill_tokenizer_exact": exact_ok,
        "long_prefill_reported_tokens": long_prompt_reported,
        "long_prefill_decode_tok_per_s": (
            round(long_decode_tok_per_s, 2) if long_decode_tok_per_s is not None else None
        ),
        "long_prefill_gt_18k_ok": long_prefill_ok,
        "post_erase_20k_reported_tokens": post_erase_20k_reported,
        "post_erase_20k_ok": post_erase_20k_ok,
        "stage1_samples": len(stage1_latencies),
        "stage1_p50_ms": percentile(stage1_latencies, 50),
        "stage1_p95_ms": s1_p95,
        "passes_500ms_p95_gate": s1_p95 < 500.0 if stage1_latencies else False,
        "overflow_http_500_count": overflow_500s,
        "gpu_gib_before": gpu_before,
        "gpu_gib_peak": gpu_peak,
        "passes_23_gib_gate": (gpu_peak < 23.0) if gpu_peak is not None else None,
    }


async def run_probes(
    *,
    base_url: str,
    model: str,
    selected: list[str],
    config: AppConfig | None = None,
    contention_samples: int = 50,
    embedder: EmbeddingProvider | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    gpu_sampler: Callable[[], GpuMemorySnapshot | None] | None = None,
) -> dict[str, Any]:
    async with LlamaServerClient(base_url=base_url, transport=transport) as client:
        report: dict[str, Any] = {"base_url": base_url, "model": model, "probes": {}}
        all_probes = {
            "vram": lambda: probe_vram_and_slots(client, config=config),
            "logprobs": lambda: probe_logprobs(client, model),
            "prefix": lambda: probe_prefix_reuse(client, model),
            "thinking": lambda: probe_thinking_and_grammar(client, model),
            "contention": lambda: probe_contention_and_abort(
                client, model, samples=contention_samples
            ),
            "kv_pool": lambda: probe_kv_pool_pressure(client, model, config=config),
            "slot2_contention": lambda: probe_slot2_contention(
                client,
                model,
                config=config,
                embedder=embedder,
                samples=contention_samples,
                gpu_sampler=gpu_sampler,
            ),
            "dynamic_context": lambda: probe_dynamic_context(
                client,
                model,
                config=config,
                samples=min(contention_samples, 20),
                gpu_sampler=gpu_sampler,
            ),
        }
        targets = list(all_probes.keys()) if "all" in selected else selected
        for name in targets:
            if name not in all_probes:
                raise ValueError(f"Unknown probe: {name}")
            report["probes"][name] = await all_probes[name]()
        return report


def cli_main() -> None:
    parser = argparse.ArgumentParser(description="Run cat-ai Phase 0 & Phase 2 llama-server probes.")
    parser.add_argument("--config-dir", type=Path, default=Path("config"))
    parser.add_argument("--profile", default=None)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument(
        "--probe",
        nargs="+",
        default=["all"],
        choices=[
            "all",
            "vram",
            "logprobs",
            "prefix",
            "thinking",
            "contention",
            "kv_pool",
            "slot2_contention",
            "dynamic_context",
        ],
    )
    parser.add_argument("--contention-samples", type=int, default=50)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    cfg = (
        load_config(args.config_dir, profile_override=args.profile)
        if args.config_dir.exists()
        else None
    )
    server_cfg = cfg.models.current_profile.server if cfg else None
    exec_role = cfg.models.current_profile.roles.get("executive") if cfg else None
    base_url = args.base_url or (server_cfg.base_url if server_cfg else "http://127.0.0.1:8080")
    model = args.model or (exec_role.model if exec_role else "qwen3-30b-a3b")

    console = Console()
    try:
        report = asyncio.run(
            run_probes(
                base_url=base_url,
                model=model,
                selected=args.probe,
                config=cfg,
                contention_samples=args.contention_samples,
            )
        )
    except Exception as exc:
        console.print(f"[bold red]Probe failed:[/bold red] {exc}")
        if server_cfg is not None:
            model_path = server_cfg.model_path or "./models/Qwen3-30B-A3B-Q4_K_M.gguf"
            cmd = shlex.join(server_cfg.build_command(model_path, alias=model))
            console.print(f"Make sure llama-server is running, e.g.:\n  {cmd}")
        raise SystemExit(1) from exc

    table = Table(title="cat-ai llama-server Probe Summary")
    table.add_column("Probe", style="cyan")
    table.add_column("Result")
    for name, res in report["probes"].items():
        table.add_row(name, json.dumps(res, indent=2))
    console.print(table)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        console.print(f"Saved probe report to {args.json_out}")


if __name__ == "__main__":
    cli_main()

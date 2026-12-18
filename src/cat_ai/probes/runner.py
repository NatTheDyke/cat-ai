"""
Phase 0 llama-server Probe Suite (ARCHITECTURE.md v2.2 §4.3 & §13).

Run against a live local llama-server to measure real RTX 4090 behavior:
  1. vram        — nvidia-smi GiB telemetry, /slots inspection, --kv-unified check
  2. logprobs    — /tokenize S/N/E single-token check + real Stage 1 pre-sampling logprobs & mass
  3. prefix      — Slot 0 Stage 1 -> Stage 2 suffix-extension KV cache hit rate
  4. thinking    — enable_thinking=false, <think>+schema collision, unified capped & uncapped cap
  5. contention  — 50-sample Slot 0 real Stage 1 p50/p95 under Slot 1/2 contention + SSE abort ms
  6. kv_pool     — Concurrent Slot 0/1/2 KV pool usage + over-budget saturation behavior
"""

from __future__ import annotations

import argparse
import asyncio
import json
import shlex
import subprocess
import time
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
from cat_ai.eval.single_moe_baseline import build_stage1_messages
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


async def run_probes(
    *,
    base_url: str,
    model: str,
    selected: list[str],
    config: AppConfig | None = None,
    contention_samples: int = 50,
) -> dict[str, Any]:
    async with LlamaServerClient(base_url=base_url) as client:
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
        }
        targets = list(all_probes.keys()) if "all" in selected else selected
        for name in targets:
            if name not in all_probes:
                raise ValueError(f"Unknown probe: {name}")
            report["probes"][name] = await all_probes[name]()
        return report


def cli_main() -> None:
    parser = argparse.ArgumentParser(description="Run cat-ai Phase 0 llama-server probes.")
    parser.add_argument("--config-dir", type=Path, default=Path("config"))
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument(
        "--probe",
        nargs="+",
        default=["all"],
        choices=["all", "vram", "logprobs", "prefix", "thinking", "contention", "kv_pool"],
    )
    parser.add_argument("--contention-samples", type=int, default=50)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config_dir) if args.config_dir.exists() else None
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
            cmd = shlex.join(
                server_cfg.build_command("./models/Qwen3-30B-A3B-Q4_K_M.gguf", alias=model)
            )
            console.print(f"Make sure llama-server is running, e.g.:\n  {cmd}")
        raise SystemExit(1) from exc

    table = Table(title="cat-ai Phase 0 llama-server Probe Summary")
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

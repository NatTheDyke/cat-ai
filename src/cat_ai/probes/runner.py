"""
Phase 0 llama-server Probe Suite (ARCHITECTURE.md v2.2 §4.3 & §13).

Run against a live local llama-server to measure real RTX 4090 behavior before Phase 1:
  1. vram_and_slots      — nvidia-smi GiB telemetry, /slots inspection, --kv-unified check
  2. logprobs            — /tokenize S/N/E single-token check + pre-sampling logprob spread
  3. prefix_reuse        — Slot 0 Stage 1 -> Stage 2 suffix-extension KV cache hit rate
  4. thinking_and_grammar— enable_thinking=false, <think>+schema collision, client thinking cap
  5. contention_and_abort— Concurrent Slot 0/1/2 contention latency + SSE stream-abort release ms
"""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx
from pydantic import ValidationError
from rich.console import Console
from rich.table import Table

from cat_ai.runtime.llama_client import LlamaServerClient, normalize_candidate_logprobs
from cat_ai.schemas.executive import ExecutiveLLMOutput
from cat_ai.schemas.perception import FullParseLLMOutput

MIB_PER_GIB = 1024.0

STAGE1_SYSTEM_PROMPT = (
    "You are the fast ambient perception gate for cat-ai, a room companion.\n"
    "Active AttentionAgenda:\n"
    "  [0] Alert Alice if plans conflict with her Wednesday evening paper deadline.\n"
    "Classify the latest message as ONE single letter:\n"
    "  S = Silent (irrelevant human side chatter)\n"
    "  N = Note (worth remembering quietly, do not interrupt)\n"
    "  E = Engage (addressed to cat-ai, follow-up to cat-ai, or matches AttentionAgenda)\n"
    "Output ONLY one letter: S, N, or E."
)

STAGE2_SUFFIX_PROMPT = (
    "\n\nNow output ONLY a valid JSON object matching this exact schema:\n"
    '{"target_kind":"self|person|group|ambient|unknown","target_name":null,'
    '"intent":"direct_request|question|casual_chat|side_conversation|statement_of_fact|'
    'confirmation_reply|correction|forget_request|cancel_interrupt|noise",'
    '"fact_worthiness":"none|low|high","complexity_hint":"trivial|tool_simple|complex",'
    '"topic_summary":"short summary","memory_queries":[],"mentioned_entities":[]}'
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


async def probe_vram_and_slots(client: LlamaServerClient) -> dict[str, Any]:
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
    return {
        "health": health,
        "gpu_gib": asdict(gpu) if gpu else None,
        "slot_count": len(slots),
        "slots": slot_summaries,
        "passes_23_gib_gate": (gpu.used_gib < 23.0) if gpu else None,
    }


async def probe_logprobs(client: LlamaServerClient, model: str) -> dict[str, Any]:
    token_counts = {
        label: len(await client.tokenize(label, add_special=False)) for label in ("S", "N", "E")
    }
    cases = [
        ("side_chatter", "Alice: Bob, did you grab oat milk from the store?"),
        ("agenda_conflict", "Alice: Hey Bob, let's go out for drinks Wednesday evening!"),
        ("direct_mention", "Alice: @cat what time is sunset tonight?"),
    ]
    samples: list[dict[str, Any]] = []
    for name, text in cases:
        res = await client.chat_complete(
            messages=[
                {"role": "system", "content": STAGE1_SYSTEM_PROMPT},
                {"role": "user", "content": f"Recent turns:\n(none)\n\nLatest:\n{text}"},
            ],
            model=model,
            id_slot=0,
            max_tokens=1,
            temperature=1.0,
            enable_thinking=False,
            logprobs=True,
            top_logprobs=5,
        )
        probs = normalize_candidate_logprobs(res.first_token_top_logprobs, ("S", "N", "E"))
        samples.append(
            {
                "case": name,
                "raw_output": res.content.strip(),
                "probs": {k: round(v, 4) for k, v in probs.items()},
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
    user_turn = (
        "Recent turns:\n"
        "[00:01] Alice: Did you check the forecast?\n"
        "[00:02] Bob: Not yet.\n\n"
        "Latest:\n"
        "[00:03] Alice: @cat check if it's freezing tonight and remind me at 6pm."
    )
    stage1 = await client.chat_complete(
        messages=[
            {"role": "system", "content": STAGE1_SYSTEM_PROMPT},
            {"role": "user", "content": user_turn},
        ],
        model=model,
        id_slot=0,
        max_tokens=1,
        temperature=1.0,
        enable_thinking=False,
        logprobs=True,
        top_logprobs=5,
    )
    stage2 = await client.chat_complete(
        messages=[
            {"role": "system", "content": STAGE1_SYSTEM_PROMPT},
            {"role": "user", "content": user_turn + STAGE2_SUFFIX_PROMPT},
        ],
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
    """Compare thinking=false + schema, thinking=true + schema, and client thinking-cap fallback."""
    exec_schema = ExecutiveLLMOutput.model_json_schema()
    prompt_messages = [
        {
            "role": "system",
            "content": (
                "You are cat-ai Executive. Respond ONLY with valid JSON matching ExecutiveLLMOutput. "
                "For direct answers needing no tools, set stance='respond', streamable_reply='<answer>', "
                "and direct_tool_calls=[]. Only use stance='execute_tools' (with streamable_reply=null) "
                "when calling home or personal MCP tools."
            ),
        },
        {"role": "user", "content": "Alice (owner): @cat what is 17 * 24?"},
    ]
    results: dict[str, Any] = {}

    # 1. enable_thinking=False + response_format json_schema
    try:
        r_nothink = await client.chat_complete(
            messages=prompt_messages,
            model=model,
            id_slot=1,
            max_tokens=180,
            temperature=0.1,
            enable_thinking=False,
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "executive_out", "strict": True, "schema": exec_schema},
            },
        )
        ExecutiveLLMOutput.model_validate_json(r_nothink.content)
        results["nothink_json_schema"] = {
            "ok": True,
            "wall_ms": round(r_nothink.timings.wall_ms, 1),
            "tok_per_s": r_nothink.timings.predicted_per_second,
        }
    except (httpx.HTTPError, ValidationError, ValueError, KeyError) as exc:
        results["nothink_json_schema"] = {"ok": False, "error": str(exc)}

    # 2. enable_thinking=True + response_format json_schema (checks for grammar/think collision)
    try:
        r_think_schema = await client.chat_complete(
            messages=prompt_messages,
            model=model,
            id_slot=1,
            max_tokens=300,
            temperature=0.3,
            enable_thinking=True,
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "executive_out", "strict": True, "schema": exec_schema},
            },
        )
        ExecutiveLLMOutput.model_validate_json(r_think_schema.content)
        results["think_plus_json_schema"] = {
            "ok": True,
            "had_reasoning": bool(r_think_schema.reasoning_content),
            "wall_ms": round(r_think_schema.timings.wall_ms, 1),
        }
    except (httpx.HTTPError, ValidationError, ValueError, KeyError) as exc:
        results["think_plus_json_schema"] = {"ok": False, "collision_error": str(exc)}

    # 3. Client 3-step thinking cap (cap=48 reasoning chunks -> abort -> continue with </think>)
    try:
        r_capped = await client.chat_complete_with_thinking_cap(
            messages=[
                prompt_messages[0],
                {
                    "role": "user",
                    "content": "Alice (owner): Explain step-by-step why 17 * 24 = 408, then reply briefly.",
                },
            ],
            thinking_cap_tokens=48,
            model=model,
            id_slot=1,
            max_tokens=200,
            temperature=0.3,
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "executive_out", "strict": True, "schema": exec_schema},
            },
        )
        valid = True
        try:
            ExecutiveLLMOutput.model_validate_json(r_capped.content)
        except ValidationError:
            valid = False
        results["client_thinking_cap_48"] = {
            "ok": valid,
            "thinking_capped": r_capped.thinking_capped,
            "wall_ms": round(r_capped.timings.wall_ms, 1),
            "ttft_ms": round(r_capped.timings.ttft_ms, 1) if r_capped.timings.ttft_ms else None,
        }
    except (httpx.HTTPError, ValidationError, ValueError, KeyError) as exc:
        results["client_thinking_cap_48"] = {"ok": False, "error": str(exc)}

    return results


async def probe_contention_and_abort(client: LlamaServerClient, model: str) -> dict[str, Any]:
    """
    Measure Slot 0 perception latency while Slot 1 + Slot 2 are actively decoding,
    then measure exact cancel-to-slot-release time on Slot 2 via HTTP SSE close.
    """
    abort_slot2 = asyncio.Event()

    async def _run_slot2_background() -> None:
        async for _ in client.chat_stream(
            messages=[
                {
                    "role": "user",
                    "content": "Write a detailed 600-word essay about the history of timekeeping.",
                }
            ],
            model=model,
            id_slot=2,
            max_tokens=500,
            temperature=0.7,
            enable_thinking=False,
            abort_event=abort_slot2,
        ):
            pass

    async def _run_slot1_exec() -> float:
        res = await client.chat_complete(
            messages=[{"role": "user", "content": "Give a 120-word overview of Python asyncio."}],
            model=model,
            id_slot=1,
            max_tokens=160,
            temperature=0.3,
            enable_thinking=False,
        )
        return res.timings.wall_ms

    bg_task = asyncio.create_task(_run_slot2_background())
    exec_task = asyncio.create_task(_run_slot1_exec())
    await asyncio.sleep(0.15)  # Allow Slots 1 & 2 to saturate GPU compute

    # Fire 3 Slot 0 Micro-Gate probes under active contention
    micro_latencies: list[float] = []
    for i in range(3):
        res = await client.chat_complete(
            messages=[
                {"role": "system", "content": STAGE1_SYSTEM_PROMPT},
                {"role": "user", "content": f"Latest:\nBob: Turn {i}, passing the salt."},
            ],
            model=model,
            id_slot=0,
            max_tokens=1,
            temperature=1.0,
            enable_thinking=False,
            logprobs=True,
            top_logprobs=5,
        )
        micro_latencies.append(round(res.timings.wall_ms, 1))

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

    exec_ms = await exec_task
    return {
        "slot0_micro_under_contention_ms": micro_latencies,
        "slot1_exec_wall_ms": round(exec_ms, 1),
        "slot2_abort_to_release_ms": release_ms,
    }


async def run_probes(
    *,
    base_url: str,
    model: str,
    selected: list[str],
) -> dict[str, Any]:
    async with LlamaServerClient(base_url=base_url) as client:
        report: dict[str, Any] = {"base_url": base_url, "model": model, "probes": {}}
        all_probes = {
            "vram": lambda: probe_vram_and_slots(client),
            "logprobs": lambda: probe_logprobs(client, model),
            "prefix": lambda: probe_prefix_reuse(client, model),
            "thinking": lambda: probe_thinking_and_grammar(client, model),
            "contention": lambda: probe_contention_and_abort(client, model),
        }
        targets = list(all_probes.keys()) if "all" in selected else selected
        for name in targets:
            if name not in all_probes:
                raise ValueError(f"Unknown probe: {name}")
            report["probes"][name] = await all_probes[name]()
        return report


def cli_main() -> None:
    parser = argparse.ArgumentParser(description="Run cat-ai Phase 0 llama-server probes.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--model", default="qwen3-30b-a3b")
    parser.add_argument(
        "--probe",
        nargs="+",
        default=["all"],
        choices=["all", "vram", "logprobs", "prefix", "thinking", "contention"],
    )
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    console = Console()
    try:
        report = asyncio.run(
            run_probes(base_url=args.base_url, model=args.model, selected=args.probe)
        )
    except Exception as exc:
        console.print(f"[bold red]Probe failed:[/bold red] {exc}")
        console.print(
            "Make sure llama-server is running, e.g.:\n"
            "  llama-server -m ./models/Qwen3-30B-A3B-Q4_K_M.gguf --port 8080 "
            "--gpu-layers 99 --ctx-size 49152 --parallel 3 --flash-attn on "
            "--cache-type-k q8_0 --cache-type-v q8_0 --reasoning-format deepseek"
        )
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

"""
C0 comparison harness (docs/phase2_runtime_refactor_plan.md C0): normalized, ordered record
of the observable effects of one or more engine turns.

`capture_effects` reads only durable state, emitted actions and mock-server bookkeeping, and
normalizes run-specific identifiers so the same scenario yields an identical snapshot before
and after a behavior-preserving refactor. It records stage names, statuses and texts written
by the scripted mock model only, never content from real conversations.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from cat_ai.runtime.engine import CognitiveEngine
from cat_ai.schemas.executive import OutgoingAction

_UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


class _IdNormalizer:
    def __init__(self) -> None:
        self._seen: dict[str, str] = {}

    def __call__(self, value: str) -> str:
        def _sub(m: re.Match[str]) -> str:
            raw = m.group(0)
            if raw not in self._seen:
                self._seen[raw] = f"<id{len(self._seen) + 1}>"
            return self._seen[raw]

        return _UUID_RE.sub(_sub, value)


async def _rows(engine: CognitiveEngine, sql: str) -> list[tuple[Any, ...]]:
    async with engine.store.read_conn.execute(sql) as cur:
        return [tuple(r) for r in await cur.fetchall()]


async def capture_effects(
    engine: CognitiveEngine,
    *,
    emitted: Sequence[OutgoingAction],
    executive_calls: int,
) -> dict[str, Any]:
    """Return an ordered, ID-normalized snapshot of durable and emitted turn effects."""
    norm = _IdNormalizer()
    traces = await _rows(engine, "SELECT stage, payload_json FROM cognitive_traces ORDER BY rowid")
    trace_summary: list[str] = []
    for stage, payload_json in traces:
        stance = ""
        if payload_json:
            out = json.loads(payload_json).get("output")
            if isinstance(out, dict) and "stance" in out:
                stance = f":{out['stance']}"
        trace_summary.append(f"{stage}{stance}")

    goals = await _rows(
        engine,
        "SELECT stream_id, status, summary, owner_person_id FROM goals ORDER BY created_at, rowid",
    )
    actions = await _rows(
        engine, "SELECT tool_name, state FROM action_records ORDER BY created_at, rowid"
    )
    confirmations = await _rows(
        engine, "SELECT tool_name FROM pending_confirmations ORDER BY created_at, rowid"
    )
    watches = await _rows(
        engine,
        "SELECT description, tombstoned_at IS NOT NULL FROM watch_items "
        "ORDER BY created_at, rowid",
    )
    return {
        "executive_calls": executive_calls,
        "traces": trace_summary,
        "goals": [(s, st, norm(summ), owner) for s, st, summ, owner in goals],
        "ram_goals": sorted(
            (g.stream_id, g.status) for g in engine.goals._goals.values()
        ),
        "actions": [(t, st) for t, st in actions],
        "confirmations": [t for (t,) in confirmations],
        "watches": [(d, bool(tomb)) for d, tomb in watches],
        "emitted": [(a.target_stream_id, norm(a.text or "")) for a in emitted],
    }


# ---------------------------------------------------------------------------
# Prompt layout golden file
# ---------------------------------------------------------------------------

GOLDEN_PATH = Path(__file__).with_name("golden") / "c0_turn_prompts.json"
_ISO_TS_RE = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:[+-]\d{2}:\d{2}|Z)?")
_REL_AGE_RE = re.compile(r"-?\d+s ago")  # wall-clock-dependent entity ages in snapshots
_REMINDER_ID_RE = re.compile(r"\brem_[0-9a-f]{6}\b")  # personal.py: rem_{uuid4().hex[:6]}


def _normalize_prompt_text(text: str, norm: Callable[[str], str]) -> str:
    text = _ISO_TS_RE.sub("<ts>", norm(text))
    return _REMINDER_ID_RE.sub("rem_<id>", _REL_AGE_RE.sub("<age> ago", text))


def normalized_prompts(
    recorded_prompts: dict[int, list[str]],
    systems: dict[str, str],
    *,
    replacements: dict[str, str] | None = None,
) -> dict[str, list[Any]]:
    """
    Normalize recorded mock-server prompts per slot. System messages are moved into `systems`
    (keyed by a short digest) so the static prefixes are stored once per golden file.
    `replacements` substitutes run-specific literals (e.g. temporary directories) first.
    """
    base_norm = _IdNormalizer()

    def norm(text: str) -> str:
        for old, new in (replacements or {}).items():
            text = text.replace(old, new)
        return base_norm(text)

    out: dict[str, list[Any]] = {}
    for slot in sorted(recorded_prompts):
        calls: list[Any] = []
        for raw in recorded_prompts[slot]:
            try:
                decoded: Any = json.loads(raw)
            except json.JSONDecodeError:
                decoded = raw
            if isinstance(decoded, list):
                msgs: list[list[str]] = []
                for m in decoded:
                    content = _normalize_prompt_text(str(m.get("content", "")), norm)
                    if m.get("role") == "system":
                        key = hashlib.sha256(content.encode()).hexdigest()[:12]
                        systems[key] = content
                        content = f"<system:{key}>"
                    msgs.append([str(m.get("role")), content])
                calls.append(msgs)
            else:
                calls.append(_normalize_prompt_text(str(decoded), norm))
        if calls:
            out[f"slot{slot}"] = calls
    return out


def check_prompt_golden(scenario: str, prompts: dict[str, list[Any]], systems: dict[str, str]) -> None:
    """Compare against tests/golden/c0_turn_prompts.json; C0_UPDATE_GOLDEN=1 rewrites it."""
    golden: dict[str, Any] = (
        json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
        if GOLDEN_PATH.exists()
        else {"systems": {}, "scenarios": {}}
    )
    if os.environ.get("C0_UPDATE_GOLDEN") == "1":
        golden["systems"].update(systems)
        golden["scenarios"][scenario] = prompts
        GOLDEN_PATH.parent.mkdir(parents=True, exist_ok=True)
        GOLDEN_PATH.write_text(
            json.dumps(golden, indent=1, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return
    assert scenario in golden["scenarios"], (
        f"No golden prompts for {scenario!r}; regenerate with C0_UPDATE_GOLDEN=1 and review the diff"
    )
    for key, text in systems.items():
        assert golden["systems"].get(key) == text, f"system prompt {key} changed"
    assert prompts == golden["scenarios"][scenario], (
        f"prompt layout changed for {scenario!r}; if intended, regenerate with "
        "C0_UPDATE_GOLDEN=1 and review the golden diff"
    )

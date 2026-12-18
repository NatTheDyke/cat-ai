"""Unit tests for SQLite COGNITIVE_TRACES store privacy and atomic purge invariants."""

from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

from cat_ai.observability.trace_store import CognitiveTraceStore
from cat_ai.schemas.common import CapturePolicy


async def test_trace_store_record_no_store_purge_and_opt_in_export(tmp_path: Path) -> None:
    db_path = tmp_path / "cat_ai_test.db"
    export_path = tmp_path / "trainable.jsonl"
    trace_id = uuid4()
    secret_event_id = uuid4()
    public_event_id = uuid4()

    async with CognitiveTraceStore(db_path) as store:
        # NO_STORE must never write to SQLite
        suppressed = await store.record(
            trace_id=trace_id,
            event_id=uuid4(),
            stage="stage1_micro_gate",
            payload={"raw": "never store this"},
            capture_policy=CapturePolicy.NO_STORE,
        )
        assert suppressed is None

        # Default trainable=False
        await store.record(
            trace_id=trace_id,
            event_id=secret_event_id,
            stage="stage2_full_parse",
            payload={"secret": "Alice birthday Oct 14"},
            trainable=True,
        )
        # Downstream trace for a LATER event whose 8-turn prompt window contained secret_event_id
        await store.record(
            trace_id=trace_id,
            event_id=public_event_id,
            stage="stage1_micro_gate",
            payload={"decision": "S", "window_quote": "Alice birthday Oct 14"},
            trainable=False,
            context_event_ids=[str(secret_event_id), str(public_event_id)],
        )
        # Unrelated later trace that did NOT include secret_event_id
        await store.record(
            trace_id=trace_id,
            event_id=uuid4(),
            stage="executive",
            payload={"stance": "respond"},
            trainable=True,
        )

        rows = await store.list_by_trace(trace_id)
        assert len(rows) == 3

        # Atomic purge of secret_event_id wipes BOTH direct AND window-referenced traces + checks WAL!
        purged, wal_ok = await store.purge_by_event_ids([str(secret_event_id)])
        assert purged == 2
        assert wal_ok is True

        remaining = await store.list_by_trace(trace_id)
        assert len(remaining) == 1
        assert all("Oct 14" not in json.dumps(r) for r in remaining)

        # Opt-in export emits ONLY trainable=1 non-tombstoned rows (1 row)
        exported_count = await store.export_trainable_jsonl(export_path)
        assert exported_count == 1
        exported_lines = export_path.read_text(encoding="utf-8").strip().splitlines()
        assert len(exported_lines) == 1
        exported_obj = json.loads(exported_lines[0])
        assert exported_obj["stage"] == "executive"

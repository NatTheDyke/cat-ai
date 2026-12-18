"""
SQLite COGNITIVE_TRACES store (ARCHITECTURE.md v2.2 §7.2-7.3).

All traces live inside SQLite with PRAGMA secure_delete=ON so PrivacyManager.purge()
can atomically tombstone/wipe raw text and truncate the WAL in a single transaction.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Self
from uuid import UUID, uuid4

import aiosqlite

from cat_ai.schemas.common import CapturePolicy, to_utc_iso, utc_now

TRACE_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS cognitive_traces (
    trace_row_id TEXT PRIMARY KEY,
    trace_id TEXT NOT NULL,
    event_id TEXT,
    stage TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    trainable INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    tombstoned_at TEXT
);

CREATE TABLE IF NOT EXISTS trace_context_events (
    trace_row_id TEXT NOT NULL REFERENCES cognitive_traces(trace_row_id) ON DELETE CASCADE,
    context_event_id TEXT NOT NULL,
    PRIMARY KEY (trace_row_id, context_event_id)
);

CREATE INDEX IF NOT EXISTS idx_cognitive_traces_trace_id
    ON cognitive_traces(trace_id);
CREATE INDEX IF NOT EXISTS idx_cognitive_traces_event_id
    ON cognitive_traces(event_id);
CREATE INDEX IF NOT EXISTS idx_cognitive_traces_stage
    ON cognitive_traces(stage);
CREATE INDEX IF NOT EXISTS idx_trace_context_event_id
    ON trace_context_events(context_event_id);
"""


class CognitiveTraceStore:
    """Async SQLite trace recorder respecting CapturePolicy and atomic tombstoning."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self._conn: aiosqlite.Connection | None = None

    async def open(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = await aiosqlite.connect(self.db_path)
        await conn.execute("PRAGMA journal_mode = WAL;")
        await conn.execute("PRAGMA secure_delete = ON;")
        await conn.execute("PRAGMA foreign_keys = ON;")
        await conn.executescript(TRACE_SCHEMA_SQL)
        await conn.commit()
        self._conn = conn

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    async def __aenter__(self) -> Self:
        await self.open()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    def _require_conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("CognitiveTraceStore is not open; call open() or use async with.")
        return self._conn

    async def record(
        self,
        *,
        trace_id: UUID | str,
        stage: str,
        payload: dict[str, Any],
        event_id: UUID | str | None = None,
        context_event_ids: list[str] | tuple[str, ...] = (),
        capture_policy: CapturePolicy = CapturePolicy.NORMAL,
        trainable: bool = False,
    ) -> str | None:
        """
        Persist a cognitive trace row unless capture_policy == NO_STORE.
        Records every `context_event_ids` included in the prompt so purging any
        source event also purges downstream window/recall traces that quoted it.
        """
        if capture_policy == CapturePolicy.NO_STORE:
            return None

        conn = self._require_conn()
        row_id = str(uuid4())
        created_at = to_utc_iso(utc_now())
        await conn.execute(
            """
            INSERT INTO cognitive_traces (
                trace_row_id, trace_id, event_id, stage, payload_json, trainable, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                row_id,
                str(trace_id),
                str(event_id) if event_id is not None else None,
                stage,
                json.dumps(payload, default=str, ensure_ascii=False),
                1 if trainable else 0,
                created_at,
            ),
        )
        linked_ids = {str(cid) for cid in context_event_ids}
        if event_id is not None:
            linked_ids.add(str(event_id))
        if linked_ids:
            await conn.executemany(
                """
                INSERT OR IGNORE INTO trace_context_events (trace_row_id, context_event_id)
                VALUES (?, ?)
                """,
                [(row_id, cid) for cid in linked_ids],
            )
        await conn.commit()
        return row_id

    async def list_by_trace(self, trace_id: UUID | str) -> list[dict[str, Any]]:
        """Return non-tombstoned trace rows for a given trace_id in chronological order."""
        conn = self._require_conn()
        cursor = await conn.execute(
            """
            SELECT trace_row_id, trace_id, event_id, stage, payload_json, trainable, created_at
            FROM cognitive_traces
            WHERE trace_id = ? AND tombstoned_at IS NULL
            ORDER BY created_at ASC
            """,
            (str(trace_id),),
        )
        rows = await cursor.fetchall()
        return [
            {
                "trace_row_id": r[0],
                "trace_id": r[1],
                "event_id": r[2],
                "stage": r[3],
                "payload": json.loads(r[4]),
                "trainable": bool(r[5]),
                "created_at": r[6],
            }
            for r in rows
        ]

    async def purge_by_event_ids(self, event_ids: list[str]) -> tuple[int, bool]:
        """
        Atomically wipe payload_json & tombstone every trace directly tagged with OR
        prompt-linked via `trace_context_events` to `event_ids`.
        Returns (purged_count, wal_truncated_ok) after checking PRAGMA wal_checkpoint(TRUNCATE).
        """
        if not event_ids:
            return 0, True
        conn = self._require_conn()
        now_iso = to_utc_iso(utc_now())
        placeholders = ",".join("?" for _ in event_ids)
        cursor = await conn.execute(
            f"""
            UPDATE cognitive_traces
            SET payload_json = '{{}}', trainable = 0, tombstoned_at = ?
            WHERE tombstoned_at IS NULL
              AND (
                event_id IN ({placeholders})
                OR trace_row_id IN (
                    SELECT trace_row_id FROM trace_context_events
                    WHERE context_event_id IN ({placeholders})
                )
              )
            """,
            [now_iso, *event_ids, *event_ids],
        )
        purged = cursor.rowcount
        await conn.execute(
            f"DELETE FROM trace_context_events WHERE context_event_id IN ({placeholders})",
            event_ids,
        )
        await conn.commit()
        ckpt = await conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        row = await ckpt.fetchone()
        wal_ok = bool(row is not None and row[0] == 0 and row[2] >= row[1])
        return purged, wal_ok

    async def export_trainable_jsonl(self, out_path: Path | str) -> int:
        """Export strictly opt-in (trainable=1) non-tombstoned traces to JSONL."""
        conn = self._require_conn()
        cursor = await conn.execute(
            """
            SELECT trace_row_id, trace_id, event_id, stage, payload_json, created_at
            FROM cognitive_traces
            WHERE trainable = 1 AND tombstoned_at IS NULL
            ORDER BY created_at ASC
            """
        )
        rows = await cursor.fetchall()
        dest = Path(out_path)
        lines = [
            json.dumps(
                {
                    "trace_row_id": r[0],
                    "trace_id": r[1],
                    "event_id": r[2],
                    "stage": r[3],
                    "payload": json.loads(r[4]),
                    "created_at": r[5],
                },
                ensure_ascii=False,
            )
            for r in rows
        ]

        def _write() -> None:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

        await asyncio.to_thread(_write)
        return len(rows)

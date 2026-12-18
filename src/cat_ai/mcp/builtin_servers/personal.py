"""
Built-in `personal` MCP server: reminders & asyncio timers emitting InternalEvent(timer_fired).
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from cat_ai.bus.event_bus import EventBus
from cat_ai.schemas.common import to_utc_iso, utc_now
from cat_ai.schemas.perception import InternalEvent


@dataclass
class ReminderEntry:
    reminder_id: str
    owner_person_id: str
    stream_id: str
    text: str
    due_at: str
    created_at: str


class PersonalMcpServer:
    """In-process built-in MCP server for reminders and timers."""

    toolset = "personal"

    def __init__(self, bus: EventBus) -> None:
        self._bus = bus
        self._reminders: dict[str, ReminderEntry] = {}
        self._timer_tasks: set[asyncio.Task[None]] = set()

    def close(self) -> None:
        for task in list(self._timer_tasks):
            task.cancel()
        self._timer_tasks.clear()

    def tool_specs(self) -> list[dict[str, Any]]:
        """Fixed canonical schema descriptions mounted in Executive prefix."""
        return [
            {
                "toolset": "personal",
                "tool_name": "personal.create_reminder",
                "args": {"text": "str", "at": "ISO-8601 or relative description", "delay_sec": "optional float"},
                "reversible": True,
                "reconciliation_hint": "read_back:personal.list_reminders",
            },
            {
                "toolset": "personal",
                "tool_name": "personal.list_reminders",
                "args": {},
                "reversible": False,
                "reconciliation_hint": None,
            },
            {
                "toolset": "personal",
                "tool_name": "personal.delete_reminder",
                "args": {"reminder_id": "str"},
                "reversible": False,
                "reconciliation_hint": "read_back:personal.list_reminders",
            },
        ]

    async def invoke(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        caller_person_id: str | None,
        stream_id: str,
    ) -> dict[str, Any]:
        owner = caller_person_id or "unknown"
        if tool_name == "personal.create_reminder":
            rid = f"rem_{uuid4().hex[:6]}"
            text = str(arguments.get("text", "")).strip()
            due_at = str(arguments.get("at", "unspecified"))
            entry = ReminderEntry(
                reminder_id=rid,
                owner_person_id=owner,
                stream_id=stream_id,
                text=text,
                due_at=due_at,
                created_at=to_utc_iso(utc_now()),
            )
            self._reminders[rid] = entry
            delay = arguments.get("delay_sec")
            if isinstance(delay, (int, float)) and delay >= 0:
                task = asyncio.create_task(self._fire_timer_later(entry, float(delay)))
                self._timer_tasks.add(task)
                task.add_done_callback(self._timer_tasks.discard)
            return {
                "ok": True,
                "reminder_id": rid,
                "text": text,
                "due_at": due_at,
                "owner": owner,
            }

        if tool_name == "personal.list_reminders":
            mine = [
                {
                    "reminder_id": r.reminder_id,
                    "text": r.text,
                    "due_at": r.due_at,
                }
                for r in self._reminders.values()
                if r.owner_person_id == owner
            ]
            return {"ok": True, "reminders": mine}

        if tool_name == "personal.delete_reminder":
            rid = str(arguments.get("reminder_id", ""))
            removed = self._reminders.pop(rid, None)
            return {"ok": removed is not None, "deleted_id": rid if removed else None}

        raise ValueError(f"Unknown personal tool: {tool_name}")

    async def _fire_timer_later(self, entry: ReminderEntry, delay_sec: float) -> None:
        await asyncio.sleep(delay_sec)
        await self._bus.publish_internal(
            InternalEvent(
                cause="timer_fired",
                stream_id=entry.stream_id,
                priority="high",
                rate_limit_key=f"timer:{entry.reminder_id}",
                payload={
                    "reminder_id": entry.reminder_id,
                    "owner_person_id": entry.owner_person_id,
                    "text": entry.text,
                },
                created_at=utc_now(),
            )
        )

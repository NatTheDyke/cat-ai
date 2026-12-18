"""
Built-in `personal` MCP server: SQLite-persisted reminders & timezone-aware asyncio timers
emitting InternalEvent(timer_fired) with preserved visibility_scope (Review N3).
"""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, tzinfo
from typing import Any
from uuid import UUID, uuid4

from cat_ai.bus.event_bus import EventBus
from cat_ai.memory.sqlite_store import SqliteCognitiveStore, StoredReminder
from cat_ai.schemas.common import to_utc_iso, utc_now
from cat_ai.schemas.perception import InternalEvent

_RELATIVE_UNIT_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(milliseconds?|msecs?|ms|seconds?|secs?|s|"
    r"minutes?|mins?|m|hours?|hrs?|h|days?|d)\b",
    re.IGNORECASE,
)
_WALL_CLOCK_RE = re.compile(
    r"^(?:(today|tomorrow)\s+)?(?:at\s+)?(\d{1,2})(?::(\d{2}))?\s*(am|pm)?$",
    re.IGNORECASE,
)


def parse_reminder_time(
    at_text: str | None,
    *,
    now: datetime,
    default_tz: tzinfo,
) -> datetime | None:
    """
    Parse ISO-8601 timestamps, relative durations ('in 15 minutes', 'in 50ms', 'in 1h 30m'),
    or wall-clock times ('6pm', '5:30 PM', 'tomorrow at 9am', '18:00') into an aware UTC datetime.
    """
    if not at_text:
        return None
    raw = at_text.strip()
    if not raw or raw.lower() in ("unspecified", "none", "null"):
        return None

    # 1. Explicit ISO-8601 datetime (naive interpreted in user's default_tz)
    iso_candidate = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
    if "T" in iso_candidate or re.match(r"^\d{4}-\d{2}-\d{2}", iso_candidate):
        try:
            dt = datetime.fromisoformat(iso_candidate)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=default_tz)
            return dt.astimezone(UTC)
        except ValueError:
            pass

    # 2. Relative duration ("in 10 minutes", "in 50ms", "1 hour 30 min")
    rel_matches = list(_RELATIVE_UNIT_RE.finditer(raw))
    if rel_matches and (raw.lower().startswith("in ") or re.fullmatch(r"[\d.\s\w]+", raw)):
        total_sec = 0.0
        for m in rel_matches:
            val = float(m.group(1))
            unit = m.group(2).lower()
            if unit in ("ms", "msec", "msecs", "millisecond", "milliseconds"):
                total_sec += val / 1000.0
            elif unit.startswith("s"):
                total_sec += val
            elif unit.startswith("m"):
                total_sec += val * 60.0
            elif unit.startswith("h"):
                total_sec += val * 3600.0
            elif unit.startswith("d"):
                total_sec += val * 86400.0
        if total_sec >= 0.0:
            return (now + timedelta(seconds=total_sec)).astimezone(UTC)

    # 3. Wall-clock time ("6pm", "5:30 PM", "tomorrow at 9am", "18:00") in default_tz
    wc = _WALL_CLOCK_RE.match(raw)
    if wc:
        day_word = (wc.group(1) or "").lower()
        hour = int(wc.group(2))
        minute = int(wc.group(3) or "0")
        ampm = (wc.group(4) or "").lower()
        if ampm == "pm" and hour < 12:
            hour += 12
        elif ampm == "am" and hour == 12:
            hour = 0
        if 0 <= hour <= 23 and 0 <= minute <= 59:
            local_now = now.astimezone(default_tz)
            target_local = local_now.replace(hour=hour, minute=minute, second=0, microsecond=0)
            if day_word == "tomorrow" or (day_word != "today" and target_local <= local_now):
                target_local += timedelta(days=1)
            return target_local.astimezone(UTC)

    return None


@dataclass
class ReminderEntry:
    reminder_id: str
    goal_id: str | None
    source_event_id: str | None
    owner_person_id: str
    stream_id: str
    visibility_scope: str
    text: str
    due_at_utc: datetime | None
    due_at_label: str
    created_at: str


class PersonalMcpServer:
    """SQLite-persisted built-in MCP server for reminders and real asyncio timers."""

    toolset = "personal"

    def __init__(
        self,
        bus: EventBus,
        *,
        store: SqliteCognitiveStore | None = None,
        default_tz: tzinfo | None = None,
    ) -> None:
        self._bus = bus
        self._store = store
        self._default_tz: tzinfo = default_tz or datetime.now().astimezone().tzinfo or UTC
        self._reminders: dict[str, ReminderEntry] = {}
        self._timer_tasks: dict[str, asyncio.Task[None]] = {}

    def close(self) -> None:
        for task in list(self._timer_tasks.values()):
            task.cancel()
        self._timer_tasks.clear()

    def get_reminder_owner(self, reminder_id: str) -> str | None:
        """Return owner_person_id for ACL derivation (Review N7)."""
        entry = self._reminders.get(reminder_id)
        return entry.owner_person_id if entry is not None else None

    def evict_ids(self, purged_ids: set[str]) -> None:
        """Cancel and evict any reminders linked to purged events/goals/reminder_ids."""
        to_remove = [
            rid
            for rid, entry in self._reminders.items()
            if rid in purged_ids
            or (entry.source_event_id is not None and entry.source_event_id in purged_ids)
            or (entry.goal_id is not None and entry.goal_id in purged_ids)
        ]
        for rid in to_remove:
            self._reminders.pop(rid, None)
            task = self._timer_tasks.pop(rid, None)
            if task is not None:
                task.cancel()

    async def load_from_store(self, *, now: datetime | None = None) -> int:
        """Reload pending reminders from SQLite on startup and reschedule their timers (Review N3)."""
        if self._store is None:
            return 0
        ts = now or utc_now()
        rows = await self._store.list_reminders(status="pending")
        self._reminders.clear()
        for r in rows:
            due_dt = datetime.fromisoformat(r.due_at_utc) if r.due_at_utc else None
            entry = ReminderEntry(
                reminder_id=r.reminder_id,
                goal_id=r.goal_id,
                source_event_id=r.source_event_id,
                owner_person_id=r.owner_person_id,
                stream_id=r.stream_id,
                visibility_scope=r.visibility_scope,
                text=r.text,
                due_at_utc=due_dt,
                due_at_label=r.due_at_label,
                created_at=r.created_at,
            )
            self._reminders[entry.reminder_id] = entry
            if due_dt is not None:
                delay = max((due_dt - ts).total_seconds(), 0.0)
                self._schedule_timer(entry, delay)
        return len(rows)

    def tool_specs(self) -> list[dict[str, Any]]:
        """Fixed canonical schema descriptions mounted in Executive prefix."""
        return [
            {
                "toolset": "personal",
                "tool_name": "personal.create_reminder",
                "args": {
                    "text": "str",
                    "at": "ISO-8601, relative ('in 15 minutes'), or wall-clock ('6pm', 'tomorrow at 9am')",
                    "delay_sec": "optional float",
                },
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
        visibility_scope: str | None = None,
        goal_id: UUID | None = None,
        source_event_id: str | None = None,
        caller_is_owner: bool = False,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        owner = caller_person_id or "unknown"
        ts = now or utc_now()
        vis = visibility_scope or (
            f"private:{owner}" if stream_id.startswith("dm:") else "household"
        )

        if tool_name == "personal.create_reminder":
            rid = f"rem_{uuid4().hex[:6]}"
            text = str(arguments.get("text", "")).strip()
            at_raw = arguments.get("at")
            at_label = str(at_raw) if at_raw is not None else "unspecified"

            due_utc: datetime | None = None
            delay_val = arguments.get("delay_sec")
            if isinstance(delay_val, (int, float)) and delay_val >= 0:
                due_utc = (ts + timedelta(seconds=float(delay_val))).astimezone(UTC)
            else:
                due_utc = parse_reminder_time(
                    str(at_raw) if at_raw is not None else None,
                    now=ts,
                    default_tz=self._default_tz,
                )

            entry = ReminderEntry(
                reminder_id=rid,
                goal_id=str(goal_id) if goal_id else None,
                source_event_id=source_event_id,
                owner_person_id=owner,
                stream_id=stream_id,
                visibility_scope=vis,
                text=text,
                due_at_utc=due_utc,
                due_at_label=to_utc_iso(due_utc) if due_utc is not None else at_label,
                created_at=to_utc_iso(ts),
            )
            self._reminders[rid] = entry

            if self._store is not None:
                await self._store.upsert_reminder(
                    StoredReminder(
                        reminder_id=entry.reminder_id,
                        goal_id=entry.goal_id,
                        source_event_id=entry.source_event_id,
                        owner_person_id=entry.owner_person_id,
                        stream_id=entry.stream_id,
                        visibility_scope=entry.visibility_scope,
                        text=entry.text,
                        due_at_utc=to_utc_iso(due_utc) if due_utc is not None else None,
                        due_at_label=entry.due_at_label,
                        status="pending",
                        created_at=entry.created_at,
                    )
                )
                if source_event_id is not None:
                    await self._store.add_derivation_edge(
                        parent_id=source_event_id,
                        parent_kind="short_term_event",
                        child_id=rid,
                        child_kind="reminder",
                        now=ts,
                    )
                if goal_id is not None:
                    await self._store.add_derivation_edge(
                        parent_id=str(goal_id),
                        parent_kind="goal",
                        child_id=rid,
                        child_kind="reminder",
                        now=ts,
                    )

            scheduled = False
            if due_utc is not None:
                delay_sec = max((due_utc - ts).total_seconds(), 0.0)
                self._schedule_timer(entry, delay_sec)
                scheduled = True

            return {
                "ok": True,
                "reminder_id": rid,
                "text": text,
                "due_at": entry.due_at_label,
                "scheduled": scheduled,
                "owner": owner,
                "visibility_scope": vis,
            }

        if tool_name == "personal.list_reminders":
            mine = [
                {
                    "reminder_id": r.reminder_id,
                    "text": r.text,
                    "due_at": r.due_at_label,
                    "visibility_scope": r.visibility_scope,
                }
                for r in self._reminders.values()
                if r.owner_person_id == owner or caller_is_owner
            ]
            return {"ok": True, "reminders": mine}

        if tool_name == "personal.delete_reminder":
            rid = str(arguments.get("reminder_id", "")).strip()
            entry = self._reminders.get(rid)
            if entry is None:
                return {"ok": False, "deleted_id": None, "reason": "not_found"}
            # Enforce owner check: non-owners can only delete their own reminders
            if entry.owner_person_id != owner and not caller_is_owner:
                return {
                    "ok": False,
                    "deleted_id": None,
                    "reason": f"permission_denied: reminder {rid} belongs to {entry.owner_person_id}",
                }
            self._reminders.pop(rid, None)
            task = self._timer_tasks.pop(rid, None)
            if task is not None:
                task.cancel()
            if self._store is not None:
                await self._store.update_reminder_status(rid, "deleted")
            return {"ok": True, "deleted_id": rid}

        raise ValueError(f"Unknown personal tool: {tool_name}")

    def _schedule_timer(self, entry: ReminderEntry, delay_sec: float) -> None:
        old = self._timer_tasks.pop(entry.reminder_id, None)
        if old is not None:
            old.cancel()
        task = asyncio.create_task(self._fire_timer_later(entry, delay_sec))
        self._timer_tasks[entry.reminder_id] = task
        task.add_done_callback(lambda _t, rid=entry.reminder_id: self._timer_tasks.pop(rid, None))

    async def _fire_timer_later(self, entry: ReminderEntry, delay_sec: float) -> None:
        try:
            await asyncio.sleep(delay_sec)
        except asyncio.CancelledError:
            return
        # Guard against race where reminder was deleted/evicted right before wake-up
        if entry.reminder_id not in self._reminders:
            return
        self._reminders.pop(entry.reminder_id, None)
        if self._store is not None:
            await self._store.update_reminder_status(entry.reminder_id, "fired")
        await self._bus.publish_internal(
            InternalEvent(
                cause="timer_fired",
                goal_id=UUID(entry.goal_id) if entry.goal_id else None,
                stream_id=entry.stream_id,
                priority="high",
                rate_limit_key=f"timer:{entry.reminder_id}",
                payload={
                    "reminder_id": entry.reminder_id,
                    "owner_person_id": entry.owner_person_id,
                    "visibility_scope": entry.visibility_scope,
                    "source_event_id": entry.source_event_id,
                    "text": entry.text,
                },
                created_at=utc_now(),
            )
        )

"""
Built-in `personal` MCP server: SQLite-persisted, audience-scoped reminders & IANA-timezone
asyncio timers emitting InternalEvent(timer_fired) with preserved visibility_scope
(Reviews N3, CRITICAL-2, CRITICAL-3, HIGH-5, M2).
"""

from __future__ import annotations

import asyncio
import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, tzinfo
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from cat_ai.bus.event_bus import EventBus
from cat_ai.memory.sqlite_store import SqliteCognitiveStore, StoredReminder
from cat_ai.schemas.common import to_utc_iso, utc_now
from cat_ai.schemas.perception import InternalEvent

_RELATIVE_TOKEN_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(milliseconds?|msecs?|ms|seconds?|secs?|s|"
    r"minutes?|mins?|m|hours?|hrs?|h|days?|d)\b",
    re.IGNORECASE,
)
_RELATIVE_FULL_RE = re.compile(
    r"^(?:in\s+)?(?:\d+(?:\.\d+)?\s*(?:milliseconds?|msecs?|ms|seconds?|secs?|s|"
    r"minutes?|mins?|m|hours?|hrs?|h|days?|d)(?:\s*(?:,|and)?\s*))+?$",
    re.IGNORECASE,
)
_DATE_WALL_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2})\s+(?:at\s+)?(?:(noon|midnight)|(\d{1,2})(?::(\d{2}))?\s*(am|pm)?)$",
    re.IGNORECASE,
)
_WALL_CLOCK_RE = re.compile(
    r"^(?:(today|tomorrow)\s+)?(?:at\s+)?(?:(noon|midnight)|(\d{1,2})(?::(\d{2}))?\s*(am|pm)?)$",
    re.IGNORECASE,
)


def detect_local_timezone() -> tzinfo:
    """Resolve an IANA ZoneInfo (DST-aware) when available, falling back cleanly to system tz."""
    tz_env = os.environ.get("TZ", "").strip().lstrip(":")
    if tz_env:
        try:
            return ZoneInfo(tz_env)
        except ZoneInfoNotFoundError:
            pass
    localtime = Path("/etc/localtime")
    try:
        if localtime.is_symlink():
            resolved = str(localtime.resolve())
            marker = "zoneinfo/"
            if marker in resolved:
                return ZoneInfo(resolved.split(marker, 1)[1])
    except (OSError, ZoneInfoNotFoundError):
        pass
    return datetime.now().astimezone().tzinfo or UTC


def _resolve_hm(
    named: str | None, hour_s: str | None, minute_s: str | None, ampm: str | None
) -> tuple[int, int, bool] | None:
    """Return (hour_24, minute, explicit_ampm_or_24h) or None if invalid (e.g. '13pm', '0am')."""
    if named:
        nl = named.lower()
        return (12, 0, True) if nl == "noon" else (0, 0, True)
    if hour_s is None:
        return None
    hour = int(hour_s)
    minute = int(minute_s or "0")
    if minute > 59:
        return None
    if ampm:
        al = ampm.lower()
        if not (1 <= hour <= 12):
            return None
        if al == "pm" and hour < 12:
            hour += 12
        elif al == "am" and hour == 12:
            hour = 0
        return (hour, minute, True)
    if not (0 <= hour <= 23):
        return None
    # Explicit 24-hour if 0, >=13, or leading zero like "05:00"
    explicit = hour == 0 or hour >= 13 or (len(hour_s) == 2 and hour_s.startswith("0"))
    return (hour, minute, explicit)


def parse_reminder_time(
    at_text: str | None,
    *,
    now: datetime,
    default_tz: tzinfo,
) -> datetime | None:
    """
    Parse ISO-8601 timestamps, strict relative durations ('in 15 minutes', 'in 50ms', '1h 30m'),
    dated times ('2026-12-20 at 6pm'), or wall-clock times ('6pm', 'noon', 'tomorrow at 9am')
    into an aware UTC datetime. Rejects past/recurring phrases ('10 mins ago', 'every 2 hours').
    """
    if not at_text:
        return None
    raw = at_text.strip()
    lowered = raw.lower()
    if not raw or lowered in ("unspecified", "none", "null"):
        return None
    if "ago" in lowered or lowered.startswith(("every ", "each ")):
        return None

    # 1. Explicit ISO-8601 datetime (naive interpreted in user's default_tz)
    iso_candidate = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
    if "T" in iso_candidate:
        try:
            dt = datetime.fromisoformat(iso_candidate)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=default_tz)
            return dt.astimezone(UTC)
        except ValueError:
            pass

    # 2. Explicit date + wall-clock ("2026-12-20 at 6pm", "2026-12-20 18:00", "2026-12-20 noon")
    dm = _DATE_WALL_RE.match(raw)
    if dm:
        hm = _resolve_hm(dm.group(2), dm.group(3), dm.group(4), dm.group(5))
        if hm is None:
            return None
        try:
            base_date = datetime.fromisoformat(dm.group(1))
        except ValueError:
            return None
        target_local = base_date.replace(
            hour=hm[0], minute=hm[1], second=0, microsecond=0, tzinfo=default_tz
        )
        return target_local.astimezone(UTC)

    # 3. Strict relative duration ("in 10 minutes", "in 50ms", "1 hour 30 min")
    if _RELATIVE_FULL_RE.match(raw):
        total_sec = 0.0
        for m in _RELATIVE_TOKEN_RE.finditer(raw):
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

    # 4. Wall-clock time ("6pm", "5:30 PM", "noon", "midnight", "tomorrow at 9am", "at 5")
    wc = _WALL_CLOCK_RE.match(raw)
    if wc:
        day_word = (wc.group(1) or "").lower()
        hm = _resolve_hm(wc.group(2), wc.group(3), wc.group(4), wc.group(5))
        if hm is None:
            return None
        hour, minute, explicit_24 = hm
        local_now = now.astimezone(default_tz)
        target_local = local_now.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if day_word == "tomorrow":
            target_local += timedelta(days=1)
        elif day_word == "today":
            if not explicit_24 and 1 <= hour <= 11 and target_local <= local_now:
                alt = target_local.replace(hour=hour + 12)
                if alt > local_now:
                    target_local = alt
        else:
            if target_local <= local_now:
                # For ambiguous bare hour like "at 5" at noon, pick 5pm today before 5am tomorrow!
                if not explicit_24 and 1 <= hour <= 11:
                    alt = target_local.replace(hour=hour + 12)
                    target_local = alt if alt > local_now else target_local + timedelta(days=1)
                else:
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
    ephemeral: bool = False


class PersonalMcpServer:
    """SQLite-persisted, audience-scoped built-in MCP server for reminders and asyncio timers."""

    toolset = "personal"

    def __init__(
        self,
        bus: EventBus,
        *,
        store: SqliteCognitiveStore | None = None,
        default_tz: tzinfo | None = None,
        can_deliver: Callable[[], bool] | None = None,
    ) -> None:
        self._bus = bus
        self._store = store
        self._default_tz: tzinfo = default_tz or detect_local_timezone()
        self._can_deliver = can_deliver
        self._reminders: dict[str, ReminderEntry] = {}
        self._timer_tasks: dict[str, asyncio.Task[None]] = {}
        self._deferred_due: dict[str, ReminderEntry] = {}

    def close(self) -> None:
        for task in list(self._timer_tasks.values()):
            task.cancel()
        self._timer_tasks.clear()

    async def aclose(self) -> None:
        """Cancel and await all running timer tasks cleanly before SQLite closes (M2)."""
        tasks = list(self._timer_tasks.values())
        for task in tasks:
            task.cancel()
        self._timer_tasks.clear()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    def get_reminder_owner(self, reminder_id: str) -> str | None:
        """Return owner_person_id for ACL derivation (Review N7)."""
        entry = self._reminders.get(reminder_id)
        return entry.owner_person_id if entry is not None else None

    def evict_ids(self, purged_ids: set[str], *, cascade: bool = True) -> None:
        """Cancel and evict any reminders linked to purged events/goals/reminder_ids."""
        to_remove = [
            rid
            for rid, entry in self._reminders.items()
            if rid in purged_ids
            or (
                cascade
                and (
                    (entry.source_event_id is not None and entry.source_event_id in purged_ids)
                    or (entry.goal_id is not None and entry.goal_id in purged_ids)
                )
            )
        ]
        for rid in to_remove:
            self._reminders.pop(rid, None)
            self._deferred_due.pop(rid, None)
            task = self._timer_tasks.pop(rid, None)
            if task is not None:
                task.cancel()
        if not cascade:
            for entry in self._reminders.values():
                if entry.source_event_id is not None and entry.source_event_id in purged_ids:
                    entry.source_event_id = None

    async def load_from_store(self, *, now: datetime | None = None) -> int:
        """
        Reload pending reminders from SQLite on startup and reschedule timers (N3 & HIGH-5).
        Overdue reminders wait in `_deferred_due` until an output sink registers so they are
        never silently dropped during `CognitiveEngine.start()`.
        """
        if self._store is None:
            return 0
        ts = now or utc_now()
        rows = await self._store.list_reminders(status="pending")
        self._reminders.clear()
        self._deferred_due.clear()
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
                if delay == 0.0 and self._can_deliver is not None and not self._can_deliver():
                    self._deferred_due[entry.reminder_id] = entry
                else:
                    self._schedule_timer(entry, delay)
        return len(rows)

    def flush_due_timers(self) -> int:
        """Schedule immediate delivery of any overdue reminders deferred until a sink attached."""
        if not self._deferred_due:
            return 0
        pending = list(self._deferred_due.values())
        self._deferred_due.clear()
        for entry in pending:
            if entry.reminder_id in self._reminders:
                self._schedule_timer(entry, 0.0)
        return len(pending)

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
        allowed_scopes: tuple[str, ...] | None = None,
        goal_id: UUID | None = None,
        source_event_id: str | None = None,
        caller_is_owner: bool = False,
        ephemeral: bool = False,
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
            # Review M2: reject bool (isinstance(False, int) is True in Python!)
            if (
                not isinstance(delay_val, bool)
                and isinstance(delay_val, (int, float))
                and delay_val >= 0
            ):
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
                ephemeral=ephemeral,
            )
            if self._store is not None and self._store.is_fenced(
                [rid, entry.goal_id, source_event_id]
            ):
                return {"ok": False, "reason": "purged_by_privacy_fence"}

            # Review CRITICAL-3: NO_STORE / ephemeral turns never persist secrets to SQLite
            if self._store is not None and not ephemeral:
                persisted = await self._store.upsert_reminder(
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
                if not persisted:
                    return {"ok": False, "reason": "purged_by_privacy_fence"}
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
                if self._store.is_fenced([rid, entry.goal_id, source_event_id]):
                    return {"ok": False, "reason": "purged_by_privacy_fence"}

            self._reminders[rid] = entry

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
            # Review CRITICAL-2: filter strictly by allowed_visibility_scopes so private:<person>
            # DM reminders NEVER leak into shared rooms!
            mine = []
            for r in self._reminders.values():
                if allowed_scopes is not None and r.visibility_scope not in allowed_scopes:
                    continue
                if r.owner_person_id != owner and not (
                    caller_is_owner and not r.visibility_scope.startswith("private:")
                ):
                    continue
                mine.append(
                    {
                        "reminder_id": r.reminder_id,
                        "text": r.text,
                        "due_at": r.due_at_label,
                        "visibility_scope": r.visibility_scope,
                    }
                )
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
            self._deferred_due.pop(rid, None)
            task = self._timer_tasks.pop(rid, None)
            if task is not None:
                task.cancel()
            if self._store is not None and not entry.ephemeral:
                await self._store.update_reminder_status(rid, "deleted")
            return {"ok": True, "deleted_id": rid}

        raise ValueError(f"Unknown personal tool: {tool_name}")

    def _schedule_timer(self, entry: ReminderEntry, delay_sec: float) -> None:
        old = self._timer_tasks.pop(entry.reminder_id, None)
        if old is not None:
            old.cancel()
        task = asyncio.create_task(self._fire_timer_later(entry, delay_sec))
        self._timer_tasks[entry.reminder_id] = task

        def _cleanup(done_task: asyncio.Task[None], rid: str = entry.reminder_id) -> None:
            # Review M2: identity check prevents cancelled predecessor from popping replacement!
            if self._timer_tasks.get(rid) is done_task:
                self._timer_tasks.pop(rid, None)

        task.add_done_callback(_cleanup)

    async def _fire_timer_later(self, entry: ReminderEntry, delay_sec: float) -> None:
        try:
            await asyncio.sleep(delay_sec)
        except asyncio.CancelledError:
            return
        if entry.reminder_id not in self._reminders:
            return
        # Review HIGH-5: defer if no output sink has registered yet rather than losing it!
        if self._can_deliver is not None and not self._can_deliver():
            self._deferred_due[entry.reminder_id] = entry
            return
        self._reminders.pop(entry.reminder_id, None)
        if self._store is not None and not entry.ephemeral:
            await self._store.update_reminder_status(entry.reminder_id, "fired")
        parsed_goal_id: UUID | None = None
        if entry.goal_id:
            try:
                parsed_goal_id = UUID(entry.goal_id)
            except ValueError:
                parsed_goal_id = None
        await self._bus.publish_internal(
            InternalEvent(
                cause="timer_fired",
                goal_id=parsed_goal_id,
                stream_id=entry.stream_id,
                priority="high",
                rate_limit_key=f"timer:{entry.reminder_id}",
                payload={
                    "reminder_id": entry.reminder_id,
                    "goal_id": entry.goal_id,
                    "owner_person_id": entry.owner_person_id,
                    "visibility_scope": entry.visibility_scope,
                    "source_event_id": entry.source_event_id,
                    "ephemeral": entry.ephemeral,
                    "text": entry.text,
                },
                created_at=utc_now(),
            )
        )

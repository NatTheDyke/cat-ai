"""
Built-in `personal` MCP server: SQLite-persisted, audience-scoped reminders, linear-time
bounded IANA-timezone duration/wall-clock parser, and `pending -> due -> delivered`
delivery lifecycle with restart recovery (ARCHITECTURE.md v2.3 §9, HIGH-1, HIGH-6, P8, P9).
"""

from __future__ import annotations

import asyncio
import math
import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta, tzinfo
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from cat_ai.bus.event_bus import EventBus
from cat_ai.executive.goals import strictest_goal_visibility_scope
from cat_ai.memory.sqlite_store import SqliteCognitiveStore, StoredReminder
from cat_ai.schemas.common import (
    InformationLabel,
    ReminderDeliveryState,
    to_utc_iso,
    utc_now,
)
from cat_ai.schemas.perception import InternalEvent
from cat_ai.security.commitment_labels import commitment_storage_label

MAX_REMINDER_TIME_LEN = 128
_MAX_RELATIVE_SECONDS = 86400.0 * 365 * 100

_DURATION_UNIT_SECONDS: dict[str, float] = {
    "ms": 0.001,
    "msec": 0.001,
    "msecs": 0.001,
    "millisecond": 0.001,
    "milliseconds": 0.001,
    "s": 1.0,
    "sec": 1.0,
    "secs": 1.0,
    "second": 1.0,
    "seconds": 1.0,
    "m": 60.0,
    "min": 60.0,
    "mins": 60.0,
    "minute": 60.0,
    "minutes": 60.0,
    "h": 3600.0,
    "hr": 3600.0,
    "hrs": 3600.0,
    "hour": 3600.0,
    "hours": 3600.0,
    "d": 86400.0,
    "day": 86400.0,
    "days": 86400.0,
}

# Non-backtracking single-step anchored patterns scanned strictly linearly in O(n) (HIGH-1 / P9)
_PREFIX_IN_RE = re.compile(r"in\s+", re.IGNORECASE)
_DURATION_PART_RE = re.compile(r"(\d+(?:\.\d+)?)\s*([a-zA-Z]+)")
_DURATION_SEP_RE = re.compile(r"(?:\s*,\s*(?:and\s+)?|\s+and\s+|\s+)", re.IGNORECASE)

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


def _parse_relative_duration_seconds(raw: str) -> float | None:
    """
    Deterministic O(n) linear-time parser for relative duration phrases such as
    `'in 15 minutes'`, `'in 50ms'`, `'1h 30m'`, `'1h30m'`, `'1 hour, and 30 mins'`.
    Zero nested quantifiers; rejects malformed tails immediately without backtracking (HIGH-1 / P9).
    """
    n = len(raw)
    pos = 0
    m_in = _PREFIX_IN_RE.match(raw, pos)
    if m_in is not None:
        pos = m_in.end()
    if pos >= n:
        return None

    total_sec = 0.0
    parts = 0
    while pos < n:
        m = _DURATION_PART_RE.match(raw, pos)
        if m is None:
            return None
        mult = _DURATION_UNIT_SECONDS.get(m.group(2).lower())
        if mult is None:
            return None
        try:
            val = float(m.group(1))
        except ValueError:
            return None
        if val < 0.0 or not math.isfinite(val):
            return None
        total_sec += val * mult
        if not math.isfinite(total_sec) or total_sec > _MAX_RELATIVE_SECONDS:
            return None
        parts += 1
        pos = m.end()
        if pos == n:
            break
        # Support compact adjacent tokens like "1h30m" without backtracking
        if raw[pos].isdigit():
            continue
        m_sep = _DURATION_SEP_RE.match(raw, pos)
        if m_sep is None:
            return None
        pos = m_sep.end()
        # Trailing separator with no following duration token is malformed
        if pos >= n:
            return None

    return total_sec if parts > 0 else None


def parse_reminder_time(
    at_text: str | None,
    *,
    now: datetime,
    default_tz: tzinfo,
) -> datetime | None:
    """
    Parse ISO-8601 timestamps, strict relative durations ('in 15 minutes', 'in 50ms', '1h 30m'),
    dated times ('2026-12-20 at 6pm'), or wall-clock times ('6pm', 'noon', 'tomorrow at 9am')
    into an aware UTC datetime. Rejects inputs > 128 chars and past/recurring phrases in O(n).
    """
    if not at_text or len(at_text) > MAX_REMINDER_TIME_LEN * 4:
        return None
    raw = at_text.strip()
    if not raw or len(raw) > MAX_REMINDER_TIME_LEN:
        return None
    lowered = raw.lower()
    if lowered in ("unspecified", "none", "null"):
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

    # 3. Strict O(n) relative duration ("in 10 minutes", "in 50ms", "1 hour 30 min")
    rel_sec = _parse_relative_duration_seconds(raw)
    if rel_sec is not None:
        try:
            return (now + timedelta(seconds=rel_sec)).astimezone(UTC)
        except OverflowError:
            return None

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
    delivery_id: str = field(default_factory=lambda: str(uuid4()))
    status: str = ReminderDeliveryState.PENDING.value
    ephemeral: bool = False
    # P4-1: the label the creating call ran under (None for a legacy, pre-v6 reminder).
    label: InformationLabel | None = None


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
        self._due_reminders: dict[str, ReminderEntry] = {}
        self._timer_tasks: dict[str, asyncio.Task[None]] = {}
        self._deferred_due: dict[str, ReminderEntry] = {}
        # Reminders inside a delivery attempt (`_fire_reminder_inner` awaiting the
        # `timer_fired` handler / output sink). Status alone cannot distinguish
        # "in flight" from "deferred, still DUE" (P4J-1); per-attempt tokens prevent
        # a stale `finally` from clearing a newer attempt's guard.
        self._firing_reminders: dict[str, object] = {}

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
        entry = self._reminders.get(reminder_id) or self._due_reminders.get(reminder_id)
        return entry.owner_person_id if entry is not None else None

    def get_reminder_label(self, reminder_id: str) -> InformationLabel | None:
        """
        The label reminder `reminder_id` was created under (P4-1). None for an unknown or
        legacy (pre-v6) reminder: callers treat its text as unclassified and fail closed.
        """
        entry = self._reminders.get(reminder_id) or self._due_reminders.get(reminder_id)
        return entry.label if entry is not None else None

    def evict_ids(self, purged_ids: set[str], *, cascade: bool = True) -> None:
        """Cancel and evict any reminders linked to purged events/goals/reminder_ids."""
        all_entries = {**self._reminders, **self._due_reminders}
        to_remove = [
            rid
            for rid, entry in all_entries.items()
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
            all_entries[rid].status = ReminderDeliveryState.CANCELLED.value
            self._reminders.pop(rid, None)
            self._due_reminders.pop(rid, None)
            self._deferred_due.pop(rid, None)
            task = self._timer_tasks.pop(rid, None)
            if task is not None:
                task.cancel()
        if not cascade:
            for entry in (*self._reminders.values(), *self._due_reminders.values()):
                if entry.source_event_id is not None and entry.source_event_id in purged_ids:
                    entry.source_event_id = None

    async def load_from_store(self, *, now: datetime | None = None) -> int:
        """
        Reload BOTH `pending` reminders AND `due` reminders (from prior restart or SpeechStop
        interruption — HIGH-6 / P8) from SQLite and reschedule timers cleanly.
        Overdue / due reminders wait in `_deferred_due` until an output sink registers.
        """
        if self._store is None:
            return 0
        ts = now or utc_now()
        pending_rows = await self._store.list_reminders(status=ReminderDeliveryState.PENDING.value)
        due_rows = await self._store.list_due_reminders_for_recovery()
        cancelled_timer_rids = tuple(self._timer_tasks)
        self.close()
        self._reminders.clear()
        self._due_reminders.clear()
        self._deferred_due.clear()
        for rid in cancelled_timer_rids:
            self._firing_reminders.pop(rid, None)

        loaded_count = 0
        for r in pending_rows:
            if self._store.is_fenced([r.reminder_id, r.goal_id, r.source_event_id]):
                continue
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
                delivery_id=r.delivery_id or str(uuid4()),
                status=ReminderDeliveryState.PENDING.value,
                label=commitment_storage_label(r.label),
            )
            self._reminders[entry.reminder_id] = entry
            loaded_count += 1
            if due_dt is not None:
                delay = max((due_dt - ts).total_seconds(), 0.0)
                if delay == 0.0 and self._can_deliver is not None and not self._can_deliver():
                    self._deferred_due[entry.reminder_id] = entry
                else:
                    self._schedule_timer(entry, delay)

        for r in due_rows:
            if self._store.is_fenced([r.reminder_id, r.goal_id, r.source_event_id]):
                continue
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
                delivery_id=r.delivery_id or str(uuid4()),
                status=ReminderDeliveryState.DUE.value,
                label=commitment_storage_label(r.label),
            )
            self._due_reminders[entry.reminder_id] = entry
            loaded_count += 1
            if self._can_deliver is not None and not self._can_deliver():
                self._deferred_due[entry.reminder_id] = entry
            else:
                self._schedule_timer(entry, 0.0)

        return loaded_count

    async def start_from_store(self, *, now: datetime | None = None) -> int:
        """Alias for `load_from_store(...)` recovering both `pending` and `due` reminders."""
        return await self.load_from_store(now=now)

    def flush_due_timers(self) -> int:
        """Schedule immediate delivery of any overdue/due reminders deferred until a sink attached."""
        if not self._deferred_due:
            return 0
        pending = list(self._deferred_due.values())
        self._deferred_due.clear()
        scheduled = 0
        for entry in pending:
            if entry.reminder_id in self._reminders or entry.reminder_id in self._due_reminders:
                self._schedule_timer(entry, 0.0)
                scheduled += 1
        return scheduled

    async def acknowledge_delivery(
        self,
        reminder_id: str,
        *,
        delivery_id: str | None = None,
        outcome: ReminderDeliveryState = ReminderDeliveryState.DELIVERED,
        now: datetime | None = None,
    ) -> bool:
        """
        Acknowledge or record the delivery outcome of a claimed `due` reminder (HIGH-6 / P8).
        - `DELIVERED`: calls `store.mark_reminder_delivered(...)` (requires matching `delivery_id`
          if provided) and clears RAM tracking.
        - `FAILED | OUTCOME_UNKNOWN | PENDING | CANCELLED`: calls
          `store.mark_reminder_delivery_outcome(...)` and updates RAM state cleanly.
        """
        entry = self._due_reminders.get(reminder_id) or self._reminders.get(reminder_id)
        is_eph = entry is not None and entry.ephemeral

        if outcome == ReminderDeliveryState.DELIVERED:
            if self._store is not None and not is_eph:
                ok = await self._store.mark_reminder_delivered(
                    reminder_id,
                    delivery_id=delivery_id,
                    ack_at=now,
                )
                if ok:
                    if entry is not None:
                        entry.status = ReminderDeliveryState.DELIVERED.value
                    self._due_reminders.pop(reminder_id, None)
                    self._reminders.pop(reminder_id, None)
                    self._deferred_due.pop(reminder_id, None)
                return ok
            if entry is None:
                return False
            if delivery_id is not None and entry.delivery_id != delivery_id:
                return False
            entry.status = ReminderDeliveryState.DELIVERED.value
            self._due_reminders.pop(reminder_id, None)
            self._reminders.pop(reminder_id, None)
            self._deferred_due.pop(reminder_id, None)
            return True

        if outcome in (
            ReminderDeliveryState.FAILED,
            ReminderDeliveryState.OUTCOME_UNKNOWN,
            ReminderDeliveryState.PENDING,
            ReminderDeliveryState.CANCELLED,
        ):
            if self._store is not None and not is_eph:
                if delivery_id is not None:
                    rec = await self._store.get_reminder(reminder_id)
                    if (
                        rec is not None
                        and rec.delivery_id is not None
                        and rec.delivery_id != delivery_id
                    ):
                        return False
                ok = await self._store.mark_reminder_delivery_outcome(
                    reminder_id, outcome, now=now
                )
                if not ok:
                    return False
            else:
                if entry is None:
                    return False
                if delivery_id is not None and entry.delivery_id != delivery_id:
                    return False

            if outcome == ReminderDeliveryState.PENDING:
                moved = self._due_reminders.pop(reminder_id, None)
                if moved is not None:
                    moved.status = ReminderDeliveryState.PENDING.value
                    self._reminders[reminder_id] = moved
            else:
                if entry is not None:
                    entry.status = outcome.value
                self._due_reminders.pop(reminder_id, None)
                self._reminders.pop(reminder_id, None)
                self._deferred_due.pop(reminder_id, None)
                task = self._timer_tasks.pop(reminder_id, None)
                if (
                    outcome == ReminderDeliveryState.CANCELLED
                    and task is not None
                    and task is not asyncio.current_task()
                ):
                    task.cancel()
            return True

        return False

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
        label: InformationLabel | None = None,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """
        Run one personal tool. `label` is the label the calling context ran under; a created
        reminder stores it (P4-1) so its text keeps its taint, expiry and lineage when it is read
        back or delivered.
        """
        owner = caller_person_id or "unknown"
        ts = now or utc_now()
        # P4E-2: a reminder from trusted content is not bound by its request's raw retention.
        label = commitment_storage_label(label)
        vis = visibility_scope or (
            f"private:{owner}" if stream_id.startswith("dm:") else "household"
        )
        # P4D-1: the scope recorded with stored text is never broader than the label it was
        # created under. The goal's scope can be (worker re-entry never narrows it), so the
        # label's strictest scope wins, as it does for a goal.
        if label is not None and label.visibility_constraints:
            vis = strictest_goal_visibility_scope(
                vis, (vis, *label.visibility_constraints)
            )

        if tool_name == "personal.create_reminder":
            rid = f"rem_{uuid4().hex[:6]}"
            delivery_id = str(uuid4())
            text = str(arguments.get("text", "")).strip()
            at_raw = arguments.get("at")
            at_label = str(at_raw) if at_raw is not None else "unspecified"

            due_utc: datetime | None = None
            delay_val = arguments.get("delay_sec")
            # Review M2: reject bool (isinstance(False, int) is True in Python!)
            if (
                not isinstance(delay_val, bool)
                and isinstance(delay_val, (int, float))
                and math.isfinite(delay_val)
                and 0 <= delay_val <= _MAX_RELATIVE_SECONDS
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
                delivery_id=delivery_id,
                status=ReminderDeliveryState.PENDING.value,
                ephemeral=ephemeral,
                label=label,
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
                        status=ReminderDeliveryState.PENDING.value,
                        created_at=entry.created_at,
                        delivery_id=delivery_id,
                        label=label,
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
                # P4B-1: link the label's own sources (worker output, recalled memory) too, so
                # the retention sweep and purge reach a reminder derived from them.
                label_parents = [
                    sid
                    for sid in dict.fromkeys(label.source_ids if label is not None else ())
                    if sid and sid not in (rid, source_event_id, str(goal_id))
                ]
                if label_parents:
                    kinds = await self._store.classify_node_kinds(label_parents)
                    for pid in label_parents:
                        await self._store.add_derivation_edge(
                            parent_id=pid,
                            parent_kind=kinds.get(pid, "short_term_event"),
                            child_id=rid,
                            child_kind="reminder",
                            now=ts,
                        )
                if self._store.is_fenced([rid, entry.goal_id, source_event_id, *label_parents]):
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
                "delivery_id": delivery_id,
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
            entry = self._reminders.get(rid) or self._due_reminders.get(rid)
            if entry is None:
                return {"ok": False, "deleted_id": None, "reason": "not_found"}
            # Enforce owner check: non-owners can only delete their own reminders
            if entry.owner_person_id != owner and not caller_is_owner:
                return {
                    "ok": False,
                    "deleted_id": None,
                    "reason": f"permission_denied: reminder {rid} belongs to {entry.owner_person_id}",
                }
            entry.status = ReminderDeliveryState.CANCELLED.value
            self._reminders.pop(rid, None)
            self._due_reminders.pop(rid, None)
            self._deferred_due.pop(rid, None)
            task = self._timer_tasks.pop(rid, None)
            if task is not None:
                task.cancel()
            if self._store is not None and not entry.ephemeral:
                await self._store.mark_reminder_delivery_outcome(
                    rid, ReminderDeliveryState.CANCELLED, now=ts
                )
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

    async def _fire_reminder(
        self,
        entry: ReminderEntry,
        *,
        expected_statuses: tuple[str, ...] | None = None,
    ) -> bool:
        """
        Atomically claim a due reminder (`pending -> due`, or revalidate recovered `due`)
        with fence and tombstone checks BEFORE publishing `InternalEvent(timer_fired)`.
        NEVER marks the reminder `delivered` here — delivery ack happens strictly after
        output adapter acknowledgement (`acknowledge_delivery(...)`) (HIGH-6 / P8).

        A reminder whose attempt is already in flight is not re-fired: the claim
        allows DUE -> DUE, so without this a resume during a slow sink would publish
        a second `timer_fired` (same `delivery_id`) and deliver twice (P4J-1). The
        guard is released when the attempt returns, so a deferred reminder whose
        attempt finished still fires on resume.
        """
        rid = entry.reminder_id
        if rid in self._firing_reminders:
            return False
        token = object()
        self._firing_reminders[rid] = token
        try:
            return await self._fire_reminder_inner(entry, expected_statuses=expected_statuses)
        finally:
            if self._firing_reminders.get(rid) is token:
                self._firing_reminders.pop(rid, None)

    async def _fire_reminder_inner(
        self,
        entry: ReminderEntry,
        *,
        expected_statuses: tuple[str, ...] | None = None,
    ) -> bool:
        if self._store is not None and self._store.is_fenced(
            [entry.reminder_id, entry.goal_id, entry.source_event_id]
        ):
            self._reminders.pop(entry.reminder_id, None)
            self._due_reminders.pop(entry.reminder_id, None)
            self._deferred_due.pop(entry.reminder_id, None)
            return False

        effective_expected = expected_statuses or (
            (ReminderDeliveryState.DUE.value,)
            if entry.status == ReminderDeliveryState.DUE.value
            else (ReminderDeliveryState.PENDING.value,)
        )

        reminder_id = entry.reminder_id
        delivery_id = entry.delivery_id
        goal_id_str = entry.goal_id
        source_event_id = entry.source_event_id
        owner_person_id = entry.owner_person_id
        visibility_scope = entry.visibility_scope
        stream_id = entry.stream_id
        text = entry.text

        if self._store is not None and not entry.ephemeral:
            claimed = await self._store.claim_reminder_due(
                entry.reminder_id,
                expected_statuses=effective_expected,
            )
            if claimed is None:
                self._reminders.pop(entry.reminder_id, None)
                self._due_reminders.pop(entry.reminder_id, None)
                self._deferred_due.pop(entry.reminder_id, None)
                return False
            reminder_id = claimed.reminder_id
            delivery_id = claimed.delivery_id or entry.delivery_id
            goal_id_str = claimed.goal_id
            source_event_id = claimed.source_event_id
            owner_person_id = claimed.owner_person_id
            visibility_scope = claimed.visibility_scope
            stream_id = claimed.stream_id
            text = claimed.text
            entry.delivery_id = delivery_id
            entry.status = claimed.status
        else:
            live = self._reminders.get(entry.reminder_id) or self._due_reminders.get(
                entry.reminder_id
            )
            if live is None or live.status not in effective_expected:
                self._reminders.pop(entry.reminder_id, None)
                self._due_reminders.pop(entry.reminder_id, None)
                self._deferred_due.pop(entry.reminder_id, None)
                return False
            entry.status = ReminderDeliveryState.DUE.value

        self._reminders.pop(entry.reminder_id, None)
        self._due_reminders[entry.reminder_id] = entry

        parsed_goal_id: UUID | None = None
        if goal_id_str:
            try:
                parsed_goal_id = UUID(goal_id_str)
            except ValueError:
                parsed_goal_id = None

        await self._bus.publish_internal(
            InternalEvent(
                cause="timer_fired",
                goal_id=parsed_goal_id,
                stream_id=stream_id,
                priority="high",
                rate_limit_key=f"timer:{reminder_id}",
                payload={
                    "reminder_id": reminder_id,
                    "delivery_id": delivery_id,
                    "goal_id": goal_id_str,
                    "owner_person_id": owner_person_id,
                    "visibility_scope": visibility_scope,
                    "source_event_id": source_event_id,
                    "ephemeral": entry.ephemeral,
                    "text": text,
                },
                created_at=utc_now(),
            )
        )
        return True

    async def _fire_timer_later(self, entry: ReminderEntry, delay_sec: float) -> None:
        try:
            await asyncio.sleep(delay_sec)
        except asyncio.CancelledError:
            return
        if (
            entry.reminder_id not in self._reminders
            and entry.reminder_id not in self._due_reminders
        ):
            return
        # Review HIGH-5: defer if no output sink has registered yet rather than losing it!
        if self._can_deliver is not None and not self._can_deliver():
            self._deferred_due[entry.reminder_id] = entry
            return
        await self._fire_reminder(entry)

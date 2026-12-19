"""
Turn control (refactor C6, moved verbatim from `CognitiveEngine`).

One authoritative instance per engine owns the per-stream turn locks, the serialized state
arbiter lock, the turn and goal abort registries, task tracking, the closing flag, and idle and
shutdown coordination. It signals aborts and cancels tasks; it never changes a goal's durable
status, decides authorization or swallows cancellation.
"""

from __future__ import annotations

import asyncio
from typing import Any, Protocol
from uuid import UUID


class WorkerIdleSource(Protocol):
    """The part of the worker runner `wait_idle` depends on."""

    async def wait_idle(self) -> None: ...

    def active_job_ids(self) -> Any: ...


class TurnControl:
    """Stream locks, abort registries and task tracking shared by every turn of one engine."""

    def __init__(self) -> None:
        # Concurrency, interrupt-lane abort tracking, and serialized state arbiter (ADD-4 / P10)
        self.closing = False
        self.arbiter_lock = asyncio.Lock()
        self._stream_turn_locks: dict[str, asyncio.Lock] = {}
        self._active_turn_aborts: dict[str, set[asyncio.Event]] = {}
        self._active_turn_owners: dict[str, dict[asyncio.Event, str | None]] = {}
        self._active_goal_aborts: dict[UUID, set[asyncio.Event]] = {}
        self._abort_event_goals: dict[asyncio.Event, set[UUID]] = {}
        self._active_turn_tasks: set[asyncio.Task[Any]] = set()

    # -- stream locks ------------------------------------------------------------------

    def stream_lock(self, stream_id: str) -> asyncio.Lock:
        lock = self._stream_turn_locks.get(stream_id)
        if lock is None:
            lock = asyncio.Lock()
            self._stream_turn_locks[stream_id] = lock
        return lock

    # -- abort registries ----------------------------------------------------------------

    def register_turn_abort(
        self, stream_id: str, ev: asyncio.Event, *, owner_person_id: str | None = None
    ) -> None:
        self._active_turn_aborts.setdefault(stream_id, set()).add(ev)
        self._active_turn_owners.setdefault(stream_id, {})[ev] = owner_person_id

    def unregister_turn_abort(self, stream_id: str, ev: asyncio.Event) -> None:
        evs = self._active_turn_aborts.get(stream_id)
        if evs is not None:
            evs.discard(ev)
            if not evs:
                self._active_turn_aborts.pop(stream_id, None)
        owners = self._active_turn_owners.get(stream_id)
        if owners is not None:
            owners.pop(ev, None)
            if not owners:
                self._active_turn_owners.pop(stream_id, None)
        bound_gids = self._abort_event_goals.pop(ev, None)
        if bound_gids:
            for gid in bound_gids:
                goal_evs = self._active_goal_aborts.get(gid)
                if goal_evs is not None:
                    goal_evs.discard(ev)
                    if not goal_evs:
                        self._active_goal_aborts.pop(gid, None)

    def register_goal_abort(self, goal_id: UUID, ev: asyncio.Event) -> None:
        self._active_goal_aborts.setdefault(goal_id, set()).add(ev)
        self._abort_event_goals.setdefault(ev, set()).add(goal_id)

    def unregister_goal_abort(self, goal_id: UUID, ev: asyncio.Event) -> None:
        evs = self._active_goal_aborts.get(goal_id)
        if evs is not None:
            evs.discard(ev)
            if not evs:
                self._active_goal_aborts.pop(goal_id, None)
        gids = self._abort_event_goals.get(ev)
        if gids is not None:
            gids.discard(goal_id)
            if not gids:
                self._abort_event_goals.pop(ev, None)

    def has_inflight_turns(self, stream_id: str) -> bool:
        """True while any turn in `stream_id` holds a registered abort handle."""
        return bool(self._active_turn_aborts.get(stream_id))

    def goal_ids_with_turns(self) -> list[UUID]:
        """Goals with at least one registered in-flight turn or re-entry (a snapshot)."""
        return list(self._active_goal_aborts)

    def abort_goal_turns(self, goal_id: UUID) -> int:
        """Signal abort on all in-flight turns/re-entries bound to `goal_id` (M3)."""
        evs = list(self._active_goal_aborts.get(goal_id, ()))
        count = 0
        for ev in evs:
            if not ev.is_set():
                ev.set()
                count += 1
        return count

    def abort_stream_turns(
        self,
        stream_id: str,
        *,
        only_owner_person_id: str | None = None,
    ) -> int:
        """Signal abort on active turn events in `stream_id` (optionally scoped by speaker)."""
        evs = list(self._active_turn_aborts.get(stream_id, ()))
        owners = self._active_turn_owners.get(stream_id, {})
        count = 0
        for ev in evs:
            if only_owner_person_id is not None and owners.get(ev) != only_owner_person_id:
                continue
            if not ev.is_set():
                ev.set()
                count += 1
        return count

    def abort_all_turns(self) -> None:
        """Signal abort on every registered stream turn, then every goal-bound turn."""
        for sid in list(self._active_turn_aborts):
            self.abort_stream_turns(sid)
        for gid in list(self._active_goal_aborts):
            self.abort_goal_turns(gid)

    # -- task tracking, idle and shutdown ------------------------------------------------

    def track_task(self, task: asyncio.Task[Any]) -> None:
        self._active_turn_tasks.add(task)
        task.add_done_callback(self._active_turn_tasks.discard)

    async def wait_idle(self, workers: WorkerIdleSource) -> None:
        """Await completion of all pending turn tasks and active Slot 2 worker jobs."""
        while True:
            if self._active_turn_tasks:
                tasks = list(self._active_turn_tasks)
                await asyncio.gather(*tasks, return_exceptions=True)
            await workers.wait_idle()
            if not self._active_turn_tasks and not workers.active_job_ids():
                break

    async def cancel_tasks(self) -> None:
        """Cancel every tracked turn task, await them all, and forget them (shutdown)."""
        tasks = list(self._active_turn_tasks)
        for t in tasks:
            if not t.done():
                t.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._active_turn_tasks.clear()


__all__ = ["TurnControl", "WorkerIdleSource"]

"""
Write-ahead durable ActionLedger (ARCHITECTURE.md v2.3 §5.3, §6.2, §7.3 & §9).

- Canonicalizes tool arguments at proposal time so `action_records.arguments_json` matches
  `claim_action_for_execution` canonical checks identically.
- Exposes `claim_for_execution(...)` delegating to SQLite's atomic `BEGIN IMMEDIATE` claim
  (never claiming ephemeral actions for durable writes).
- Exposes `complete_claimed(...)` delegating to Decision-2-aware `complete_claimed_action(...)`
  so late receipts for actions purged while `EXECUTING` update status only without restoring
  erased arguments or receipt content.
- Hardens `transition(...)` against resurrecting missing, tombstoned, cancelled, or redacted
  durable actions back into `AUTHORIZED` or `EXECUTING`.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from uuid import UUID, uuid4

from cat_ai.memory.sqlite_store import SqliteCognitiveStore
from cat_ai.schemas.common import ActionState, utc_now
from cat_ai.schemas.executive import ActionRecord, DirectToolCallSpec
from cat_ai.security.policy import canonicalize_tool_arguments

_ACTIVE_GOAL_STATUSES: tuple[str, ...] = ("active", "awaiting_worker", "awaiting_confirmation")
_TERMINAL_ACTION_STATES: frozenset[ActionState] = frozenset(
    {
        ActionState.SUCCEEDED,
        ActionState.FAILED,
        ActionState.OUTCOME_UNKNOWN,
        ActionState.DENIED,
        ActionState.CANCELLED,
    }
)
_COMPLETION_STATES: frozenset[ActionState] = frozenset(
    {
        ActionState.SUCCEEDED,
        ActionState.FAILED,
        ActionState.OUTCOME_UNKNOWN,
    }
)


class ActionLedger:
    """Durable write-ahead lifecycle tracker for MCP tool invocations."""

    def __init__(self, store: SqliteCognitiveStore) -> None:
        self._store = store
        self._ephemeral_actions: dict[UUID, ActionRecord] = {}

    def is_ephemeral(self, action_id: UUID) -> bool:
        return action_id in self._ephemeral_actions

    async def propose(
        self,
        *,
        goal_id: UUID,
        goal_version: int,
        call: DirectToolCallSpec,
        reversible: bool = False,
        reconciliation_hint: str | None = None,
        source_event_id: str | None = None,
        ephemeral: bool = False,
        now: datetime | None = None,
    ) -> ActionRecord:
        ts = now or utc_now()
        canon_args = canonicalize_tool_arguments(call.tool_name, call.arguments)
        action = ActionRecord(
            idempotency_key=f"{goal_id}:v{goal_version}:{call.tool_name}:{uuid4().hex[:8]}",
            goal_id=goal_id,
            goal_version=goal_version,
            toolset=call.toolset,
            tool_name=call.tool_name,
            target_resource=call.target_resource,
            arguments=canon_args,
            state=ActionState.PROPOSED,
            reversible=reversible,
            reconciliation_hint=reconciliation_hint,
            created_at=ts,
            updated_at=ts,
        )
        src_ids = (source_event_id,) if source_event_id is not None else ()
        if self._store.is_fenced([str(action.action_id), str(goal_id), *src_ids]):
            return action
        if ephemeral:
            self._ephemeral_actions[action.action_id] = action
            return action

        persisted = await self._store.upsert_action_record(action, source_event_ids=src_ids)
        if not persisted:
            return action
        await self._store.add_derivation_edge(
            parent_id=str(goal_id),
            parent_kind="goal",
            child_id=str(action.action_id),
            child_kind="action_record",
            now=ts,
        )
        if source_event_id is not None:
            await self._store.add_derivation_edge(
                parent_id=source_event_id,
                parent_kind="short_term_event",
                child_id=str(action.action_id),
                child_kind="action_record",
                now=ts,
            )
        return action

    async def claim_for_execution(
        self,
        *,
        action: ActionRecord,
        expected_goal_version: int,
        allowed_goal_statuses: Sequence[str] = _ACTIVE_GOAL_STATUSES,
        expected_action_states: Sequence[ActionState] = (
            ActionState.PROPOSED,
            ActionState.AUTHORIZED,
        ),
        source_event_ids: Sequence[str] = (),
        require_grant_id: UUID | None = None,
        consume_confirmation_id: UUID | None = None,
        is_read_only: bool = False,
        now: datetime | None = None,
    ) -> tuple[bool, str, ActionRecord | None]:
        """
        Atomically claim `action` for execution (`PROPOSED/AUTHORIZED -> EXECUTING`) inside
        SQLite's `BEGIN IMMEDIATE` transaction (ADD-1, HIGH-4, P6, P7).

        Ephemeral actions are strictly rejected for durable writes (`is_read_only=False`);
        only explicitly read-only ephemeral actions may be claimed in RAM.
        """
        if action.action_id in self._ephemeral_actions:
            if not is_read_only:
                return False, "ephemeral_action_forbidden_for_durable_write", None
            if require_grant_id is not None or consume_confirmation_id is not None:
                return False, "ephemeral_action_cannot_consume_durable_authority", None
            if self._store.is_fenced(
                [str(action.action_id), str(action.goal_id), *(str(e) for e in source_event_ids)]
            ):
                self._ephemeral_actions.pop(action.action_id, None)
                return False, "fenced", None
            cur = self._ephemeral_actions.get(action.action_id)
            if cur is None:
                return False, "action_not_found", None
            if cur.state not in expected_action_states:
                return False, f"unexpected_action_state_{cur.state.value}", None
            if cur.goal_version != expected_goal_version:
                return False, "stale_goal_version", None
            claimed = cur.model_copy(
                update={"state": ActionState.EXECUTING, "updated_at": now or utc_now()}
            )
            self._ephemeral_actions[action.action_id] = claimed
            return True, "claimed_ephemeral_read_only", claimed

        canon_args = canonicalize_tool_arguments(action.tool_name, action.arguments)
        claim_act = (
            action if canon_args == action.arguments else action.model_copy(update={"arguments": canon_args})
        )
        return await self._store.claim_action_for_execution(
            action=claim_act,
            expected_goal_version=expected_goal_version,
            allowed_goal_statuses=allowed_goal_statuses,
            expected_action_states=expected_action_states,
            source_event_ids=source_event_ids,
            require_grant_id=require_grant_id,
            consume_confirmation_id=consume_confirmation_id,
            now=now,
        )

    async def complete_claimed(
        self,
        action: ActionRecord,
        new_state: ActionState,
        *,
        receipt_summary: str | None = None,
        now: datetime | None = None,
    ) -> tuple[bool, ActionRecord | None]:
        """
        Complete a claimed `EXECUTING` action (Decision 2 aware):
        - For durable actions, delegates to `store.complete_claimed_action(...)` so if the row
          was purged into a safety stub while `EXECUTING`, ONLY `state` and `updated_at` update
          and erased `arguments` / `receipt_summary` are NEVER restored.
        """
        if action.action_id in self._ephemeral_actions:
            if self._store.is_fenced([str(action.action_id), str(action.goal_id)]):
                self._ephemeral_actions.pop(action.action_id, None)
                return False, None
            cur = self._ephemeral_actions.get(action.action_id)
            if cur is None or cur.state != ActionState.EXECUTING:
                return False, None
            if new_state not in _COMPLETION_STATES:
                return False, None
            done = cur.model_copy(
                update={
                    "state": new_state,
                    "receipt_summary": (
                        receipt_summary if receipt_summary is not None else cur.receipt_summary
                    ),
                    "updated_at": now or utc_now(),
                }
            )
            self._ephemeral_actions[action.action_id] = done
            return True, done

        return await self._store.complete_claimed_action(
            action.action_id,
            new_state,
            receipt_summary=receipt_summary,
            now=now,
        )

    async def transition(
        self,
        action: ActionRecord,
        new_state: ActionState,
        *,
        receipt_summary: str | None = None,
        now: datetime | None = None,
    ) -> ActionRecord:
        """
        Transition an ActionRecord while rejecting stale/invalid durable transitions:
        - NEVER resurrects non-existent, tombstoned, cancelled, denied, or redacted actions into
          `AUTHORIZED` or `EXECUTING`.
        - Routes `EXECUTING -> SUCCEEDED | FAILED | OUTCOME_UNKNOWN` (including safety stubs)
          through `complete_claimed_action(...)`.
        """
        ts = now or utc_now()
        if action.action_id in self._ephemeral_actions:
            cur = self._ephemeral_actions[action.action_id]
            if cur.state in _TERMINAL_ACTION_STATES:
                return cur
            if cur.state == ActionState.EXECUTING and new_state not in _COMPLETION_STATES:
                return cur
            if new_state == ActionState.PROPOSED:
                return cur
            updated = cur.model_copy(
                update={
                    "state": new_state,
                    "receipt_summary": (
                        receipt_summary if receipt_summary is not None else cur.receipt_summary
                    ),
                    "updated_at": ts,
                }
            )
            self._ephemeral_actions[action.action_id] = updated
            return updated

        current = await self._store.get_action_record(action.action_id)
        if current is None:
            # Non-existent or tombstoned durable action: reject stale write without re-inserting!
            return action

        if current.redacted_reason is not None:
            # Post-deletion safety stub: allow status-only completion, never restore content or revive!
            if new_state in _COMPLETION_STATES:
                ok, stub = await self._store.complete_claimed_action(
                    action.action_id,
                    new_state,
                    receipt_summary=None,
                    now=ts,
                )
                return stub if (ok and stub is not None) else current
            return current

        if current.state in _TERMINAL_ACTION_STATES:
            return current

        if current.state == ActionState.EXECUTING:
            if new_state in _COMPLETION_STATES:
                ok, done = await self._store.complete_claimed_action(
                    action.action_id,
                    new_state,
                    receipt_summary=receipt_summary,
                    now=ts,
                )
                return done if (ok and done is not None) else current
            return current

        if new_state == ActionState.PROPOSED:
            return current

        if new_state in (ActionState.AUTHORIZED, ActionState.EXECUTING):
            if self._store.is_fenced([str(current.action_id), str(current.goal_id)]):
                return current
            goal = await self._store.get_goal(current.goal_id)
            if (
                goal is None
                or goal.status not in _ACTIVE_GOAL_STATUSES
                or goal.goal_version != current.goal_version
            ):
                return current

        updated = current.model_copy(
            update={
                "state": new_state,
                "receipt_summary": (
                    receipt_summary if receipt_summary is not None else current.receipt_summary
                ),
                "updated_at": ts,
            }
        )
        persisted = await self._store.upsert_action_record(updated)
        return updated if persisted else current

    async def list_for_goal(self, goal_id: UUID) -> list[ActionRecord]:
        persisted = await self._store.list_actions_for_goal(goal_id)
        ephemeral = [a for a in self._ephemeral_actions.values() if a.goal_id == goal_id]
        return [*persisted, *ephemeral]

    async def get(self, action_id: UUID) -> ActionRecord | None:
        if action_id in self._ephemeral_actions:
            return self._ephemeral_actions[action_id]
        return await self._store.get_action_record(action_id)

    def evict_ids(self, purged_ids: set[str], *, cascade: bool = True) -> None:
        for aid in [
            k
            for k, a in self._ephemeral_actions.items()
            if str(k) in purged_ids or (cascade and str(a.goal_id) in purged_ids)
        ]:
            self._ephemeral_actions.pop(aid, None)

    async def recover_stuck_executing(self, *, now: datetime | None = None) -> list[ActionRecord]:
        """
        Startup crash recovery (Review N4): transition any non-tombstoned action left in
        EXECUTING across a process crash into OUTCOME_UNKNOWN via `complete_claimed(...)`.
        """
        ts = now or utc_now()
        stuck = await self._store.list_actions_by_state(ActionState.EXECUTING)
        recovered: list[ActionRecord] = []
        for act in stuck:
            ok, updated = await self.complete_claimed(
                act,
                ActionState.OUTCOME_UNKNOWN,
                receipt_summary="interrupted_by_restart_while_executing",
                now=ts,
            )
            if ok and updated is not None:
                recovered.append(updated)
        return recovered

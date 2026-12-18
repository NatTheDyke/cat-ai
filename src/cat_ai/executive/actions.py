"""
Write-ahead durable ActionLedger (ARCHITECTURE.md v2.2 §5.3 & §9).

Records every external/stateful action BEFORE invoking the MCP tool, tracks
`Proposed -> Authorized -> Executing -> Succeeded | Failed | OutcomeUnknown | Denied | Cancelled`,
supports RAM-only ephemeral mode for `CapturePolicy.NO_STORE` (Review CRITICAL-3), and
recovers leftover EXECUTING actions on startup (Review N4).
"""

from __future__ import annotations

from datetime import datetime
from uuid import UUID, uuid4

from cat_ai.memory.sqlite_store import SqliteCognitiveStore
from cat_ai.schemas.common import ActionState, utc_now
from cat_ai.schemas.executive import ActionRecord, DirectToolCallSpec


class ActionLedger:
    """Durable write-ahead lifecycle tracker for MCP tool invocations."""

    def __init__(self, store: SqliteCognitiveStore) -> None:
        self._store = store
        self._ephemeral_actions: dict[UUID, ActionRecord] = {}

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
        action = ActionRecord(
            idempotency_key=f"{goal_id}:v{goal_version}:{call.tool_name}:{uuid4().hex[:8]}",
            goal_id=goal_id,
            goal_version=goal_version,
            toolset=call.toolset,
            tool_name=call.tool_name,
            target_resource=call.target_resource,
            arguments=dict(call.arguments),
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

    async def transition(
        self,
        action: ActionRecord,
        new_state: ActionState,
        *,
        receipt_summary: str | None = None,
        now: datetime | None = None,
    ) -> ActionRecord:
        updated = action.model_copy(
            update={
                "state": new_state,
                "receipt_summary": (
                    receipt_summary if receipt_summary is not None else action.receipt_summary
                ),
                "updated_at": now or utc_now(),
            }
        )
        if action.action_id in self._ephemeral_actions:
            self._ephemeral_actions[action.action_id] = updated
            return updated
        await self._store.upsert_action_record(updated)
        return updated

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
        EXECUTING across a process crash into OUTCOME_UNKNOWN so it is never stranded.
        """
        ts = now or utc_now()
        stuck = await self._store.list_actions_by_state(ActionState.EXECUTING)
        recovered: list[ActionRecord] = []
        for act in stuck:
            updated = await self.transition(
                act,
                ActionState.OUTCOME_UNKNOWN,
                receipt_summary="interrupted_by_restart_while_executing",
                now=ts,
            )
            recovered.append(updated)
        return recovered

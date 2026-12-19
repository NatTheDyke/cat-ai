"""
C0 retention-sweep characterization ahead of C12a (docs/phase2_runtime_refactor_plan.md C3, C12a).

C12a extracts the goal/commitment filtering phase of `PrivacyManager.sweep_expired_retention`
into a named phase as a behavior-preserving commit: the owner-tier filters (baseline
`privacy.py:1378–1511`, `_is_protected_owner` at `1330`, candidate collection at `1335–1376`)
and the untrusted-root stage for actions and confirmations (`2074–2193`, including the
descendant collection at `2120–2131`). This test pins both stages' decisions so C12a can prove
it changed none of them. It fails under a one-tier change to `_PROTECTED_RETENTION_TIERS` and
under a change to `_UNEXECUTED_ACTION_STATES`.

Fixture: one expired raw STM root event. Hanging off it, directly or through goals:

- one goal per owner kind (OWNER, HOUSEHOLD, GUEST, UNTRUSTED, an unregistered person, no
  owner), each derived from the root by a derivation edge, with an action, a confirmation, a
  watch and a reminder (owned by an UNTRUSTED person) attached to the goal, and an efference
  STM row carrying the goal_id;
- cross cases where a watch's or reminder's own owner is protected but its goal is not, and the
  reverse;
- watches and reminders linked only by `source_event_id`, and an action and a confirmation
  linked only by derivation edge;
- an executed action under a protected goal linked directly to the root (redacted, not wiped);
- a second expired root spoken by an OWNER, with actions and confirmations linked to it;
- a two-hop chain (root -> efference STM -> goal), and unrelated controls.

Baseline semantics pinned in C0 (not endorsed): protection followed the *owner's tier* only, so
a protected owner's goal survived even though it derived from an expiring guest turn (H1-P3).
C3 changed those rows deliberately, after C12a landed against this test: a protected owner's
goal derived from the expiring untrusted root is now redacted in place (summary cleared, version
bumped) while an independent watch, reminder or executed action still refers to it, and wiped
otherwise. Either way it loses its pending confirmations, unexecuted actions and efference rows
(`REDACTED_GOALS`; `two_hop_owner` moved to `WIPED_GOALS`). The C3 follow-up wipes watches and
reminders derived from the untrusted root whoever owns them (`src_household` moved to
`WIPED_WATCH_REMINDER`); those attached to a goal only by its id are not derived from the root.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest

from cat_ai.config import load_config
from cat_ai.memory.privacy import PrivacyManager
from cat_ai.memory.sqlite_store import SqliteCognitiveStore, StoredReminder
from cat_ai.schemas import ActionRecord, ActionState, GoalRecord, PendingConfirmation
from cat_ai.schemas.common import PermissionTier, to_utc_iso
from cat_ai.schemas.state import WatchItem

pytestmark = pytest.mark.asyncio

T0 = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
SWEEP_AT = T0 + timedelta(days=2)
S = "room:sweep"
VIS = f"stream:{S}"
PERSONS = {
    "olive": PermissionTier.OWNER,
    "hank": PermissionTier.HOUSEHOLD,
    "gus": PermissionTier.GUEST,
    "ursa": PermissionTier.UNTRUSTED,
}
# Goal owner kinds: protected tiers, unprotected tiers, unregistered person, no owner.
OWNER_KINDS: dict[str, str | None] = {
    "owner": "olive",
    "household": "hank",
    "guest": "gus",
    "untrusted": "ursa",
    "unregistered": "ghost",
    "none": None,
}


class _Fixture:
    def __init__(self, store: SqliteCognitiveStore) -> None:
        self.store = store
        self.names: dict[str, str] = {}

    def _name(self, real: UUID | str, name: str) -> None:
        self.names[str(real)] = name

    async def stm(
        self,
        name: str,
        *,
        speaker: str,
        expires: datetime | None,
        efference: bool = False,
        goal_id: UUID | None = None,
    ) -> str:
        event_id = f"ev_{name}"
        await self.store.append_short_term_event(
            event_id=event_id,
            trace_id=str(uuid4()),
            stream_id=S,
            visibility_scope=VIS,
            speaker_person_id=speaker,
            raw_content=f"STM_{name}",
            provenance="self_output" if efference else "user_stated",
            is_efference_copy=efference,
            goal_id=str(goal_id) if goal_id is not None else None,
            event_timestamp=T0,
            retention_expires_at=expires,
        )
        self._name(event_id, name)
        return event_id

    async def edge(self, parent: str, parent_kind: str, child: str, child_kind: str) -> None:
        assert await self.store.add_derivation_edge(
            parent_id=parent,
            parent_kind=parent_kind,
            child_id=child,
            child_kind=child_kind,
            now=T0,
        )

    async def goal(self, name: str, owner: str | None, *, parent: str | None) -> GoalRecord:
        goal = GoalRecord(
            stream_id=S,
            owner_person_id=owner,
            visibility_scope=VIS,
            summary=f"G_{name}",
            status="active",
            created_at=T0,
            updated_at=T0,
        )
        assert await self.store.upsert_goal(goal)
        self._name(goal.goal_id, name)
        if parent is not None:
            await self.edge(parent, "short_term_event", str(goal.goal_id), "goal")
        return goal

    async def action(
        self, name: str, goal: GoalRecord, *, state: ActionState = ActionState.PROPOSED
    ) -> ActionRecord:
        action = ActionRecord(
            idempotency_key=f"key_{name}",
            goal_id=goal.goal_id,
            goal_version=1,
            toolset="home",
            tool_name="home.toggle_light",
            target_resource="home.light:kitchen",
            arguments={"on": True, "tag": name},
            state=state,
            created_at=T0,
            updated_at=T0,
        )
        assert await self.store.upsert_action_record(action)
        self._name(action.action_id, name)
        return action

    async def confirmation(
        self, name: str, goal: GoalRecord, action: ActionRecord
    ) -> PendingConfirmation:
        conf = PendingConfirmation(
            action_id=action.action_id,
            goal_id=goal.goal_id,
            goal_version=1,
            stream_id=S,
            toolset="home",
            tool_name="home.toggle_light",
            arguments={"on": True},
            action_summary=f"C_{name}",
            required_approver_ids=("olive",),
            reason="tainted_write",
            created_at=T0,
            expires_at=T0 + timedelta(days=30),
        )
        assert await self.store.upsert_pending_confirmation(conf)
        self._name(conf.confirmation_id, name)
        return conf

    async def watch(
        self,
        name: str,
        owner: str,
        *,
        goal: GoalRecord | None = None,
        source_event: str | None = None,
    ) -> None:
        item = WatchItem(
            source_goal_id=goal.goal_id if goal is not None else None,
            source_event_id=UUID(int=0) if source_event is not None else None,
            owner_person_id=owner,
            visibility_scope=VIS,
            description=f"W_{name}",
            created_at=T0,
        )
        assert await self.store.upsert_watch_item(item)
        if source_event is not None:
            # WatchItem.source_event_id is a UUID; the fixture's event ids are names, so link the
            # stored row to the root by id directly (as the engine's UUID ids would be).
            conn = self.store._conn
            assert conn is not None
            await conn.execute(
                "UPDATE watch_items SET source_event_id = ? WHERE watch_id = ?",
                (source_event, str(item.watch_id)),
            )
            await conn.commit()
        self._name(item.watch_id, name)

    async def reminder(
        self,
        name: str,
        owner: str,
        *,
        goal: GoalRecord | None = None,
        source_event: str | None = None,
    ) -> None:
        assert await self.store.upsert_reminder(
            StoredReminder(
                reminder_id=f"rem_{name}",
                goal_id=str(goal.goal_id) if goal is not None else None,
                source_event_id=source_event,
                owner_person_id=owner,
                stream_id=S,
                visibility_scope=VIS,
                text=f"R_{name}",
                due_at_utc=to_utc_iso(T0 + timedelta(days=9)),
                due_at_label="later",
                status="pending",
                created_at=to_utc_iso(T0),
            )
        )
        self._name(f"rem_{name}", f"rem_{name}")


async def _build(fx: _Fixture) -> None:
    root = await fx.stm("root", speaker="gus", expires=T0 + timedelta(days=1))
    await fx.stm("unrelated_expired", speaker="gus", expires=T0 + timedelta(days=1))
    await fx.stm("unrelated_live", speaker="gus", expires=None)

    # One goal per owner kind, derived from the root, with its dependent records.
    for kind, owner in OWNER_KINDS.items():
        goal = await fx.goal(kind, owner, parent=root)
        action = await fx.action(kind, goal)
        await fx.confirmation(kind, goal, action)
        await fx.watch(kind, "ursa", goal=goal)
        await fx.reminder(kind, "ursa", goal=goal)
        await fx.stm(
            f"eff_{kind}", speaker="self", expires=None, efference=True, goal_id=goal.goal_id
        )

    # Cross cases: record owner vs goal owner.
    guest_goal = await fx.goal("guest_x", "gus", parent=root)
    owner_goal = await fx.goal("owner_x", "olive", parent=root)
    await fx.watch("own_owner_on_guest_goal", "olive", goal=guest_goal)
    await fx.reminder("own_owner_on_guest_goal", "olive", goal=guest_goal)
    await fx.watch("own_untrusted_on_owner_goal", "ursa", goal=owner_goal)
    await fx.reminder("own_untrusted_on_owner_goal", "ursa", goal=owner_goal)

    # Linked only by source_event_id.
    await fx.watch("src_untrusted", "ursa", source_event=root)
    await fx.watch("src_household", "hank", source_event=root)
    await fx.reminder("src_untrusted", "ursa", source_event=root)
    await fx.reminder("src_household", "hank", source_event=root)

    # Action / confirmation linked only by derivation edge, under unlinked goals.
    free_guest = await fx.goal("free_guest", "gus", parent=None)
    free_owner = await fx.goal("free_owner", "olive", parent=None)
    for goal, tag in ((free_guest, "edge_on_guest_goal"), (free_owner, "edge_on_owner_goal")):
        action = await fx.action(tag, goal)
        await fx.edge(root, "short_term_event", str(action.action_id), "action_record")
        conf = await fx.confirmation(tag, goal, action)
        await fx.edge(root, "short_term_event", str(conf.confirmation_id), "pending_confirmation")

    # Executed action on a protected goal, linked directly to the untrusted root: redacted.
    executed = await fx.action("executed_on_owner_goal", free_owner, state=ActionState.SUCCEEDED)
    await fx.edge(root, "short_term_event", str(executed.action_id), "action_record")

    # Expired root from a trusted (OWNER) speaker: only the owner-tier rule applies.
    trusted = await fx.stm("trusted_root", speaker="olive", expires=T0 + timedelta(days=1))
    for goal, tag in (
        (free_guest, "trusted_edge_on_guest_goal"),
        (free_owner, "trusted_edge_on_owner_goal"),
    ):
        action = await fx.action(tag, goal)
        await fx.edge(trusted, "short_term_event", str(action.action_id), "action_record")
        conf = await fx.confirmation(tag, goal, action)
        await fx.edge(
            trusted, "short_term_event", str(conf.confirmation_id), "pending_confirmation"
        )

    # Two hops: root -> efference STM -> goal.
    hop = await fx.stm("hop_eff", speaker="self", expires=None, efference=True)
    await fx.edge(root, "short_term_event", hop, "short_term_event")
    await fx.goal("two_hop_guest", "gus", parent=hop)
    await fx.goal("two_hop_owner", "olive", parent=hop)

    # Controls: unlinked unprotected goal with records.
    control = await fx.goal("control_guest", "gus", parent=None)
    await fx.watch("control", "ursa", goal=control)
    await fx.reminder("control", "ursa", goal=control)


async def _snapshot(fx: _Fixture) -> dict[str, Any]:
    conn = fx.store._conn
    assert conn is not None

    def n(value: Any) -> Any:
        return fx.names.get(str(value), value)

    async def rows(sql: str) -> list[tuple[Any, ...]]:
        return sorted(tuple(n(v) for v in r) for r in await conn.execute_fetchall(sql))

    return {
        "stm": await rows(
            "SELECT event_id, raw_content IS NOT NULL AND raw_content != '',"
            " tombstoned_at IS NOT NULL FROM short_term_events"
        ),
        "goals": await rows(
            "SELECT goal_id, status, summary, tombstoned_at IS NOT NULL FROM goals"
        ),
        "actions": await rows(
            "SELECT action_id, state, arguments_json != '{}', redacted_reason,"
            " tombstoned_at IS NOT NULL FROM action_records"
        ),
        "confirmations": await rows("SELECT confirmation_id FROM pending_confirmations"),
        "watches": await rows(
            "SELECT watch_id, description, tombstoned_at IS NOT NULL FROM watch_items"
        ),
        "reminders": await rows(
            "SELECT reminder_id, text, status, tombstoned_at IS NOT NULL FROM reminders"
        ),
    }


def _alive_goal(name: str) -> tuple[str, str, str, int]:
    return (name, "active", f"G_{name}", 0)


def _redacted_goal(name: str) -> tuple[str, str, str, int]:
    return (name, "active", "", 0)


def _wiped_goal(name: str) -> tuple[str, str, str, int]:
    return (name, "cancelled", "", 1)


def _stm_rows() -> list[tuple[str, int, int]]:
    """
    (event, has content, tombstoned). Efference rows of wiped or redacted goals and of the root
    expire.
    """
    alive = {"unrelated_live"}
    names = [
        "root",
        "trusted_root",
        "unrelated_expired",
        "unrelated_live",
        "hop_eff",
        *(f"eff_{k}" for k in OWNER_KINDS),
    ]
    return sorted((n, 1, 0) if n in alive else (n, 0, 1) for n in names)


# REDACTED_*: a protected owner's goal derived from the expiring guest root keeps only a redacted
# stub, because an independent watch and reminder still refer to it (H1-P3, changed in C3; in C0
# these survived intact). `two_hop_owner` has no such commitment, so it is wiped.
REDACTED_GOALS = ["owner", "household", "owner_x"]
WIPED_GOALS = [
    "guest",
    "untrusted",
    "unregistered",
    "none",
    "guest_x",
    "two_hop_guest",
    "two_hop_owner",
]
UNTOUCHED_GOALS = ["free_guest", "free_owner", "control_guest"]

# Actions: (state, has arguments, redacted_reason, tombstoned).
_WIPED_ACTION = ("cancelled", 0, None, 1)
_ALIVE_ACTION = ("proposed", 1, None, 0)
EXPECTED_ACTIONS = {
    # Attached only through a goal: follow the goal owner's tier, except that an unexecuted
    # action on an untrusted-derived goal is wiped with the goal's authority (C3).
    "owner": _WIPED_ACTION,
    "household": _WIPED_ACTION,
    "guest": _WIPED_ACTION,
    "untrusted": _WIPED_ACTION,
    "unregistered": _WIPED_ACTION,
    "none": _WIPED_ACTION,
    # Directly derived from the untrusted (guest-spoken) root: unexecuted actions are wiped even
    # under a protected goal, and executed ones keep their row with arguments redacted
    # (`untrusted_root_stage`). Since C3 goals follow the same lineage (`untrusted_goal_stage`).
    "edge_on_guest_goal": _WIPED_ACTION,
    "edge_on_owner_goal": _WIPED_ACTION,
    "executed_on_owner_goal": ("succeeded", 0, "retention_expired_untrusted_args", 0),
    # Directly derived from an expired trusted (OWNER-spoken) root: goal owner's tier only.
    "trusted_edge_on_guest_goal": _WIPED_ACTION,
    "trusted_edge_on_owner_goal": _ALIVE_ACTION,
}
EXPECTED_CONFIRMATIONS = ["trusted_edge_on_owner_goal"]

# Watches/reminders survive if either their own owner or their goal's owner is protected,
# unless they derive from the untrusted root itself (C3 follow-up: `src_household`).
SURVIVING_WATCH_REMINDER = [
    "owner",
    "household",
    "own_owner_on_guest_goal",
    "own_untrusted_on_owner_goal",
    "control",
]
WIPED_WATCH_REMINDER = [
    "guest",
    "untrusted",
    "unregistered",
    "none",
    "src_untrusted",
    "src_household",
]

EXPECTED_REPORT = {
    "stm_purged": 10,
    "goals_purged": 7,
    "goals_redacted": 3,
    "goals_reconciled": 0,
    "actions_purged": 9,
    "actions_redacted_stubs": 1,
    "confirmations_deleted": 9,
    "watch_items_purged": 6,
    "reminders_purged": 6,
    "traces_purged": 0,
    "anchors_removed": 0,
}


def _expected() -> dict[str, Any]:
    return {
        "stm": _stm_rows(),
        "goals": sorted(
            [_alive_goal(g) for g in UNTOUCHED_GOALS]
            + [_redacted_goal(g) for g in REDACTED_GOALS]
            + [_wiped_goal(g) for g in WIPED_GOALS]
        ),
        "actions": sorted((a, *v) for a, v in EXPECTED_ACTIONS.items()),
        "confirmations": sorted((c,) for c in EXPECTED_CONFIRMATIONS),
        "watches": sorted(
            [(w, f"W_{w}", 0) for w in SURVIVING_WATCH_REMINDER]
            + [(w, "", 1) for w in WIPED_WATCH_REMINDER]
        ),
        "reminders": sorted(
            [(f"rem_{r}", f"R_{r}", "pending", 0) for r in SURVIVING_WATCH_REMINDER]
            + [(f"rem_{r}", "", "purged", 1) for r in WIPED_WATCH_REMINDER]
        ),
    }


async def test_c0_sweep_goal_commitment_filtering(tmp_path: Path) -> None:
    async with SqliteCognitiveStore(tmp_path / "c0_sweep.db") as store:
        privacy = PrivacyManager(store, security_cfg=load_config("config").security)
        for pid, tier in PERSONS.items():
            await store.upsert_person(person_id=pid, display_name=pid, permission_tier=tier)
        fx = _Fixture(store)
        await _build(fx)

        report = await privacy.sweep_expired_retention(now=SWEEP_AT)
        assert {k: getattr(report, k) for k in EXPECTED_REPORT} == EXPECTED_REPORT
        assert set(report.root_event_ids) == {"ev_root", "ev_unrelated_expired", "ev_trusted_root"}
        assert await _snapshot(fx) == _expected()

        # Idempotent: a second sweep at the same instant finds nothing more to do.
        again = await privacy.sweep_expired_retention(now=SWEEP_AT)
        assert (
            again.goals_purged,
            again.goals_redacted,
            again.stm_purged,
            again.reminders_purged,
        ) == (0, 0, 0, 0)
        assert await _snapshot(fx) == _expected()

"""
PrivacyManager: pre-capture enforcement, authorized root checks, fixed-point atomic
cascading deletion across DERIVATION_EDGES, post-deletion action safety stubs (Decision 2),
bounded LTM retention & content-free source anchors (Decision 1), in-RAM Purge Fence,
and verified WAL truncation (ARCHITECTURE.md v2.3 §7.3).
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

import aiosqlite

from cat_ai.config import SecurityConfig
from cat_ai.memory.retention_sweep import (
    RetentionSweepApplier,
    RetentionSweepPlanner,
    SweepApplyResult,
    SweepTransaction,
    chunked,
)
from cat_ai.memory.sqlite_store import SqliteCognitiveStore
from cat_ai.schemas.common import (
    ActionState,
    PermissionTier,
    ReminderDeliveryState,
    to_utc_iso,
    utc_now,
)

logger = logging.getLogger(__name__)

_DEFAULT_SAFE_STUB_TOOLS = frozenset(
    {
        "home.set_thermostat",
        "home.toggle_light",
        "home.unlock_door",
        "home.disarm_alarm",
        "personal.create_reminder",
        "personal.delete_reminder",
    }
)
_DEFAULT_SAFE_STUB_VERIFIED_RESOURCES = frozenset(
    {
        "home.thermostat:living_room",
        "home.thermostat:bedroom",
        "home.thermostat:kitchen",
        "home.light:living_room",
        "home.light:bedroom",
        "home.light:kitchen",
        "home.light:porch",
        "home.lock:front",
        "home.lock:back",
        "home.alarm:main",
    }
)
_DEFAULT_SAFE_STUB_RESOURCE_PREFIXES = (
    "home.thermostat:",
    "home.light:",
    "home.lock:",
    "home.alarm:",
)
_DEFAULT_LTM_RETENTION_DAYS: dict[PermissionTier, int | None] = {
    PermissionTier.OWNER: None,
    PermissionTier.HOUSEHOLD: 365,
    PermissionTier.GUEST: 7,
    PermissionTier.UNTRUSTED: 1,
}
_EXECUTED_OR_INFLIGHT_STATES = frozenset(
    {
        ActionState.SUCCEEDED.value,
        ActionState.FAILED.value,
        ActionState.OUTCOME_UNKNOWN.value,
        ActionState.EXECUTING.value,
    }
)


def compute_ltm_retention_expiry(
    source_event_time: datetime,
    tier: PermissionTier,
    *,
    security_cfg: SecurityConfig | None = None,
) -> datetime | None:
    """
    Compute authorized LTM retention expiry anchored strictly to `source_event_time`
    (never `now` / consolidation time — v2.3 Locked Decision 1).
    """
    if source_event_time.tzinfo is None:
        raise ValueError("Naive datetimes are forbidden; pass a timezone-aware source_event_time.")
    if security_cfg is not None:
        days = security_cfg.effective_ltm_retention_days(tier)
    else:
        days = _DEFAULT_LTM_RETENTION_DAYS.get(tier, 1)
    if days is None:
        return None
    return source_event_time + timedelta(days=int(days))


@dataclass(frozen=True)
class PurgeReport:
    root_event_ids: tuple[str, ...]
    stm_purged: int
    fts_deleted: int
    goals_purged: int
    actions_purged: int
    confirmations_deleted: int
    watch_items_purged: int
    beliefs_purged: int
    episodes_purged: int
    traces_purged: int
    reminders_purged: int = 0
    wal_truncated: bool = True
    actions_redacted_stubs: int = 0
    anchors_removed: int = 0
    edges_deleted: int = 0
    incomplete_checkpoint: bool = False
    ltm_fts_deleted: int = 0
    episode_vecs_deleted: int = 0
    belief_vecs_deleted: int = 0
    goals_redacted: int = 0
    goals_reconciled: int = 0


class _FenceClaim:
    """
    One purge or sweep flow's provisional purge-fence entries (R-FN1).

    The fence itself stays one set of fenced IDs. Alongside it, `claims` counts how many
    in-flight flows rely on each provisional entry. A flow claims every ID it needs fenced:
    an unfenced ID, or one another in-flight flow fenced provisionally. An ID fenced
    permanently (by a committed flow, or as RAM-only eviction) needs no claim.

    On rollback a flow releases only its own claims, and an ID leaves the fence when no
    in-flight flow claims it any more. On commit a flow's entries become permanent: a later
    rollback of another flow that also claimed them leaves them fenced.
    """

    def __init__(self, fence: set[str], claims: dict[str, int]) -> None:
        self._fence = fence
        self._claims = claims
        self._mine: set[str] = set()

    def claim(self, record_ids: set[str] | Sequence[str]) -> None:
        for rid in record_ids:
            if rid in self._mine:
                continue
            if rid in self._fence and rid not in self._claims:
                continue
            self._claims[rid] = self._claims.get(rid, 0) + 1
            self._fence.add(rid)
            self._mine.add(rid)

    def release(self) -> None:
        """Roll back: drop this flow's claims, unfencing IDs no other in-flight flow claims."""
        for rid in self._mine:
            count = self._claims.get(rid)
            if count is None:
                continue  # made permanent by a committed flow
            if count <= 1:
                del self._claims[rid]
                self._fence.discard(rid)
            else:
                self._claims[rid] = count - 1
        self._mine.clear()

    def commit(self) -> None:
        """The flow committed: its entries become permanent."""
        for rid in self._mine:
            self._claims.pop(rid, None)
        self._mine.clear()


class PrivacyManager:
    """Enforces cascading 'forget that' purges, bounded LTM retention, and in-flight fences."""

    def __init__(
        self,
        store: SqliteCognitiveStore,
        *,
        security_cfg: SecurityConfig | None = None,
        on_ram_evict: Callable[[set[str]], None] | None = None,
        on_retention_ram_evict: Callable[[set[str]], None] | None = None,
        on_retention_goals_changed: Callable[[set[str]], Awaitable[None]] | None = None,
    ) -> None:
        self._store = store
        self._security_cfg = security_cfg
        self._safe_stub_tools: frozenset[str] = (
            frozenset(security_cfg.safe_stub_tool_allowlist)
            if security_cfg is not None
            else _DEFAULT_SAFE_STUB_TOOLS
        )
        self._safe_stub_verified_resources: frozenset[str] = (
            frozenset(security_cfg.safe_stub_verified_resources)
            if security_cfg is not None
            else _DEFAULT_SAFE_STUB_VERIFIED_RESOURCES
        )
        self._safe_stub_resource_prefixes: tuple[str, ...] = (
            tuple(security_cfg.safe_stub_resource_prefixes)
            if security_cfg is not None
            else _DEFAULT_SAFE_STUB_RESOURCE_PREFIXES
        )
        self._on_ram_evict = on_ram_evict
        self._on_retention_ram_evict = on_retention_ram_evict
        self._on_retention_goals_changed = on_retention_goals_changed
        self._purge_fence: set[str] = set()
        # In-flight flows' provisional fence entries (R-FN1); see `_FenceClaim`.
        self._fence_claims: dict[str, int] = {}
        self._retention_anchor_fence_suppress: set[str] = set()
        self._store.set_purge_fence_checker(self.any_parent_fenced)

    def is_fenced(self, record_id: str) -> bool:
        """Return True if a record (or its parent) was recently purged."""
        return record_id in self._purge_fence

    def any_parent_fenced(self, parent_ids: Sequence[str]) -> bool:
        return any(pid in self._purge_fence for pid in parent_ids)

    def add_to_purge_fence(self, record_ids: set[str] | list[str]) -> None:
        """Record RAM-only / ephemeral evicted IDs in the Purge Fence as well (CRITICAL-3).
        These entries are permanent: no flow's rollback removes them (R-FN1)."""
        if self._retention_anchor_fence_suppress:
            added = [rid for rid in record_ids if rid not in self._retention_anchor_fence_suppress]
        else:
            added = list(record_ids)
        self._purge_fence.update(added)
        for rid in added:
            self._fence_claims.pop(rid, None)

    def _new_fence_claim(self) -> _FenceClaim:
        return _FenceClaim(self._purge_fence, self._fence_claims)

    def compute_ltm_retention_expiry(
        self, source_event_time: datetime, tier: PermissionTier
    ) -> datetime | None:
        """Compute authorized LTM retention expiry anchored to `source_event_time` (Decision 1)."""
        return compute_ltm_retention_expiry(
            source_event_time, tier, security_cfg=self._security_cfg
        )

    def compute_mixed_ltm_retention_expiry(
        self, sources: Sequence[tuple[datetime, PermissionTier]]
    ) -> datetime | None:
        """Return earliest non-None LTM deadline across all contributing `(event_time, tier)` pairs."""
        deadlines: list[datetime] = []
        for ts, tier in sources:
            exp = self.compute_ltm_retention_expiry(ts, tier)
            if exp is not None:
                deadlines.append(exp)
        return min(deadlines) if deadlines else None

    @staticmethod
    async def _select_ids(
        conn: aiosqlite.Connection, sql_template: str, ids: set[str] | Sequence[str]
    ) -> set[str]:
        if not ids:
            return set()
        found: set[str] = set()
        for batch in chunked(ids):
            ph = ",".join("?" for _ in batch)
            async with conn.execute(sql_template.format(ph=ph), batch) as cur:
                found |= {str(r[0]) for r in await cur.fetchall()}
        return found

    @staticmethod
    async def _wipe(
        conn: aiosqlite.Connection,
        sql_template: str,
        ids: set[str],
        extra_params: list[str],
    ) -> int:
        if not ids:
            return 0
        total = 0
        for batch in chunked(ids):
            ph = ",".join("?" for _ in batch)
            async with conn.execute(sql_template.format(ph=ph), [*extra_params, *batch]) as cur:
                total += cur.rowcount
        return total

    # ------------------------------------------------------------------
    # Explicit Forget Root Authorization & Target Resolution (CRITICAL-1 / A2)
    # ------------------------------------------------------------------

    async def authorize_forget_roots(
        self,
        root_ids: Sequence[str],
        *,
        actor_person_id: str | None,
        actor_permission: PermissionTier,
        actor_confidence: float = 1.0,
    ) -> list[str]:
        """
        Authorize explicit forget root IDs strictly via direct authorship/ownership
        (`short_term_events.speaker_person_id`, `source_anchors.author_person_id`,
        `goals.owner_person_id`, `reminders.owner_person_id`, `watch_items.owner_person_id`,
        or verified `OWNER` privilege). NEVER walks transitive `derivation_edges` to infer
        authorship across unrelated speakers!
        """
        ordered = list(dict.fromkeys(str(r) for r in root_ids if r))
        if not ordered:
            return []
        if actor_person_id is None or actor_confidence < 0.80:
            return []
        if actor_permission == PermissionTier.OWNER and actor_confidence >= 0.90:
            return ordered

        authorized: set[str] = set()
        efference_candidates: set[str] = set()
        conn = self._store.read_conn

        for batch in chunked(ordered):
            ph = ",".join("?" for _ in batch)
            # 1. Direct STM authorship (non-efference); collect efference copies for 1-hop check
            async with conn.execute(
                f"""
                SELECT event_id, speaker_person_id, is_efference_copy
                FROM short_term_events
                WHERE event_id IN ({ph}) AND tombstoned_at IS NULL
                """,
                batch,
            ) as cur:
                for eid, speaker_pid, is_eff in await cur.fetchall():
                    if not is_eff and speaker_pid == actor_person_id:
                        authorized.add(str(eid))
                    elif is_eff:
                        efference_candidates.add(str(eid))

            # 2. Content-free source_anchors (for surviving LTM whose raw STM expired)
            async with conn.execute(
                f"""
                SELECT source_id
                FROM source_anchors
                WHERE source_id IN ({ph}) AND author_person_id = ?
                """,
                [*batch, actor_person_id],
            ) as cur:
                authorized |= {str(r[0]) for r in await cur.fetchall()}

            # 3. Direct goal ownership
            async with conn.execute(
                f"""
                SELECT goal_id
                FROM goals
                WHERE goal_id IN ({ph}) AND tombstoned_at IS NULL AND owner_person_id = ?
                """,
                [*batch, actor_person_id],
            ) as cur:
                authorized |= {str(r[0]) for r in await cur.fetchall()}

            # 4. Direct reminder ownership
            async with conn.execute(
                f"""
                SELECT reminder_id
                FROM reminders
                WHERE reminder_id IN ({ph}) AND tombstoned_at IS NULL AND owner_person_id = ?
                """,
                [*batch, actor_person_id],
            ) as cur:
                authorized |= {str(r[0]) for r in await cur.fetchall()}

            # 5. Direct watch_item ownership
            async with conn.execute(
                f"""
                SELECT watch_id
                FROM watch_items
                WHERE watch_id IN ({ph}) AND tombstoned_at IS NULL AND owner_person_id = ?
                """,
                [*batch, actor_person_id],
            ) as cur:
                authorized |= {str(r[0]) for r in await cur.fetchall()}

        # For AI efference copies, allow ONLY if direct 1-hop non-efference parent(s) exist
        # and EVERY direct parent was authored exclusively by `actor_person_id` (no multi-hop,
        # no cross-speaker hijack!).
        for eff_id in efference_candidates:
            if eff_id in authorized:
                continue
            async with conn.execute(
                """
                SELECT e.speaker_person_id, e.is_efference_copy
                FROM derivation_edges d
                JOIN short_term_events e ON e.event_id = d.parent_id
                WHERE d.child_id = ?
                  AND d.child_kind = 'short_term_event'
                  AND d.parent_kind = 'short_term_event'
                  AND e.tombstoned_at IS NULL
                """,
                (eff_id,),
            ) as cur:
                parent_rows = await cur.fetchall()
            if parent_rows and all(
                (not bool(is_eff)) and (speaker_pid == actor_person_id)
                for speaker_pid, is_eff in parent_rows
            ):
                authorized.add(eff_id)

        return [rid for rid in ordered if rid in authorized]

    @staticmethod
    def _query_matches_text(query: str, text: str) -> bool:
        low_text = text.lower()
        tokens = [tok for tok in query.lower().split() if tok]
        if not tokens:
            return False
        return all(tok in low_text for tok in tokens)

    async def resolve_forget_targets(
        self,
        *,
        queries: Sequence[str] = (),
        actor_person_id: str | None,
        actor_permission: PermissionTier,
        actor_confidence: float = 1.0,
        allowed_visibility_scopes: Sequence[str] | None = (),
        stream_id: str | None = None,
        limit: int = 25,
    ) -> list[str]:
        """
        Resolve authorized forget root IDs across BOTH live STM (FTS5 AND-mode) and surviving
        LTM / protected commitments (`belief_assertions`, `ltm_episodes`, `reminders`, and
        `watch_items` traced back to `source_anchors` when raw STM has already expired),
        enforcing `authorize_forget_roots` strictly and failing closed on empty scopes.
        """
        if actor_person_id is None or actor_confidence < 0.80:
            return []
        if allowed_visibility_scopes is not None and len(allowed_visibility_scopes) == 0:
            return []

        clean_queries = [q.strip() for q in queries if q and q.strip()]
        scopes_tuple: tuple[str, ...] | None = (
            tuple(allowed_visibility_scopes) if allowed_visibility_scopes is not None else None
        )
        allowed_scope_set = set(scopes_tuple) if scopes_tuple is not None else None
        candidates: list[str] = []
        seen: set[str] = set()

        def _add_candidate(cid: str) -> None:
            if cid and cid not in seen:
                seen.add(cid)
                candidates.append(cid)

        if clean_queries:
            # 1. Search live STM via AND-mode FTS5
            if scopes_tuple:
                for q in clean_queries:
                    hits = await self._store.search_stm_fts(
                        query=q,
                        allowed_visibility_scopes=scopes_tuple,
                        limit=limit,
                        require_all_tokens=True,
                    )
                    for h in hits:
                        if stream_id is not None and h.stream_id != stream_id:
                            continue
                        _add_candidate(h.event_id)

            # 2. Search surviving LTM beliefs, episodes (FTS5 + scan), reminders & watches and
            # trace back to source_anchors / STM (never failing open on empty scopes).
            matched_derived_ids: list[tuple[str, str]] = []
            seen_derived: set[tuple[str, str]] = set()

            def _add_derived(item_id: str, item_kind: str) -> None:
                key = (item_id, item_kind)
                if key not in seen_derived:
                    seen_derived.add(key)
                    matched_derived_ids.append(key)

            if scopes_tuple:
                for q in clean_queries:
                    ep_fts_hits = await self._store.search_ltm_episodes_fts(
                        query=q,
                        allowed_visibility_scopes=scopes_tuple,
                        include_expired=True,
                        limit=limit,
                        require_all_tokens=True,
                    )
                    for hit in ep_fts_hits:
                        ep = hit.episode
                        if stream_id is not None and ep.stream_id != stream_id:
                            continue
                        _add_derived(ep.episode_summary_id, "ltm_episode")

            for belief in await self._store.list_belief_assertions(
                allowed_visibility_scopes=scopes_tuple, include_expired=True
            ):
                blob = f"{belief.subject_key} {belief.predicate} {belief.object_value}"
                if any(self._query_matches_text(q, blob) for q in clean_queries):
                    _add_derived(belief.assertion_id, "belief_assertion")

            for episode in await self._store.list_ltm_episodes(
                allowed_visibility_scopes=scopes_tuple, include_expired=True
            ):
                if stream_id is not None and episode.stream_id != stream_id:
                    continue
                if any(self._query_matches_text(q, episode.summary_text) for q in clean_queries):
                    _add_derived(episode.episode_summary_id, "ltm_episode")

            for rem in await self._store.list_reminders(status=None):
                if stream_id is not None and rem.stream_id != stream_id:
                    continue
                if allowed_scope_set is not None and rem.visibility_scope not in allowed_scope_set:
                    continue
                if any(self._query_matches_text(q, rem.text) for q in clean_queries):
                    _add_derived(rem.reminder_id, "reminder")

            for watch in await self._store.list_watch_items():
                if (
                    allowed_scope_set is not None
                    and watch.visibility_scope not in allowed_scope_set
                ):
                    continue
                blob = f"{watch.description} {' '.join(watch.match_hints)}"
                if any(self._query_matches_text(q, blob) for q in clean_queries):
                    _add_derived(str(watch.watch_id), "watch_item")

            if matched_derived_ids:
                conn = self._store.read_conn
                derived_only_ids = [item_id for item_id, _ in matched_derived_ids]
                parent_map: dict[str, list[str]] = {}
                for batch in chunked(derived_only_ids):
                    ph = ",".join("?" for _ in batch)
                    async with conn.execute(
                        f"""
                        SELECT child_id, parent_id
                        FROM derivation_edges
                        WHERE child_id IN ({ph})
                          AND parent_kind IN ('source_anchor', 'short_term_event')
                        """,
                        batch,
                    ) as cur:
                        for cid, pid in await cur.fetchall():
                            parent_map.setdefault(str(cid), []).append(str(pid))

                for item_id, item_kind in matched_derived_ids:
                    parents = parent_map.get(item_id, [])
                    if parents:
                        for pid in parents:
                            _add_candidate(pid)
                    elif item_kind in ("reminder", "watch_item") or (
                        actor_permission == PermissionTier.OWNER and actor_confidence >= 0.90
                    ):
                        _add_candidate(item_id)
        elif stream_id is not None and scopes_tuple:
            # Bare "forget that" in a stream: latest authorized non-efference STM turn
            recent = await self._store.recent_stm_events(
                stream_id=stream_id,
                allowed_visibility_scopes=scopes_tuple,
                limit=12,
            )
            human_recent = [e for e in reversed(recent) if not e.is_efference_copy]
            is_verified_owner = (
                actor_permission == PermissionTier.OWNER and actor_confidence >= 0.90
            )
            if is_verified_owner:
                own = [e for e in human_recent[:3] if e.speaker_person_id == actor_person_id]
                if own:
                    _add_candidate(own[0].event_id)
                elif human_recent:
                    _add_candidate(human_recent[0].event_id)
            else:
                own = [e for e in human_recent if e.speaker_person_id == actor_person_id]
                if own:
                    _add_candidate(own[0].event_id)

        return await self.authorize_forget_roots(
            candidates,
            actor_person_id=actor_person_id,
            actor_permission=actor_permission,
            actor_confidence=actor_confidence,
        )

    # ------------------------------------------------------------------
    # Atomic Fixed-Point Cascading Purge + Safety Stubs (M4 / HIGH-2 / Decision 2)
    # ------------------------------------------------------------------

    def _safe_stub_resource(
        self, target_resource: str | None, *, state: ActionState | str | None = None
    ) -> str | None:
        """
        Return `target_resource` ONLY if the action is not FAILED and `target_resource` is an
        exact member of the verified configured device ID allowlist (Decision 2 / HIGH-4).
        """
        state_val = state.value if isinstance(state, ActionState) else state
        if state_val == ActionState.FAILED.value:
            return None
        if not target_resource:
            return None
        if target_resource in self._safe_stub_verified_resources:
            return target_resource
        return None

    async def purge_events(
        self,
        event_ids: Sequence[str],
        *,
        preserve_safety_stubs: bool = True,
        now: datetime | None = None,
    ) -> PurgeReport:
        """
        Atomically purge `event_ids` and ALL recursively derived rows across:
        short_term_events, short_term_events_fts, goals, preapproved_grants,
        action_grant_claims, action_records (applying Decision 2 safety stubs where permitted),
        pending_confirmations, watch_items, reminders, belief_assertions, ltm_episodes,
        cognitive_traces, source_anchors, and derivation_edges — then verify
        `PRAGMA wal_checkpoint(TRUNCATE)`.
        """
        if not event_ids:
            return PurgeReport((), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, True)

        now_iso = to_utc_iso(now or utc_now())
        root_ids = list(dict.fromkeys(str(eid) for eid in event_ids if eid))
        if not root_ids:
            return PurgeReport((), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, True)

        # Populate Purge Fence immediately with root_ids BEFORE awaiting write_lock
        # so concurrent tasks see the root fence immediately (HIGH-1). The claim tracks this
        # purge's provisional entries so a rollback restores only those (H3, R-FN1).
        fence_claim = self._new_fence_claim()
        fence_claim.claim(root_ids)
        all_purged: set[str] = set()
        gc_removed_anchors: set[str] = set()
        actions_redacted_stubs = 0
        anchors_removed = 0
        edges_deleted = 0
        ltm_fts_deleted = 0
        episode_vecs_deleted = 0
        belief_vecs_deleted = 0

        try:
            async with self._store.transaction() as conn:
                root_set = set(root_ids)
                stm_ids = set(root_set)
                anchor_ids = await self._select_ids(
                    conn,
                    "SELECT source_id FROM source_anchors WHERE source_id IN ({ph})",
                    root_set,
                )
                goal_ids = await self._select_ids(
                    conn,
                    "SELECT goal_id FROM goals WHERE goal_id IN ({ph})",
                    root_set,
                )
                action_ids = await self._select_ids(
                    conn,
                    "SELECT action_id FROM action_records WHERE action_id IN ({ph})",
                    root_set,
                )
                conf_ids = await self._select_ids(
                    conn,
                    "SELECT confirmation_id FROM pending_confirmations "
                    "WHERE confirmation_id IN ({ph})",
                    root_set,
                )
                watch_ids = await self._select_ids(
                    conn,
                    "SELECT watch_id FROM watch_items WHERE watch_id IN ({ph})",
                    root_set,
                )
                reminder_ids = await self._select_ids(
                    conn,
                    "SELECT reminder_id FROM reminders WHERE reminder_id IN ({ph})",
                    root_set,
                )
                belief_ids = await self._select_ids(
                    conn,
                    "SELECT assertion_id FROM belief_assertions WHERE assertion_id IN ({ph})",
                    root_set,
                )
                episode_ids = await self._select_ids(
                    conn,
                    "SELECT episode_summary_id FROM ltm_episodes "
                    "WHERE episode_summary_id IN ({ph})",
                    root_set,
                )
                trace_row_ids: set[str] = set()

                # Fixed-point closure across DERIVATION_EDGES + FK relations (M4, HIGH-2).
                # trace_context_events is NEVER part of this loop!
                expanded_edge_parents: set[str] = set()
                while True:
                    prev_total = (
                        len(stm_ids)
                        + len(goal_ids)
                        + len(action_ids)
                        + len(conf_ids)
                        + len(watch_ids)
                        + len(reminder_ids)
                        + len(belief_ids)
                        + len(episode_ids)
                    )
                    content_nodes = (
                        stm_ids
                        | anchor_ids
                        | goal_ids
                        | action_ids
                        | conf_ids
                        | watch_ids
                        | reminder_ids
                        | belief_ids
                        | episode_ids
                    )
                    to_expand = content_nodes - expanded_edge_parents
                    if to_expand:
                        descendants = await self._store.collect_descendants(list(to_expand))
                        expanded_edge_parents |= to_expand
                        stm_ids |= descendants.get("short_term_event", set())
                        goal_ids |= descendants.get("goal", set())
                        action_ids |= descendants.get("action_record", set())
                        conf_ids |= descendants.get("pending_confirmation", set())
                        watch_ids |= descendants.get("watch_item", set())
                        reminder_ids |= descendants.get("reminder", set())
                        belief_ids |= descendants.get("belief_assertion", set())
                        episode_ids |= descendants.get("ltm_episode", set())
                        trace_row_ids |= descendants.get("cognitive_trace", set())

                    if goal_ids:
                        # HIGH-2: capture cancel efference & any STM event tied to purged goals
                        stm_ids |= await self._select_ids(
                            conn,
                            "SELECT event_id FROM short_term_events WHERE goal_id IN ({ph})",
                            goal_ids,
                        )
                        action_ids |= await self._select_ids(
                            conn,
                            "SELECT action_id FROM action_records WHERE goal_id IN ({ph})",
                            goal_ids,
                        )
                        conf_ids |= await self._select_ids(
                            conn,
                            "SELECT confirmation_id FROM pending_confirmations "
                            "WHERE goal_id IN ({ph})",
                            goal_ids,
                        )
                        watch_ids |= await self._select_ids(
                            conn,
                            "SELECT watch_id FROM watch_items WHERE source_goal_id IN ({ph})",
                            goal_ids,
                        )
                        reminder_ids |= await self._select_ids(
                            conn,
                            "SELECT reminder_id FROM reminders WHERE goal_id IN ({ph})",
                            goal_ids,
                        )
                    if action_ids:
                        conf_ids |= await self._select_ids(
                            conn,
                            "SELECT confirmation_id FROM pending_confirmations "
                            "WHERE action_id IN ({ph})",
                            action_ids,
                        )
                    if stm_ids:
                        watch_ids |= await self._select_ids(
                            conn,
                            "SELECT watch_id FROM watch_items WHERE source_event_id IN ({ph})",
                            stm_ids,
                        )
                        reminder_ids |= await self._select_ids(
                            conn,
                            "SELECT reminder_id FROM reminders WHERE source_event_id IN ({ph})",
                            stm_ids,
                        )

                    new_total = (
                        len(stm_ids)
                        + len(goal_ids)
                        + len(action_ids)
                        + len(conf_ids)
                        + len(watch_ids)
                        + len(reminder_ids)
                        + len(belief_ids)
                        + len(episode_ids)
                    )
                    if new_total == prev_total:
                        break

                # Prompt exposure (trace_context_events) ONLY collects cognitive_traces to purge;
                # it NEVER feeds back into goal/reminder/watch/event deletion!
                if stm_ids:
                    trace_row_ids |= await self._select_ids(
                        conn,
                        "SELECT trace_row_id FROM cognitive_traces WHERE event_id IN ({ph})",
                        stm_ids,
                    )
                exposed_context_ids = (
                    stm_ids | goal_ids | belief_ids | episode_ids | watch_ids | anchor_ids
                )
                if exposed_context_ids:
                    trace_row_ids |= await self._select_ids(
                        conn,
                        "SELECT trace_row_id FROM trace_context_events "
                        "WHERE context_event_id IN ({ph})",
                        exposed_context_ids,
                    )

                all_purged = (
                    stm_ids
                    | anchor_ids
                    | goal_ids
                    | action_ids
                    | conf_ids
                    | watch_ids
                    | reminder_ids
                    | belief_ids
                    | episode_ids
                    | trace_row_ids
                )
                fence_claim.claim(all_purged)

                # 1-3: STM, FTS5, Goals (preserve call ordering for H3 rollback test)
                stm_purged = await self._wipe(
                    conn,
                    """
                    UPDATE short_term_events
                    SET raw_content = '', parsed_json = NULL, trainable = 0, tombstoned_at = ?
                    WHERE event_id IN ({ph}) AND tombstoned_at IS NULL
                    """,
                    stm_ids,
                    [now_iso],
                )
                fts_deleted = await self._wipe(
                    conn,
                    "DELETE FROM short_term_events_fts WHERE event_id IN ({ph})",
                    stm_ids,
                    [],
                )
                goals_purged = await self._wipe(
                    conn,
                    """
                    UPDATE goals
                    SET summary = '', preapproved_actions_json = '[]', label_json = NULL,
                        visibility_constraints_json = '["private:__none__"]',
                        status = 'cancelled', tombstoned_at = ?, updated_at = ?
                    WHERE goal_id IN ({ph}) AND tombstoned_at IS NULL
                    """,
                    goal_ids,
                    [now_iso, now_iso],
                )

                # Wipe bounded grant tables tied to purged goals/actions so zero secret args linger
                if goal_ids:
                    await self._wipe(
                        conn,
                        "DELETE FROM preapproved_grants WHERE goal_id IN ({ph})",
                        goal_ids,
                        [],
                    )
                    await self._wipe(
                        conn,
                        "DELETE FROM action_grant_claims WHERE goal_id IN ({ph})",
                        goal_ids,
                        [],
                    )
                if action_ids:
                    await self._wipe(
                        conn,
                        "DELETE FROM action_grant_claims WHERE action_id IN ({ph})",
                        action_ids,
                        [],
                    )

                # Decision 2: Partition action_records into safety stubs vs full tombstone purge
                purge_action_ids: set[str] = set()
                stub_candidates: list[tuple[str, str, str | None, str, str | None]] = []
                if action_ids:
                    for batch in chunked(action_ids):
                        ph = ",".join("?" for _ in batch)
                        async with conn.execute(
                            f"""
                            SELECT action_id, tool_name, target_resource, state, redacted_reason
                            FROM action_records
                            WHERE action_id IN ({ph}) AND tombstoned_at IS NULL
                            """,
                            batch,
                        ) as cur:
                            for (
                                aid,
                                tool_name,
                                target_res,
                                state,
                                red_reason,
                            ) in await cur.fetchall():
                                if (
                                    preserve_safety_stubs
                                    and str(state) in _EXECUTED_OR_INFLIGHT_STATES
                                    and str(tool_name) in self._safe_stub_tools
                                ):
                                    stub_candidates.append(
                                        (
                                            str(aid),
                                            str(tool_name),
                                            str(target_res) if target_res is not None else None,
                                            str(state),
                                            str(red_reason) if red_reason is not None else None,
                                        )
                                    )
                                else:
                                    purge_action_ids.add(str(aid))

                actions_purged = await self._wipe(
                    conn,
                    """
                    UPDATE action_records
                    SET arguments_json = '{{}}', target_resource = NULL, receipt_summary = NULL,
                        reconciliation_hint = NULL, consumed_grant_id = NULL,
                        state = CASE
                            WHEN state IN ('proposed', 'authorized') THEN 'cancelled'
                            ELSE state
                        END,
                        tombstoned_at = ?, updated_at = ?
                    WHERE action_id IN ({ph}) AND tombstoned_at IS NULL
                    """,
                    purge_action_ids,
                    [now_iso, now_iso],
                )

                for aid, _tool_name, target_res, state, existing_red_reason in stub_candidates:
                    if existing_red_reason is not None:
                        continue
                    safe_res = self._safe_stub_resource(target_res, state=state)
                    next_state = (
                        ActionState.OUTCOME_UNKNOWN.value
                        if state == ActionState.EXECUTING.value
                        else state
                    )
                    async with conn.execute(
                        """
                        UPDATE action_records
                        SET arguments_json = '{}',
                            target_resource = ?,
                            receipt_summary = NULL,
                            reconciliation_hint = NULL,
                            consumed_grant_id = NULL,
                            state = ?,
                            redacted_reason = 'erased_source',
                            tombstoned_at = NULL,
                            updated_at = ?
                        WHERE action_id = ?
                          AND tombstoned_at IS NULL
                          AND redacted_reason IS NULL
                        """,
                        (safe_res, next_state, now_iso, aid),
                    ) as cur:
                        if cur.rowcount > 0:
                            actions_redacted_stubs += cur.rowcount

                confs_del = await self._wipe(
                    conn,
                    "DELETE FROM pending_confirmations WHERE confirmation_id IN ({ph})",
                    conf_ids,
                    [],
                )
                watch_purged = await self._wipe(
                    conn,
                    """
                    UPDATE watch_items
                    SET description = '', match_hints_json = '[]', label_json = NULL,
                        tombstoned_at = ?
                    WHERE watch_id IN ({ph}) AND tombstoned_at IS NULL
                    """,
                    watch_ids,
                    [now_iso],
                )
                reminders_purged = await self._wipe(
                    conn,
                    """
                    UPDATE reminders
                    SET text = '', due_at_label = '', status = ?, tombstoned_at = ?
                    WHERE reminder_id IN ({ph}) AND tombstoned_at IS NULL
                    """,
                    reminder_ids,
                    [ReminderDeliveryState.PURGED.value, now_iso],
                )
                beliefs_purged = await self._wipe(
                    conn,
                    """
                    UPDATE belief_assertions
                    SET subject_key = '', predicate = '', object_value = '',
                        visibility_scope = 'private:__none__',
                        visibility_constraints_json = '["private:__none__"]',
                        superseded_by_id = NULL,
                        assertion_status = 'retracted',
                        invalidated_at = ?, tombstoned_at = ?
                    WHERE assertion_id IN ({ph}) AND tombstoned_at IS NULL
                    """,
                    belief_ids,
                    [now_iso, now_iso],
                )
                if belief_ids:
                    await self._wipe(
                        conn,
                        "UPDATE belief_assertions SET superseded_by_id = NULL "
                        "WHERE superseded_by_id IN ({ph})",
                        belief_ids,
                        [],
                    )
                belief_vecs_deleted = await self._wipe(
                    conn,
                    "DELETE FROM belief_assertions_vec WHERE assertion_id IN ({ph})",
                    belief_ids,
                    [],
                )
                episodes_purged = await self._wipe(
                    conn,
                    """
                    UPDATE ltm_episodes
                    SET stream_id = '', summary_text = '', participant_ids_json = '[]',
                        visibility_scope = 'private:__none__',
                        visibility_constraints_json = '["private:__none__"]',
                        tombstoned_at = ?
                    WHERE episode_summary_id IN ({ph}) AND tombstoned_at IS NULL
                    """,
                    episode_ids,
                    [now_iso],
                )
                ltm_fts_deleted = await self._wipe(
                    conn,
                    "DELETE FROM ltm_episodes_fts WHERE episode_summary_id IN ({ph})",
                    episode_ids,
                    [],
                )
                episode_vecs_deleted = await self._wipe(
                    conn,
                    "DELETE FROM ltm_episodes_vec WHERE episode_summary_id IN ({ph})",
                    episode_ids,
                    [],
                )
                traces_purged = await self._wipe(
                    conn,
                    """
                    UPDATE cognitive_traces
                    SET payload_json = '{{}}', trainable = 0, tombstoned_at = ?
                    WHERE trace_row_id IN ({ph}) AND tombstoned_at IS NULL
                    """,
                    trace_row_ids,
                    [now_iso],
                )
                if trace_row_ids:
                    await self._wipe(
                        conn,
                        "DELETE FROM trace_context_events WHERE trace_row_id IN ({ph})",
                        trace_row_ids,
                        [],
                    )
                if exposed_context_ids:
                    await self._wipe(
                        conn,
                        "DELETE FROM trace_context_events WHERE context_event_id IN ({ph})",
                        exposed_context_ids,
                        [],
                    )

                # M4: Delete purged IDs from DERIVATION_EDGES so stale edges never linger
                if all_purged:
                    edges_deleted += await self._wipe(
                        conn,
                        "DELETE FROM derivation_edges WHERE parent_id IN ({ph})",
                        all_purged,
                        [],
                    )
                    edges_deleted += await self._wipe(
                        conn,
                        "DELETE FROM derivation_edges WHERE child_id IN ({ph})",
                        all_purged,
                        [],
                    )

                # Delete explicitly purged source_anchors and GC any newly orphaned anchors
                if anchor_ids:
                    anchors_removed += await self._wipe(
                        conn,
                        "DELETE FROM source_anchors WHERE source_id IN ({ph})",
                        anchor_ids,
                        [],
                    )
                gc_removed_anchors.clear()
                gc_anchors, gc_edges = await self._store._gc_orphan_source_anchors_in_tx(
                    conn, removed_ids_out=gc_removed_anchors
                )
                anchors_removed += gc_anchors
                edges_deleted += gc_edges
                if gc_removed_anchors:
                    fence_claim.claim(gc_removed_anchors)
        except BaseException:
            fence_claim.release()
            raise
        fence_claim.commit()

        # After the commit (R-PC1): RAM eviction and the WAL checkpoint each run even if an
        # earlier one failed, since the purge is already durable. The first failure is re-raised
        # at the end; later ones are logged. Cancellation still propagates at once.
        post_commit_error: Exception | None = None

        def _post_commit_failed(step: str, exc: Exception) -> None:
            nonlocal post_commit_error
            if post_commit_error is None:
                post_commit_error = exc
            else:
                logger.error("Purge post-commit step %s also failed: %r", step, exc)

        # Evict RAM ONLY after the SQLite transaction has committed cleanly (H3).
        if self._on_ram_evict is not None:
            try:
                self._on_ram_evict(all_purged | gc_removed_anchors)
            except Exception as exc:  # noqa: BLE001 - re-raised after the remaining steps
                _post_commit_failed("ram_evict", exc)

        try:
            wal_truncated = await self._store.checkpoint_wal_truncate()
        except Exception as exc:  # noqa: BLE001 - re-raised after the remaining steps
            wal_truncated = False
            _post_commit_failed("wal_checkpoint", exc)
        if post_commit_error is not None:
            raise post_commit_error

        return PurgeReport(
            root_event_ids=tuple(root_ids),
            stm_purged=stm_purged,
            fts_deleted=fts_deleted,
            goals_purged=goals_purged,
            actions_purged=actions_purged,
            confirmations_deleted=confs_del,
            watch_items_purged=watch_purged,
            beliefs_purged=beliefs_purged,
            episodes_purged=episodes_purged,
            traces_purged=traces_purged,
            reminders_purged=reminders_purged,
            wal_truncated=wal_truncated,
            actions_redacted_stubs=actions_redacted_stubs,
            anchors_removed=anchors_removed,
            edges_deleted=edges_deleted,
            incomplete_checkpoint=not wal_truncated,
            ltm_fts_deleted=ltm_fts_deleted,
            episode_vecs_deleted=episode_vecs_deleted,
            belief_vecs_deleted=belief_vecs_deleted,
        )

    # ------------------------------------------------------------------
    # Locked Decision 1: Retention Sweep & Content-Free Source Anchors (HIGH-3 / P5)
    # ------------------------------------------------------------------

    async def sweep_expired_retention(self, *, now: datetime | None = None) -> PurgeReport:
        """
        Run a retention-scoped TTL expiry sweep implementing Locked Decision 1 (HIGH-3, P5):
        - Expires raw `short_term_events` past `retention_expires_at`, their FTS5 entries,
          directly referencing `cognitive_traces`, and `raw`/`derived` efference copies
          inheriting `min(E(x))` across contributing sources (including 7d guest efference).
        - Protects `goals`, `reminders`, `action_records`, and `watch_items` owned by
          `OWNER` or `HOUSEHOLD` users from automatic raw STM expiry, except that goals
          descending from expiring untrusted material are wiped or redacted regardless of the
          owner (H1-P3, C3), reminders and watch items descending from it are wiped, and
          `awaiting_confirmation` goals left without confirmations are cancelled.
        - Treats an expired source anchor authored by a guest, untrusted, unknown or unrecorded
          speaker as an expiring untrusted root even when its only live descendants are goals,
          reminders or watch items (the v5 legacy cleanup marks such leftovers expired).
        - Protects `belief_assertions` and `ltm_episodes` with `retention_class == 'approved_ltm'`
          ONLY while within their authorized LTM deadline (anchored to original source event time,
          never reset by consolidation/recall, and strictly capped for GUEST/UNTRUSTED even if
          linked to an OWNER).
        - Writes content-free `source_anchors` rows and preserves anchor edges whenever an
          expiring raw STM event still has surviving `approved_ltm` descendants, and GCs
          orphaned anchors + obsolete edges once no retained descendants remain.
        """
        now_dt = now or utc_now()
        now_iso = to_utc_iso(now_dt)

        fence_claim = self._new_fence_claim()
        noop_report: PurgeReport | None = None
        expired_ids: list[str] = []
        all_wiped: set[str] = set()
        gc_removed_anchors: set[str] = set()
        surviving_anchor_ids: set[str] = set()
        anchors_removed = 0
        edges_deleted = 0
        mutated = False

        planner = RetentionSweepPlanner(
            select_ids=self._select_ids,
            collect_descendants=self._store.collect_descendants,
            compute_ltm_retention_expiry=self.compute_ltm_retention_expiry,
        )
        applier = RetentionSweepApplier(
            select_ids=self._select_ids,
            wipe=self._wipe,
            upsert_source_anchor=self._store._upsert_source_anchor_in_tx,
            gc_orphan_source_anchors=self._store._gc_orphan_source_anchors_in_tx,
        )
        applied = SweepApplyResult()

        try:
            async with self._store.transaction() as conn:
                tx = SweepTransaction(conn)
                try:
                    roots = await planner.collect_roots(conn, now_iso=now_iso)
                    if roots.is_empty():
                        async with conn.execute("SELECT 1 FROM source_anchors LIMIT 1") as cur_a:
                            has_anchors = (await cur_a.fetchone()) is not None
                        if has_anchors:
                            gc_removed_anchors.clear()
                            (
                                anchors_removed,
                                edges_deleted,
                            ) = await self._store._gc_orphan_source_anchors_in_tx(
                                conn, removed_ids_out=gc_removed_anchors
                            )
                            if gc_removed_anchors:
                                fence_claim.claim(gc_removed_anchors)
                            mutated = (anchors_removed > 0) or (edges_deleted > 0)
                        if not mutated:
                            noop_report = PurgeReport((), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, True)
                        applied = SweepApplyResult(
                            anchors_removed=anchors_removed, edges_deleted=edges_deleted
                        )
                    else:
                        mutated = True
                        plan = await planner.plan(
                            conn, roots, tx=tx, now_dt=now_dt, now_iso=now_iso
                        )
                        expired_ids = list(plan.expired_ids)
                        all_wiped = set(plan.all_wiped)
                        # Surviving source_anchors written for retained approved_ltm or
                        # protected commitments remain valid lineage roots for post-Day-90
                        # re-consolidation and explicit forgetting; their raw STM rows are
                        # tombstoned in SQLite and evicted from RAM, while _purge_fence blocks
                        # truly erased IDs and GC'd orphan anchors.
                        surviving_anchor_ids = set(plan.surviving_anchor_ids)
                        fence_claim.claim(all_wiped - surviving_anchor_ids)
                        applied = await applier.apply(conn, plan)
                        gc_removed_anchors = set(applied.gc_removed_anchors)
                        if gc_removed_anchors:
                            surviving_anchor_ids -= gc_removed_anchors
                            fence_claim.claim(gc_removed_anchors)
                finally:
                    tx.close()
        except BaseException:
            fence_claim.release()
            raise
        fence_claim.commit()
        if noop_report is not None:
            return noop_report

        # After the commit (R-PC1): RAM eviction, the goal resync and the WAL checkpoint each
        # run even if an earlier one failed, since the wipe is already durable and RAM must
        # still catch up. The first failure is re-raised at the end; later ones are logged.
        # Cancellation still propagates at once.
        post_commit_error: Exception | None = None

        def _post_commit_failed(step: str, exc: Exception) -> None:
            nonlocal post_commit_error
            if post_commit_error is None:
                post_commit_error = exc
            else:
                logger.error("Retention sweep post-commit step %s also failed: %r", step, exc)

        # Evict ONLY the actually-wiped IDs from RAM after commit succeeds.
        evictor = self._on_retention_ram_evict or self._on_ram_evict
        evict_ids = all_wiped | gc_removed_anchors
        if evictor is not None and evict_ids:
            prev_suppress = self._retention_anchor_fence_suppress
            self._retention_anchor_fence_suppress = surviving_anchor_ids - self._purge_fence
            try:
                evictor(evict_ids)
            except Exception as exc:  # noqa: BLE001 - re-raised after the remaining steps
                _post_commit_failed("ram_evict", exc)
            finally:
                self._retention_anchor_fence_suppress = prev_suppress
        # H1-P3 (C3): goals redacted or reconciled in place are reloaded, not evicted.
        changed_goal_ids = set(applied.changed_goal_ids) - evict_ids
        if self._on_retention_goals_changed is not None and changed_goal_ids:
            try:
                await self._on_retention_goals_changed(changed_goal_ids)
            except Exception as exc:  # noqa: BLE001 - re-raised after the remaining steps
                _post_commit_failed("goal_resync", exc)

        try:
            wal_truncated = await self._store.checkpoint_wal_truncate()
        except Exception as exc:  # noqa: BLE001 - re-raised after the remaining steps
            wal_truncated = False
            _post_commit_failed("wal_checkpoint", exc)
        if post_commit_error is not None:
            raise post_commit_error

        return PurgeReport(
            root_event_ids=tuple(expired_ids),
            stm_purged=applied.stm_purged,
            fts_deleted=applied.fts_deleted,
            goals_purged=applied.goals_purged,
            actions_purged=applied.actions_purged,
            confirmations_deleted=applied.confs_del,
            watch_items_purged=applied.watch_purged,
            beliefs_purged=applied.beliefs_purged,
            episodes_purged=applied.episodes_purged,
            traces_purged=applied.traces_purged,
            reminders_purged=applied.reminders_purged,
            wal_truncated=wal_truncated,
            actions_redacted_stubs=applied.actions_redacted_stubs,
            anchors_removed=applied.anchors_removed,
            edges_deleted=applied.edges_deleted,
            incomplete_checkpoint=not wal_truncated,
            ltm_fts_deleted=applied.ltm_fts_deleted,
            episode_vecs_deleted=applied.episode_vecs_deleted,
            belief_vecs_deleted=applied.belief_vecs_deleted,
            goals_redacted=applied.goals_redacted,
            goals_reconciled=applied.goals_reconciled,
        )

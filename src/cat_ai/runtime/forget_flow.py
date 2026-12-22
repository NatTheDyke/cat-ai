"""
Forget orchestration (Phase 2 refactor C11; plan §3.2).

`handle_forget_request` is the always-ephemeral forget command (HIGH-2, CRITICAL-1, P4, P5).
It never persists the command or candidate secrets on any branch, and always evicts the
command from RAM before returning. It resolves roots across STM and surviving LTM, authorizes
them by direct authorship, and purges through `PrivacyManager`.

`forget_last_in_stream` is the adapter-facing purge of a stream's most recent events.

Closure, transactions and erasure policy stay with `PrivacyManager`; RAM eviction across
components stays with the engine, passed in as `evict_ram_ids`.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from uuid import uuid4

from cat_ai.memory.privacy import PrivacyManager, PurgeReport
from cat_ai.memory.sqlite_store import SqliteCognitiveStore
from cat_ai.output.coordinator import (
    OutputCoordinator,
)
from cat_ai.perception.identity import ResolvedIdentity
from cat_ai.runtime.inference_queue import (
    InferenceQueue,
)
from cat_ai.schemas.common import (
    CapturePolicy,
    InformationLabel,
    PermissionTier,
)
from cat_ai.schemas.executive import (
    OutgoingAction,
)
from cat_ai.schemas.perception import FullParseLLMOutput, Percept
from cat_ai.schemas.state import SituationalState
from cat_ai.state.world_state import WindowTurn, WorldStateManager


class ForgetFlow:
    """Route forget commands and stream purges to `PrivacyManager`."""

    def __init__(
        self,
        *,
        world_state: WorldStateManager,
        store: SqliteCognitiveStore,
        privacy: PrivacyManager,
        output: OutputCoordinator,
        inference_queue: InferenceQueue,
        last_event_by_stream: dict[str, list[str]],
        evict_ram_ids: Callable[[set[str]], None],
    ) -> None:
        self.world_state = world_state
        self.store = store
        self.privacy = privacy
        self.output = output
        self.inference_queue = inference_queue
        # Shared with the engine and the perception lane, which records each stream's events.
        self._last_event_by_stream = last_event_by_stream
        self._evict_ram_ids = evict_ram_ids

    async def handle_forget_request(
        self,
        *,
        percept: Percept,
        sit: SituationalState,
        ident: ResolvedIdentity,
        parsed: FullParseLLMOutput,
        allowed_scopes: tuple[str, ...],
        vis_scope: str,
        forget_event_id: str,
        was_persisted_to_stm: bool,
    ) -> OutgoingAction | None:
        """
        Always-ephemeral, direct-authorship-authorized forget command handler (HIGH-2, CRITICAL-1, P4, P5):
        - NEVER persists forget command text or candidate secrets to SQLite on ANY branch.
        - ALWAYS evicts `forget_event_id` from RAM before returning (matched, unmatched, denied, low-conf).
        - Resolves roots across STM FTS5 + surviving LTM via `PrivacyManager.resolve_forget_targets`
          and authorizes roots strictly via `PrivacyManager.authorize_forget_roots`.
        """
        ephemeral_status_label = InformationLabel(
            visibility_constraints=(vis_scope,),
            capture_policy=CapturePolicy.NO_STORE,
            provenance="system_internal",
            context_tainted=False,
            retention_class="derived",
            content_expires_at=None,
            source_ids=(),
        )
        try:
            # Defensively purge the forget command itself if non-regex wording persisted it earlier
            if was_persisted_to_stm:
                await self.privacy.purge_events([forget_event_id], now=percept.timestamp)

            if ident.person_id is None or ident.identity_confidence < 0.80:
                return await self.output.emit(
                    trace_id=percept.trace_id,
                    goal_id=uuid4(),
                    target_stream_id=percept.stream_id,
                    text=(
                        "I can't verify your identity strongly enough to delete records, so nothing was removed."
                    ),
                    visibility_scope=vis_scope,
                    persist_efference=False,
                    label=ephemeral_status_label,
                    expected_audience_revision=sit.audience_revision,
                    now=percept.timestamp,
                )

            is_verified_owner = (
                ident.permission_tier == PermissionTier.OWNER and ident.identity_confidence >= 0.90
            )
            search_queries = [
                q.strip()
                for q in (*parsed.memory_queries, *parsed.mentioned_entities)
                if q and q.strip()
            ]

            # 1. Resolve authorized DB roots across live STM AND surviving LTM source_anchors!
            db_root_ids = await self.privacy.resolve_forget_targets(
                queries=search_queries,
                actor_person_id=ident.person_id,
                actor_permission=ident.permission_tier,
                actor_confidence=ident.identity_confidence,
                allowed_visibility_scopes=allowed_scopes,
                stream_id=percept.stream_id,
            )
            db_root_ids = [rid for rid in db_root_ids if rid != forget_event_id]

            # 2. Scan RAM window turns (for NO_STORE ephemeral turns) with direct authorship only
            ram_evict_ids: set[str] = set()
            unauthorized_hit_seen = False
            window_turns = self.world_state.get_recent_turns(
                percept.stream_id, limit=20, now=percept.timestamp, include_expired=True
            )

            def _is_direct_ram_author(turn: WindowTurn, idx: int) -> bool:
                if is_verified_owner:
                    return True
                if not turn.is_efference_copy:
                    return turn.speaker_person_id == ident.person_id
                # Efference copy in RAM: allow only if immediate preceding human turn was authored by speaker
                for prev in reversed(window_turns[:idx]):
                    if not prev.is_efference_copy:
                        return prev.speaker_person_id == ident.person_id
                return False

            if search_queries:
                def _query_matches_text(q: str, low_text: str) -> bool:
                    toks = [tok for tok in q.lower().split() if len(tok) > 1]
                    if toks:
                        return all(tok in low_text for tok in toks)
                    stripped = q.lower().strip()
                    if not stripped:
                        return False
                    return re.search(rf"(?<!\w){re.escape(stripped)}(?!\w)", low_text) is not None

                for idx, t in enumerate(window_turns):
                    if t.event_id == forget_event_id or t.event_id in db_root_ids:
                        continue
                    if any(_query_matches_text(q, t.content.lower()) for q in search_queries):
                        if _is_direct_ram_author(t, idx):
                            ram_evict_ids.add(t.event_id)
                        else:
                            unauthorized_hit_seen = True

                # Check if SQLite had unauthorized matches when nothing authorized matched
                if not db_root_ids and not ram_evict_ids and not unauthorized_hit_seen:
                    for q in search_queries:
                        hits = await self.store.search_stm_fts(
                            query=q,
                            allowed_visibility_scopes=allowed_scopes,
                            limit=10,
                            require_all_tokens=True,
                        )
                        if any(
                            h.stream_id == percept.stream_id and h.event_id != forget_event_id
                            for h in hits
                        ):
                            unauthorized_hit_seen = True
                            break
            else:
                # Bare "forget that" fallback for NO_STORE RAM-only streams
                if not db_root_ids:
                    ram_recent = [
                        (idx, t)
                        for idx, t in enumerate(window_turns[-12:])
                        if t.event_id != forget_event_id and not t.is_efference_copy
                    ]
                    if is_verified_owner and ram_recent:
                        ram_evict_ids.add(ram_recent[-1][1].event_id)
                    else:
                        own_ram = [
                            t for _, t in ram_recent if t.speaker_person_id == ident.person_id
                        ]
                        if own_ram:
                            ram_evict_ids.add(own_ram[-1].event_id)
                        elif ram_recent:
                            unauthorized_hit_seen = True

                if not db_root_ids and not ram_evict_ids and not unauthorized_hit_seen:
                    recent_db = await self.store.recent_stm_events(
                        stream_id=percept.stream_id,
                        allowed_visibility_scopes=allowed_scopes,
                        limit=12,
                    )
                    if any(
                        e.event_id != forget_event_id and not e.is_efference_copy for e in recent_db
                    ):
                        unauthorized_hit_seen = True

            # Also evict immediately following AI efference copy turn(s) in RAM for forgotten human turns
            forgotten_human_ids = set(db_root_ids) | (ram_evict_ids - {forget_event_id})
            for idx, turn in enumerate(window_turns):
                if turn.is_efference_copy or turn.event_id not in forgotten_human_ids:
                    continue
                for later in window_turns[idx + 1 :]:
                    if not later.is_efference_copy:
                        break
                    ram_evict_ids.add(later.event_id)

            if not db_root_ids and not ram_evict_ids:
                if unauthorized_hit_seen:
                    msg = (
                        "You can only forget your own messages, so I didn't remove anyone else's records."
                    )
                else:
                    msg = "I couldn't find an authorized matching message in this stream to forget."
                return await self.output.emit(
                    trace_id=percept.trace_id,
                    goal_id=uuid4(),
                    target_stream_id=percept.stream_id,
                    text=msg,
                    visibility_scope=vis_scope,
                    persist_efference=False,
                    label=ephemeral_status_label,
                    expected_audience_revision=sit.audience_revision,
                    now=percept.timestamp,
                )

            # Enforce direct authorization one final time before committing purge
            authorized_roots = (
                await self.privacy.authorize_forget_roots(
                    db_root_ids,
                    actor_person_id=ident.person_id,
                    actor_permission=ident.permission_tier,
                    actor_confidence=ident.identity_confidence,
                )
                if db_root_ids
                else []
            )
            # Capture non-content metadata (speaker + timestamp) for audit receipt before wiping
            root_meta_desc: list[str] = []
            if authorized_roots:
                ph = ",".join("?" for _ in authorized_roots)
                async with self.store.read_conn.execute(
                    f"SELECT speaker_person_id, event_timestamp FROM short_term_events WHERE event_id IN ({ph})",
                    authorized_roots,
                ) as cur:
                    for spk, ets in await cur.fetchall():
                        root_meta_desc.append(f"{spk or 'unknown'} ({str(ets)[:19]}Z)")
                if not root_meta_desc:
                    async with self.store.read_conn.execute(
                        f"SELECT author_person_id, created_at FROM source_anchors WHERE source_id IN ({ph})",
                        authorized_roots,
                    ) as cur:
                        for spk, cts in await cur.fetchall():
                            root_meta_desc.append(f"{spk or 'unknown'} ({str(cts)[:19]}Z)")

            report = await self.privacy.purge_events(authorized_roots, now=percept.timestamp)
            if ram_evict_ids:
                self._evict_ram_ids(ram_evict_ids)

            # Invalidate active streams and clear resident KV cache slots after purge!
            await self.output.invalidate_stream(percept.stream_id, reason="privacy_purge")
            self.inference_queue.invalidate_scopes(
                scope_tags={
                    f"stream:{percept.stream_id}",
                    *(f"src:{sid}" for sid in (*authorized_roots, *ram_evict_ids)),
                },
                signal_active=True,
                cancel_queued=True,
            )
            await self.inference_queue.evict_resident_cache_async()

            ephemeral_only_count = len(ram_evict_ids - {forget_event_id} - set(authorized_roots))
            total_msgs = len(authorized_roots) + ephemeral_only_count
            desc_parts = list(root_meta_desc) or (
                [f"{len(authorized_roots)} persisted root(s)"] if authorized_roots else []
            )
            if ephemeral_only_count:
                desc_parts.append("ephemeral RAM turn(s)")
            summary = ", ".join(desc_parts) or "matched item(s)"
            return await self.output.emit(
                trace_id=percept.trace_id,
                goal_id=uuid4(),
                target_stream_id=percept.stream_id,
                text=(
                    f"Forgotten {total_msgs} message(s) [{summary}]: removed {report.stm_purged} "
                    f"event(s), {report.fts_deleted} search entries, {report.reminders_purged} "
                    f"reminder(s), and {report.traces_purged} trace rows."
                ),
                visibility_scope=vis_scope,
                persist_efference=False,
                label=ephemeral_status_label,
                expected_audience_revision=sit.audience_revision,
                now=percept.timestamp,
            )
        finally:
            # ALWAYS evict forget command from RAM on EVERY branch (matched, unmatched, denied, low-conf)!
            self.world_state.evict_ids({forget_event_id})
            self.privacy.add_to_purge_fence({forget_event_id})

    async def forget_last_in_stream(self, stream_id: str, count: int = 1) -> PurgeReport:
        """Purge the most recent `count` non-efference events (SQLite + RAM) in `stream_id`."""
        if count <= 0:
            return await self.privacy.purge_events([])
        targets = await self.store.recent_non_efference_event_ids(stream_id, limit=count)
        if not targets:
            evs = self._last_event_by_stream.get(stream_id, [])
            targets = list(evs[-count:])

        ram_ids: set[str] = set()
        if not targets:
            window_turns = self.world_state.get_recent_turns(
                stream_id, limit=20, include_expired=True
            )
            human_indices = [
                idx for idx, t in enumerate(window_turns) if not t.is_efference_copy
            ]
            for idx in human_indices[-count:]:
                ram_ids.add(window_turns[idx].event_id)
                for later in window_turns[idx + 1 :]:
                    if not later.is_efference_copy:
                        break
                    ram_ids.add(later.event_id)
            if not ram_ids:
                ram_ids = {t.event_id for t in window_turns[-count:]}

        report = await self.privacy.purge_events(targets)
        if ram_ids:
            self._evict_ram_ids(ram_ids)
        await self.output.invalidate_stream(stream_id, reason="privacy_purge")
        self.inference_queue.invalidate_scopes(
            scope_tags={f"stream:{stream_id}", *(f"src:{sid}" for sid in (*targets, *ram_ids))},
            signal_active=True,
            cancel_queued=True,
        )
        await self.inference_queue.evict_resident_cache_async()
        return report

"""
IdentityResolver: resolves raw SourceHints to PersonRecords + deterministic identity_confidence
against static RBAC tables (ARCHITECTURE.md v2.2 §5.2 & §6).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from cat_ai.config import SecurityConfig
from cat_ai.memory.sqlite_store import SqliteCognitiveStore
from cat_ai.schemas.common import PermissionTier
from cat_ai.schemas.perception import SourceHint

_LOCAL_TRUSTED_CHANNELS: frozenset[str] = frozenset({"cli_sim", "local_dm", "eval_replay", "test"})


@dataclass(frozen=True)
class ResolvedIdentity:
    person_id: str | None
    display_name: str
    permission_tier: PermissionTier
    identity_confidence: float


class IdentityResolver:
    """Maps sensory SourceHints to static PersonRecords without allowing LLM RBAC edits."""

    def __init__(self, store: SqliteCognitiveStore) -> None:
        self._store = store

    async def bootstrap_from_config(self, security_cfg: SecurityConfig) -> None:
        """Seed static bootstrap personas and aliases from config/security.yaml."""
        for person_id, pcfg in security_cfg.bootstrap_persons.items():
            await self._store.upsert_person(
                person_id=person_id,
                display_name=pcfg.display_name,
                permission_tier=pcfg.permission_tier,
            )
            await self._store.upsert_identity(
                person_id=person_id,
                channel="*",
                external_id=person_id,
                alias=pcfg.display_name,
                confidence=1.0,
            )
            for alias in pcfg.aliases:
                await self._store.upsert_identity(
                    person_id=person_id,
                    channel="*",
                    external_id=alias.lstrip("@"),
                    alias=alias,
                    confidence=1.0,
                )

    async def resolve(
        self,
        source: SourceHint,
        *,
        audience_mode: Literal["private_dm", "complete_member_list", "partial_unknown"] = (
            "partial_unknown"
        ),
    ) -> ResolvedIdentity:
        """
        Deterministically resolve identity and compute identity_confidence:
        - 1.00: authenticated local CLI or verified private DM external_id match
        - 0.85: verified shared-channel chat-bridge external_id match
        - 0.60: display_name / alias match only (no external_id)
        - 0.30: unknown speaker (PermissionTier.UNTRUSTED)
        """
        channel_cap = (
            1.0
            if (source.channel in _LOCAL_TRUSTED_CHANNELS or audience_mode == "private_dm")
            else 0.85
        )

        if source.external_id:
            found = await self._store.find_person_by_channel_external_id(
                source.channel, source.external_id
            )
            if found is not None:
                person, id_conf = found
                conf = round(min(channel_cap, id_conf, source.confidence), 4)
                return ResolvedIdentity(
                    person_id=person.person_id,
                    display_name=person.display_name,
                    permission_tier=person.permission_tier,
                    identity_confidence=conf,
                )

        # Only permit display_name/alias-only resolution on trusted local channels;
        # remote/non-local channels MUST match a verified external_id (Review CRITICAL-1).
        if source.display_name and source.channel in _LOCAL_TRUSTED_CHANNELS:
            found = await self._store.find_person_by_alias(source.display_name)
            if found is not None:
                person, id_conf = found
                conf = round(min(0.60, id_conf, source.confidence), 4)
                return ResolvedIdentity(
                    person_id=person.person_id,
                    display_name=person.display_name,
                    permission_tier=person.permission_tier,
                    identity_confidence=conf,
                )

        return ResolvedIdentity(
            person_id=None,
            display_name=source.display_name or source.external_id or "Unknown",
            permission_tier=PermissionTier.UNTRUSTED,
            identity_confidence=round(min(0.30, source.confidence), 4),
        )

"""
IdentityResolver: resolves raw SourceHints to PersonRecords + deterministic identity_confidence
against static RBAC tables (ARCHITECTURE.md v2.2 §5.2 & §6).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from cat_ai.config import SecurityConfig
from cat_ai.memory.sqlite_store import PersonRecord, SqliteCognitiveStore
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
        """
        Seed static bootstrap personas and aliases ONLY for trusted local channels
        (Review CRITICAL-3: never insert wildcard channel='*' bindings).
        """
        for person_id, pcfg in security_cfg.bootstrap_persons.items():
            await self._store.upsert_person(
                person_id=person_id,
                display_name=pcfg.display_name,
                permission_tier=pcfg.permission_tier,
            )
            for ch in sorted(_LOCAL_TRUSTED_CHANNELS):
                await self._store.upsert_identity(
                    person_id=person_id,
                    channel=ch,
                    external_id=person_id,
                    alias=pcfg.display_name,
                    confidence=1.0,
                )
                for alias in pcfg.aliases:
                    await self._store.upsert_identity(
                        person_id=person_id,
                        channel=ch,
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
        Deterministically resolve identity and compute identity_confidence (§5.2, CRITICAL-3, M8):
        - 1.00: authenticated local trusted channel external_id match
        - 0.95: explicit registered remote channel + external_id match in private_dm
        - 0.85: explicit registered remote channel + external_id match in shared channel
        - 0.60: unambiguous local-channel display_name / alias match only (never on remote channels)
        - <= 0.40: ambiguous alias match (PermissionTier.UNTRUSTED)
        - <= 0.30: unknown speaker (PermissionTier.UNTRUSTED)
        """
        is_local = source.channel in _LOCAL_TRUSTED_CHANNELS
        if is_local:
            channel_cap = 1.0
        elif audience_mode == "private_dm":
            channel_cap = 0.95
        else:
            channel_cap = 0.85

        if source.external_id and source.channel and source.channel != "*":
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
        # remote/non-local channels MUST match an explicit registered channel + external_id
        # binding (Review CRITICAL-1, CRITICAL-3). Reject ambiguous aliases (Review M8).
        if source.display_name and is_local:
            find_many = getattr(self._store, "find_persons_by_alias", None)
            if find_many is not None:
                raw_matches: list[tuple[PersonRecord, float]] = await find_many(
                    source.display_name
                )
            else:
                single = await self._store.find_person_by_alias(source.display_name)
                raw_matches = [single] if single is not None else []

            deduped: dict[str, tuple[PersonRecord, float]] = {}
            for person, id_conf in raw_matches:
                existing = deduped.get(person.person_id)
                if existing is None or id_conf > existing[1]:
                    deduped[person.person_id] = (person, id_conf)
            matches = list(deduped.values())

            if len(matches) == 1:
                person, id_conf = matches[0]
                conf = round(min(0.60, id_conf, source.confidence), 4)
                return ResolvedIdentity(
                    person_id=person.person_id,
                    display_name=person.display_name,
                    permission_tier=person.permission_tier,
                    identity_confidence=conf,
                )
            if len(matches) > 1:
                return ResolvedIdentity(
                    person_id=None,
                    display_name=source.display_name,
                    permission_tier=PermissionTier.UNTRUSTED,
                    identity_confidence=round(min(0.40, source.confidence), 4),
                )

        return ResolvedIdentity(
            person_id=None,
            display_name=source.display_name or source.external_id or "Unknown",
            permission_tier=PermissionTier.UNTRUSTED,
            identity_confidence=round(min(0.30, source.confidence), 4),
        )

"""
IdentityResolver: resolves raw SourceHints to PersonRecords + deterministic identity_confidence
against static RBAC tables (ARCHITECTURE.md v2.2 §5.2 & §6).
"""

from __future__ import annotations

import secrets
from collections import OrderedDict
from dataclasses import dataclass
from typing import Literal
from uuid import UUID

from cat_ai.config import AudioSpeakerIdConfig, SecurityConfig
from cat_ai.memory.sqlite_store import PersonRecord, SqliteCognitiveStore
from cat_ai.schemas.common import IdentityBasis, Modality, PermissionTier
from cat_ai.schemas.perception import SourceHint

_LOCAL_TRUSTED_CHANNELS: frozenset[str] = frozenset({"cli_sim", "local_dm", "eval_replay", "test"})
AUDIO_CHANNEL: str = "local_audio"
# Hard code ceiling for voiceprint attribution, independent of audience_mode or YAML config (A-C1).
VOICEPRINT_MAX_CONFIDENCE: float = 0.85


@dataclass(frozen=True)
class AudioSpeakerAttestation:
    """
    Process-local verifier output bound to one immutable audio utterance and adapter session (A-C1).

    Raw `SourceHint.biometric_ref` strings are never trusted on their own; only an attestation
    minted by a registered local audio ingress session and matched to `percept.percept_id` can
    produce `identity_basis="voice_attribution"`.
    """

    percept_id: UUID
    utterance_id: str
    adapter_session_id: str
    voiceprint_id: str | None
    similarity_score: float
    top2_margin: float
    voiced_duration_ms: int
    discontinuous: bool = False
    overlapping_speech: bool = False


class AudioIngressVerifier:
    """Process-local one-shot attestation registry for registered local audio adapters (A-C1)."""

    def __init__(self, *, max_pending: int = 512) -> None:
        self._max_pending = max(int(max_pending), 1)
        self._active_sessions: set[str] = set()
        self._pending: OrderedDict[str, AudioSpeakerAttestation] = OrderedDict()

    def register_session(self, adapter_session_id: str) -> str:
        if not adapter_session_id or not adapter_session_id.strip():
            raise ValueError("adapter_session_id must be non-empty")
        self._active_sessions.add(adapter_session_id)
        return adapter_session_id

    def revoke_session(self, adapter_session_id: str) -> int:
        """Revoke an audio adapter session and discard all pending unconsumed attestations."""
        self._active_sessions.discard(adapter_session_id)
        to_remove = [
            tok
            for tok, att in self._pending.items()
            if att.adapter_session_id == adapter_session_id
        ]
        for tok in to_remove:
            self._pending.pop(tok, None)
        return len(to_remove)

    def revoke_voiceprint(self, voiceprint_id: str) -> int:
        """Purge any pending unconsumed attestations referencing a revoked `voiceprint_id` (case-insensitive)."""
        target = voiceprint_id.strip().lower()
        if not target:
            return 0
        to_remove = [
            tok
            for tok, att in self._pending.items()
            if att.voiceprint_id is not None and att.voiceprint_id.strip().lower() == target
        ]
        for tok in to_remove:
            self._pending.pop(tok, None)
        return len(to_remove)

    def is_session_active(self, adapter_session_id: str) -> bool:
        return adapter_session_id in self._active_sessions

    def issue_attestation(self, attestation: AudioSpeakerAttestation) -> str:
        """Mint a one-shot opaque token bound to `(percept_id, utterance_id, adapter_session_id)`."""
        if attestation.adapter_session_id not in self._active_sessions:
            raise ValueError(
                f"Audio ingress session {attestation.adapter_session_id!r} is not registered/active"
            )
        token = secrets.token_urlsafe(24)
        self._pending[token] = attestation
        while len(self._pending) > self._max_pending:
            self._pending.popitem(last=False)
        return token

    def consume_attestation(
        self, token: str | None, *, percept_id: UUID | None
    ) -> AudioSpeakerAttestation | None:
        """Atomically consume and validate a verifier-issued token for `percept_id`."""
        if not token or percept_id is None:
            return None
        att = self._pending.pop(token, None)
        if att is None:
            return None
        if att.adapter_session_id not in self._active_sessions:
            return None
        if att.percept_id != percept_id:
            return None
        return att


@dataclass(frozen=True)
class ResolvedIdentity:
    person_id: str | None
    display_name: str
    permission_tier: PermissionTier
    identity_confidence: float
    identity_basis: IdentityBasis = "authenticated"


class IdentityResolver:
    """Maps sensory SourceHints to static PersonRecords without allowing LLM RBAC edits."""

    def __init__(
        self,
        store: SqliteCognitiveStore,
        *,
        audio_speaker_cfg: AudioSpeakerIdConfig | None = None,
    ) -> None:
        self._store = store
        self._audio_speaker_cfg = audio_speaker_cfg or AudioSpeakerIdConfig()
        self.audio_ingress = AudioIngressVerifier()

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

    async def _resolve_audio(
        self,
        source: SourceHint,
        *,
        percept_id: UUID | None,
        audio_attestation_token: str | None,
    ) -> ResolvedIdentity:
        """
        Resolve local audio strictly through process-local verifier attestation (A-C1).

        Never falls through to `_LOCAL_TRUSTED_CHANNELS`, generic `external_id`, or alias
        matching—even if `audience_mode == "private_dm"`. Enforces hard `VOICEPRINT_MAX_CONFIDENCE`
        ceiling and marks matched speakers as `identity_basis="voice_attribution"`.
        """
        unknown_conf = round(min(0.30, max(0.0, source.confidence)), 4)
        unknown = ResolvedIdentity(
            person_id=None,
            display_name="Unknown",
            permission_tier=PermissionTier.UNTRUSTED,
            identity_confidence=unknown_conf,
            identity_basis="unverified",
        )
        cfg = self._audio_speaker_cfg
        token = (
            audio_attestation_token if audio_attestation_token is not None else source.biometric_ref
        )
        # Always consume any one-shot attestation token even when speaker-ID is disabled so a
        # previously issued token cannot be replayed after a later disable/enable toggle (L2).
        att = self.audio_ingress.consume_attestation(token, percept_id=percept_id)
        if not cfg.enabled:
            return unknown
        if att is None:
            return unknown
        if att.discontinuous or att.overlapping_speech:
            return unknown
        if att.voiced_duration_ms < cfg.min_audio_ms:
            return unknown
        if not att.voiceprint_id or not att.voiceprint_id.strip():
            return unknown
        if att.similarity_score < cfg.match_threshold or att.top2_margin < cfg.min_margin:
            return unknown

        found = await self._store.find_person_by_channel_external_id(
            AUDIO_CHANNEL, att.voiceprint_id
        )
        if found is None:
            return unknown
        person, id_conf = found
        hard_cap = min(VOICEPRINT_MAX_CONFIDENCE, cfg.max_confidence_cap)
        conf = round(
            min(hard_cap, id_conf, max(0.0, att.similarity_score), max(0.0, source.confidence)),
            4,
        )
        return ResolvedIdentity(
            person_id=person.person_id,
            display_name=person.display_name,
            permission_tier=person.permission_tier,
            identity_confidence=conf,
            identity_basis="voice_attribution",
        )

    async def resolve(
        self,
        source: SourceHint,
        *,
        audience_mode: Literal["private_dm", "complete_member_list", "partial_unknown"] = (
            "partial_unknown"
        ),
        modality: Modality = Modality.TEXT,
        percept_id: UUID | None = None,
        audio_attestation_token: str | None = None,
    ) -> ResolvedIdentity:
        """
        Deterministically resolve identity and compute identity_confidence (§5.2, CRITICAL-3, M8, A-C1):
        - 1.00: authenticated local trusted channel external_id match
        - 0.95: explicit registered remote channel + external_id match in private_dm
        - 0.85: explicit registered remote channel + external_id match in shared channel
        - <= 0.85 (`voice_attribution`): attested local audio voiceprint match (never authenticated!)
        - 0.60: unambiguous local-channel display_name / alias match only (never on remote/audio)
        - <= 0.40: ambiguous alias match (PermissionTier.UNTRUSTED)
        - <= 0.30: unknown speaker (PermissionTier.UNTRUSTED)
        """
        if modality == Modality.AUDIO or source.channel == AUDIO_CHANNEL:
            return await self._resolve_audio(
                source,
                percept_id=percept_id,
                audio_attestation_token=audio_attestation_token,
            )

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
                    identity_basis="authenticated",
                )

        # Only permit display_name/alias-only resolution on trusted local channels;
        # remote/non-local channels MUST match an explicit registered channel + external_id
        # binding (Review CRITICAL-1, CRITICAL-3). Reject ambiguous aliases (Review M8).
        if source.display_name and is_local:
            find_many = getattr(self._store, "find_persons_by_alias", None)
            if find_many is not None:
                raw_matches: list[tuple[PersonRecord, float]] = await find_many(source.display_name)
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
                    identity_basis="unverified",
                )
            if len(matches) > 1:
                return ResolvedIdentity(
                    person_id=None,
                    display_name=source.display_name,
                    permission_tier=PermissionTier.UNTRUSTED,
                    identity_confidence=round(min(0.40, source.confidence), 4),
                    identity_basis="unverified",
                )

        return ResolvedIdentity(
            person_id=None,
            display_name=source.display_name or source.external_id or "Unknown",
            permission_tier=PermissionTier.UNTRUSTED,
            identity_confidence=round(min(0.30, source.confidence), 4),
            identity_basis="unverified",
        )

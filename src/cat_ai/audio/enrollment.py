"""
Phase 3.3 Milestone A2 — Admin-controlled, revocable voiceprint template store & CLI (`A-C1`).

Security & privacy invariants:
- Enrollment is explicit, admin-controlled (`PermissionTier.OWNER` when bound to a cognitive store),
  and revocable (`revoke()` wipes the stored embedding blob under `PRAGMA secure_delete=ON` and
  deletes the corresponding `local_audio` binding from `person_identities`).
- Stores ONLY versioned L2-normalized embedding templates — NEVER persists raw WAV/PCM audio.
- Database files are restricted to owner-only permissions (`0o600` on POSIX) and isolated from
  general conversation/FTS5 tables.
- Biometric embeddings are redacted from `__repr__` and CLI listings.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import math
import os
import stat
import sys
import wave
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, Self
from uuid import uuid4

import aiosqlite
import numpy as np
from pydantic import AwareDatetime, Field, model_validator

from cat_ai.audio.resampler import resample_pcm16_mono
from cat_ai.memory.sqlite_store import SqliteCognitiveStore
from cat_ai.perception.identity import (
    AUDIO_CHANNEL,
    VOICEPRINT_MAX_CONFIDENCE,
    AudioIngressVerifier,
)
from cat_ai.schemas.common import FrozenModel, PermissionTier, to_utc_iso, utc_now

_MIN_ENROLL_AUDIO_MS = 800

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS voiceprint_templates (
    voiceprint_id TEXT PRIMARY KEY COLLATE NOCASE,
    person_id TEXT NOT NULL,
    template_version INTEGER NOT NULL,
    embedding_model TEXT NOT NULL,
    embedding_dim INTEGER NOT NULL,
    embedding_blob BLOB NOT NULL,
    enrolled_by TEXT NOT NULL,
    enrolled_at TEXT NOT NULL,
    revoked_at TEXT,
    active INTEGER NOT NULL DEFAULT 1
);
CREATE INDEX IF NOT EXISTS idx_vp_person_active
    ON voiceprint_templates(person_id, active);
"""


def normalize_embedding(vec: Sequence[float] | np.ndarray) -> tuple[float, ...]:
    """Validate finiteness and return an exact L2-normalized embedding tuple."""
    arr = np.asarray(vec, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        raise ValueError("Embedding vector must be non-empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Embedding vector contains non-finite values")
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        raise ValueError("Embedding vector norm must be strictly positive")
    unit = arr / norm
    return tuple(float(x) for x in unit)


class VoiceTemplate(FrozenModel):
    """Versioned, L2-normalized speaker attribution template (never stores raw audio)."""

    voiceprint_id: str
    person_id: str
    template_version: int = Field(default=1, ge=1)
    embedding_model: str = "spectral-v1"
    embedding_dim: int = Field(ge=1)
    normalized_embedding: tuple[float, ...]
    enrolled_by: str
    enrolled_at: AwareDatetime
    revoked_at: AwareDatetime | None = None
    active: bool = True

    @model_validator(mode="after")
    def _validate_embedding(self) -> Self:
        if len(self.normalized_embedding) != self.embedding_dim:
            raise ValueError(
                f"embedding_dim ({self.embedding_dim}) does not match "
                f"len(normalized_embedding) ({len(self.normalized_embedding)})"
            )
        if not all(math.isfinite(v) for v in self.normalized_embedding):
            raise ValueError("normalized_embedding contains non-finite values")
        return self

    def __repr__(self) -> str:
        return (
            f"VoiceTemplate(voiceprint_id={self.voiceprint_id!r}, "
            f"person_id={self.person_id!r}, template_version={self.template_version}, "
            f"embedding_model={self.embedding_model!r}, "
            f"normalized_embedding=<redacted {self.embedding_dim}-d>, "
            f"enrolled_by={self.enrolled_by!r}, active={self.active})"
        )


def _restrict_owner_only(path: Path) -> None:
    """Apply `0o600` POSIX permissions to the voiceprint DB and SQLite sidecars (best-effort)."""
    for suffix in ("", "-wal", "-shm"):
        p = Path(f"{path}{suffix}")
        if p.exists():
            with contextlib.suppress(OSError):
                os.chmod(p, stat.S_IRUSR | stat.S_IWUSR)


class VoiceTemplateStore:
    """Dedicated access-controlled local SQLite store for revocable voiceprint templates."""

    def __init__(self, db_path: Path | str) -> None:
        self._db_path = Path(db_path)
        self._conn: aiosqlite.Connection | None = None

    @property
    def db_path(self) -> Path:
        return self._db_path

    @property
    def is_open(self) -> bool:
        return self._conn is not None

    async def open(self) -> None:
        if self._conn is not None:
            return
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = await aiosqlite.connect(str(self._db_path))
        await conn.execute("PRAGMA journal_mode = WAL;")
        await conn.execute("PRAGMA synchronous = NORMAL;")
        await conn.execute("PRAGMA secure_delete = ON;")
        await conn.execute("PRAGMA foreign_keys = ON;")
        await conn.executescript(_SCHEMA_SQL)
        await conn.commit()
        self._conn = conn
        _restrict_owner_only(self._db_path)

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None
            _restrict_owner_only(self._db_path)

    async def __aenter__(self) -> Self:
        await self.open()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    def _require_conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("VoiceTemplateStore is not open")
        return self._conn

    @staticmethod
    async def _require_admin_actor(
        cognitive_store: SqliteCognitiveStore | None,
        actor_person_id: str,
        *,
        allow_unverified_actor: bool = False,
    ) -> None:
        if not actor_person_id or not actor_person_id.strip():
            raise ValueError("Admin actor person_id is required")
        if cognitive_store is None:
            if allow_unverified_actor:
                return
            raise PermissionError(
                "Voiceprint enrollment/revocation requires a cognitive_store to verify OWNER permission"
            )
        actor = await cognitive_store.get_person(actor_person_id)
        if actor is None or actor.permission_tier != PermissionTier.OWNER:
            raise PermissionError(
                f"Voiceprint enrollment/revocation requires OWNER permission "
                f"(actor={actor_person_id!r})"
            )

    async def enroll(
        self,
        *,
        person_id: str,
        embedding: Sequence[float] | np.ndarray,
        enrolled_by: str,
        voiceprint_id: str | None = None,
        embedding_model: str = "spectral-v1",
        cognitive_store: SqliteCognitiveStore | None = None,
        allow_unverified_actor: bool = False,
        confidence: float = VOICEPRINT_MAX_CONFIDENCE,
        now: datetime | None = None,
    ) -> VoiceTemplate:
        """
        Enroll a versioned normalized voiceprint template (admin-controlled, no raw audio stored).
        """
        conn = self._require_conn()
        if not person_id or not person_id.strip():
            raise ValueError("person_id must be non-empty")
        await self._require_admin_actor(
            cognitive_store, enrolled_by, allow_unverified_actor=allow_unverified_actor
        )
        if cognitive_store is not None:
            target = await cognitive_store.get_person(person_id)
            if target is None:
                raise ValueError(f"Unknown person_id {person_id!r} in cognitive store")

        unit = normalize_embedding(embedding)
        ts = now or utc_now()
        ts_iso = to_utc_iso(ts)
        blob = np.asarray(unit, dtype="<f4").tobytes()

        async with conn.execute(
            "SELECT COALESCE(MAX(template_version), 0) FROM voiceprint_templates WHERE person_id = ?",
            (person_id,),
        ) as cur:
            row = await cur.fetchone()
        next_ver = int(row[0] if row else 0) + 1
        vp_id = (
            voiceprint_id.strip()
            if voiceprint_id and voiceprint_id.strip()
            else f"vp_{person_id}_v{next_ver}_{uuid4().hex[:8]}"
        )

        # Enforce case-insensitive uniqueness explicitly so `person_identities` lower() lookup
        # can NEVER collide across two different people or templates (#2).
        async with conn.execute(
            "SELECT voiceprint_id FROM voiceprint_templates WHERE lower(voiceprint_id) = lower(?)",
            (vp_id,),
        ) as cur:
            existing = await cur.fetchone()
        if existing is not None:
            raise ValueError(
                f"Voiceprint id {vp_id!r} collides case-insensitively with existing {existing[0]!r}"
            )

        await conn.execute(
            """
            INSERT INTO voiceprint_templates (
                voiceprint_id, person_id, template_version, embedding_model,
                embedding_dim, embedding_blob, enrolled_by, enrolled_at, revoked_at, active
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, 1)
            """,
            (
                vp_id,
                person_id,
                next_ver,
                embedding_model,
                len(unit),
                blob,
                enrolled_by,
                ts_iso,
            ),
        )
        await conn.commit()
        _restrict_owner_only(self._db_path)

        if cognitive_store is not None:
            capped_conf = round(min(VOICEPRINT_MAX_CONFIDENCE, max(0.0, float(confidence))), 4)
            try:
                await cognitive_store.upsert_identity(
                    person_id=person_id,
                    channel=AUDIO_CHANNEL,
                    external_id=vp_id,
                    alias=f"voiceprint:{person_id}:v{next_ver}",
                    confidence=capped_conf,
                )
            except Exception:
                # Roll back the newly inserted template row so no orphaned active template lingers.
                await conn.execute(
                    "DELETE FROM voiceprint_templates WHERE lower(voiceprint_id) = lower(?)",
                    (vp_id,),
                )
                await conn.commit()
                raise

        # Read back float32-quantized normalized embedding so in-memory & DB match exactly.
        stored_unit = normalize_embedding(np.frombuffer(blob, dtype="<f4"))
        return VoiceTemplate(
            voiceprint_id=vp_id,
            person_id=person_id,
            template_version=next_ver,
            embedding_model=embedding_model,
            embedding_dim=len(stored_unit),
            normalized_embedding=stored_unit,
            enrolled_by=enrolled_by,
            enrolled_at=ts,
            revoked_at=None,
            active=True,
        )

    async def revoke(
        self,
        *,
        revoked_by: str,
        voiceprint_id: str | None = None,
        person_id: str | None = None,
        cognitive_store: SqliteCognitiveStore | None = None,
        audio_ingress: AudioIngressVerifier | None = None,
        allow_unverified_actor: bool = False,
        now: datetime | None = None,
    ) -> int:
        """
        Revoke one template (by `voiceprint_id`) or all templates for `person_id`:
        1. Purge any pending in-flight attestations in `audio_ingress`.
        2. Delete `local_audio` bindings from `cognitive_store` BEFORE wiping template rows so
           no concurrent attribution can resolve a revoked voiceprint (#3).
        3. Wipe `embedding_blob` under `secure_delete=ON` and truncate the WAL (#8).
        """
        conn = self._require_conn()
        if voiceprint_id is None and person_id is None:
            raise ValueError("Must specify voiceprint_id or person_id to revoke")
        await self._require_admin_actor(
            cognitive_store, revoked_by, allow_unverified_actor=allow_unverified_actor
        )

        ts_iso = to_utc_iso(now or utc_now())
        clauses = ["active = 1"]
        params: list[Any] = []
        if voiceprint_id is not None:
            clauses.append("lower(voiceprint_id) = lower(?)")
            params.append(voiceprint_id)
        if person_id is not None:
            clauses.append("person_id = ?")
            params.append(person_id)
        where_sql = " AND ".join(clauses)

        async with conn.execute(
            f"SELECT voiceprint_id FROM voiceprint_templates WHERE {where_sql}",
            tuple(params),
        ) as cur:
            rows = await cur.fetchall()
        vp_ids = [str(r[0]) for r in rows]
        if not vp_ids:
            return 0

        # 1. Immediately purge any pending unconsumed attestations referencing these voiceprints.
        if audio_ingress is not None:
            for vp_id in vp_ids:
                audio_ingress.revoke_voiceprint(vp_id)

        # 2. Remove identity bindings FIRST so `_resolve_audio()` fails closed immediately (#3).
        if cognitive_store is not None:
            for vp_id in vp_ids:
                await cognitive_store.delete_identity(channel=AUDIO_CHANNEL, external_id=vp_id)

        # 3. Wipe embedding_blob under `secure_delete=ON` and checkpoint-truncate the WAL (#8).
        await conn.execute(
            f"""
            UPDATE voiceprint_templates
            SET active = 0, revoked_at = ?, embedding_blob = X''
            WHERE {where_sql}
            """,
            (ts_iso, *params),
        )
        await conn.commit()
        await conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        _restrict_owner_only(self._db_path)
        return len(vp_ids)

    async def list_active_templates(
        self,
        *,
        person_id: str | None = None,
        embedding_model: str | None = None,
    ) -> list[VoiceTemplate]:
        """Return all active, non-revoked normalized templates."""
        conn = self._require_conn()
        clauses = ["active = 1", "revoked_at IS NULL"]
        params: list[Any] = []
        if person_id is not None:
            clauses.append("person_id = ?")
            params.append(person_id)
        if embedding_model is not None:
            clauses.append("embedding_model = ?")
            params.append(embedding_model)
        where_sql = " AND ".join(clauses)

        async with conn.execute(
            f"""
            SELECT voiceprint_id, person_id, template_version, embedding_model,
                   embedding_dim, embedding_blob, enrolled_by, enrolled_at, revoked_at, active
            FROM voiceprint_templates
            WHERE {where_sql}
            ORDER BY person_id ASC, template_version ASC
            """,
            tuple(params),
        ) as cur:
            rows = await cur.fetchall()

        out: list[VoiceTemplate] = []
        for r in rows:
            blob = bytes(r[5])
            if not blob:
                continue
            raw_vec = np.frombuffer(blob, dtype="<f4")
            if raw_vec.size != int(r[4]):
                continue
            try:
                vec = normalize_embedding(raw_vec)
            except ValueError:
                continue
            out.append(
                VoiceTemplate(
                    voiceprint_id=str(r[0]),
                    person_id=str(r[1]),
                    template_version=int(r[2]),
                    embedding_model=str(r[3]),
                    embedding_dim=int(r[4]),
                    normalized_embedding=vec,
                    enrolled_by=str(r[6]),
                    enrolled_at=datetime.fromisoformat(str(r[7])),
                    revoked_at=datetime.fromisoformat(str(r[8])) if r[8] else None,
                    active=bool(r[9]),
                )
            )
        return out

    async def list_metadata(self, *, include_revoked: bool = False) -> list[dict[str, Any]]:
        """Return redacted template metadata (never exposes embedding vectors)."""
        conn = self._require_conn()
        where_sql = "" if include_revoked else "WHERE active = 1"
        async with conn.execute(
            f"""
            SELECT voiceprint_id, person_id, template_version, embedding_model,
                   embedding_dim, enrolled_by, enrolled_at, revoked_at, active
            FROM voiceprint_templates
            {where_sql}
            ORDER BY person_id ASC, template_version ASC
            """
        ) as cur:
            rows = await cur.fetchall()
        return [
            {
                "voiceprint_id": str(r[0]),
                "person_id": str(r[1]),
                "template_version": int(r[2]),
                "embedding_model": str(r[3]),
                "embedding_dim": int(r[4]),
                "enrolled_by": str(r[5]),
                "enrolled_at": str(r[6]),
                "revoked_at": str(r[7]) if r[7] else None,
                "active": bool(r[8]),
            }
            for r in rows
        ]


def load_wav_as_16k_mono_pcm16(wav_path: Path | str) -> tuple[bytes, int]:
    """
    Read a 16-bit PCM WAV file into RAM as 16 kHz mono PCM16 and return `(pcm16, duration_ms)`.

    The caller MUST extract an embedding and immediately discard the raw PCM (never persisted).
    """
    path = Path(wav_path)
    if not path.is_file():
        raise FileNotFoundError(f"WAV file not found: {path}")
    with wave.open(str(path), "rb") as wf:
        sampwidth = wf.getsampwidth()
        channels = wf.getnchannels()
        rate = wf.getframerate()
        if sampwidth != 2:
            raise ValueError(f"Expected 16-bit PCM WAV (sampwidth=2), got sampwidth={sampwidth}")
        if channels not in (1, 2):
            raise ValueError(f"Expected mono or stereo WAV, got {channels} channels")
        raw = wf.readframes(wf.getnframes())
    pcm16 = resample_pcm16_mono(raw, src_rate_hz=rate, dst_rate_hz=16000, src_channels=channels)
    duration_ms = round((len(pcm16) / 2.0) * 1000.0 / 16000.0)
    return pcm16, duration_ms


async def _run_cli_async(args: argparse.Namespace) -> int:
    from cat_ai.audio.engines import SpectralSpeakerVerifier

    templates_db = Path(args.templates_db)
    cog_store: SqliteCognitiveStore | None = None
    if getattr(args, "db", None):
        cog_store = SqliteCognitiveStore(Path(args.db))
        await cog_store.open()

    try:
        async with VoiceTemplateStore(templates_db) as store:
            if args.command == "enroll":
                pcm16, duration_ms = load_wav_as_16k_mono_pcm16(args.wav)
                if duration_ms < _MIN_ENROLL_AUDIO_MS:
                    raise ValueError(
                        f"Enrollment audio too short ({duration_ms} ms < {_MIN_ENROLL_AUDIO_MS} ms)"
                    )
                verifier = SpectralSpeakerVerifier()
                embedding = verifier.extract_embedding(pcm16, sample_rate_hz=16000)
                tpl = await store.enroll(
                    person_id=args.person_id,
                    embedding=embedding,
                    enrolled_by=args.enrolled_by,
                    embedding_model=verifier.embedding_model,
                    cognitive_store=cog_store,
                )
                print(
                    json.dumps(
                        {
                            "status": "enrolled",
                            "voiceprint_id": tpl.voiceprint_id,
                            "person_id": tpl.person_id,
                            "template_version": tpl.template_version,
                            "embedding_model": tpl.embedding_model,
                            "embedding_dim": tpl.embedding_dim,
                            "enrolled_by": tpl.enrolled_by,
                            "raw_audio_persisted": False,
                        }
                    )
                )
                return 0

            if args.command == "list":
                items = await store.list_metadata(include_revoked=bool(args.all))
                print(json.dumps(items, indent=2))
                return 0

            if args.command == "revoke":
                count = await store.revoke(
                    revoked_by=args.revoked_by,
                    voiceprint_id=args.voiceprint_id,
                    person_id=args.person_id,
                    cognitive_store=cog_store,
                )
                print(json.dumps({"status": "revoked", "revoked_count": count}))
                return 0
    finally:
        if cog_store is not None:
            await cog_store.close()
    return 1


def cli_main(argv: Sequence[str] | None = None) -> int:
    """Entry point for `cat-ai-voice-enroll` admin CLI."""
    parser = argparse.ArgumentParser(
        prog="cat-ai-voice-enroll",
        description="Admin-controlled voiceprint template enrollment & revocation (no raw audio stored).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_enroll = sub.add_parser(
        "enroll", help="Enroll a normalized voiceprint template from a WAV file"
    )
    p_enroll.add_argument("--templates-db", default="data/voice_templates.db")
    p_enroll.add_argument(
        "--db",
        required=True,
        help="cat-ai SQLite DB used to verify OWNER and bind local_audio identity",
    )
    p_enroll.add_argument("--person-id", required=True)
    p_enroll.add_argument("--enrolled-by", required=True)
    p_enroll.add_argument("--wav", required=True)

    p_list = sub.add_parser("list", help="List redacted voiceprint template metadata")
    p_list.add_argument("--templates-db", default="data/voice_templates.db")
    p_list.add_argument("--all", action="store_true", help="Include revoked templates")

    p_revoke = sub.add_parser("revoke", help="Revoke and wipe one or all voiceprint templates")
    p_revoke.add_argument("--templates-db", default="data/voice_templates.db")
    p_revoke.add_argument(
        "--db",
        required=True,
        help="cat-ai SQLite DB used to verify OWNER and delete local_audio binding",
    )
    p_revoke.add_argument("--revoked-by", required=True)
    p_revoke.add_argument("--voiceprint-id", default=None)
    p_revoke.add_argument("--person-id", default=None)

    parsed = parser.parse_args(list(argv) if argv is not None else None)
    try:
        return asyncio.run(_run_cli_async(parsed))
    except Exception as exc:  # noqa: BLE001
        print(f"error: {exc}", file=sys.stderr)
        return 2

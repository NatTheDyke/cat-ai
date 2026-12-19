"""CPU-only ONNX / deterministic mock embedding runtime (ARCHITECTURE.md v2.3 §4.2, C1).

Enforces:
- Strict CPU-only ONNX execution (`providers=["CPUExecutionProvider"], cuda=False`) so GPU VRAM
  remains at 0.00 GiB alongside Profile A `llama-server`.
- Lazy model loading guarded by `asyncio.Lock` and offloaded via `asyncio.to_thread` so imports,
  constructor calls, and encoding never block the event loop or download weights unexpectedly.
- Fail-closed vector dimension, type, and finiteness validation (rejects empty, NaN, Inf, bool).
- Deterministic unit-norm `HashMockEmbedder` for zero-network unit and acceptance testing.
"""

from __future__ import annotations

import asyncio
import hashlib
import math
import numbers
import re
import struct
from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

from cat_ai.config import EmbeddingConfig

DEFAULT_EMBEDDING_MODEL: str = "BAAI/bge-small-en-v1.5"
DEFAULT_EMBEDDING_DIMENSIONS: int = 384

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_WEIGHT_WORD: float = 1.0
_WEIGHT_BIGRAM: float = 0.7
_WEIGHT_CHAR3: float = 0.35

__all__ = [
    "DEFAULT_EMBEDDING_DIMENSIONS",
    "DEFAULT_EMBEDDING_MODEL",
    "EmbeddingProvider",
    "FastEmbedProvider",
    "HashMockEmbedder",
    "cosine_similarity",
    "create_embedding_provider",
    "deserialize_f32_vector",
    "l2_normalize",
    "serialize_f32_vector",
]


def _validate_expected_dim(expected_dim: int | None) -> None:
    if expected_dim is None:
        return
    if isinstance(expected_dim, bool) or not isinstance(expected_dim, int) or expected_dim <= 0:
        raise ValueError(f"expected_dim must be a positive integer, got {expected_dim!r}")


def _coerce_finite_floats(
    vector: Sequence[float],
    *,
    expected_dim: int | None = None,
) -> tuple[float, ...]:
    _validate_expected_dim(expected_dim)
    if isinstance(vector, (str, bytes, bytearray, memoryview)):
        raise TypeError("vector must be a sequence of finite real numbers, not str/bytes")

    seq: Any = vector
    if not isinstance(seq, (list, tuple)):
        to_list = getattr(seq, "tolist", None)
        if callable(to_list):
            seq = to_list()
            if not isinstance(seq, list):
                raise TypeError("vector must be a 1D sequence of finite real numbers")

    try:
        length = len(seq)
    except TypeError as exc:
        raise ValueError("vector must be a sized sequence of finite real numbers") from exc

    if length == 0:
        raise ValueError("vector must not be empty")
    if expected_dim is not None and length != expected_dim:
        raise ValueError(f"Expected vector dimension {expected_dim}, got {length}")

    vals: list[float] = []
    for idx, raw in enumerate(seq):
        if type(raw) is float:
            val = raw
        elif isinstance(raw, bool) or not isinstance(raw, numbers.Real):
            raise ValueError(
                f"vector element at index {idx} must be a non-bool real number, "
                f"got {type(raw).__name__}"
            )
        else:
            val = float(raw)
        if not math.isfinite(val):
            raise ValueError(f"vector element at index {idx} is not finite: {val!r}")
        vals.append(val)
    return tuple(vals)


def _fallback_unit_vector(seed: str, dimensions: int) -> tuple[float, ...]:
    digest = hashlib.blake2b(seed.encode("utf-8"), digest_size=8).digest()
    h = int.from_bytes(digest, "little")
    sign = 1.0 if (h & 1) == 0 else -1.0
    bucket = (h >> 1) % dimensions
    out = [0.0] * dimensions
    out[bucket] = sign
    return tuple(out)


def serialize_f32_vector(
    vector: Sequence[float],
    *,
    expected_dim: int | None = DEFAULT_EMBEDDING_DIMENSIONS,
) -> bytes:
    """Pack a validated finite real vector as little-endian IEEE 754 float32 bytes."""
    vals = _coerce_finite_floats(vector, expected_dim=expected_dim)
    try:
        return struct.pack(f"<{len(vals)}f", *vals)
    except OverflowError as exc:
        raise ValueError("vector contains value out of IEEE 754 float32 range") from exc


def deserialize_f32_vector(
    blob: bytes | bytearray | memoryview,
    *,
    expected_dim: int | None = DEFAULT_EMBEDDING_DIMENSIONS,
) -> tuple[float, ...]:
    """Unpack little-endian IEEE 754 float32 bytes into a validated tuple of finite floats."""
    _validate_expected_dim(expected_dim)
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise TypeError(
            f"vector blob must be bytes, bytearray, or memoryview, got {type(blob).__name__}"
        )

    raw: bytes | bytearray | memoryview
    if isinstance(blob, memoryview):
        raw = blob.cast("B") if blob.c_contiguous else blob.tobytes()
    else:
        raw = blob

    byte_len = len(raw)
    if byte_len == 0:
        raise ValueError("vector blob must not be empty")
    if byte_len % 4 != 0:
        raise ValueError(f"vector blob byte length must be a multiple of 4, got {byte_len}")

    n = byte_len // 4
    if expected_dim is not None and n != expected_dim:
        raise ValueError(f"Expected vector dimension {expected_dim}, got {n}")

    vals = struct.unpack(f"<{n}f", raw)
    for idx, val in enumerate(vals):
        if not math.isfinite(val):
            raise ValueError(f"deserialized vector element at index {idx} is not finite: {val!r}")
    return vals


def l2_normalize(vector: Sequence[float]) -> tuple[float, ...]:
    """Return L2-normalized tuple of finite floats (all-zero input returns all-zero tuple)."""
    vals = _coerce_finite_floats(vector, expected_dim=None)
    norm = math.hypot(*vals)
    if norm == 0.0:
        return tuple(0.0 for _ in vals)
    return tuple(v / norm for v in vals)


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Return cosine similarity clamped to [-1.0, 1.0] (returns 0.0 if either vector has 0 norm)."""
    va = _coerce_finite_floats(a, expected_dim=None)
    vb = _coerce_finite_floats(b, expected_dim=None)
    if len(va) != len(vb):
        raise ValueError(
            f"cosine_similarity requires equal vector lengths, got {len(va)} and {len(vb)}"
        )
    norm_a = math.hypot(*va)
    norm_b = math.hypot(*vb)
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    sim = math.fsum((x / norm_a) * (y / norm_b) for x, y in zip(va, vb, strict=True))
    return max(-1.0, min(1.0, sim))


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Async structural protocol for local CPU / deterministic mock text embedders."""

    @property
    def model_name(self) -> str: ...

    @property
    def dimensions(self) -> int: ...

    async def embed_texts(self, texts: Sequence[str]) -> list[tuple[float, ...]]: ...

    async def embed_query(self, query: str) -> tuple[float, ...]: ...


class HashMockEmbedder:
    """Deterministic, zero-download, feature-hashed unit-norm embedder for offline tests."""

    def __init__(
        self,
        *,
        dimensions: int = DEFAULT_EMBEDDING_DIMENSIONS,
        model_name: str = "hash-mock-384",
    ) -> None:
        if isinstance(dimensions, bool) or not isinstance(dimensions, int) or dimensions <= 0:
            raise ValueError(f"dimensions must be a positive integer, got {dimensions!r}")
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string")
        self._dimensions = dimensions
        self._model_name = model_name

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def _embed_one(self, text: str) -> tuple[float, ...]:
        if not isinstance(text, str):
            raise TypeError(f"text must be str, got {type(text).__name__}")
        tokens = _TOKEN_RE.findall(text.lower())
        features: list[tuple[str, float]] = []
        if not tokens:
            features.append(("__empty__", _WEIGHT_WORD))
        else:
            for tok in tokens:
                features.append((f"w:{tok}", _WEIGHT_WORD))
                if len(tok) >= 4:
                    for idx in range(len(tok) - 2):
                        features.append((f"c3:{tok[idx : idx + 3]}", _WEIGHT_CHAR3))
            for idx in range(len(tokens) - 1):
                features.append((f"b:{tokens[idx]}_{tokens[idx + 1]}", _WEIGHT_BIGRAM))

        accum = [0.0] * self._dimensions
        for feature, weight in features:
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            h = int.from_bytes(digest, "little")
            sign = 1.0 if (h & 1) == 0 else -1.0
            bucket = (h >> 1) % self._dimensions
            accum[bucket] += sign * weight

        norm = math.hypot(*accum)
        if norm == 0.0:
            return _fallback_unit_vector(f"__empty__:{text}", self._dimensions)
        return tuple(v / norm for v in accum)

    async def embed_texts(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
        if isinstance(texts, (str, bytes, bytearray)):
            raise TypeError("texts must be a sequence of strings, not a bare string or bytes")
        if not texts:
            return []
        return [self._embed_one(text) for text in texts]

    async def embed_query(self, query: str) -> tuple[float, ...]:
        if not isinstance(query, str):
            raise TypeError(f"query must be str, got {type(query).__name__}")
        return (await self.embed_texts([query]))[0]


class FastEmbedProvider:
    """Lazy, CPU-only ONNX `fastembed.TextEmbedding` wrapper (0.00 GiB GPU VRAM)."""

    def __init__(
        self,
        *,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        dimensions: int = DEFAULT_EMBEDDING_DIMENSIONS,
        cache_dir: str | None = None,
        threads: int = 2,
    ) -> None:
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string")
        if isinstance(dimensions, bool) or not isinstance(dimensions, int) or dimensions <= 0:
            raise ValueError(f"dimensions must be a positive integer, got {dimensions!r}")
        if isinstance(threads, bool) or not isinstance(threads, int) or threads <= 0:
            raise ValueError(f"threads must be a positive integer, got {threads!r}")
        if cache_dir is not None and not isinstance(cache_dir, str):
            raise ValueError(f"cache_dir must be str or None, got {type(cache_dir).__name__}")

        self._model_name = model_name
        self._dimensions = dimensions
        self._cache_dir = cache_dir
        self._threads = threads
        self._model: Any | None = None
        self._init_lock = asyncio.Lock()
        self._generation = 0

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def _create_model_sync(self) -> Any:
        from fastembed import TextEmbedding

        return TextEmbedding(
            model_name=self._model_name,
            cache_dir=self._cache_dir,
            threads=self._threads,
            providers=["CPUExecutionProvider"],
            cuda=False,
        )

    async def _ensure_model(self) -> Any:
        model = self._model
        if model is not None:
            return model
        async with self._init_lock:
            model = self._model
            if model is not None:
                return model
            gen = self._generation
            loaded = await asyncio.to_thread(self._create_model_sync)
            if self._generation != gen:
                close_fn = getattr(loaded, "close", None)
                if callable(close_fn):
                    close_fn()
                raise RuntimeError("FastEmbedProvider was closed during initialization")
            self._model = loaded
            return loaded

    def _postprocess_vector(self, raw_vec: Sequence[float], seed_text: str) -> tuple[float, ...]:
        vals = _coerce_finite_floats(raw_vec, expected_dim=self._dimensions)
        norm = math.hypot(*vals)
        if norm == 0.0:
            return _fallback_unit_vector(f"__zero__:{seed_text}", self._dimensions)
        return tuple(v / norm for v in vals)

    def _encode_texts_sync(self, model: Any, texts: list[str]) -> list[tuple[float, ...]]:
        raw_vectors = list(model.embed(texts))
        if len(raw_vectors) != len(texts):
            raise ValueError(
                f"Embedding backend returned {len(raw_vectors)} vectors for {len(texts)} texts"
            )
        return [
            self._postprocess_vector(raw_vec, text)
            for raw_vec, text in zip(raw_vectors, texts, strict=True)
        ]

    def _encode_query_sync(self, model: Any, query: str) -> tuple[float, ...]:
        raw_vectors = list(model.query_embed([query]))
        if len(raw_vectors) != 1:
            raise ValueError(
                f"Embedding backend query_embed returned {len(raw_vectors)} vectors for 1 query"
            )
        return self._postprocess_vector(raw_vectors[0], query)

    async def embed_texts(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
        if isinstance(texts, (str, bytes, bytearray)):
            raise TypeError("texts must be a sequence of strings, not a bare string or bytes")
        text_list = list(texts)
        for idx, item in enumerate(text_list):
            if not isinstance(item, str):
                raise TypeError(f"texts[{idx}] must be str, got {type(item).__name__}")
        if not text_list:
            return []
        model = await self._ensure_model()
        return await asyncio.to_thread(self._encode_texts_sync, model, text_list)

    async def embed_query(self, query: str) -> tuple[float, ...]:
        if not isinstance(query, str):
            raise TypeError(f"query must be str, got {type(query).__name__}")
        model = await self._ensure_model()
        return await asyncio.to_thread(self._encode_query_sync, model, query)

    def close(self) -> None:
        """Release any loaded ONNX embedding model instance."""
        self._generation += 1
        model = self._model
        self._model = None
        if model is not None:
            close_fn = getattr(model, "close", None)
            if callable(close_fn):
                close_fn()


def create_embedding_provider(config: EmbeddingConfig) -> EmbeddingProvider:
    """Create the configured CPU-only ONNX or deterministic mock embedding provider."""
    if config.provider == "mock":
        return HashMockEmbedder(
            dimensions=config.dimensions,
            model_name=config.model_name,
        )
    if config.provider == "fastembed":
        return FastEmbedProvider(
            model_name=config.model_name,
            dimensions=config.dimensions,
            cache_dir=config.cache_dir,
            threads=config.threads,
        )
    raise ValueError(f"Unsupported embedding provider: {config.provider!r}")

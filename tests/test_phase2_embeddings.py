"""Unit tests for Phase 2 Contract C1: CPU Embedding Runtime (`runtime/embeddings.py`)."""

from __future__ import annotations

import asyncio
import math
import sqlite3
import struct
import sys
import threading
import types
from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest
import sqlite_vec

from cat_ai.config import EmbeddingConfig
from cat_ai.runtime.embeddings import (
    DEFAULT_EMBEDDING_DIMENSIONS,
    DEFAULT_EMBEDDING_MODEL,
    EmbeddingProvider,
    FastEmbedProvider,
    HashMockEmbedder,
    cosine_similarity,
    create_embedding_provider,
    deserialize_f32_vector,
    l2_normalize,
    serialize_f32_vector,
)


def _norm(vec: tuple[float, ...]) -> float:
    return math.hypot(*vec)


# ---------------------------------------------------------------------------
# Constants & Vector Helpers (C1.1)
# ---------------------------------------------------------------------------


def test_default_constants() -> None:
    assert DEFAULT_EMBEDDING_MODEL == "BAAI/bge-small-en-v1.5"
    assert DEFAULT_EMBEDDING_DIMENSIONS == 384


def test_serialize_deserialize_f32_round_trip() -> None:
    vec = tuple(math.sin(i * 0.1) for i in range(DEFAULT_EMBEDDING_DIMENSIONS))
    blob = serialize_f32_vector(vec)
    assert isinstance(blob, bytes)
    assert len(blob) == DEFAULT_EMBEDDING_DIMENSIONS * 4

    unpacked = deserialize_f32_vector(blob)
    assert isinstance(unpacked, tuple)
    assert len(unpacked) == DEFAULT_EMBEDDING_DIMENSIONS
    assert all(type(x) is float for x in unpacked)
    for orig, rec in zip(vec, unpacked, strict=True):
        assert math.isclose(orig, rec, rel_tol=1e-6, abs_tol=1e-6)

    # bytearray and memoryview (including sliced view) accepted
    assert deserialize_f32_vector(bytearray(blob)) == unpacked
    assert deserialize_f32_vector(memoryview(blob)) == unpacked

    # Explicit expected_dim and expected_dim=None
    small = [1.0, -2.5, 0.0, 3.25]
    small_blob = serialize_f32_vector(small, expected_dim=4)
    assert small_blob == struct.pack("<4f", *small)
    assert deserialize_f32_vector(small_blob, expected_dim=4) == (1.0, -2.5, 0.0, 3.25)
    assert deserialize_f32_vector(small_blob, expected_dim=None) == (1.0, -2.5, 0.0, 3.25)
    assert serialize_f32_vector(np.array(small, dtype=np.float32), expected_dim=None) == small_blob


@pytest.mark.parametrize(
    "bad_vec,expected_dim",
    [
        ([], None),
        ([], 384),
        ([1.0, 2.0, 3.0], 4),
        ([1.0, 2.0, 3.0], DEFAULT_EMBEDDING_DIMENSIONS),
        ([1.0, float("nan"), 0.0], 3),
        ([1.0, float("inf"), 0.0], 3),
        ([1.0, float("-inf"), 0.0], 3),
        ([True, 0.0, 1.0], 3),
        ([False, 1.0], None),
        (np.array([True, False]), None),
        ([1e308, 0.0], None),
        (["1.0", "2.0"], None),
        ([None, 1.0], None),
        ([1 + 2j, 3.0], None),
        (np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32), None),
    ],
)
def test_serialize_f32_vector_rejects_invalid_inputs(
    bad_vec: Any, expected_dim: int | None
) -> None:
    with pytest.raises(ValueError):
        serialize_f32_vector(bad_vec, expected_dim=expected_dim)


@pytest.mark.parametrize("bad_container", ["1234", b"1234", np.array(1.0, dtype=np.float32)])
def test_serialize_f32_vector_rejects_non_vector_containers(bad_container: Any) -> None:
    with pytest.raises(TypeError):
        serialize_f32_vector(bad_container, expected_dim=None)


def test_serialize_and_deserialize_reject_bad_expected_dim() -> None:
    with pytest.raises(ValueError):
        serialize_f32_vector([1.0], expected_dim=0)
    with pytest.raises(ValueError):
        serialize_f32_vector([1.0], expected_dim=-2)
    with pytest.raises(ValueError):
        serialize_f32_vector([1.0], expected_dim=True)
    with pytest.raises(ValueError):
        deserialize_f32_vector(struct.pack("<1f", 1.0), expected_dim=0)
    with pytest.raises(ValueError):
        deserialize_f32_vector(struct.pack("<1f", 1.0), expected_dim=True)


@pytest.mark.parametrize(
    "bad_blob,expected_dim",
    [
        (b"", None),
        (b"", 384),
        (b"\x00\x01\x02", None),
        (struct.pack("<3f", 1.0, 2.0, 3.0), 4),
        (struct.pack("<2f", 1.0, float("nan")), 2),
        (struct.pack("<2f", 1.0, float("inf")), 2),
        (struct.pack("<2f", 1.0, float("-inf")), 2),
    ],
)
def test_deserialize_f32_vector_rejects_invalid_inputs(
    bad_blob: Any, expected_dim: int | None
) -> None:
    with pytest.raises(ValueError):
        deserialize_f32_vector(bad_blob, expected_dim=expected_dim)


def test_deserialize_f32_vector_rejects_non_bytes_blob() -> None:
    with pytest.raises(TypeError):
        deserialize_f32_vector("not-bytes", expected_dim=None)  # type: ignore[arg-type]


def test_l2_normalize_behavior_and_edge_cases() -> None:
    normed = l2_normalize([3.0, 4.0])
    assert isinstance(normed, tuple)
    assert math.isclose(normed[0], 0.6, rel_tol=1e-12)
    assert math.isclose(normed[1], 0.8, rel_tol=1e-12)
    assert math.isclose(_norm(normed), 1.0, rel_tol=1e-12)

    # Zero vector stays all-zero
    assert l2_normalize([0.0, 0.0, 0.0]) == (0.0, 0.0, 0.0)

    # Extreme magnitudes do not overflow/underflow
    big = l2_normalize([1e200, 1e200])
    assert math.isclose(_norm(big), 1.0, rel_tol=1e-12)
    small = l2_normalize([1e-200, 1e-200])
    assert math.isclose(_norm(small), 1.0, rel_tol=1e-12)

    # Invalid inputs raise ValueError
    for bad in ([], [True, 1.0], [float("nan")], [float("inf")]):
        with pytest.raises(ValueError):
            l2_normalize(bad)


def test_cosine_similarity_behavior_and_edge_cases() -> None:
    assert math.isclose(cosine_similarity([1.0, 2.0], [2.0, 4.0]), 1.0, rel_tol=1e-12)
    assert math.isclose(cosine_similarity([1.0, 0.0], [-1.0, 0.0]), -1.0, rel_tol=1e-12)
    assert math.isclose(cosine_similarity([1.0, 0.0], [0.0, 1.0]), 0.0, abs_tol=1e-12)
    assert cosine_similarity([0.0, 0.0], [1.0, 2.0]) == 0.0
    assert cosine_similarity([1.0, 2.0], [0.0, 0.0]) == 0.0

    # Clamped within [-1.0, 1.0]
    sim = cosine_similarity([0.1, 0.2, 0.3], [0.1, 0.2, 0.3])
    assert -1.0 <= sim <= 1.0

    # Validation errors
    with pytest.raises(ValueError):
        cosine_similarity([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        cosine_similarity([], [])
    with pytest.raises(ValueError):
        cosine_similarity([True, 1.0], [1.0, 1.0])
    with pytest.raises(ValueError):
        cosine_similarity([float("nan"), 1.0], [1.0, 1.0])


# ---------------------------------------------------------------------------
# HashMockEmbedder (C1.2.1)
# ---------------------------------------------------------------------------


async def test_hash_mock_embedder_protocol_determinism_and_unit_norm() -> None:
    embedder = HashMockEmbedder()
    assert isinstance(embedder, EmbeddingProvider)
    assert embedder.model_name == "hash-mock-384"
    assert embedder.dimensions == DEFAULT_EMBEDDING_DIMENSIONS

    assert await embedder.embed_texts([]) == []

    sample = "Alice asked to set the living room thermostat to 70 degrees."
    v1 = await embedder.embed_query(sample)
    v2 = (await embedder.embed_texts([sample]))[0]
    other_instance = HashMockEmbedder()
    v3 = await other_instance.embed_query(sample)

    assert len(v1) == DEFAULT_EMBEDDING_DIMENSIONS
    assert all(type(x) is float for x in v1)
    assert v1 == v2 == v3
    assert math.isclose(_norm(v1), 1.0, rel_tol=1e-9, abs_tol=1e-9)
    assert cosine_similarity(v1, v3) >= 0.9999


@pytest.mark.parametrize(
    "edge_text",
    [
        "",
        "   ",
        "\t\n  \r\n",
        "!!! ... --- ??? @#$%^&*()",
        "日本語のみ",
    ],
)
async def test_hash_mock_embedder_empty_and_punctuation_never_zero(edge_text: str) -> None:
    embedder = HashMockEmbedder()
    vec = await embedder.embed_query(edge_text)
    assert len(vec) == DEFAULT_EMBEDDING_DIMENSIONS
    assert all(math.isfinite(x) for x in vec)
    assert math.isclose(_norm(vec), 1.0, rel_tol=1e-9, abs_tol=1e-9)
    assert any(x != 0.0 for x in vec)


async def test_hash_mock_embedder_tiny_dimensions_never_zero() -> None:
    for dim in (1, 2, 3):
        embedder = HashMockEmbedder(dimensions=dim, model_name=f"hash-mock-{dim}")
        for text in ("", "a b", "alpha beta gamma delta", "hello world test case"):
            vec = await embedder.embed_query(text)
            assert len(vec) == dim
            assert math.isclose(_norm(vec), 1.0, rel_tol=1e-9, abs_tol=1e-9)


async def test_hash_mock_embedder_lexical_similarity_ranking() -> None:
    embedder = HashMockEmbedder()
    query = await embedder.embed_query("living room thermostat temperature 70")
    related = await embedder.embed_query("Set the living room thermostat to 70 degrees")
    morph_related = await embedder.embed_query("thermostats controlling room temperatures")
    unrelated = await embedder.embed_query("quantum superconducting magnet experiment")

    sim_related = cosine_similarity(query, related)
    sim_morph = cosine_similarity(query, morph_related)
    sim_unrelated = cosine_similarity(query, unrelated)

    assert sim_related > 0.4
    assert sim_related > sim_unrelated + 0.3
    assert sim_morph > sim_unrelated


async def test_hash_mock_embedder_sqlite_vec_integration() -> None:
    """Serialized HashMockEmbedder vectors work directly with sqlite-vec cosine KNN."""
    embedder = HashMockEmbedder()
    docs = {
        "thermostat": "Set living room thermostat to 70 degrees",
        "grocery": "Buy oat milk and sourdough bread at the market",
        "empty": "   !!!   ",
    }
    vecs = {k: await embedder.embed_query(v) for k, v in docs.items()}

    conn = sqlite3.connect(":memory:")
    try:
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        conn.enable_load_extension(False)
        conn.execute(
            "CREATE VIRTUAL TABLE items_vec USING vec0("
            "item_id TEXT PRIMARY KEY, embedding float[384] distance_metric=cosine)"
        )
        for item_id, vec in vecs.items():
            conn.execute(
                "INSERT INTO items_vec(item_id, embedding) VALUES (?, ?)",
                (item_id, serialize_f32_vector(vec)),
            )

        q_blob = serialize_f32_vector(await embedder.embed_query("living room thermostat 70"))
        rows = conn.execute(
            "SELECT item_id, distance FROM items_vec WHERE embedding MATCH ? AND k = 3 "
            "ORDER BY distance",
            (q_blob,),
        ).fetchall()
    finally:
        conn.close()

    assert len(rows) == 3
    assert rows[0][0] == "thermostat"
    # None of the distances should be None (non-zero unit-norm invariant for empty input too)
    assert all(dist is not None for _, dist in rows)


async def test_hash_mock_embedder_validation() -> None:
    with pytest.raises(ValueError):
        HashMockEmbedder(dimensions=0)
    with pytest.raises(ValueError):
        HashMockEmbedder(dimensions=True)
    with pytest.raises(ValueError):
        HashMockEmbedder(model_name="   ")

    embedder = HashMockEmbedder()
    with pytest.raises(TypeError):
        await embedder.embed_texts("bare-string-not-allowed")
    with pytest.raises(TypeError):
        await embedder.embed_query(123)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# FastEmbedProvider (C1.2.2 — Strictly Mocked Backend, Zero Downloads)
# ---------------------------------------------------------------------------


def _install_fake_fastembed(
    monkeypatch: pytest.MonkeyPatch,
    fake_cls: type[Any],
) -> None:
    fake_mod = types.ModuleType("fastembed")
    fake_mod.TextEmbedding = fake_cls  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fastembed", fake_mod)


async def test_fastembed_provider_lazy_init_does_not_import_on_construct_or_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Setting sys.modules["fastembed"] = None causes any `import fastembed` to raise
    # ModuleNotFoundError immediately — proving neither __init__ nor embed_texts([]) imports it.
    monkeypatch.setitem(sys.modules, "fastembed", None)

    provider = FastEmbedProvider(
        model_name=DEFAULT_EMBEDDING_MODEL,
        dimensions=DEFAULT_EMBEDDING_DIMENSIONS,
        cache_dir="/tmp/cat-ai-test-cache",
        threads=3,
    )
    assert isinstance(provider, EmbeddingProvider)
    assert provider.model_name == DEFAULT_EMBEDDING_MODEL
    assert provider.dimensions == DEFAULT_EMBEDDING_DIMENSIONS

    assert await provider.embed_texts([]) == []
    provider.close()


async def test_fastembed_provider_enforces_cpu_only_args_and_to_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loop_thread_id = threading.get_ident()
    init_calls: list[dict[str, Any]] = []
    init_threads: list[int] = []
    embed_threads: list[int] = []
    query_threads: list[int] = []
    embed_inputs: list[list[str]] = []
    query_inputs: list[list[str]] = []

    class FakeTextEmbedding:
        def __init__(self, **kwargs: Any) -> None:
            init_calls.append(kwargs)
            init_threads.append(threading.get_ident())

        def embed(self, documents: list[str]) -> Iterator[np.ndarray]:
            embed_inputs.append(list(documents))

            def _gen() -> Iterator[np.ndarray]:
                embed_threads.append(threading.get_ident())
                for idx, _doc in enumerate(documents):
                    arr = np.zeros(4, dtype=np.float32)
                    arr[idx % 4] = 3.0
                    arr[(idx + 1) % 4] = 4.0
                    yield arr

            return _gen()

        def query_embed(self, queries: list[str]) -> Iterator[np.ndarray]:
            query_inputs.append(list(queries))

            def _gen() -> Iterator[np.ndarray]:
                query_threads.append(threading.get_ident())
                for _q in queries:
                    yield np.array([0.0, 3.0, 4.0, 0.0], dtype=np.float32)

            return _gen()

    _install_fake_fastembed(monkeypatch, FakeTextEmbedding)

    provider = FastEmbedProvider(
        model_name="BAAI/bge-small-en-v1.5",
        dimensions=4,
        cache_dir="/tmp/fake-onnx-cache",
        threads=2,
    )
    assert init_calls == []

    doc_vecs = await provider.embed_texts(["first doc", "second doc"])
    q_vec = await provider.embed_query("search query")

    # Verified exact CPU-only constructor kwargs (0.00 GiB GPU VRAM guarantee)
    assert len(init_calls) == 1
    assert init_calls[0] == {
        "model_name": "BAAI/bge-small-en-v1.5",
        "cache_dir": "/tmp/fake-onnx-cache",
        "threads": 2,
        "providers": ["CPUExecutionProvider"],
        "cuda": False,
    }
    assert init_calls[0]["cuda"] is False

    # Verified init, embed generator consumption, and query_embed generator consumption ran off loop
    assert init_threads == [t for t in init_threads if t != loop_thread_id]
    assert embed_threads and all(t != loop_thread_id for t in embed_threads)
    assert query_threads and all(t != loop_thread_id for t in query_threads)

    # Verified proper method delegation
    assert embed_inputs == [["first doc", "second doc"]]
    assert query_inputs == [["search query"]]

    # Verified native Python float tuples & unit-norm postprocessing
    assert len(doc_vecs) == 2
    for vec in (*doc_vecs, q_vec):
        assert isinstance(vec, tuple)
        assert len(vec) == 4
        assert all(type(x) is float for x in vec)
        assert math.isclose(_norm(vec), 1.0, rel_tol=1e-6)
    assert math.isclose(q_vec[1], 0.6, rel_tol=1e-6)
    assert math.isclose(q_vec[2], 0.8, rel_tol=1e-6)


async def test_fastembed_provider_concurrent_lazy_init_runs_once_and_does_not_block_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    init_started = threading.Event()
    allow_init_finish = threading.Event()
    init_count = 0
    init_lock = threading.Lock()

    class SlowInitFakeEmbedding:
        def __init__(self, **kwargs: Any) -> None:
            nonlocal init_count
            with init_lock:
                init_count += 1
            init_started.set()
            assert allow_init_finish.wait(timeout=5.0), "test deadlock waiting to release init"

        def embed(self, documents: list[str]) -> Iterator[np.ndarray]:
            for _ in documents:
                yield np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

        def query_embed(self, queries: list[str]) -> Iterator[np.ndarray]:
            for _ in queries:
                yield np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)

    _install_fake_fastembed(monkeypatch, SlowInitFakeEmbedding)
    provider = FastEmbedProvider(dimensions=4)

    tasks = [
        asyncio.create_task(provider.embed_texts([f"doc-{i}"]))
        for i in range(4)
    ]
    tasks.append(asyncio.create_task(provider.embed_query("concurrent-query")))

    # Wait deterministically until worker thread enters __init__
    await asyncio.to_thread(init_started.wait, 5.0)
    assert init_started.is_set()

    # Prove event loop stays responsive while SlowInitFakeEmbedding.__init__ is blocked
    loop_ticks = 0
    for _ in range(5):
        await asyncio.sleep(0)
        loop_ticks += 1
    assert loop_ticks == 5

    # Release worker thread init and await all 5 concurrent callers
    allow_init_finish.set()
    results = await asyncio.gather(*tasks)

    assert init_count == 1
    assert len(results) == 5
    for res in results[:4]:
        assert isinstance(res, list) and len(res) == 1
        assert res[0] == (1.0, 0.0, 0.0, 0.0)
    assert results[4] == (0.0, 1.0, 0.0, 0.0)


async def test_fastembed_provider_encode_does_not_block_event_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    encode_entered = threading.Event()
    allow_encode_finish = threading.Event()

    class BlockingEncodeFakeEmbedding:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def embed(self, documents: list[str]) -> Iterator[np.ndarray]:
            encode_entered.set()
            assert allow_encode_finish.wait(timeout=5.0)
            for _ in documents:
                yield np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)

        def query_embed(self, queries: list[str]) -> Iterator[np.ndarray]:
            for _ in queries:
                yield np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)

    _install_fake_fastembed(monkeypatch, BlockingEncodeFakeEmbedding)
    provider = FastEmbedProvider(dimensions=4)

    # Warm up model first so only encode blocks
    await provider.embed_query("warmup")

    embed_task = asyncio.create_task(provider.embed_texts(["blocked-doc"]))
    await asyncio.to_thread(encode_entered.wait, 5.0)

    # Concurrent coroutine executes freely on event loop while worker thread is blocked
    event_loop_ran = asyncio.Event()

    async def _probe() -> None:
        event_loop_ran.set()

    await asyncio.create_task(_probe())
    assert event_loop_ran.is_set()

    allow_encode_finish.set()
    vecs = await embed_task
    assert vecs == [(0.0, 0.0, 1.0, 0.0)]


async def test_fastembed_provider_zero_vector_fallback_and_strict_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mode = {"kind": "zero"}

    class EdgeFakeEmbedding:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def embed(self, documents: list[str]) -> Iterator[np.ndarray]:
            if mode["kind"] == "zero":
                for _ in documents:
                    yield np.zeros(4, dtype=np.float32)
            elif mode["kind"] == "bad_dim":
                for _ in documents:
                    yield np.ones(3, dtype=np.float32)
            elif mode["kind"] == "nan":
                for _ in documents:
                    yield np.array([1.0, np.nan, 0.0, 0.0], dtype=np.float32)
            elif mode["kind"] == "inf":
                for _ in documents:
                    yield np.array([1.0, np.inf, 0.0, 0.0], dtype=np.float32)
            elif mode["kind"] == "wrong_count":
                yield np.ones(4, dtype=np.float32)

        def query_embed(self, queries: list[str]) -> Iterator[np.ndarray]:
            if mode["kind"] == "wrong_query_count":
                return iter([])
            return self.embed(queries)

    _install_fake_fastembed(monkeypatch, EdgeFakeEmbedding)
    provider = FastEmbedProvider(dimensions=4)

    # Zero vector from backend falls back to deterministic non-zero unit vector
    v1 = (await provider.embed_texts(["empty"]))[0]
    v2 = (await provider.embed_texts(["empty"]))[0]
    assert v1 == v2
    assert len(v1) == 4
    assert math.isclose(_norm(v1), 1.0, rel_tol=1e-9)
    assert any(x != 0.0 for x in v1)

    for bad_kind in ("bad_dim", "nan", "inf"):
        mode["kind"] = bad_kind
        with pytest.raises(ValueError):
            await provider.embed_texts(["test"])
        with pytest.raises(ValueError):
            await provider.embed_query("test")

    mode["kind"] = "wrong_count"
    with pytest.raises(ValueError):
        await provider.embed_texts(["one", "two"])

    mode["kind"] = "wrong_query_count"
    with pytest.raises(ValueError):
        await provider.embed_query("one")


async def test_fastembed_provider_close_and_close_during_init(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    init_count = 0
    close_count = 0
    init_entered = threading.Event()
    allow_finish = threading.Event()
    block_init = {"enabled": False}

    class ClosableFakeEmbedding:
        def __init__(self, **kwargs: Any) -> None:
            nonlocal init_count
            init_count += 1
            if block_init["enabled"]:
                init_entered.set()
                assert allow_finish.wait(timeout=5.0)

        def embed(self, documents: list[str]) -> Iterator[np.ndarray]:
            for _ in documents:
                yield np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

        def query_embed(self, queries: list[str]) -> Iterator[np.ndarray]:
            for _ in queries:
                yield np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

        def close(self) -> None:
            nonlocal close_count
            close_count += 1

    _install_fake_fastembed(monkeypatch, ClosableFakeEmbedding)
    provider = FastEmbedProvider(dimensions=4)

    # Normal load -> close -> reload cycle
    await provider.embed_query("first")
    assert init_count == 1
    provider.close()
    assert close_count == 1
    await provider.embed_query("second")
    assert init_count == 2
    provider.close()
    assert close_count == 2

    # Close while lazy init is in flight discards stale instance cleanly
    block_init["enabled"] = True
    task = asyncio.create_task(provider.embed_query("racing-close"))
    await asyncio.to_thread(init_entered.wait, 5.0)
    provider.close()
    allow_finish.set()
    with pytest.raises(RuntimeError, match="closed during initialization"):
        await task
    assert close_count == 3


async def test_fastembed_provider_constructor_and_call_validation() -> None:
    with pytest.raises(ValueError):
        FastEmbedProvider(model_name="")
    with pytest.raises(ValueError):
        FastEmbedProvider(dimensions=0)
    with pytest.raises(ValueError):
        FastEmbedProvider(dimensions=True)
    with pytest.raises(ValueError):
        FastEmbedProvider(threads=0)
    with pytest.raises(ValueError):
        FastEmbedProvider(threads=False)
    with pytest.raises(ValueError):
        FastEmbedProvider(cache_dir=123)  # type: ignore[arg-type]

    provider = FastEmbedProvider(dimensions=4)
    with pytest.raises(TypeError):
        await provider.embed_texts("not-a-list")
    with pytest.raises(TypeError):
        await provider.embed_texts([123])  # type: ignore[list-item]
    with pytest.raises(TypeError):
        await provider.embed_query(123)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Factory (C1.2.3)
# ---------------------------------------------------------------------------


def test_create_embedding_provider_factory(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "fastembed", None)

    mock_cfg = EmbeddingConfig(
        provider="mock",
        dimensions=128,
        model_name="custom-mock-128",
    )
    mock_provider = create_embedding_provider(mock_cfg)
    assert isinstance(mock_provider, HashMockEmbedder)
    assert isinstance(mock_provider, EmbeddingProvider)
    assert mock_provider.dimensions == 128
    assert mock_provider.model_name == "custom-mock-128"

    fast_cfg = EmbeddingConfig(
        provider="fastembed",
        dimensions=384,
        model_name=DEFAULT_EMBEDDING_MODEL,
        cache_dir="/tmp/cat-ai-embed-cache",
        threads=4,
    )
    fast_provider = create_embedding_provider(fast_cfg)
    assert isinstance(fast_provider, FastEmbedProvider)
    assert isinstance(fast_provider, EmbeddingProvider)
    assert fast_provider.dimensions == 384
    assert fast_provider.model_name == DEFAULT_EMBEDDING_MODEL

    bad_cfg = EmbeddingConfig.model_construct(
        provider="gpu_unsupported",
        dimensions=384,
        model_name=DEFAULT_EMBEDDING_MODEL,
        cache_dir=None,
        threads=2,
    )
    with pytest.raises(ValueError, match="Unsupported embedding provider"):
        create_embedding_provider(bad_cfg)

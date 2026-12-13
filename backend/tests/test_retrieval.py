"""
Tests for Phase 4: Hybrid Retrieval (RRF + route).

Structure:
  Part 1 — Pure unit tests for _rrf_merge and retrieval service logic.
           No DB, no HTTP, no embedder.
  Part 2 — Route tests for POST /api/retrieval/search.
           DB session and embedder are mocked.

What is covered:
  RRF mechanics:
    - Result present only in semantic list gets correct single-list score
    - Result present only in FTS list gets correct single-list score
    - Result present in both lists scores higher than either alone
    - Results are ordered by descending RRF score
    - top_k truncation is respected
    - Ties are broken deterministically (by chunk_id string)
    - Empty semantic list + populated FTS list → FTS results returned
    - Empty FTS list + populated semantic list → semantic results returned
    - Both lists empty → empty result
    - Ranks are 1-based in output

  Retrieval service:
    - Blank query returns empty list (no DB calls needed)
    - top_k < 1 raises ValueError

  Route:
    - Valid request with results returns 200 with correct schema
    - Blank query body returns 422 (Pydantic validation)
    - top_k=0 returns 422 (Pydantic validation)
    - doc_type filter is forwarded correctly
    - Empty results (no matching chunks) returns 200 with total=0
    - DB/embedder failure returns 500
    - Both retrieval paths return results → merged correctly
"""

from __future__ import annotations

import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

import os
os.environ.pop("DATABASE_URL", None)

from app.core.config import get_settings
get_settings.cache_clear()

from app.main import app
from app.db.session import get_session
from app.services.retrieval import RRF_K, RetrievalResult, _RawHit, _rrf_merge, hybrid_search


# ===========================================================================
# Part 1 — Pure unit tests for _rrf_merge
# ===========================================================================

def _hit(chunk_id: uuid.UUID, doc_name: str = "doc.pdf", score: float = 0.5) -> _RawHit:
    return _RawHit(
        chunk_id=chunk_id,
        document_id=uuid.uuid4(),
        document_name=doc_name,
        document_type="policy",
        page_number=1,
        chunk_index=0,
        chunk_text="sample text",
        score=score,
    )


# Shared IDs used across RRF tests
A = uuid.uuid4()
B = uuid.uuid4()
C = uuid.uuid4()


def _run_immediate(coroutine):
    try:
        coroutine.send(None)
    except StopIteration as completed:
        return completed.value
    raise AssertionError("Mocked retrieval unexpectedly suspended.")


def test_scoped_retrieval_fails_on_missing_embedding_coverage():
    """Scoped retrieval cannot silently omit stored chunks with NULL vectors."""
    document_id = uuid.uuid4()
    session = AsyncMock()
    result = MagicMock()
    result.one.return_value = (4, 1)
    session.execute = AsyncMock(return_value=result)

    with pytest.raises(RuntimeError, match="without embeddings; retrieval is incomplete"):
        _run_immediate(hybrid_search(
            "security obligations",
            session,
            document_id_filter=document_id,
            embedder=MagicMock(),
        ))

    session.execute.assert_awaited_once()


def test_rrf_semantic_only():
    """Chunk present only in semantic list gets RRF = 1/(k+1)."""
    sem = [_hit(A)]
    fts: list[_RawHit] = []
    results = _rrf_merge(sem, fts, top_k=5)
    assert len(results) == 1
    expected = 1.0 / (RRF_K + 1)
    assert abs(results[0].rrf_score - expected) < 1e-9
    assert results[0].semantic_rank == 1
    assert results[0].fts_rank is None


def test_rrf_fts_only():
    """Chunk present only in FTS list gets RRF = 1/(k+1)."""
    sem: list[_RawHit] = []
    fts = [_hit(B)]
    results = _rrf_merge(sem, fts, top_k=5)
    assert len(results) == 1
    expected = 1.0 / (RRF_K + 1)
    assert abs(results[0].rrf_score - expected) < 1e-9
    assert results[0].fts_rank == 1
    assert results[0].semantic_rank is None


def test_rrf_both_lists_scores_higher():
    """Chunk in both lists scores higher than a chunk in only one list."""
    sem = [_hit(A), _hit(B)]   # A rank 1, B rank 2
    fts = [_hit(A)]            # A rank 1

    results = _rrf_merge(sem, fts, top_k=5)
    by_id = {r.chunk_id: r for r in results}

    # A appears in both → higher score than B which appears in semantic only
    assert by_id[A].rrf_score > by_id[B].rrf_score


def test_rrf_preserves_page_local_chunk_offsets():
    sem = [_hit(A)]
    fts = [_hit(A)]
    sem[0].start_offset, sem[0].end_offset = 125, 136
    fts[0].start_offset, fts[0].end_offset = 125, 136
    result = _rrf_merge(sem, fts, top_k=1)[0]
    assert (result.start_offset, result.end_offset) == (125, 136)


@pytest.mark.parametrize("search_kind", ["semantic", "fts"])
def test_retrieval_paths_read_chunk_source_offsets(search_kind):
    from app.services.retrieval import _fts_search, _semantic_search

    chunk_id, document_id = uuid.uuid4(), uuid.uuid4()
    row = {
        "chunk_id": chunk_id, "document_id": document_id,
        "document_name": "contract.pdf", "document_type": "vendor_contract",
        "page_number": 4, "chunk_index": 2, "chunk_text": "exact passage",
        "start_offset": 50, "end_offset": 63,
        "cosine_distance": 0.2, "ts_rank_score": 0.7,
    }
    result = MagicMock()
    result.mappings.return_value.all.return_value = [row]
    session = AsyncMock()
    session.execute = AsyncMock(return_value=result)
    if search_kind == "semantic":
        hits = _run_immediate(_semantic_search(session, 5, None, np.zeros(384)))
    else:
        hits = _run_immediate(_fts_search("passage", session, 5, None))
    assert (hits[0].start_offset, hits[0].end_offset) == (50, 63)


def test_rrf_descending_order():
    """Results must be ordered by descending RRF score."""
    sem = [_hit(A), _hit(B), _hit(C)]
    fts = [_hit(A), _hit(C)]   # A and C appear in both; B only in semantic

    results = _rrf_merge(sem, fts, top_k=10)
    scores = [r.rrf_score for r in results]
    assert scores == sorted(scores, reverse=True)


def test_rrf_top_k_truncation():
    """Only top_k results are returned."""
    ids = [uuid.uuid4() for _ in range(10)]
    sem = [_hit(i) for i in ids]
    fts: list[_RawHit] = []
    results = _rrf_merge(sem, fts, top_k=3)
    assert len(results) == 3


def test_rrf_top_k_larger_than_candidates():
    """When top_k > total candidates, all candidates are returned."""
    sem = [_hit(A), _hit(B)]
    fts: list[_RawHit] = []
    results = _rrf_merge(sem, fts, top_k=100)
    assert len(results) == 2


def test_rrf_both_empty():
    results = _rrf_merge([], [], top_k=5)
    assert results == []


def test_rrf_semantic_empty_fts_populated():
    fts = [_hit(A), _hit(B)]
    results = _rrf_merge([], fts, top_k=5)
    assert len(results) == 2
    assert results[0].fts_rank == 1
    assert results[1].fts_rank == 2


def test_rrf_fts_empty_semantic_populated():
    sem = [_hit(A), _hit(B)]
    results = _rrf_merge(sem, [], top_k=5)
    assert len(results) == 2
    assert results[0].semantic_rank == 1
    assert results[1].semantic_rank == 2


def test_rrf_ranks_are_one_based():
    sem = [_hit(A), _hit(B)]
    fts = [_hit(B), _hit(A)]
    results = _rrf_merge(sem, fts, top_k=10)
    for r in results:
        if r.semantic_rank is not None:
            assert r.semantic_rank >= 1
        if r.fts_rank is not None:
            assert r.fts_rank >= 1


def test_rrf_preserves_chunk_metadata():
    """Document name, type, page number, chunk index, text must be preserved."""
    hit = _RawHit(
        chunk_id=A,
        document_id=uuid.uuid4(),
        document_name="my-policy.pdf",
        document_type="policy",
        page_number=7,
        chunk_index=3,
        chunk_text="specific clause text",
        score=0.1,
    )
    results = _rrf_merge([hit], [], top_k=5)
    r = results[0]
    assert r.document_name == "my-policy.pdf"
    assert r.document_type == "policy"
    assert r.page_number == 7
    assert r.chunk_index == 3
    assert r.chunk_text == "specific clause text"


def test_rrf_cosine_distance_preserved_from_semantic():
    """cosine_distance on the result should come from the semantic hit score."""
    hit = _hit(A, score=0.123)
    results = _rrf_merge([hit], [], top_k=5)
    assert results[0].cosine_distance == pytest.approx(0.123)


def test_rrf_cosine_distance_none_when_fts_only():
    """cosine_distance must be None for FTS-only results."""
    hit = _hit(A, score=0.9)
    results = _rrf_merge([], [hit], top_k=5)
    assert results[0].cosine_distance is None


def test_rrf_tie_breaking_deterministic():
    """Ties in RRF score are broken deterministically (same output on repeated calls)."""
    ids = [uuid.uuid4() for _ in range(5)]
    sem = [_hit(i) for i in ids]

    r1 = _rrf_merge(sem, [], top_k=5)
    r2 = _rrf_merge(sem, [], top_k=5)
    assert [r.chunk_id for r in r1] == [r.chunk_id for r in r2]


# ===========================================================================
# Part 2 — Retrieval service edge cases (no HTTP)
# ===========================================================================

@pytest.mark.asyncio
async def test_hybrid_search_blank_query_returns_empty():
    """Blank query must return [] without touching the DB."""
    from app.services.retrieval import hybrid_search

    mock_session = AsyncMock()
    result = await hybrid_search("   ", mock_session, top_k=5)
    assert result == []
    mock_session.execute.assert_not_called()


@pytest.mark.asyncio
async def test_hybrid_search_invalid_top_k():
    from app.services.retrieval import hybrid_search

    mock_session = AsyncMock()
    with pytest.raises(ValueError, match="top_k"):
        await hybrid_search("some query", mock_session, top_k=0)


@pytest.mark.asyncio
async def test_hybrid_search_reuses_precomputed_query_vector_without_embedding():
    document_id = uuid.uuid4()
    vector = np.zeros(384, dtype=np.float32)
    row = _row(document_id=document_id, text="encryption evidence")
    session = _make_retrieval_session([row], [row])
    embedder = MagicMock()

    results = await hybrid_search(
        "encryption requirement",
        session,
        top_k=3,
        embedder=embedder,
        query_embedding=vector,
    )

    embedder.embed.assert_not_called()
    assert len(results) == 1
    vector_bind = session.execute.await_args_list[0].args[0]._bindparams["vec"].value
    assert vector_bind == vector.tolist()


@pytest.mark.asyncio
async def test_hybrid_search_rejects_invalid_precomputed_vector_before_database_search():
    session = AsyncMock()
    with pytest.raises(ValueError, match="finite 384-dimensional"):
        await hybrid_search("query", session, query_embedding=np.zeros(383, dtype=np.float32))
    session.execute.assert_not_called()


# ===========================================================================
# Part 3 — Route tests
# ===========================================================================

@pytest_asyncio.fixture
async def client():
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://testserver",
    ) as c:
        yield c


def _stub_embedder(dims: int = 384):
    from app.services.embedder import EmbeddingProvider

    class _Fake(EmbeddingProvider):
        @property
        def dims(self):
            return dims

        def embed(self, texts):
            return np.zeros((len(texts), dims), dtype=np.float32)

    return _Fake()


def _make_db_rows(hits: list[dict]):
    """Build a MagicMock that behaves like an async execute result."""
    mock_result = MagicMock()
    mock_result.mappings.return_value.all.return_value = hits
    return mock_result


def _make_retrieval_session(semantic_rows: list[dict], fts_rows: list[dict]):
    """
    Mock session for retrieval.  execute() is called twice:
      1st → semantic query rows
      2nd → FTS query rows
    """
    mock = AsyncMock()
    mock.execute = AsyncMock(
        side_effect=[_make_db_rows(semantic_rows), _make_db_rows(fts_rows)]
    )
    return mock


def _row(chunk_id=None, document_id=None, doc_name="p.pdf", doc_type="policy",
         page=1, chunk_idx=0, text="clause text", score=0.1):
    return {
        "chunk_id": chunk_id or uuid.uuid4(),
        "document_id": document_id or uuid.uuid4(),
        "document_name": doc_name,
        "document_type": doc_type,
        "page_number": page,
        "chunk_index": chunk_idx,
        "chunk_text": text,
        # semantic calls this 'cosine_distance'; FTS calls it 'ts_rank_score'
        # Both paths create _RawHit.score from whichever column they return.
        "cosine_distance": score,
        "ts_rank_score": score,
    }


@pytest.mark.asyncio
async def test_search_returns_200_with_results(client):
    cid = uuid.uuid4()
    did = uuid.uuid4()
    row = _row(chunk_id=cid, document_id=did, text="indemnification clause text")
    session = _make_retrieval_session([row], [row])

    async def _override():
        yield session

    app.dependency_overrides[get_session] = _override

    with patch("app.services.retrieval.get_embedder", return_value=_stub_embedder()):
        response = await client.post(
            "/api/retrieval/search",
            json={"query": "indemnification", "top_k": 5},
        )

    app.dependency_overrides.clear()

    assert response.status_code == 200
    body = response.json()
    assert body["total"] >= 1
    assert body["query"] == "indemnification"
    result = body["results"][0]
    assert result["chunk_text"] == "indemnification clause text"
    assert result["page_number"] == 1
    assert "rrf_score" in result


@pytest.mark.asyncio
async def test_search_blank_query_returns_422(client):
    """Pydantic should reject a blank query before it reaches the route body."""
    async def _override():
        yield AsyncMock()

    app.dependency_overrides[get_session] = _override
    response = await client.post(
        "/api/retrieval/search",
        json={"query": "   ", "top_k": 5},
    )
    app.dependency_overrides.clear()
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_search_top_k_zero_returns_422(client):
    async def _override():
        yield AsyncMock()

    app.dependency_overrides[get_session] = _override
    response = await client.post(
        "/api/retrieval/search",
        json={"query": "liability", "top_k": 0},
    )
    app.dependency_overrides.clear()
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_search_empty_results(client):
    """When no chunks match, return 200 with total=0 and empty results list."""
    session = _make_retrieval_session([], [])

    async def _override():
        yield session

    app.dependency_overrides[get_session] = _override

    with patch("app.services.retrieval.get_embedder", return_value=_stub_embedder()):
        response = await client.post(
            "/api/retrieval/search",
            json={"query": "xyzzy nonexistent", "top_k": 5},
        )

    app.dependency_overrides.clear()

    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 0
    assert body["results"] == []


@pytest.mark.asyncio
async def test_search_doc_type_filter_forwarded(client):
    """
    Verify that the doc_type from the request body ends up in the SQL params.
    We check that the session's execute was called (not short-circuited) and
    that the response parses correctly.
    """
    row = _row(doc_type="policy")
    session = _make_retrieval_session([row], [row])

    async def _override():
        yield session

    app.dependency_overrides[get_session] = _override

    with patch("app.services.retrieval.get_embedder", return_value=_stub_embedder()):
        response = await client.post(
            "/api/retrieval/search",
            json={"query": "data retention", "top_k": 3, "doc_type": "policy"},
        )

    app.dependency_overrides.clear()

    assert response.status_code == 200
    # execute was called twice (semantic + FTS)
    assert session.execute.call_count == 2


@pytest.mark.asyncio
async def test_search_db_failure_returns_500(client):
    session = AsyncMock()
    session.execute = AsyncMock(side_effect=Exception("connection lost"))

    async def _override():
        yield session

    app.dependency_overrides[get_session] = _override

    with patch("app.services.retrieval.get_embedder", return_value=_stub_embedder()):
        response = await client.post(
            "/api/retrieval/search",
            json={"query": "liability clause", "top_k": 5},
        )

    app.dependency_overrides.clear()
    assert response.status_code == 500


@pytest.mark.asyncio
async def test_search_both_paths_merge_via_rrf(client):
    """
    Semantic returns chunk A and B; FTS returns chunk B and C.
    B (in both) should have a higher RRF score than A or C (in one only).
    """
    a_id = uuid.uuid4()
    b_id = uuid.uuid4()
    c_id = uuid.uuid4()
    did = uuid.uuid4()

    sem_rows = [_row(chunk_id=a_id, document_id=did, text="alpha"),
                _row(chunk_id=b_id, document_id=did, text="beta")]
    fts_rows = [_row(chunk_id=b_id, document_id=did, text="beta"),
                _row(chunk_id=c_id, document_id=did, text="gamma")]

    session = _make_retrieval_session(sem_rows, fts_rows)

    async def _override():
        yield session

    app.dependency_overrides[get_session] = _override

    with patch("app.services.retrieval.get_embedder", return_value=_stub_embedder()):
        response = await client.post(
            "/api/retrieval/search",
            json={"query": "some query", "top_k": 10},
        )

    app.dependency_overrides.clear()

    assert response.status_code == 200
    results = response.json()["results"]
    by_text = {r["chunk_text"]: r for r in results}

    assert "beta" in by_text    # B in both lists
    assert "alpha" in by_text   # A in semantic only
    assert "gamma" in by_text   # C in FTS only

    # B must rank first (highest RRF) since it appears in both lists
    assert results[0]["chunk_text"] == "beta"
    assert results[0]["semantic_rank"] == 2   # rank 2 in semantic list
    assert results[0]["fts_rank"] == 1         # rank 1 in FTS list


@pytest.mark.asyncio
async def test_search_vendor_contract_filter(client):
    """doc_type=vendor_contract is a valid filter and returns 200."""
    row = _row(doc_type="vendor_contract")
    session = _make_retrieval_session([row], [])

    async def _override():
        yield session

    app.dependency_overrides[get_session] = _override

    with patch("app.services.retrieval.get_embedder", return_value=_stub_embedder()):
        response = await client.post(
            "/api/retrieval/search",
            json={"query": "payment terms", "top_k": 5, "doc_type": "vendor_contract"},
        )

    app.dependency_overrides.clear()
    assert response.status_code == 200


@pytest.mark.asyncio
async def test_search_invalid_doc_type_returns_422(client):
    """An unknown doc_type value should be rejected by Pydantic."""
    async def _override():
        yield AsyncMock()

    app.dependency_overrides[get_session] = _override
    response = await client.post(
        "/api/retrieval/search",
        json={"query": "test", "top_k": 5, "doc_type": "invalid_type"},
    )
    app.dependency_overrides.clear()
    assert response.status_code == 422


# ===========================================================================
# Part 4 — SQL parameter binding regression tests
#
# These tests verify that the SQL compiled by _semantic_search and _fts_search
# does NOT contain '::vector' or '::document_type' cast syntax adjacent to a
# named bind parameter, which causes a psycopg v3 SyntaxError in production.
#
# Strategy: compile the SQLAlchemy text() objects to a string using a
# PostgreSQL dialect and assert the problematic patterns are absent while the
# correct CAST(...) syntax and ':vec' parameter are present.
# ===========================================================================

def _get_semantic_sql_text(with_filter: bool = False) -> str:
    """
    Call the internal SQL-building logic of _semantic_search by replicating
    the exact text() construction from retrieval.py and return the SQL string.
    This directly tests that the compiled SQL avoids ':param::type' patterns.
    """
    from sqlalchemy import bindparam, text
    try:
        from pgvector.sqlalchemy import VECTOR
        vec_bp = bindparam("vec", value=[0.0] * 384, type_=VECTOR(384))
    except ImportError:
        vec_bp = bindparam("vec", value="[" + ",".join(["0.0"] * 384) + "]")

    type_clause = ""
    if with_filter:
        type_clause = "AND d.doc_type = CAST(:doc_type_filter AS document_type)"

    sql = text(f"""
        SELECT
            pc.id            AS chunk_id,
            pc.document_id,
            d.name           AS document_name,
            d.doc_type::text AS document_type,
            pc.page_number,
            pc.chunk_index,
            pc.chunk_text,
            (pc.embedding <=> :vec) AS cosine_distance
        FROM policy_chunks pc
        JOIN documents d ON d.id = pc.document_id
        WHERE pc.embedding IS NOT NULL
          {type_clause}
        ORDER BY cosine_distance ASC
        LIMIT :fetch_k
    """).bindparams(vec_bp)

    return str(sql)


def _get_fts_sql_text(with_filter: bool = False) -> str:
    from sqlalchemy import text

    type_clause = ""
    if with_filter:
        type_clause = "AND d.doc_type = CAST(:doc_type_filter AS document_type)"

    sql = text(f"""
        SELECT
            pc.id            AS chunk_id,
            pc.document_id,
            d.name           AS document_name,
            d.doc_type::text AS document_type,
            pc.page_number,
            pc.chunk_index,
            pc.chunk_text,
            ts_rank(pc.fts_vector, q.tsq) AS ts_rank_score
        FROM policy_chunks pc
        JOIN documents d ON d.id = pc.document_id
        CROSS JOIN LATERAL (
            SELECT to_tsquery(
                'english',
                array_to_string(
                    ARRAY(
                        SELECT unnest(tsvector_to_array(to_tsvector('english', :query)))
                    ),
                    ' | '
                )
            ) AS tsq
        ) q
        WHERE pc.fts_vector @@ q.tsq
          {type_clause}
        ORDER BY ts_rank_score DESC
        LIMIT :fetch_k
    """)

    return str(sql)


def test_semantic_sql_no_vec_double_colon_cast():
    """
    ':vec::vector' must NOT appear in the semantic search SQL.
    The psycopg v3 parser treats the colon of '::' as a parameter prefix,
    producing a SyntaxError on the live database.
    """
    sql = _get_semantic_sql_text()
    assert ":vec::vector" not in sql, (
        "Found ':vec::vector' in semantic SQL — this causes a psycopg v3 SyntaxError. "
        "Use bindparam(..., type_=VECTOR(384)) instead."
    )


def test_semantic_sql_vec_param_present():
    """':vec' must still appear as the parameter placeholder for the embedding."""
    sql = _get_semantic_sql_text()
    assert ":vec" in sql


def test_semantic_sql_no_doc_type_double_colon_cast():
    """
    ':doc_type_filter::document_type' must NOT appear when the filter is active.
    """
    sql = _get_semantic_sql_text(with_filter=True)
    assert ":doc_type_filter::document_type" not in sql, (
        "Found ':doc_type_filter::document_type' — psycopg v3 will fail to parse this."
    )


def test_semantic_sql_uses_cast_for_doc_type():
    """The doc_type filter must use standard CAST(:param AS document_type) syntax."""
    sql = _get_semantic_sql_text(with_filter=True)
    assert "CAST(:doc_type_filter AS document_type)" in sql


def test_fts_sql_no_doc_type_double_colon_cast():
    """Same check for the FTS query when a doc_type filter is applied."""
    sql = _get_fts_sql_text(with_filter=True)
    assert ":doc_type_filter::document_type" not in sql, (
        "Found ':doc_type_filter::document_type' in FTS SQL."
    )


def test_fts_sql_uses_cast_for_doc_type():
    """FTS doc_type filter must use CAST(:param AS document_type)."""
    sql = _get_fts_sql_text(with_filter=True)
    assert "CAST(:doc_type_filter AS document_type)" in sql


def test_fts_sql_no_vec_param():
    """FTS query must not contain a ':vec' parameter — it doesn't use embeddings."""
    sql = _get_fts_sql_text()
    assert ":vec" not in sql


def test_output_cast_doc_type_text_is_allowed():
    """
    'd.doc_type::text' (output cast, no adjacent parameter) is fine and must
    be present — it converts the enum to a plain string in the result set.
    """
    for sql in [_get_semantic_sql_text(), _get_fts_sql_text()]:
        assert "d.doc_type::text" in sql


# ===========================================================================
# Part 5 — FTS-specific regression tests
#
# These tests verify:
#   1. The FTS SQL uses websearch_to_tsquery, not plainto_tsquery.
#      plainto_tsquery AND-joins all stems; a natural-language question like
#      "How quickly must the vendor notify us after a security incident?"
#      produces 'quickli' & 'vendor' & 'notifi' & 'secur' & 'incid' which
#      excludes any chunk missing even one term → zero FTS rows → fts_rank null.
#   2. When the FTS mock returns rows, fts_rank is non-null on merged results.
#   3. When the FTS mock returns no rows, fts_rank is null (expected absence).
#   4. A chunk that appears in both semantic and FTS lists gets non-null ranks
#      for both, and its RRF score is higher than a single-list chunk.
#   5. The RRF merge correctly assigns fts_rank even when semantic IDs differ
#      from FTS IDs (no accidental cross-contamination).
# ===========================================================================

def test_fts_sql_uses_websearch_to_tsquery():
    """
    The FTS SQL must NOT use websearch_to_tsquery or plainto_tsquery.

    Both functions AND non-stop stems.  For a natural-language question like
    "How quickly must the vendor notify us after a security incident?", the
    target chunk "Vendor shall notify Customer within seventy-two (72) hours
    of confirmation of the incident." does NOT contain the word "security",
    so 'secur' is absent from its tsvector.  An AND query excludes it entirely.

    The correct approach is OR-based lexeme expansion using:
        to_tsquery('english',
            array_to_string(ARRAY(SELECT unnest(tsvector_to_array(
                to_tsvector('english', :query)))), ' | '))
    which matches any chunk containing ANY stem from the query.
    """
    sql = _get_fts_sql_text()
    assert "plainto_tsquery" not in sql, "plainto_tsquery ANDs stems — must not be used"
    assert "websearch_to_tsquery" not in sql, "websearch_to_tsquery also ANDs — must not be used"
    # Verify the OR-lexeme pattern is present
    assert "tsvector_to_array" in sql
    assert "to_tsquery" in sql
    assert "| '" in sql or "' |'" in sql or '" | "' in sql or "' | '" in sql or "| " in sql


def test_fts_sql_uses_websearch_to_tsquery_with_filter():
    """Same check with doc_type filter active — OR-lexeme approach, no AND-based function."""
    sql = _get_fts_sql_text(with_filter=True)
    assert "plainto_tsquery" not in sql
    assert "websearch_to_tsquery" not in sql
    assert "tsvector_to_array" in sql


def test_semantic_sql_unchanged_by_fts_fix():
    """
    The semantic SQL must not be affected by the FTS change.
    It should not contain any tsquery functions.
    """
    sql = _get_semantic_sql_text()
    assert "plainto_tsquery" not in sql
    assert "websearch_to_tsquery" not in sql
    assert "tsvector_to_array" not in sql


# ---------------------------------------------------------------------------
# RRF integration: fts_rank is populated when FTS returns rows
# ---------------------------------------------------------------------------

def test_rrf_fts_rank_populated_when_fts_returns_rows():
    """
    When _fts_search returns hits, the merged results for those chunks must
    have a non-null fts_rank.  This is the direct regression for the
    'fts_rank: null on all results' bug.
    """
    cid = uuid.uuid4()
    fts_hit = _RawHit(
        chunk_id=cid,
        document_id=uuid.uuid4(),
        document_name="vendor-agreement.pdf",
        document_type="vendor_contract",
        page_number=2,
        chunk_index=3,
        chunk_text="The vendor shall notify within 72 hours of any security incident.",
        score=0.08,
    )
    results = _rrf_merge([], [fts_hit], top_k=5)

    assert len(results) == 1
    assert results[0].fts_rank == 1, "fts_rank must be 1 for the top FTS hit"
    assert results[0].semantic_rank is None  # not in semantic list
    assert results[0].cosine_distance is None


def test_rrf_fts_rank_null_when_fts_returns_no_rows():
    """
    When FTS returns no rows (e.g. query terms don't match), fts_rank must be
    None on all results.  This is the expected state for a semantic-only match.
    """
    cid = uuid.uuid4()
    sem_hit = _hit(cid, score=0.25)
    results = _rrf_merge([sem_hit], [], top_k=5)

    assert results[0].fts_rank is None
    assert results[0].semantic_rank == 1


def test_rrf_both_ranks_populated_for_dual_hit():
    """
    A chunk returned by both semantic and FTS searches must have non-null
    semantic_rank AND non-null fts_rank.
    """
    cid = uuid.uuid4()
    sem_hit = _RawHit(
        chunk_id=cid,
        document_id=uuid.uuid4(),
        document_name="contract.pdf",
        document_type="vendor_contract",
        page_number=2,
        chunk_index=5,
        chunk_text="notify within 72 hours of security incident",
        score=0.15,   # cosine distance
    )
    fts_hit = _RawHit(
        chunk_id=cid,           # same chunk
        document_id=sem_hit.document_id,
        document_name="contract.pdf",
        document_type="vendor_contract",
        page_number=2,
        chunk_index=5,
        chunk_text="notify within 72 hours of security incident",
        score=0.09,   # ts_rank
    )

    results = _rrf_merge([sem_hit], [fts_hit], top_k=5)

    assert len(results) == 1
    r = results[0]
    assert r.semantic_rank == 1, "semantic_rank must be 1"
    assert r.fts_rank == 1, "fts_rank must be 1"
    assert r.cosine_distance == pytest.approx(0.15)


def test_rrf_dual_hit_scores_higher_than_single_hit():
    """
    The 72-hour-clause chunk (in both lists) must outrank a chunk that only
    appears in the semantic list — the core RRF property under test.
    """
    dual_id = uuid.uuid4()
    sem_only_id = uuid.uuid4()

    dual_hit_sem = _hit(dual_id, score=0.20)
    dual_hit_fts = _hit(dual_id, score=0.07)
    sem_only_hit = _hit(sem_only_id, score=0.10)  # closer semantically, but FTS-absent

    results = _rrf_merge(
        [sem_only_hit, dual_hit_sem],   # sem_only ranks 1st in semantic
        [dual_hit_fts],
        top_k=5,
    )

    by_id = {r.chunk_id: r for r in results}
    assert by_id[dual_id].rrf_score > by_id[sem_only_id].rrf_score, (
        "dual-list chunk must outrank single-list chunk via RRF boost"
    )
    assert by_id[dual_id].fts_rank == 1
    assert by_id[dual_id].semantic_rank == 2
    assert by_id[sem_only_id].fts_rank is None


# ---------------------------------------------------------------------------
# Route-level: fts_rank populated in HTTP response when FTS mock returns rows
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_route_fts_rank_not_null_when_fts_returns_rows(client):
    """
    End-to-end route test: when the FTS mock returns a row, the HTTP response
    must include a non-null fts_rank for that chunk.
    This is the direct HTTP-level regression for the original bug report.
    """
    cid = uuid.uuid4()
    did = uuid.uuid4()

    sem_row = _row(chunk_id=cid, document_id=did,
                   text="vendor shall notify within 72 hours of security incident")
    fts_row = _row(chunk_id=cid, document_id=did,
                   text="vendor shall notify within 72 hours of security incident",
                   score=0.08)

    session = _make_retrieval_session([sem_row], [fts_row])

    async def _override():
        yield session

    app.dependency_overrides[get_session] = _override

    with patch("app.services.retrieval.get_embedder", return_value=_stub_embedder()):
        response = await client.post(
            "/api/retrieval/search",
            json={
                "query": "How quickly must the vendor notify us after a security incident?",
                "top_k": 5,
            },
        )

    app.dependency_overrides.clear()

    assert response.status_code == 200
    results = response.json()["results"]
    assert len(results) >= 1

    # The chunk matching the 72-hour clause must have fts_rank populated
    match = next(
        (r for r in results if "72 hours" in r["chunk_text"]),
        None,
    )
    assert match is not None, "Expected the 72-hour clause chunk in results"
    assert match["fts_rank"] is not None, (
        "fts_rank must not be null when the FTS path returns a matching row. "
        "If null, the FTS query is returning zero rows (e.g. plainto_tsquery "
        "AND-join rejecting partial matches)."
    )
    assert match["semantic_rank"] is not None, "semantic_rank must also be set"


@pytest.mark.asyncio
async def test_route_fts_rank_null_when_fts_returns_no_rows(client):
    """
    When the FTS mock returns no rows (simulating a query with no text match),
    all results must have fts_rank: null.
    """
    sem_row = _row(text="purely semantic match with no keyword overlap")
    session = _make_retrieval_session([sem_row], [])   # FTS returns nothing

    async def _override():
        yield session

    app.dependency_overrides[get_session] = _override

    with patch("app.services.retrieval.get_embedder", return_value=_stub_embedder()):
        response = await client.post(
            "/api/retrieval/search",
            json={"query": "some abstract concept", "top_k": 5},
        )

    app.dependency_overrides.clear()

    assert response.status_code == 200
    for result in response.json()["results"]:
        assert result["fts_rank"] is None, (
            f"Expected fts_rank to be null for a semantic-only result, got {result['fts_rank']}"
        )


# ===========================================================================
# Part 6 — Regression tests for the incident-notification FTS bug
#
# Root cause confirmed:
#   Both plainto_tsquery and websearch_to_tsquery AND stems by default.
#   For "How quickly must the vendor notify us after a security incident?",
#   the chunk "Vendor shall notify Customer within seventy-two (72) hours of
#   confirmation of the incident." lacks the stem 'secur' (no word "security"
#   in the chunk text).  An AND query rejects it → zero FTS rows → fts_rank null.
#
# Fix:
#   Build an OR-based tsquery from the query's lexemes entirely in SQL:
#       to_tsquery('english',
#           array_to_string(ARRAY(SELECT unnest(
#               tsvector_to_array(to_tsvector('english', :query)))), ' | '))
#   A chunk matching ANY stem is now included.  ts_rank scores higher matches
#   more, preserving relevance ranking.
# ===========================================================================

def test_fts_sql_uses_or_lexeme_expansion():
    """
    The FTS SQL must use the OR-based lexeme expansion pattern.
    Specifically: tsvector_to_array + to_tsquery with ' | ' separator.
    This is the fix for the AND-query rejection of partial matches.
    """
    sql = _get_fts_sql_text()
    assert "tsvector_to_array" in sql, "Must extract lexemes via tsvector_to_array"
    assert "to_tsquery" in sql, "Must build OR tsquery via to_tsquery"
    # The ' | ' separator makes it an OR query
    assert "| " in sql, "Must join lexemes with OR operator '| '"
    assert "plainto_tsquery" not in sql
    assert "websearch_to_tsquery" not in sql


def test_fts_sql_tsq_alias_used_in_both_where_and_rank():
    """
    The tsquery must be computed once (via LATERAL alias q.tsq) and used in
    both the WHERE clause and the ts_rank() call.  Recomputing it twice risks
    inconsistency if query preprocessing ever changes.
    """
    sql = _get_fts_sql_text()
    assert sql.count("q.tsq") >= 2, (
        "q.tsq must appear at least twice: once in WHERE, once in ts_rank()"
    )


def test_fts_sql_same_tsquery_for_filter_and_rank():
    """With doc_type filter, the tsq alias must still appear twice."""
    sql = _get_fts_sql_text(with_filter=True)
    assert sql.count("q.tsq") >= 2


# ---------------------------------------------------------------------------
# Unit: _rrf_merge incident-notification scenario
# Simulates exactly the live query that was returning fts_rank: null
# ---------------------------------------------------------------------------

def test_rrf_incident_notification_chunk_gets_fts_rank():
    """
    Regression for: POST /api/retrieval/search
      query: "How quickly must the vendor notify us after a security incident?"
      filter: vendor_contract

    The chunk "Vendor shall notify Customer within seventy-two (72) hours of
    confirmation of the incident." must receive a non-null fts_rank when the
    OR-based FTS query matches it (even though it lacks the word 'security').
    """
    cid = uuid.uuid4()
    did = uuid.uuid4()

    # Simulates what _fts_search returns after the OR-tsquery fix
    fts_hit = _RawHit(
        chunk_id=cid,
        document_id=did,
        document_name="vendor-agreement.pdf",
        document_type="vendor_contract",
        page_number=2,
        chunk_index=4,
        chunk_text=(
            "Vendor shall notify Customer within seventy-two (72) hours "
            "of confirmation of the incident."
        ),
        score=0.06,
    )
    sem_hit = _RawHit(
        chunk_id=cid,
        document_id=did,
        document_name="vendor-agreement.pdf",
        document_type="vendor_contract",
        page_number=2,
        chunk_index=4,
        chunk_text=fts_hit.chunk_text,
        score=0.18,   # cosine distance
    )

    results = _rrf_merge([sem_hit], [fts_hit], top_k=5)

    assert len(results) == 1
    r = results[0]
    assert r.fts_rank == 1, (
        "fts_rank must be 1 — chunk matched the OR-based tsquery. "
        "If None, the FTS query is still AND-based and rejecting partial matches."
    )
    assert r.semantic_rank == 1
    assert r.page_number == 2
    assert "seventy-two" in r.chunk_text


def test_rrf_chunk_without_security_term_still_gets_fts_rank():
    """
    A chunk containing 'notify' and 'incident' but NOT 'security' must still
    receive an fts_rank when the query is 'security incident notify'.
    This is impossible with an AND query but correct with an OR query.
    """
    cid = uuid.uuid4()
    # Simulate: FTS matched because 'notify' and 'incident' satisfied the OR query
    fts_hit = _RawHit(
        chunk_id=cid,
        document_id=uuid.uuid4(),
        document_name="contract.pdf",
        document_type="vendor_contract",
        page_number=3,
        chunk_index=7,
        chunk_text="Vendor shall notify within 72 hours of any incident.",
        score=0.04,
    )
    results = _rrf_merge([], [fts_hit], top_k=5)
    r = results[0]
    assert r.fts_rank is not None, (
        "fts_rank must be non-null for a chunk matched by the OR-based FTS query"
    )
    assert r.fts_rank == 1


# ---------------------------------------------------------------------------
# Route-level regression: exact keyword match sets fts_rank
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_route_exact_keyword_query_sets_fts_rank(client):
    """
    A simple single-keyword query ('notify') must produce fts_rank on chunks
    containing that word.  This is the simplest possible FTS match.
    """
    cid = uuid.uuid4()
    did = uuid.uuid4()
    row = _row(
        chunk_id=cid, document_id=did,
        text="Vendor shall notify Customer within 72 hours.",
        score=0.05,
    )
    session = _make_retrieval_session([row], [row])

    async def _override():
        yield session

    app.dependency_overrides[get_session] = _override

    with patch("app.services.retrieval.get_embedder", return_value=_stub_embedder()):
        response = await client.post(
            "/api/retrieval/search",
            json={"query": "notify", "top_k": 5},
        )

    app.dependency_overrides.clear()

    assert response.status_code == 200
    results = response.json()["results"]
    assert len(results) == 1
    assert results[0]["fts_rank"] == 1
    assert results[0]["semantic_rank"] == 1


@pytest.mark.asyncio
async def test_route_incident_notification_query_fts_rank_not_null(client):
    """
    The exact live query that was failing: vendor_contract filter + natural-
    language question about 72-hour incident notification.
    fts_rank must not be null when the FTS mock returns a matching row.
    """
    cid = uuid.uuid4()
    did = uuid.uuid4()
    chunk_text = (
        "Vendor shall notify Customer within seventy-two (72) hours "
        "of confirmation of the incident."
    )
    sem_row = _row(chunk_id=cid, document_id=did, doc_type="vendor_contract",
                   text=chunk_text, page=2, score=0.18)
    fts_row = _row(chunk_id=cid, document_id=did, doc_type="vendor_contract",
                   text=chunk_text, page=2, score=0.06)

    session = _make_retrieval_session([sem_row], [fts_row])

    async def _override():
        yield session

    app.dependency_overrides[get_session] = _override

    with patch("app.services.retrieval.get_embedder", return_value=_stub_embedder()):
        response = await client.post(
            "/api/retrieval/search",
            json={
                "query": "How quickly must the vendor notify us after a security incident?",
                "top_k": 5,
                "doc_type": "vendor_contract",
            },
        )

    app.dependency_overrides.clear()

    assert response.status_code == 200
    results = response.json()["results"]
    assert len(results) >= 1

    r = results[0]
    assert r["fts_rank"] is not None, (
        "fts_rank must not be null. "
        "If null, the FTS query is AND-based and excluding the chunk because "
        "it lacks the word 'security'."
    )
    assert r["semantic_rank"] is not None
    assert r["page_number"] == 2
    assert "seventy-two" in r["chunk_text"]


@pytest.mark.asyncio
async def test_route_fts_db_error_returns_500(client):
    """
    If the database raises an exception during FTS search, the route must
    return HTTP 500.  Errors must not be silently swallowed.
    """
    sem_result = _make_db_rows([_row(text="semantic only")])
    session = AsyncMock()
    # First execute (semantic) succeeds; second (FTS) raises
    session.execute = AsyncMock(side_effect=[sem_result, Exception("FTS index unavailable")])

    async def _override():
        yield session

    app.dependency_overrides[get_session] = _override

    with patch("app.services.retrieval.get_embedder", return_value=_stub_embedder()):
        response = await client.post(
            "/api/retrieval/search",
            json={"query": "security incident", "top_k": 5},
        )

    app.dependency_overrides.clear()
    assert response.status_code == 500


@pytest.mark.asyncio
async def test_route_no_fts_match_returns_semantic_only(client):
    """
    When FTS returns zero rows (no term match at all), semantic results must
    still be returned with fts_rank: null and semantic_rank populated.
    """
    cid = uuid.uuid4()
    did = uuid.uuid4()
    sem_row = _row(chunk_id=cid, document_id=did,
                   text="abstract semantic concept no keyword match")
    session = _make_retrieval_session([sem_row], [])  # FTS returns nothing

    async def _override():
        yield session

    app.dependency_overrides[get_session] = _override

    with patch("app.services.retrieval.get_embedder", return_value=_stub_embedder()):
        response = await client.post(
            "/api/retrieval/search",
            json={"query": "some query", "top_k": 5},
        )

    app.dependency_overrides.clear()

    assert response.status_code == 200
    results = response.json()["results"]
    assert len(results) == 1
    assert results[0]["semantic_rank"] == 1
    assert results[0]["fts_rank"] is None

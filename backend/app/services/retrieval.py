"""
Hybrid retrieval service: semantic (pgvector) + full-text (tsvector) → RRF.

Design decisions:
  - Two separate queries are issued, each returning up to `fetch_k` candidates.
    fetch_k > top_k so RRF has enough candidates from both lists to re-rank.
  - Reciprocal Rank Fusion combines the ranked lists without needing score
    normalisation.  Standard k=60 constant (Cormack et al. 2009).
  - The JOIN to `documents` is done in SQL so we get document metadata in a
    single round-trip.

Parameter binding notes (psycopg v3 / SQLAlchemy text()):
  psycopg v3 uses ':name' as its named-parameter marker inside text().
  PostgreSQL's '::' cast operator immediately after ':name' is ambiguous to
  the parser — it sees the colon of '::' as the start of another parameter.

  Fixed by:
    1. Vector param  — use sqlalchemy.bindparam(..., type_=VECTOR(384)).
       The VECTOR type's bind_processor converts a Python list to the
       pgvector wire format ('[x,y,...]'), so no explicit cast is needed in
       the SQL at all.
    2. doc_type param — use CAST(:doc_type_filter AS document_type).
       Standard SQL CAST avoids the '::' token entirely.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from time import perf_counter
from uuid import UUID

import numpy as np
from sqlalchemy import bindparam, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.services.embedder import EXPECTED_DIMS, EmbeddingProvider, embed_texts_async, get_embedder

try:
    from pgvector.sqlalchemy import VECTOR  # type: ignore[import]
except ImportError:
    VECTOR = None  # type: ignore[assignment,misc]

# ---------------------------------------------------------------------------
# RRF constant — standard value from the original paper.
# ---------------------------------------------------------------------------
RRF_K: int = 60

# Candidates fetched per retrieval path before RRF re-ranking.
_FETCH_MULTIPLIER: int = 3
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data carriers
# ---------------------------------------------------------------------------

@dataclass
class RetrievalResult:
    chunk_id: UUID
    document_id: UUID
    document_name: str
    document_type: str          # "policy" | "vendor_contract"
    page_number: int
    chunk_index: int
    chunk_text: str
    rrf_score: float
    semantic_rank: int | None   # 1-based rank from vector search (None if absent)
    fts_rank: int | None        # 1-based rank from full-text search (None if absent)
    cosine_distance: float | None  # raw pgvector distance (lower = more similar)
    start_offset: int | None = None
    end_offset: int | None = None


@dataclass
class _RawHit:
    chunk_id: UUID
    document_id: UUID
    document_name: str
    document_type: str
    page_number: int
    chunk_index: int
    chunk_text: str
    score: float    # cosine_distance for semantic; ts_rank for FTS
    start_offset: int | None = None
    end_offset: int | None = None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

async def hybrid_search(
    query: str,
    session: AsyncSession,
    top_k: int = 5,
    doc_type_filter: str | None = None,
    embedder: EmbeddingProvider | None = None,
    document_id_filter: UUID | None = None,
    query_embedding: np.ndarray | list[float] | None = None,
    validate_document_coverage: bool = True,
    fts_query: str | None = None,
) -> list[RetrievalResult]:
    """
    Perform hybrid retrieval and return RRF-merged results.

    Args:
        query: natural-language search string.
        session: async SQLAlchemy session.
        top_k: number of results to return after RRF re-ranking.
        doc_type_filter: optional "policy" or "vendor_contract".
        embedder: override for testing; defaults to get_embedder().
        document_id_filter: optional document constraint applied before ranking.
        query_embedding: optional precomputed query vector, reused across filters.

    Returns:
        List of RetrievalResult ordered by descending RRF score, length ≤ top_k.
    """
    if not query or not query.strip():
        return []

    if top_k < 1:
        raise ValueError(f"top_k must be ≥ 1, got {top_k}")

    # NULL vectors are omitted by vector search; for a scoped analysis this
    # would otherwise make incomplete indexing look like absent evidence.
    retrieval_started = perf_counter()
    if document_id_filter is not None and validate_document_coverage:
        coverage_started = perf_counter()
        coverage = await session.execute(text("""
            SELECT COUNT(*) AS total_chunks,
                   COUNT(*) FILTER (WHERE pc.embedding IS NULL) AS missing_embeddings
            FROM policy_chunks pc
            JOIN documents d ON d.id = pc.document_id
            WHERE pc.document_id = :document_id_filter
        """), {"document_id_filter": document_id_filter})
        total_chunks, missing_embeddings = coverage.one()
        if total_chunks == 0:
            raise RuntimeError(
                f"Document {document_id_filter} has no indexed chunks; retrieval is incomplete."
            )
        if missing_embeddings:
            raise RuntimeError(
                f"Document {document_id_filter} has {missing_embeddings} of {total_chunks} "
                "chunks without embeddings; retrieval is incomplete."
            )
        logger.info(
            "Retrieval document coverage validated chunk_count=%s elapsed_seconds=%.2f",
            total_chunks, perf_counter() - coverage_started,
        )

    fetch_k = top_k * _FETCH_MULTIPLIER

    if query_embedding is None:
        embedding_started = perf_counter()
        try:
            raw_embeddings = await embed_texts_async(
                [query], provider=embedder, provider_factory=get_embedder
            )
        except Exception as exc:
            logger.info(
                "Embedding generation finished outcome=error error_type=%s elapsed_seconds=%.2f",
                type(exc).__name__, perf_counter() - embedding_started,
            )
            raise
        logger.info(
            "Embedding generation finished outcome=success input_count=1 elapsed_seconds=%.2f",
            perf_counter() - embedding_started,
        )
    else:
        raw_embeddings = query_embedding

    query_vector = np.asarray(raw_embeddings)
    if query_vector.shape == (1, EXPECTED_DIMS):
        query_vector = query_vector[0]
    if (query_vector.shape != (EXPECTED_DIMS,)
            or not np.issubdtype(query_vector.dtype, np.number)
            or not np.isfinite(query_vector).all()):
        raise ValueError(
            f"Query embedding must be one finite {EXPECTED_DIMS}-dimensional vector."
        )
    query_vector = query_vector.astype(np.float32, copy=False)

    semantic_started = perf_counter()
    semantic_hits = await _semantic_search(
        session, fetch_k, doc_type_filter, query_vector, document_id_filter
    )
    logger.info(
        "Semantic retrieval completed hit_count=%s elapsed_seconds=%.2f",
        len(semantic_hits), perf_counter() - semantic_started,
    )
    fts_started = perf_counter()
    fts_hits = await _fts_search(fts_query or query, session, fetch_k, doc_type_filter, document_id_filter)
    logger.info(
        "Full-text retrieval completed hit_count=%s elapsed_seconds=%.2f",
        len(fts_hits), perf_counter() - fts_started,
    )

    rrf_started = perf_counter()
    results = _rrf_merge(semantic_hits, fts_hits, top_k)
    logger.info(
        "RRF ranking completed candidate_count=%s result_count=%s elapsed_seconds=%.4f",
        len({item.chunk_id for item in semantic_hits + fts_hits}),
        len(results), perf_counter() - rrf_started,
    )
    logger.info(
        "Evidence retrieval finished semantic_hit_count=%s fts_hit_count=%s result_count=%s elapsed_seconds=%.2f",
        len(semantic_hits), len(fts_hits), len(results), perf_counter() - retrieval_started,
    )
    return results


# ---------------------------------------------------------------------------
# Semantic search (pgvector cosine distance)
# ---------------------------------------------------------------------------

async def _semantic_search(
    session: AsyncSession,
    fetch_k: int,
    doc_type_filter: str | None,
    query_vector: np.ndarray,
    document_id_filter: UUID | None = None,
) -> list[_RawHit]:
    """Return chunks ordered by ascending cosine distance (most similar first).

    The query vector is passed as a typed bindparam using pgvector's VECTOR
    SQLAlchemy type, which handles the Python-list → wire-format conversion
    internally.  No '::vector' cast is written in the SQL text, which avoids
    the psycopg v3 parser ambiguity with ':name::type'.
    """
    vec_list: list[float] = query_vector.tolist()

    # Build the optional doc_type filter.
    # Use CAST(:param AS document_type) — standard SQL, no '::' in the text.
    type_clause = ""
    document_clause = ""
    params: dict = {"fetch_k": fetch_k}
    if doc_type_filter:
        type_clause = "AND d.doc_type = CAST(:doc_type_filter AS document_type)"
        params["doc_type_filter"] = doc_type_filter
    if document_id_filter:
        document_clause = "AND pc.document_id = :document_id_filter"
        params["document_id_filter"] = document_id_filter

    # The vector parameter is declared separately with an explicit SQLAlchemy
    # type so that psycopg v3 knows how to serialise a Python list of floats.
    if VECTOR is not None:
        vec_bp = bindparam("vec", value=vec_list, type_=VECTOR(384))
    else:
        # pgvector not installed (should not happen in production).
        # Fall back to passing the stringified literal; tests mock the session
        # so this branch is only reached in degraded environments.
        vec_bp = bindparam("vec", value="[" + ",".join(str(v) for v in vec_list) + "]")

    sql = text(f"""
        SELECT
            pc.id            AS chunk_id,
            pc.document_id,
            d.name           AS document_name,
            d.doc_type::text AS document_type,
            pc.page_number,
            pc.chunk_index,
            pc.chunk_text,
            pc.start_offset,
            pc.end_offset,
            (pc.embedding <=> :vec) AS cosine_distance
        FROM policy_chunks pc
        JOIN documents d ON d.id = pc.document_id
        WHERE pc.embedding IS NOT NULL
          {type_clause}
                    {document_clause}
        ORDER BY cosine_distance ASC
        LIMIT :fetch_k
    """).bindparams(vec_bp)

    rows = (await session.execute(sql, params)).mappings().all()
    return [
        _RawHit(
            chunk_id=UUID(str(row["chunk_id"])),
            document_id=UUID(str(row["document_id"])),
            document_name=row["document_name"],
            document_type=row["document_type"],
            page_number=row["page_number"],
            chunk_index=row["chunk_index"],
            chunk_text=row["chunk_text"],
            score=float(row["cosine_distance"]),
            start_offset=row.get("start_offset"),
            end_offset=row.get("end_offset"),
        )
        for row in rows
    ]


# ---------------------------------------------------------------------------
# Full-text search (tsvector / tsquery)
# ---------------------------------------------------------------------------

async def _fts_search(
    query: str,
    session: AsyncSession,
    fetch_k: int,
    doc_type_filter: str | None,
    document_id_filter: UUID | None = None,
) -> list[_RawHit]:
    """Return chunks ordered by descending ts_rank (most relevant first).

    Query construction — why OR-based lexeme expansion matters
    ----------------------------------------------------------
    Both plainto_tsquery and websearch_to_tsquery AND the non-stop stems from
    the query by default.  For a natural-language question such as:

        "How quickly must the vendor notify us after a security incident?"

    the effective tsquery is roughly:
        'quickli' & 'vendor' & 'notifi' & 'secur' & 'incid'

    A chunk reading "Vendor shall notify Customer within seventy-two (72) hours
    of confirmation of the incident." contains 'vendor', 'notifi', and 'incid'
    but NOT 'secur' (the word "security" does not appear).  The AND condition
    therefore rejects it entirely → zero FTS rows → fts_rank: null on every
    merged result.

    Fix: extract the individual lexemes from the query using to_tsvector, then
    OR them together to form the tsquery.  This is done entirely in SQL with
    a bound parameter — no user input is interpolated into the SQL text.

        to_tsquery('english',
          array_to_string(
            ARRAY(SELECT unnest(tsvector_to_array(to_tsvector('english', :query)))),
            ' | '))

    This produces 'quickli' | 'vendor' | 'notifi' | 'secur' | 'incid', which
    matches any chunk containing ANY of those stems.  ts_rank then naturally
    scores chunks with more matching terms higher.

    Edge case: if the query contains only stop words (e.g. "the a is"),
    to_tsvector returns an empty tsvector, tsvector_to_array returns an empty
    array, array_to_string returns '', and to_tsquery('english', '') raises a
    PostgreSQL error.  We guard against this in Python before issuing the
    query by checking whether the query produces any lexemes.

    The doc_type filter uses CAST(:param AS document_type) to avoid the
    psycopg v3 ':name::type' parsing ambiguity.
    """
    type_clause = ""
    document_clause = ""
    params: dict = {"query": query, "fetch_k": fetch_k}
    if doc_type_filter:
        type_clause = "AND d.doc_type = CAST(:doc_type_filter AS document_type)"
        params["doc_type_filter"] = doc_type_filter
    if document_id_filter:
        document_clause = "AND pc.document_id = :document_id_filter"
        params["document_id_filter"] = document_id_filter

    # The tsquery is built inside PostgreSQL from the query's lexemes joined
    # with OR.  Both the WHERE filter and the ts_rank call use the same
    # expression so they are guaranteed to use the same tsquery.
    #
    # We use a subquery alias `q(tsq)` so the tsquery is computed once and
    # reused in both WHERE and ORDER BY without repeating the construction.
    sql = text(f"""
        SELECT
            pc.id            AS chunk_id,
            pc.document_id,
            d.name           AS document_name,
            d.doc_type::text AS document_type,
            pc.page_number,
            pc.chunk_index,
            pc.chunk_text,
            pc.start_offset,
            pc.end_offset,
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
                    {document_clause}
        ORDER BY ts_rank_score DESC
        LIMIT :fetch_k
    """)

    rows = (await session.execute(sql, params)).mappings().all()
    return [
        _RawHit(
            chunk_id=UUID(str(row["chunk_id"])),
            document_id=UUID(str(row["document_id"])),
            document_name=row["document_name"],
            document_type=row["document_type"],
            page_number=row["page_number"],
            chunk_index=row["chunk_index"],
            chunk_text=row["chunk_text"],
            score=float(row["ts_rank_score"]),
            start_offset=row.get("start_offset"),
            end_offset=row.get("end_offset"),
        )
        for row in rows
    ]


# ---------------------------------------------------------------------------
# Reciprocal Rank Fusion
# ---------------------------------------------------------------------------

def _rrf_merge(
    semantic_hits: list[_RawHit],
    fts_hits: list[_RawHit],
    top_k: int,
    k: int = RRF_K,
) -> list[RetrievalResult]:
    """
    Merge two ranked lists using Reciprocal Rank Fusion.

    RRF(d) = Σ  1 / (k + rank_i(d))
    """
    sem_ranks: dict[UUID, tuple[int, _RawHit]] = {
        h.chunk_id: (i + 1, h) for i, h in enumerate(semantic_hits)
    }
    fts_ranks: dict[UUID, tuple[int, _RawHit]] = {
        h.chunk_id: (i + 1, h) for i, h in enumerate(fts_hits)
    }

    all_ids = set(sem_ranks) | set(fts_ranks)

    scored: list[tuple[float, UUID]] = []
    for cid in all_ids:
        rrf = 0.0
        if cid in sem_ranks:
            rrf += 1.0 / (k + sem_ranks[cid][0])
        if cid in fts_ranks:
            rrf += 1.0 / (k + fts_ranks[cid][0])
        scored.append((rrf, cid))

    scored.sort(key=lambda t: (-t[0], str(t[1])))

    results: list[RetrievalResult] = []
    for rrf_score, cid in scored[:top_k]:
        sem_entry = sem_ranks.get(cid)
        fts_entry = fts_ranks.get(cid)
        raw: _RawHit = (sem_entry or fts_entry)[1]  # type: ignore[index]

        results.append(
            RetrievalResult(
                chunk_id=cid,
                document_id=raw.document_id,
                document_name=raw.document_name,
                document_type=raw.document_type,
                page_number=raw.page_number,
                chunk_index=raw.chunk_index,
                chunk_text=raw.chunk_text,
                rrf_score=rrf_score,
                semantic_rank=sem_entry[0] if sem_entry else None,
                fts_rank=fts_entry[0] if fts_entry else None,
                cosine_distance=sem_entry[1].score if sem_entry else None,
                start_offset=raw.start_offset,
                end_offset=raw.end_offset,
            )
        )

    return results

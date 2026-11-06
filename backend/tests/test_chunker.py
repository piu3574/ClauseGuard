"""
Unit tests for the text chunker service.

Pure function tests — no database, no embedder, no mocking required.
Tests cover:
  - Basic chunking produces non-empty chunks
  - Chunk size is respected (no chunk exceeds chunk_size chars)
  - Overlap: consecutive chunks share a suffix/prefix
  - Empty page text is skipped, not stored as empty chunks
  - Page number and document_id are preserved in each chunk
  - Chunk index is globally sequential across pages
  - Single-chunk text (shorter than chunk_size)
  - Exact chunk_size boundary
  - Invalid overlap raises ValueError
  - Multi-page document retains page traceability
"""

from __future__ import annotations

import pytest
from app.services.chunker import TextChunk, chunk_pages


DOC_ID = "00000000-0000-0000-0000-000000000001"


# ---------------------------------------------------------------------------
# Basic behaviour
# ---------------------------------------------------------------------------

def test_basic_chunking_produces_chunks():
    pages = [(1, "word " * 200)]  # 1000 chars
    chunks = chunk_pages(DOC_ID, pages, chunk_size=200, overlap=20)
    assert len(chunks) > 1


def test_chunks_do_not_exceed_chunk_size():
    pages = [(1, "a" * 2000)]
    chunks = chunk_pages(DOC_ID, pages, chunk_size=300, overlap=30)
    for c in chunks:
        assert len(c.chunk_text) <= 300, f"Chunk too long: {len(c.chunk_text)}"


def test_single_short_page_produces_one_chunk():
    text = "Short text that fits in one chunk."
    pages = [(1, text)]
    chunks = chunk_pages(DOC_ID, pages, chunk_size=500, overlap=50)
    assert len(chunks) == 1
    assert chunks[0].chunk_text == text


def test_empty_page_skipped():
    pages = [(1, ""), (2, "   "), (3, "Real content here to include.")]
    chunks = chunk_pages(DOC_ID, pages, chunk_size=500, overlap=50)
    # Only page 3 should contribute
    assert len(chunks) == 1
    assert chunks[0].page_number == 3


def test_all_empty_pages_returns_empty_list():
    pages = [(1, ""), (2, "")]
    chunks = chunk_pages(DOC_ID, pages, chunk_size=500, overlap=50)
    assert chunks == []


# ---------------------------------------------------------------------------
# Overlap
# ---------------------------------------------------------------------------

def test_consecutive_chunks_share_overlap():
    # Create text long enough to produce at least 2 chunks
    text = "hello world " * 60   # ~720 chars
    pages = [(1, text)]
    chunks = chunk_pages(DOC_ID, pages, chunk_size=200, overlap=30)
    assert len(chunks) >= 2

    for i in range(len(chunks) - 1):
        tail = chunks[i].chunk_text[-30:]
        head = chunks[i + 1].chunk_text[:30]
        # The overlap means the end of one chunk overlaps the start of the next.
        # Due to whitespace-aware splitting the boundary isn't exact to the char,
        # but the first 20 chars of the next chunk should appear somewhere in the
        # last 60 chars of the previous one.
        assert tail[:20] in chunks[i + 1].chunk_text or \
               head[:20] in chunks[i].chunk_text, (
            f"No overlap detected between chunk {i} and {i+1}"
        )


# ---------------------------------------------------------------------------
# Traceability
# ---------------------------------------------------------------------------

def test_document_id_preserved():
    pages = [(1, "Some text for this document.")]
    chunks = chunk_pages(DOC_ID, pages, chunk_size=500, overlap=50)
    for c in chunks:
        assert c.document_id == DOC_ID


def test_page_number_preserved():
    pages = [(3, "Text on page three.")]
    chunks = chunk_pages(DOC_ID, pages, chunk_size=500, overlap=50)
    assert all(c.page_number == 3 for c in chunks)


def test_multi_page_page_numbers_correct():
    pages = [
        (1, "Page one content " * 10),
        (2, "Page two content " * 10),
        (3, "Page three " * 10),
    ]
    chunks = chunk_pages(DOC_ID, pages, chunk_size=100, overlap=10)
    page_nums = {c.page_number for c in chunks}
    assert page_nums == {1, 2, 3}


def test_chunk_index_sequential():
    pages = [(1, "a b c " * 100), (2, "d e f " * 100)]
    chunks = chunk_pages(DOC_ID, pages, chunk_size=100, overlap=10)
    indices = [c.chunk_index for c in chunks]
    assert indices == list(range(len(chunks))), "chunk_index must be globally sequential"


# ---------------------------------------------------------------------------
# Exact boundary
# ---------------------------------------------------------------------------

def test_text_exactly_chunk_size():
    text = "x" * 500
    pages = [(1, text)]
    chunks = chunk_pages(DOC_ID, pages, chunk_size=500, overlap=50)
    # Should produce exactly one chunk since the text fits in one window
    assert len(chunks) == 1
    assert len(chunks[0].chunk_text) == 500


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------

def test_overlap_gte_chunk_size_raises():
    with pytest.raises(ValueError, match="overlap"):
        chunk_pages(DOC_ID, [(1, "some text")], chunk_size=100, overlap=100)


def test_overlap_greater_than_chunk_size_raises():
    with pytest.raises(ValueError):
        chunk_pages(DOC_ID, [(1, "some text")], chunk_size=50, overlap=60)


def test_prefers_sentence_boundary_when_splitting():
    text = "First complete sentence. Second sentence continues beyond the target boundary."
    chunks = chunk_pages(DOC_ID, [(1, text)], chunk_size=35, overlap=5)
    assert chunks[0].chunk_text.endswith(".")
    assert "Second sentence" in chunks[1].chunk_text


def test_page_text_tokens_are_covered_and_page_citations_preserved():
    pages = [(4, "FIRST OBLIGATION. " + "middle clause " * 35 + "FINAL OBLIGATION."),
             (5, "NEXT PAGE REQUIREMENT.")]
    chunks = chunk_pages(DOC_ID, pages, chunk_size=80, overlap=12)
    for page_number, text in pages:
        page_chunks = [c for c in chunks if c.page_number == page_number]
        assert page_chunks
        words = text.split()
        joined = " ".join(c.chunk_text for c in page_chunks)
        assert all(word in joined for word in words)
        assert all(c.document_id == DOC_ID for c in page_chunks)

"""
Text chunker — pure function, no I/O.

Strategy: character-based sliding window with overlap.
Splits on sentence/word boundaries where possible to avoid cutting mid-word.

Why character-based rather than token-based?
  Token counting requires loading the tokenizer, which couples this module to
  a specific embedding model.  Character counts are model-agnostic and
  predictable enough for an MVP.  The sentence-transformers model used here
  handles up to ~256 word-pieces; ~500 chars is well within that limit.
"""

from __future__ import annotations

from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Data carrier
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TextChunk:
    document_id: str       # UUID string — kept as str to avoid UUID import here
    page_number: int       # 1-based, matching document_pages
    chunk_index: int       # 0-based order within the whole document
    chunk_text: str


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def chunk_pages(
    document_id: str,
    pages: list[tuple[int, str]],   # list of (page_number, raw_text)
    chunk_size: int = 500,          # max characters per chunk
    overlap: int = 50,              # overlap between consecutive chunks
) -> list[TextChunk]:
    """
    Chunk a document's pages into overlapping text windows.

    Args:
        document_id: UUID string of the parent document.
        pages: list of (1-based page_number, raw_text) tuples, in page order.
        chunk_size: maximum characters per chunk (default 500).
        overlap: how many characters from the end of one chunk to repeat at
                 the start of the next (default 50).  Must be < chunk_size.

    Returns:
        List of TextChunk, ordered by chunk_index across the whole document.
        Pages with no extractable text are silently skipped.

    Raises:
        ValueError: if overlap >= chunk_size.
    """
    if overlap >= chunk_size:
        raise ValueError(
            f"overlap ({overlap}) must be less than chunk_size ({chunk_size})."
        )

    all_chunks: list[TextChunk] = []
    global_index = 0

    for page_number, raw_text in pages:
        text = raw_text.strip()
        if not text:
            continue   # nothing to chunk on this page

        page_chunks = _split_text(text, chunk_size, overlap)

        for chunk_text in page_chunks:
            all_chunks.append(
                TextChunk(
                    document_id=document_id,
                    page_number=page_number,
                    chunk_index=global_index,
                    chunk_text=chunk_text,
                )
            )
            global_index += 1

    return all_chunks


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """
    Split `text` into overlapping windows of up to `chunk_size` characters.

    Tries to break at the last whitespace before the chunk boundary so we
    don't cut mid-word.  If there is no whitespace, falls back to a hard cut.
    """
    chunks: list[str] = []
    start = 0
    length = len(text)

    while start < length:
        end = start + chunk_size

        if end >= length:
            # Last chunk — take everything remaining
            chunk = text[start:].strip()
            if chunk:
                chunks.append(chunk)
            break

        # Try to break at a whitespace boundary
        break_at = _find_break(text, start, end)
        chunk = text[start:break_at].strip()
        if chunk:
            chunks.append(chunk)

        # Advance by (chunk length - overlap), but at least 1 char to avoid
        # an infinite loop on degenerate input
        actual_chunk_len = break_at - start
        advance = max(1, actual_chunk_len - overlap)
        start += advance

    return chunks


def _find_break(text: str, start: int, end: int) -> int:
    """
    Return the best break position at or before `end`.
    Prefers sentence/clause boundaries, then whitespace within 80 chars of
    `end`; falls back to a hard cut.
    """
    search_start = max(start + max(1, (end - start) // 2), end - 80)
    # Prefer complete sentence endings, then clause/paragraph boundaries.
    # Keep the punctuation and its following whitespace in the preceding chunk.
    for punctuation in (".!?", ";:", "\n"):
        for i in range(end, search_start, -1):
            if text[i - 1] in punctuation and i < len(text) and text[i].isspace():
                return i

    # Otherwise choose the last whitespace before the chunk boundary.
    for i in range(end, search_start, -1):
        if text[i - 1].isspace():
            return i
    return end

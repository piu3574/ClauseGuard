"""Page-local, structure-aware chunking with exact source offsets."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable


class ChunkTokenizerUnavailableError(RuntimeError):
    """Token-aware chunking cannot proceed without the embedding tokenizer."""


@dataclass(frozen=True)
class TextChunk:
    document_id: str
    page_number: int
    chunk_index: int
    chunk_text: str
    start_offset: int
    end_offset: int


_PARAGRAPH_BREAK = re.compile(r"\r?\n[ \t]*\r?\n+")
_NUMBERED_HEADING_LINE = re.compile(
    r"^[ \t]*(?:(?:section|clause|article)\s+|§\s*)?"
    r"(?P<number>\d+(?:\.\d+)*\.?|\([A-Za-z0-9]+\))\s+(?P<title>\S.*)$",
    re.IGNORECASE,
)
_CLOSERS = "\"'”’)]}»"
_ABBREVIATIONS = {
    "mr.", "mrs.", "ms.", "dr.", "prof.", "sr.", "jr.", "st.",
    "vs.", "etc.", "e.g.", "i.e.", "inc.", "ltd.", "no.", "fig.",
    "approx.", "u.s.", "a.m.", "p.m.",
}
_HEADING_CONNECTORS = {"a", "an", "and", "at", "by", "for", "in", "of", "on", "or", "the", "to", "with"}
_QUALIFIER_HEADING = re.compile(
    r"\b(?:exceptions?|conditions?|qualifications?)\b|"
    r"^(?:if|unless|except|provided|subject\s+to|however|notwithstanding)\b",
    re.IGNORECASE,
)
_OBLIGATION_LANGUAGE = re.compile(
    r"\b(?:shall|must|will|may|should|agrees?|requires?|provides?|"
    r"retains?|remains?|applies?|includes?|excludes?|protects?|encrypts?|"
    r"deletes?|notifies?|maintains?|performs?|conducts?)\b",
    re.IGNORECASE,
)


def chunk_pages(
    document_id: str,
    pages: list[tuple[int, str]],
    *,
    token_counter: Callable[[str], int] | None,
    max_tokens: int = 200,
) -> list[TextChunk]:
    """Chunk each page by paragraph and sentence boundaries.

    ``token_counter`` must count with the actual embedding model tokenizer,
    including special tokens. No character-count fallback is used.
    Offsets are half-open Python string indices into the supplied raw page text.
    """
    if max_tokens < 1:
        raise ValueError("max_tokens must be positive")
    if token_counter is None:
        if any(text.strip() for _, text in pages):
            raise ChunkTokenizerUnavailableError(
                "The all-MiniLM-L6-v2 tokenizer is unavailable; refusing to create "
                "chunks with an unverified token limit."
            )
        return []

    chunks: list[TextChunk] = []
    global_index = 0
    token_cache: dict[str, int] = {}

    def count(text: str) -> int:
        if text not in token_cache:
            try:
                value = int(token_counter(text))
            except Exception as exc:
                raise ChunkTokenizerUnavailableError(
                    "The all-MiniLM-L6-v2 tokenizer failed while measuring a chunk."
                ) from exc
            if value < 0:
                raise ChunkTokenizerUnavailableError(
                    "The embedding tokenizer returned an invalid token count."
                )
            token_cache[text] = value
        return token_cache[text]

    for page_number, raw_text in pages:
        if not raw_text.strip():
            continue
        for structure_start, structure_end in _structural_ranges(raw_text):
            pending_start: int | None = None
            pending_end: int | None = None

            def emit(start: int, end: int) -> None:
                nonlocal global_index
                text = raw_text[start:end]
                if not text.strip():
                    return
                if text.startswith((" ", "\t", "\r", "\n")) or text.endswith((" ", "\t", "\r", "\n")):
                    # Trimming here would invalidate source offsets. Ranges are
                    # constructed on non-whitespace boundaries instead.
                    raise AssertionError("chunk range unexpectedly contains edge whitespace")
                chunks.append(TextChunk(
                    document_id=document_id,
                    page_number=page_number,
                    chunk_index=global_index,
                    chunk_text=text,
                    start_offset=start,
                    end_offset=end,
                ))
                global_index += 1

            local_text = raw_text[structure_start:structure_end]
            for local_start, local_end in _paragraph_ranges(local_text):
                paragraph_start = structure_start + local_start
                paragraph_end = structure_start + local_end
                sentences = _sentence_ranges(raw_text, paragraph_start, paragraph_end)
                for sentence_start, sentence_end in sentences:
                    if count(raw_text[sentence_start:sentence_end]) > max_tokens:
                        if pending_start is not None and pending_end is not None:
                            emit(pending_start, pending_end)
                            pending_start = pending_end = None
                        for part_start, part_end in _split_oversized_sentence(
                            raw_text, sentence_start, sentence_end, count, max_tokens
                        ):
                            emit(part_start, part_end)
                        continue

                    candidate_start = sentence_start if pending_start is None else pending_start
                    if pending_start is not None and count(raw_text[candidate_start:sentence_end]) > max_tokens:
                        emit(pending_start, pending_end)  # type: ignore[arg-type]
                        pending_start, pending_end = sentence_start, sentence_end
                    elif pending_start is None:
                        pending_start, pending_end = sentence_start, sentence_end
                    else:
                        pending_end = sentence_end

            # A numbered heading is a hard boundary: do not carry a partially
            # filled chunk into the next contractual section.
            if pending_start is not None and pending_end is not None:
                emit(pending_start, pending_end)

    return chunks


def _paragraph_ranges(text: str) -> list[tuple[int, int]]:
    """Blank lines delimit paragraphs; single PDF line wraps do not."""
    ranges: list[tuple[int, int]] = []
    start = 0
    for match in _PARAGRAPH_BREAK.finditer(text):
        _append_trimmed_range(ranges, text, start, match.start())
        start = match.end()
    _append_trimmed_range(ranges, text, start, len(text))
    return ranges


def _structural_ranges(text: str) -> list[tuple[int, int]]:
    """Split at clear section headings, retaining heading and qualification context.

    Numbered lines are structural even when the heading is sentence-case or
    begins with a section/article label. Unnumbered headings require a strong
    standalone signal (short title case, all caps, or a colon). Exception and
    condition labels are deliberately excluded so they stay beside the
    obligation they qualify.
    """
    headings: list[tuple[int, str | None, int]] = []
    offset = 0
    physical_lines = text.splitlines(keepends=True)
    for line_index, physical_line in enumerate(physical_lines):
        line = physical_line.rstrip("\r\n")
        numbered = _NUMBERED_HEADING_LINE.match(line)
        title: str | None = None
        number: str | None = None
        if numbered:
            number = numbered.group("number")
            title = numbered.group("title").strip()
        elif _is_unambiguous_unnumbered_heading(line):
            title = line.strip().rstrip(":").strip()

        following_line = (
            physical_lines[line_index + 1].strip()
            if line_index + 1 < len(physical_lines) else ""
        )
        is_initial_document_banner = (
            offset == 0
            and re.fullmatch(r"(?:page|p\.?)\s+\d+", following_line, flags=re.IGNORECASE)
        )
        if title and not _QUALIFIER_HEADING.search(title) and not is_initial_document_banner:
            headings.append((offset, number, offset + len(physical_line)))
        offset += len(physical_line)

    # splitlines() yields no item for an empty string, which correctly means
    # that the page has no structural boundary.
    if not headings:
        return [(0, len(text))]

    suppressed_child_starts: set[int] = set()
    for parent, child in zip(headings, headings[1:]):
        parent_number = parent[1]
        child_number = child[1]
        if parent_number is None or child_number is None:
            continue
        parent_number = parent_number.strip("().")
        child_number = child_number.strip("().")
        if not child_number.startswith(parent_number + "."):
            continue
        if not text[parent[2]:child[0]].strip():
            # A standalone heading such as "2. Data handling" stays with its
            # first subordinate clause, e.g. "2.1 Return and deletion".
            suppressed_child_starts.add(child[0])

    boundaries = [0]
    # Keep the page's opening title/header material with the first numbered
    # or unnumbered section instead of emitting it as a tiny standalone chunk.
    boundaries.extend(
        heading[0] for index, heading in enumerate(headings)
        if index > 0 and heading[0] not in suppressed_child_starts
    )
    boundaries = sorted(set(boundaries))
    boundaries.append(len(text))
    return [
        (start, end)
        for start, end in zip(boundaries, boundaries[1:])
        if start < end
    ]


def _is_unambiguous_unnumbered_heading(line: str) -> bool:
    """Recognize only short standalone title-like lines, not wrapped prose."""
    stripped = line.strip()
    if not stripped or len(stripped) > 110 or stripped.endswith((".", "!", "?", ";")):
        return False
    if re.fullmatch(r"(?:page|p\.?)\s+\d+", stripped, flags=re.IGNORECASE):
        return False
    if _QUALIFIER_HEADING.search(stripped):
        return False
    if _OBLIGATION_LANGUAGE.search(stripped):
        return False
    words = re.findall(r"[^\W_]+(?:['’][^\W_]+)?", stripped, flags=re.UNICODE)
    if not words or len(words) > 12:
        return False

    # An explicit label colon is a strong heading signal. Otherwise require
    # title case or all caps; sentence fragments such as "The retention period"
    # are intentionally not treated as headings.
    if stripped.endswith(":"):
        return True
    if not any(char.isalpha() for char in stripped):
        return False
    return all(
        word.lower() in _HEADING_CONNECTORS
        or not any(char.isalpha() for char in word)
        or word[0].isupper()
        or word.isupper()
        for word in words
    )


def _append_trimmed_range(
    ranges: list[tuple[int, int]], text: str, start: int, end: int
) -> None:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if start < end:
        ranges.append((start, end))


def _sentence_ranges(text: str, start: int, end: int) -> list[tuple[int, int]]:
    """Split at likely sentence endings, retaining source whitespace in spans."""
    boundaries: list[tuple[int, int]] = []
    index = start
    while index < end:
        char = text[index]
        if char not in ".!?":
            index += 1
            continue

        punctuation_end = index + 1
        while punctuation_end < end and text[punctuation_end] in ".!?":
            punctuation_end += 1
        while punctuation_end < end and text[punctuation_end] in _CLOSERS:
            punctuation_end += 1
        if punctuation_end < end and not text[punctuation_end].isspace():
            index += 1
            continue
        if char == "." and _is_abbreviation_or_decimal(text, start, index, punctuation_end, end):
            index += 1
            continue

        next_start = punctuation_end
        while next_start < end and text[next_start].isspace():
            next_start += 1
        if next_start > punctuation_end and next_start < end:
            boundaries.append((punctuation_end, next_start))
            index = next_start
        else:
            index = punctuation_end

    if not boundaries:
        return [(start, end)]

    sentences: list[tuple[int, int]] = []
    sentence_start = start
    for punctuation_end, next_start in boundaries:
        if punctuation_end > sentence_start:
            sentences.append((sentence_start, punctuation_end))
        sentence_start = next_start
    if sentence_start < end:
        sentences.append((sentence_start, end))
    return sentences or [(start, end)]


def _is_abbreviation_or_decimal(
    text: str, paragraph_start: int, period_index: int, punctuation_end: int, paragraph_end: int
) -> bool:
    if period_index > paragraph_start and text[period_index - 1].isdigit() and punctuation_end < paragraph_end and text[punctuation_end].isdigit():
        return True
    token_start = period_index
    while token_start > paragraph_start and not text[token_start - 1].isspace():
        token_start -= 1
    token = text[token_start:period_index + 1].lower().strip("([{")
    if token in _ABBREVIATIONS:
        return True
    line_start = token_start == paragraph_start or text[token_start - 1] in "\r\n"
    if line_start and re.fullmatch(r"\d{1,3}\.", token):
        return True
    if re.fullmatch(r"(?:[a-z]\.){2,}", token):
        return True
    if re.fullmatch(r"(?:section\s+)?\d+(?:\.\d+)+\.", token):
        return True
    # Single-letter initials (e.g. "J. Smith") are not sentence endings.
    return len(token) == 2 and token[0].isalpha() and token[1] == "."


def _split_oversized_sentence(
    text: str,
    start: int,
    end: int,
    count: Callable[[str], int],
    max_tokens: int,
) -> list[tuple[int, int]]:
    """Last-resort whitespace splitting, retaining exact non-overlapping spans."""
    words = list(re.finditer(r"\S+", text[start:end]))
    parts: list[tuple[int, int]] = []
    part_start: int | None = None
    part_end: int | None = None
    for match in words:
        word_start = start + match.start()
        word_end = start + match.end()
        if count(text[word_start:word_end]) > max_tokens:
            raise ChunkTokenizerUnavailableError(
                "A single whitespace-delimited token exceeds the configured chunk token limit; "
                "the text was left unchunked rather than truncated."
            )
        candidate_start = word_start if part_start is None else part_start
        if part_start is not None and count(text[candidate_start:word_end]) > max_tokens:
            parts.append((part_start, part_end))  # type: ignore[arg-type]
            part_start, part_end = word_start, word_end
        elif part_start is None:
            part_start, part_end = word_start, word_end
        else:
            part_end = word_end
    if part_start is not None and part_end is not None:
        parts.append((part_start, part_end))
    return parts

"""
PDF text extraction using PyMuPDF (imported as `fitz`).

Design decisions:
- Returns a list of PageText dataclasses; no database I/O here.
- Raises specific exceptions so the calling route can map them to HTTP errors.
- Scanned (image-only) PDFs are detected and rejected with a clear message;
  we do not silently store empty text as a successful extraction.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any

import fitz  # PyMuPDF


# ---------------------------------------------------------------------------
# Custom exceptions — routes catch these and return HTTP errors
# ---------------------------------------------------------------------------

class PDFExtractionError(Exception):
    """Base class for all extraction errors."""


class InvalidPDFError(PDFExtractionError):
    """The bytes provided are not a valid PDF."""


class EmptyPDFError(PDFExtractionError):
    """The PDF has no pages."""


class ScannedPDFError(PDFExtractionError):
    """
    The PDF appears to be entirely image-based (scanned).
    OCR is not yet supported — extraction is refused rather than
    silently storing empty text.
    """


# ---------------------------------------------------------------------------
# Data carrier
# ---------------------------------------------------------------------------

@dataclass
class PageText:
    page_number: int   # 1-based
    text: str
    word_map: list[dict[str, Any]]
    geometry: dict[str, Any]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

# Minimum non-whitespace characters across the whole document before we
# consider it to have extractable text.  Tune as needed.
_MIN_TEXT_CHARS = 50


def _align_words_to_text(raw_text: str, words: list[tuple]) -> list[dict[str, Any]]:
    """Map words to exact canonical-text spans, leaving uncertain words unmapped.

    Words are grouped by PyMuPDF block/line and aligned as an exact ordered line
    pattern. We do not search each repeated token independently: that can assign
    the wrong occurrence. A line is accepted only when its exact word sequence
    has one occurrence in raw_text. Hyphenated line endings are supported when
    PyMuPDF reports the hyphen as part of the word; normalization/ligature
    substitutions deliberately fail closed.
    """
    records: list[dict[str, Any]] = []
    groups: dict[tuple[int, int], list[tuple[int, tuple]]] = {}
    for index, item in enumerate(words):
        # get_text("words") returns x0,y0,x1,y1,text,block,line,word[, ...].
        if len(item) < 8:
            continue
        groups.setdefault((int(item[5]), int(item[6])), []).append((index, item))

    aligned: dict[int, tuple[int, int, list[float]]] = {}
    claimed_spans: dict[tuple[int, int], int] = {}
    colliding_words: set[int] = set()

    # Index canonical text lines by contiguous one-to-three-token sequences.
    # Each PyMuPDF word line can then examine only plausible source lines rather
    # than rescanning every page line. Candidate lines still go through the
    # exact regex match and uniqueness checks below, so this is an optimization
    # only: it does not relax source-alignment requirements.
    line_index: dict[tuple[str, ...], dict[int, tuple[int, str]]] = {}
    for line_start, line in _line_ranges(raw_text):
        tokens = [match.group(0) for match in re.finditer(r"[^ \t]+", line)]
        for token_start in range(len(tokens)):
            for size in range(1, min(3, len(tokens) - token_start) + 1):
                key = tuple(tokens[token_start:token_start + size])
                line_index.setdefault(key, {})[line_start] = (line_start, line)

    for group in groups.values():
        group.sort(key=lambda pair: int(pair[1][7]))
        tokens = [str(item[4]) for _, item in group]
        # Match only within a canonical line. This allows reordered PDF blocks,
        # while avoiding speculative matches across columns or page regions.
        pattern = r"[ \t]+".join(re.escape(token) for token in tokens)
        if tokens[0] and tokens[0][0].isalnum():
            pattern = r"(?<!\w)" + pattern
        if tokens[-1] and tokens[-1][-1].isalnum():
            pattern += r"(?!\w)"
        prefix = tuple(tokens[:min(3, len(tokens))])
        candidate_lines = line_index.get(prefix, {}).values()
        matches = [
            (line_start, line, match)
            for line_start, line in candidate_lines
            for match in re.finditer(pattern, line)
        ]
        if len(matches) != 1:
            continue
        line_start, line_text, match = matches[0]
        cursor = match.start()
        ok = True
        local: list[tuple[int, int]] = []
        for token in tokens:
            token_match = re.match(re.escape(token), line_text[cursor:])
            if token_match is None:
                ok = False
                break
            start = cursor
            end = cursor + len(token)
            local.append((start, end))
            cursor = end
            # Skip the separator matched by the line pattern before next token.
            separator = re.match(r"[ \t]+", line_text[cursor:])
            if separator:
                cursor += separator.end()
        if not ok:
            continue
        for (word_index, item), (start, end) in zip(group, local):
            absolute_start, absolute_end = line_start + start, line_start + end
            span = (absolute_start, absolute_end)
            previous = claimed_spans.get(span)
            if previous is not None:
                colliding_words.update((previous, word_index))
            else:
                claimed_spans[span] = word_index
            aligned[word_index] = (
                absolute_start,
                absolute_end,
                [float(item[0]), float(item[1]), float(item[2]), float(item[3])],
            )

    for index, item in enumerate(words):
        if len(item) < 8:
            continue
        location = None if index in colliding_words else aligned.get(index)
        records.append({
            "text": str(item[4]),
            "bbox": location[2] if location else None,
            "block_number": int(item[5]),
            "line_number": int(item[6]),
            "word_number": int(item[7]),
            "start_offset": location[0] if location else None,
            "end_offset": location[1] if location else None,
        })
    return records


def _line_ranges(text: str):
    offset = 0
    for line in text.splitlines(keepends=True):
        content = line.rstrip("\r\n")
        yield offset, content
        offset += len(line)
    if text and not text.endswith(("\n", "\r")) and not text.splitlines(keepends=True):
        yield 0, text


def extract_pages(pdf_bytes: bytes) -> tuple[list[PageText], str]:
    """
    Extract text from every page of a PDF.

    Args:
        pdf_bytes: Raw bytes of the uploaded PDF file.

    Returns:
        A tuple of (pages, file_hash) where:
          - pages is a list of PageText with 1-based page numbers.
          - file_hash is the hex SHA-256 of the original bytes.

    Raises:
        InvalidPDFError: bytes are not a readable PDF.
        EmptyPDFError: the PDF contains zero pages.
        ScannedPDFError: no extractable text found (image-only PDF).
    """
    file_hash = hashlib.sha256(pdf_bytes).hexdigest()

    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        raise InvalidPDFError(f"Could not open PDF: {exc}") from exc

    if doc.page_count == 0:
        raise EmptyPDFError("The PDF contains no pages.")

    pages: list[PageText] = []
    total_chars = 0

    for i in range(doc.page_count):
        page = doc.load_page(i)
        text = page.get_text("text")          # plain text extraction
        stripped = text.strip()
        total_chars += len(stripped)
        word_map = _align_words_to_text(stripped, page.get_text("words", sort=False))
        rect = page.rect
        cropbox = page.cropbox
        mediabox = page.mediabox
        rotation_matrix = page.rotation_matrix
        transformation_matrix = page.transformation_matrix
        cropbox_position = page.cropbox_position
        # Viewer coordinate contract: word bboxes are unrotated PyMuPDF page
        # coordinates (points, top-left origin, visible crop-local). For a
        # PDF.js viewport using the PDF's default /Rotate and crop view, map a
        # bbox by bbox * rotation_matrix, then scale x/y by
        # viewport.width / geometry.width and viewport.height / geometry.height.
        # PDF.js's viewport already applies crop, page rotation, UserUnit and
        # its top-left canvas origin; do not apply rotation a second time.
        # `pdf_to_pymupdf_matrix` records PyMuPDF's PDF/MuPDF bridge. An
        # integration converting through native PDF coordinates must account
        # for the crop origin and verify the result against its target viewer;
        # this matrix alone does not define PDF.js viewport coordinates.
        geometry = {
            "width": float(rect.width),
            "height": float(rect.height),
            "rotation": int(page.rotation),
            "coordinate_space": "pymupdf_page",
            # Word boxes use PyMuPDF's unrotated page coordinate space. This
            # matrix maps PDF user-space points into that space; its inverse
            # can be used when an integration needs native PDF coordinates.
            "pdf_to_pymupdf_matrix": [float(value) for value in transformation_matrix],
            "cropbox_position": [float(cropbox_position.x), float(cropbox_position.y)],
            "rotation_matrix": [float(value) for value in rotation_matrix],
            "mediabox": [float(mediabox.x0), float(mediabox.y0), float(mediabox.x1), float(mediabox.y1)],
            "cropbox": [float(cropbox.x0), float(cropbox.y0), float(cropbox.x1), float(cropbox.y1)],
        }
        pages.append(PageText(page_number=i + 1, text=stripped, word_map=word_map, geometry=geometry))

    doc.close()

    if total_chars < _MIN_TEXT_CHARS:
        raise ScannedPDFError(
            "No extractable text was found in this PDF. "
            "It appears to be a scanned (image-only) document. "
            "OCR is not yet supported."
        )

    return pages, file_hash

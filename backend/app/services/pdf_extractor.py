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
from dataclasses import dataclass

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


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

# Minimum non-whitespace characters across the whole document before we
# consider it to have extractable text.  Tune as needed.
_MIN_TEXT_CHARS = 50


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
        pages.append(PageText(page_number=i + 1, text=stripped))

    doc.close()

    if total_chars < _MIN_TEXT_CHARS:
        raise ScannedPDFError(
            "No extractable text was found in this PDF. "
            "It appears to be a scanned (image-only) document. "
            "OCR is not yet supported."
        )

    return pages, file_hash

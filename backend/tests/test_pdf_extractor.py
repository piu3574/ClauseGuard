from __future__ import annotations

import io

import fitz
from uuid import uuid4

import app.services.pdf_extractor as pdf_extractor
from app.schemas.documents import DocumentPageResponse
from app.services.pdf_extractor import _align_words_to_text, extract_pages


def _pdf_with_pages(page_specs: list[tuple[str, int]]) -> bytes:
    doc = fitz.open()
    for text, rotation in page_specs:
        page = doc.new_page(width=400, height=600)
        if text:
            page.insert_textbox(fitz.Rect(30, 30, 370, 570), text, fontsize=11)
        if rotation:
            page.set_rotation(rotation)
    output = io.BytesIO()
    doc.save(output)
    doc.close()
    return output.getvalue()


def test_maps_normal_text_punctuation_and_repeated_words_exactly():
    pdf = _pdf_with_pages([("Notice: the the vendor shall notify us within 24 hours. " * 2, 0)])
    pages, _ = extract_pages(pdf)
    page = pages[0]

    assert page.text == page.text.strip()
    assert page.word_map
    for word in page.word_map:
        if word["start_offset"] is not None:
            start, end = word["start_offset"], word["end_offset"]
            assert page.text[start:end] == word["text"]
            assert word["bbox"] and len(word["bbox"]) == 4
    repeated = [w for w in page.word_map if w["text"] == "the"]
    assert len(repeated) == 4
    assert all(w["start_offset"] is not None for w in repeated)
    assert any(w["text"].endswith(":") for w in page.word_map)
    assert any(w["text"].endswith(".") for w in page.word_map)


def test_maps_multiple_lines_and_hyphenated_words():
    pdf = _pdf_with_pages([("First line contains enough words for extraction.\nSecond line includes a hyphen-\nated expression and more text.", 0)])
    pages, _ = extract_pages(pdf)
    page = pages[0]
    assert "\n" in page.text
    assert all(
        page.text[w["start_offset"] : w["end_offset"]] == w["text"]
        for w in page.word_map
        if w["start_offset"] is not None
    )
    # Regardless of PyMuPDF's line-break treatment, any word reported exactly
    # by its word extractor must map to the same literal substring.
    assert any(w["text"].endswith("-") for w in page.word_map)


def test_empty_page_has_empty_word_map_and_geometry_is_preserved():
    pdf = _pdf_with_pages([("", 90), ("This second page contains sufficient text to allow extraction.", 0)])
    pages, _ = extract_pages(pdf)
    first = pages[0]
    assert first.text == ""
    assert first.word_map == []
    assert first.geometry == {
        "width": 600.0,
        "height": 400.0,
        "rotation": 90,
        "coordinate_space": "pymupdf_page",
        "pdf_to_pymupdf_matrix": [1.0, 0.0, 0.0, -1.0, 0.0, 600.0],
        "cropbox_position": [0.0, 0.0],
        "rotation_matrix": [0.0, 1.0, -1.0, 0.0, 600.0, 0.0],
        "mediabox": [0.0, 0.0, 400.0, 600.0],
        "cropbox": [0.0, 0.0, 400.0, 600.0],
    }


def test_cropped_rotated_page_keeps_crop_and_rotation_transform():
    doc = fitz.open()
    page = doc.new_page(width=600, height=800)
    page.insert_text((150, 160), "A cropped rotated page has enough text for extraction testing.")
    page.set_cropbox(fitz.Rect(100, 100, 500, 700))
    page.set_rotation(90)
    output = io.BytesIO()
    doc.save(output)
    doc.close()

    pages, _ = extract_pages(output.getvalue())
    geometry = pages[0].geometry
    assert geometry["rotation"] == 90
    assert geometry["cropbox"] == [100.0, 100.0, 500.0, 700.0]
    assert geometry["mediabox"] == [0.0, 0.0, 600.0, 800.0]
    assert geometry["width"] == 600.0
    assert geometry["height"] == 400.0
    assert geometry["rotation_matrix"] == [0.0, 1.0, -1.0, 0.0, 600.0, 0.0]
    assert geometry["pdf_to_pymupdf_matrix"] == [1.0, 0.0, 0.0, -1.0, 0.0, 600.0]
    assert geometry["cropbox_position"] == [100.0, 100.0]


def _to_pdfjs_default_viewport(word_bbox, geometry, viewport_width, viewport_height):
    """Project PyMuPDF's unrotated crop-local bbox into a matching PDF.js view.

    PDF.js's viewport uses the page's visible view box and produces a
    top-left-origin CSS viewport. PyMuPDF's rotation matrix produces the same
    visible-page orientation; viewport dimension ratios account for PDF.js
    scale and UserUnit without assuming 1 CSS pixel per PDF point.
    """
    rotation = fitz.Matrix(*geometry["rotation_matrix"])
    displayed = fitz.Rect(word_bbox) * rotation
    sx = viewport_width / geometry["width"]
    sy = viewport_height / geometry["height"]
    return fitz.Rect(displayed.x0 * sx, displayed.y0 * sy,
                     displayed.x1 * sx, displayed.y1 * sy)


def _round_trip_bbox(bbox, matrix_values):
    matrix = fitz.Matrix(*matrix_values)
    inverse = ~matrix
    source = fitz.Rect(bbox)
    mapped = source * matrix * inverse
    return mapped


def test_bbox_transform_round_trip_and_pdfjs_viewport_correspondence():
    """Normal, rotated, cropped and offset pages map to visible page bounds."""
    cases = [(0, None), (90, None), (0, fitz.Rect(100, 100, 500, 700)),
             (90, fitz.Rect(100, 100, 500, 700))]
    for rotation, crop in cases:
        doc = fitz.open()
        page = doc.new_page(width=600, height=800)
        # Near a crop/page edge, but inside every selected crop.
        page.insert_text((110 if crop else 10, 130 if crop else 30),
                         "Boundary word coordinate correspondence test passage.", fontsize=11)
        if crop:
            page.set_cropbox(crop)
        if rotation:
            page.set_rotation(rotation)
        output = io.BytesIO()
        doc.save(output)
        doc.close()

        pages, _ = extract_pages(output.getvalue())
        extracted = pages[0]
        geometry = extracted.geometry
        assert geometry["rotation"] == rotation
        assert geometry["cropbox_position"] == ([100.0, 100.0] if crop else [0.0, 0.0])
        assert geometry["pdf_to_pymupdf_matrix"]
        assert extracted.word_map

        mapped_words = [word for word in extracted.word_map if word["bbox"]]
        assert mapped_words
        for word in mapped_words:
            # The stored PDF<->PyMuPDF affine matrix is invertible and round
            # trips all four bbox edges within float precision.
            round_trip = _round_trip_bbox(word["bbox"], geometry["pdf_to_pymupdf_matrix"])
            assert all(abs(actual - expected) < 1e-3 for actual, expected in zip(round_trip, word["bbox"]))

            # For the default PDF.js rotation, scale the rotated visible-page
            # coordinates into its CSS viewport. A doubled viewport must map
            # to exactly twice the base coordinates and remain page-local.
            box = _to_pdfjs_default_viewport(word["bbox"], geometry,
                                             geometry["width"], geometry["height"])
            doubled = _to_pdfjs_default_viewport(word["bbox"], geometry,
                                                 geometry["width"] * 2, geometry["height"] * 2)
            assert all(abs(v2 - 2 * v1) < 1e-3 for v1, v2 in zip(box, doubled))
            assert box.x1 >= box.x0 and box.y1 >= box.y0
            assert box.x0 >= -1 and box.y0 >= -1
            assert box.x1 <= geometry["width"] + 1
            assert box.y1 <= geometry["height"] + 1

        # Compare that same transform with PyMuPDF's rendered, rotated page at
        # 2x. Dark glyph pixels should fall inside their mapped word rectangles.
        source = fitz.open(stream=output.getvalue(), filetype="pdf")
        pix = source[0].get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
        first_box = _to_pdfjs_default_viewport(
            mapped_words[0]["bbox"], geometry, geometry["width"] * 2, geometry["height"] * 2
        )
        left = max(0, int(first_box.x0) - pix.x)
        top = max(0, int(first_box.y0) - pix.y)
        right = min(pix.width, int(first_box.x1 + 1) - pix.x)
        bottom = min(pix.height, int(first_box.y1 + 1) - pix.y)
        channels = pix.n
        ink_found = any(
            min(pix.samples[(y * pix.width + x) * channels : (y * pix.width + x) * channels + 3]) < 230
            for y in range(top, bottom)
            for x in range(left, right)
        )
        assert ink_found
        source.close()


def test_document_page_response_includes_word_map_and_transform_metadata():
    pages, _ = extract_pages(_pdf_with_pages([("This page contains enough words to test the response metadata.", 0)]))
    page = pages[0]
    response = DocumentPageResponse(
        id=uuid4(), document_id=uuid4(), page_number=page.page_number,
        raw_text=page.text, word_map=page.word_map, page_geometry=page.geometry,
    )
    payload = response.model_dump()
    assert payload["word_map"] == page.word_map
    assert payload["page_geometry"]["pdf_to_pymupdf_matrix"] == page.geometry["pdf_to_pymupdf_matrix"]


def test_uncertain_alignment_never_returns_offsets_or_bbox():
    # Ligature-style text differences must not be normalized into a speculative
    # source match. A two-token sequence is intentionally not present verbatim.
    words = [
        (10, 20, 30, 30, "ofﬁce", 0, 0, 0),
        (35, 20, 50, 30, "policy", 0, 0, 1),
    ]
    mapped = _align_words_to_text("office policy", words)
    assert len(mapped) == 2
    assert all(item["bbox"] is None for item in mapped)
    assert all(item["start_offset"] is None and item["end_offset"] is None for item in mapped)


def test_duplicate_identical_line_is_marked_unavailable():
    words = [(1, 2, 3, 4, "Repeated", 0, 0, 0), (4, 2, 6, 4, "line", 0, 0, 1)]
    mapped = _align_words_to_text("Repeated line\nRepeated line", words)
    assert all(item["start_offset"] is None for item in mapped)


def test_duplicate_geometry_words_cannot_claim_the_same_text_span():
    words = [
        (1, 2, 3, 4, "Same", 0, 0, 0),
        (4, 2, 6, 4, "line", 0, 0, 1),
        (10, 2, 12, 4, "Same", 1, 0, 0),
        (13, 2, 15, 4, "line", 1, 0, 1),
    ]
    mapped = _align_words_to_text("Same line", words)
    assert all(item["start_offset"] is None and item["bbox"] is None for item in mapped)


def test_different_word_reading_order_fails_closed():
    # Simulates two extractors enumerating a line differently. It must not
    # attach the first bbox to a different source token by token-level search.
    words = [
        (100, 10, 130, 20, "Second", 0, 0, 0),
        (10, 10, 35, 20, "First", 0, 0, 1),
        (140, 10, 165, 20, "column", 0, 0, 2),
    ]
    mapped = _align_words_to_text("First column Second", words)
    assert all(item["start_offset"] is None and item["bbox"] is None for item in mapped)


def test_alignment_indexes_page_lines_once_and_keeps_exact_offsets(monkeypatch):
    lines = [f"Unrelated contract text on source line {index}." for index in range(250)]
    lines.insert(173, "Security review occurs annually and exceptions require approval.")
    raw_text = "\n".join(lines)
    source_line = lines[173]
    source_offset = raw_text.index(source_line)
    words = [
        (10, 10, 40, 20, "Security", 0, 0, 0),
        (45, 10, 80, 20, "review", 0, 0, 1),
        (85, 10, 125, 20, "occurs", 0, 0, 2),
        (130, 10, 160, 20, "annually", 0, 0, 3),
        (165, 10, 190, 20, "and", 0, 0, 4),
        (195, 10, 245, 20, "exceptions", 0, 0, 5),
        (250, 10, 295, 20, "require", 0, 0, 6),
        (300, 10, 360, 20, "approval.", 0, 0, 7),
    ]
    original_line_ranges = pdf_extractor._line_ranges
    iteration_count = 0

    def counted_line_ranges(text):
        nonlocal iteration_count
        iteration_count += 1
        yield from original_line_ranges(text)

    monkeypatch.setattr(pdf_extractor, "_line_ranges", counted_line_ranges)
    mapped = _align_words_to_text(raw_text, words)

    assert iteration_count == 1
    assert all(item["start_offset"] is not None for item in mapped)
    assert raw_text[mapped[0]["start_offset"]:mapped[-1]["end_offset"]] == source_line
    assert mapped[0]["start_offset"] == source_offset

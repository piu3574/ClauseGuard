from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from app.services.evidence_provenance import (
    match_validated_evidence_to_chunk,
    validate_evidence_mappings,
)


def test_evidence_link_metadata_matches_nullable_offset_and_state_contract():
    from sqlalchemy import Integer
    from sqlalchemy.dialects.postgresql import JSONB
    from app.db.models import DocumentPage, EvidenceLink, PolicyChunk

    page_columns = DocumentPage.__table__.c
    assert isinstance(page_columns.word_map.type, JSONB) and page_columns.word_map.nullable
    assert isinstance(page_columns.page_geometry.type, JSONB) and page_columns.page_geometry.nullable
    assert isinstance(PolicyChunk.__table__.c.start_offset.type, Integer)
    assert isinstance(PolicyChunk.__table__.c.end_offset.type, Integer)
    columns = EvidenceLink.__table__.c
    assert isinstance(columns.start_offset.type, Integer)
    assert isinstance(columns.end_offset.type, Integer)
    assert columns.start_offset.nullable and columns.end_offset.nullable
    assert not columns.mapping_status.nullable
    assert columns.mapping_status.server_default.arg == "UNAVAILABLE"
    names = {constraint.name for constraint in EvidenceLink.__table__.constraints}
    assert {
        "ck_evidence_links_source_offsets",
        "ck_evidence_links_mapping_status",
        "ck_evidence_links_mapping_offsets",
    } <= names


def _rows(items):
    result = MagicMock()
    result.scalars.return_value.all.return_value = items
    return result


def _run(coroutine):
    try:
        coroutine.send(None)
    except StopIteration as result:
        return result.value
    raise AssertionError("Mocked provenance validation unexpectedly suspended")


def test_exact_source_range_is_validated_and_multiple_links_stay_distinct():
    document_id, chunk_id = uuid4(), uuid4()
    raw = "Header. Vendor shall encrypt data. Notice follows."
    chunk_start = raw.index("Vendor")
    chunk_text = "Vendor shall encrypt data."
    chunk = SimpleNamespace(
        id=chunk_id, document_id=document_id, page_number=1,
        start_offset=chunk_start, end_offset=chunk_start + len(chunk_text),
        chunk_text=chunk_text,
    )
    page = SimpleNamespace(document_id=document_id, page_number=1, raw_text=raw)
    session = AsyncMock()
    session.execute = AsyncMock(side_effect=[_rows([page]), _rows([chunk])])
    first, second = chunk_start, chunk_start + 7
    finding_id = uuid4()
    records = [
        {"finding_id": finding_id, "document_id": document_id, "chunk_id": chunk_id,
         "page_number": 1, "passage_text": "Vendor", "start_offset": first,
         "end_offset": first + 6},
        {"finding_id": finding_id, "document_id": document_id, "chunk_id": chunk_id,
         "page_number": 1, "passage_text": "shall encrypt data.", "start_offset": second,
         "end_offset": second + len("shall encrypt data.")},
    ]

    mapped = _run(validate_evidence_mappings(session, records))
    assert [item["mapping_status"] for item in mapped] == ["VALIDATED", "VALIDATED"]
    assert [raw[item["start_offset"]:item["end_offset"]] for item in mapped] == [
        "Vendor", "shall encrypt data."
    ]
    assert {item["finding_id"] for item in mapped} == {finding_id}


def test_out_of_range_or_wrong_quote_mapping_is_invalid_and_cleared():
    document_id, chunk_id = uuid4(), uuid4()
    raw, chunk_text = "Vendor shall encrypt data.", "Vendor shall encrypt data."
    chunk = SimpleNamespace(
        id=chunk_id, document_id=document_id, page_number=2,
        start_offset=0, end_offset=len(chunk_text), chunk_text=chunk_text,
    )
    page = SimpleNamespace(document_id=document_id, page_number=2, raw_text=raw)
    session = AsyncMock()
    session.execute = AsyncMock(side_effect=[_rows([page]), _rows([chunk])])
    mapped = _run(validate_evidence_mappings(session, [{
        "document_id": document_id, "chunk_id": chunk_id, "page_number": 2,
        "passage_text": "invented", "start_offset": len(raw) + 1,
        "end_offset": len(raw) + 9,
    }]))
    assert mapped[0]["mapping_status"] == "INVALID"
    assert mapped[0]["start_offset"] is None
    assert mapped[0]["end_offset"] is None
    assert mapped[0]["passage_text"] == "invented"


def test_missing_offsets_are_unavailable_not_validated():
    document_id, chunk_id = uuid4(), uuid4()
    raw = "Vendor shall encrypt data."
    chunk = SimpleNamespace(
        id=chunk_id, document_id=document_id, page_number=1,
        start_offset=None, end_offset=None, chunk_text=raw,
    )
    page = SimpleNamespace(document_id=document_id, page_number=1, raw_text=raw)
    session = AsyncMock()
    session.execute = AsyncMock(side_effect=[_rows([page]), _rows([chunk])])
    mapped = _run(validate_evidence_mappings(session, [{
        "document_id": document_id, "chunk_id": chunk_id, "page_number": 1,
        "passage_text": raw, "start_offset": None, "end_offset": None,
    }]))
    assert mapped[0]["mapping_status"] == "UNAVAILABLE"
    assert mapped[0]["start_offset"] is None
    assert mapped[0]["passage_text"] == raw


def _remap_fixture(raw: str, passage_start: int):
    document_id = uuid4()
    page = SimpleNamespace(document_id=document_id, page_number=1, raw_text=raw)
    passage = "target evidence"
    evidence = SimpleNamespace(
        document_id=document_id,
        page_number=1,
        passage_text=passage,
        start_offset=passage_start,
        end_offset=passage_start + len(passage),
        mapping_status="VALIDATED",
    )
    return document_id, page, evidence, passage


def test_remap_validated_evidence_to_unique_containing_chunk():
    raw = "Prefix. target evidence. Suffix."
    start = raw.index("target evidence")
    document_id, page, evidence, passage = _remap_fixture(raw, start)
    chunk_id = uuid4()
    chunk_start = 0
    chunk_end = len(raw)
    chunk = SimpleNamespace(
        id=chunk_id, document_id=document_id, page_number=1,
        start_offset=chunk_start, end_offset=chunk_end,
        chunk_text=raw[chunk_start:chunk_end],
    )

    assert match_validated_evidence_to_chunk(
        evidence=evidence, page=page, new_chunks=[chunk]
    ) == chunk_id
    assert evidence.passage_text == passage
    assert (evidence.start_offset, evidence.end_offset) == (start, start + len(passage))


@pytest.mark.parametrize("status", ["UNAVAILABLE", "INVALID"])
def test_remap_never_promotes_previously_unvalidated_evidence(status):
    raw = "target evidence"
    document_id, page, evidence, _ = _remap_fixture(raw, 0)
    evidence.mapping_status = status
    chunk = SimpleNamespace(
        id=uuid4(), document_id=document_id, page_number=1,
        start_offset=0, end_offset=len(raw), chunk_text=raw,
    )

    assert match_validated_evidence_to_chunk(
        evidence=evidence, page=page, new_chunks=[chunk]
    ) is None
    assert evidence.mapping_status == status


@pytest.mark.parametrize("offsets", [
    (None, None),
    (-1, 14),
    (0, 3),  # valid-shaped range, but does not equal the saved passage
])
def test_remap_rejects_missing_or_invalid_canonical_source_offsets(offsets):
    raw = "target evidence"
    document_id, page, evidence, _ = _remap_fixture(raw, 0)
    evidence.start_offset, evidence.end_offset = offsets
    chunk = SimpleNamespace(
        id=uuid4(), document_id=document_id, page_number=1,
        start_offset=0, end_offset=len(raw), chunk_text=raw,
    )

    assert match_validated_evidence_to_chunk(
        evidence=evidence, page=page, new_chunks=[chunk]
    ) is None


def test_remap_rejects_chunk_without_exact_canonical_offsets_or_containment():
    raw = "target evidence with more text"
    document_id, page, evidence, _ = _remap_fixture(raw, 0)
    wrong_text = SimpleNamespace(
        id=uuid4(), document_id=document_id, page_number=1,
        start_offset=0, end_offset=len(raw), chunk_text="different text",
    )
    too_short = SimpleNamespace(
        id=uuid4(), document_id=document_id, page_number=1,
        start_offset=0, end_offset=5, chunk_text=raw[:5],
    )

    assert match_validated_evidence_to_chunk(
        evidence=evidence, page=page, new_chunks=[wrong_text, too_short]
    ) is None


def test_remap_rejects_multiple_qualifying_chunks_as_ambiguous():
    raw = "target evidence"
    document_id, page, evidence, _ = _remap_fixture(raw, 0)
    chunks = [
        SimpleNamespace(
            id=uuid4(), document_id=document_id, page_number=1,
            start_offset=0, end_offset=len(raw), chunk_text=raw,
        )
        for _ in range(2)
    ]

    assert match_validated_evidence_to_chunk(
        evidence=evidence, page=page, new_chunks=chunks
    ) is None


def test_repeated_passage_text_maps_by_saved_occurrence_offsets():
    raw = "target evidence; other text; target evidence"
    first = raw.index("target evidence")
    second = raw.rindex("target evidence")
    document_id, page, evidence, _ = _remap_fixture(raw, second)
    chunks = [
        SimpleNamespace(
            id=uuid4(), document_id=document_id, page_number=1,
            start_offset=start, end_offset=start + len("target evidence"),
            chunk_text="target evidence",
        )
        for start in (first, second)
    ]

    assert match_validated_evidence_to_chunk(
        evidence=evidence, page=page, new_chunks=chunks
    ) == chunks[1].id


def test_legacy_persistence_retains_policy_and_contract_chunk_ids():
    from app.db.models import EvidenceLink
    from app.services.compliance import Citation, ComplianceResult, Verdict, _persist_finding
    from app.services.retrieval import RetrievalResult

    policy_document, contract_document = uuid4(), uuid4()
    policy_chunk, contract_chunk = uuid4(), uuid4()
    session = AsyncMock()
    session.execute = AsyncMock(side_effect=[_rows([]), _rows([])])
    added = []
    session.add = added.append
    session.add_all = lambda records: added.extend(records)
    policy_hit = RetrievalResult(
        chunk_id=policy_chunk, document_id=policy_document, document_name="policy",
        document_type="policy", page_number=1, chunk_index=0,
        chunk_text="Policy text.", rrf_score=1.0, semantic_rank=1,
        fts_rank=1, cosine_distance=0.0, start_offset=0, end_offset=12,
    )
    result = ComplianceResult(
        verdict=Verdict.NEEDS_REVIEW, summary="Review", explanation="Review evidence.",
        confidence=0.0, policy_citations=[], contract_citations=[Citation(
            document_id=contract_document, chunk_id=contract_chunk, page_number=2,
            quoted_text="Contract text.", document_type="vendor_contract",
        )], method="llm",
    )

    _run(_persist_finding(session, uuid4(), result, [policy_hit]))
    links = [item for item in added if isinstance(item, EvidenceLink)]
    assert {item.chunk_id for item in links} == {policy_chunk, contract_chunk}
    assert len(links) == 2

"""Focused tests for chunk-scoped sentence-ID policy evidence."""

from __future__ import annotations

import json
import uuid

import pytest

from app.db.models import PolicyChunk
from app.services.policy_analysis import (
    PolicyAnalysisError,
    _extract_policy_requirements,
    _label_source_sentences,
    _split_source_sentences,
)


def _chunk(text: str, chunk_id=None) -> PolicyChunk:
    return PolicyChunk(
        id=chunk_id or uuid.uuid4(),
        document_id=uuid.uuid4(),
        page_number=3,
        chunk_index=0,
        chunk_text=text,
        embedding=None,
    )


class _Provider:
    def __init__(self, responses):
        self.responses = list(responses)
        self.messages = []

    async def chat(self, system_prompt, user_message, *, max_tokens=None):
        self.messages.append((system_prompt, user_message))
        return self.responses.pop(0)


def _run(coro):
    try:
        coro.send(None)
    except StopIteration as completed:
        return completed.value
    raise AssertionError("The mocked extraction unexpectedly suspended.")


def _response(requirement: str, sentence_ids) -> str:
    return json.dumps({"requirements": [{
        "requirement": requirement,
        "source_sentence_ids": sentence_ids,
    }]})


def test_valid_sentence_id_resolves_to_exact_original_sentence():
    source = "The vendor must encrypt sensitive data at rest. Notice follows."
    chunk = _chunk(source)
    sentence_map, _ = _label_source_sentences(chunk.id, source)
    sentence_id = next(key for key, value in sentence_map.items() if "encrypt" in value)

    result = _run(_extract_policy_requirements(
        [chunk], chunk.document_id,
        _Provider([_response("Encrypt sensitive data at rest.", [sentence_id])]),
    ))

    assert len(result) == 1
    assert result[0].sources[0].chunk.id == chunk.id
    assert result[0].sources[0].quote == sentence_map[sentence_id]
    assert result[0].sources[0].quote in source


def test_fabricated_sentence_id_is_rejected():
    chunk = _chunk("Vendors must encrypt sensitive data at rest.")
    fabricated = f"{chunk.id.hex}-S99"
    response = _response("Encrypt sensitive data.", [fabricated])

    with pytest.raises(PolicyAnalysisError, match="invalid structure"):
        _run(_extract_policy_requirements(
            [chunk], chunk.document_id, _Provider([response, response]),
        ))


def test_sentence_id_from_another_chunk_is_rejected():
    first = _chunk("The vendor must notify the organization within 48 hours.")
    other = _chunk("The vendor must encrypt sensitive data at rest.")
    other_map, _ = _label_source_sentences(other.id, other.chunk_text)
    foreign_id = next(iter(other_map))
    response = _response("Notify within 48 hours.", [foreign_id])

    with pytest.raises(PolicyAnalysisError, match="invalid structure"):
        _run(_extract_policy_requirements(
            [first], first.document_id, _Provider([response, response]),
        ))


def test_missing_sentence_id_is_rejected():
    chunk = _chunk("The vendor must encrypt sensitive data at rest.")
    response = json.dumps({"requirements": [{"requirement": "Encrypt sensitive data."}]})

    with pytest.raises(PolicyAnalysisError, match="invalid structure"):
        _run(_extract_policy_requirements(
            [chunk], chunk.document_id, _Provider([response, response]),
        ))


def test_requirement_can_reference_multiple_supporting_sentences():
    first = "The vendor must notify the organization of a security incident."
    second = "Notice is due within 48 hours after discovery."
    source = first + "\r\n" + second
    chunk = _chunk(source)
    sentence_map, _ = _label_source_sentences(chunk.id, source)
    ids = list(sentence_map)

    result = _run(_extract_policy_requirements(
        [chunk], chunk.document_id,
        _Provider([_response("Notify security incidents within 48 hours.", ids)]),
    ))

    assert len(result) == 1
    assert [item.quote for item in result[0].sources] == [first, second]
    assert all(item.chunk.id == chunk.id and item.chunk.page_number == 3 for item in result[0].sources)


def test_original_source_slices_preserve_unicode_and_line_endings():
    source = "Vendor\u00a0shall protect e\u0301vidence.\r\nNotice follows."
    chunk = _chunk(source)
    sentence_map, _ = _label_source_sentences(chunk.id, source)
    ids = list(sentence_map)

    result = _run(_extract_policy_requirements(
        [chunk], chunk.document_id,
        _Provider([_response("Protect evidence and provide notice.", ids)]),
    ))

    assert [item.quote for item in result[0].sources] == list(sentence_map.values())
    assert all(item.quote in source for item in result[0].sources)
    assert result[0].sources[0].quote == "Vendor\u00a0shall protect e\u0301vidence."


@pytest.mark.parametrize("bad_item", [
    {"requirement": "Encrypt data.", "source_sentence_ids": "S1"},
    {"requirement": "Encrypt data.", "source_sentence_ids": []},
    {"requirement": "Encrypt data.", "source_sentence_ids": [None]},
    {"requirement": "Encrypt data.", "source_sentence_ids": ["S1"], "supporting_quote": "invented"},
    {"requirement": "Encrypt data.", "candidate_locator": "Vendors encrypt all customer records everywhere."},
])
def test_invalid_model_response_is_rejected(bad_item):
    chunk = _chunk("Vendors encrypt sensitive data.")
    response = json.dumps({"requirements": [bad_item]})

    with pytest.raises(PolicyAnalysisError, match="invalid structure"):
        _run(_extract_policy_requirements(
            [chunk], chunk.document_id, _Provider([response, response]),
        ))


def test_sentence_splitter_keeps_abbreviations_and_returns_source_slices():
    source = "Use e.g. AES-256. Notify within 48 hours."
    assert _split_source_sentences(source) == ["Use e.g. AES-256.", "Notify within 48 hours."]

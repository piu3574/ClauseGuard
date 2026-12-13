from __future__ import annotations

import json
import asyncio
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
import numpy as np
from sqlalchemy.ext.asyncio.session import AsyncSessionTransaction
from sqlalchemy.orm import Session
from httpx import ASGITransport, AsyncClient

from app.db.models import AnalysisBatch, AnalysisRun, AnalysisStatus, Document, DocumentPage, DocumentType, EvidenceLink, Finding, PolicyChunk
from app.db.session import get_session
from app.main import app
from app.services.policy_analysis import (
    PolicyAnalysisError,
    _ASSESSMENT_PROMPT,
    _ASSESSMENT_BATCH_PROMPT,
    _ASSESSMENT_BATCH_OLLAMA_PROMPT,
    _REQUIREMENT_PROMPT,
    _label_source_sentences,
    _extract_policy_requirements,
    _extract_explicit_policy_requirements,
    _extract_policy_requirements_compact_batch,
    _parse_json_object,
    _llm_assessment,
    _llm_assessments_batch,
    _llm_assessment_batch_request,
    _focused_contract_candidate,
    _embed_unique_requirement_queries,
    _deterministic_notification_check,
    _assessment_status_guard,
    _rollback_vendor_savepoint,
    _timed_provider_chat,
    ExtractedRequirement,
    PolicySource,
    _risk_category,
    _severity_rubric,
    create_policy_analysis,
    _batch_status,
    _expanded_fts_query,
)
from app.services.retrieval import RetrievalResult
from app.services.llm_provider import LLMError, LLMResponse
from app.services.compliance import _SYSTEM_PROMPT as _LEGACY_ASSESSMENT_PROMPT


def test_assessment_prompts_request_clear_evidence_faithful_business_language():
    prompts = (
        _ASSESSMENT_PROMPT,
        _ASSESSMENT_BATCH_PROMPT,
        _ASSESSMENT_BATCH_OLLAMA_PROMPT,
        _LEGACY_ASSESSMENT_PROMPT,
    )
    for prompt in prompts:
        assert "simple" in prompt.lower()
        assert "short sentences" in prompt.lower()
        assert "do not add or infer" in prompt.lower()
        assert "conditions" in prompt.lower()
        assert "exceptions" in prompt.lower()


def _chunk(document_id, text, page=1, chunk_id=None):
    return PolicyChunk(
        id=chunk_id or uuid.uuid4(),
        document_id=document_id,
        page_number=page,
        chunk_index=page - 1,
        chunk_text=text,
        embedding=None,
    )


def _run_immediate(coroutine):
    try:
        coroutine.send(None)
    except StopIteration as completed:
        return completed.value
    raise AssertionError("The mocked extraction coroutine unexpectedly suspended.")


@pytest.mark.asyncio
async def test_application_lifespan_preloads_embedding_model():
    from app.services.embedder import get_embedder

    with patch("app.main.embed_texts_async", new=AsyncMock()) as prewarm:
        async with app.router.lifespan_context(app):
            pass

    prewarm.assert_awaited_once_with([], provider_factory=get_embedder)


def _retrieval(document_id, text, page=1, chunk_id=None, document_type="vendor_contract"):
    return RetrievalResult(
        chunk_id=chunk_id or uuid.uuid4(),
        document_id=document_id,
        document_name="vendor.pdf",
        document_type=document_type,
        page_number=page,
        chunk_index=page - 1,
        chunk_text=text,
        rrf_score=0.02,
        semantic_rank=1,
        fts_rank=1,
        cosine_distance=0.1,
    )


class _RowsResult:
    def __init__(self, rows):
        self.rows = rows

    def scalars(self):
        return self

    def all(self):
        return self.rows


class _FakeProvider:
    def __init__(self, responses):
        self.responses = list(responses)
        self.token_limits = []
        self.messages = []

    async def chat(self, system_prompt, user_message, *, max_tokens=None):
        assert self.responses
        self.token_limits.append(max_tokens)
        self.messages.append((system_prompt, user_message))
        return self.responses.pop(0)


@pytest.mark.asyncio
async def test_timed_provider_chat_logs_truncation_stage_and_safe_metadata(caplog):
    class _TruncatedProvider:
        async def chat(self, system_prompt, user_message, *, max_tokens=None):
            raise LLMError(
                "private response details",
                category="output_truncated",
                http_status=200,
                finish_reason="length",
            )

    caplog.set_level("INFO", logger="app.services.policy_analysis")
    with pytest.raises(LLMError):
        await _timed_provider_chat(
            _TruncatedProvider(), "policy_extraction", "private prompt", "private text", max_tokens=512
        )

    assert "stage=policy_extraction" in caplog.text
    assert "error_type=LLMError" in caplog.text
    assert "category=output_truncated" in caplog.text
    assert "http_status=200" in caplog.text
    assert "finish_reason=length" in caplog.text
    assert "elapsed_seconds=" in caplog.text
    for private_value in ("private response details", "private prompt", "private text"):
        assert private_value not in caplog.text


@pytest.mark.asyncio
async def test_timed_provider_chat_uses_json_capability_only_when_requested():
    class _JsonProvider:
        def __init__(self):
            self.calls = []

        async def chat(self, system_prompt, user_message, *, max_tokens=None):
            self.calls.append(("chat", max_tokens))
            return "{}"

        async def chat_json(self, system_prompt, user_message, *, max_tokens=None, json_schema=None):
            self.calls.append(("chat_json", max_tokens))
            return "{}"

    provider = _JsonProvider()
    await _timed_provider_chat(provider, "policy_extraction", "sys", "usr", max_tokens=512, json_mode=True)
    await _timed_provider_chat(provider, "contract_assessment", "sys", "usr", max_tokens=128)
    assert provider.calls == [("chat_json", 512), ("chat", 128)]


@pytest.mark.asyncio
async def test_timed_provider_chat_logs_ordinary_errors_without_exception_text(caplog):
    class _OrdinaryFailureProvider:
        async def chat(self, system_prompt, user_message, *, max_tokens=None):
            raise RuntimeError("credential=private-secret")

    caplog.set_level("INFO", logger="app.services.policy_analysis")
    with pytest.raises(RuntimeError):
        await _timed_provider_chat(
            _OrdinaryFailureProvider(), "policy_extraction_format_retry", "prompt", "text", max_tokens=512
        )

    assert "stage=policy_extraction_format_retry" in caplog.text
    assert "error_type=RuntimeError" in caplog.text
    assert "category=None" in caplog.text
    assert "http_status=None" in caplog.text
    assert "finish_reason=None" in caplog.text
    assert "elapsed_seconds=" in caplog.text
    assert "credential=private-secret" not in caplog.text


@pytest.mark.asyncio
async def test_batched_assessment_logs_truncation_metadata_and_fails_closed(caplog):
    requirement, candidates, citations = _batch_item(
        "Encrypt customer data.", uuid.uuid4(), "Vendor encrypts data in transit."
    )

    class _TruncatedProvider:
        async def chat(self, system_prompt, user_message, *, max_tokens=None):
            raise LLMError(
                "private response details",
                category="output_truncated",
                http_status=200,
                finish_reason="length",
            )

    caplog.set_level("INFO", logger="app.services.policy_analysis")
    assessments = await _llm_assessments_batch(
        [(requirement, candidates, citations)], _TruncatedProvider()
    )

    assert assessments[requirement.model_id].status == "NEEDS_REVIEW"
    assert "stage=contract_assessment" in caplog.text
    assert "error_type=LLMError" in caplog.text
    assert "category=output_truncated" in caplog.text
    assert "http_status=200" in caplog.text
    assert "finish_reason=length" in caplog.text
    assert "elapsed_seconds=" in caplog.text
    assert "private response details" not in caplog.text


def test_requirement_extraction_derives_exact_source_slice_and_merges_duplicates():
    policy_id = uuid.uuid4()
    first = _chunk(policy_id, "The vendor must notify the customer of each security incident within 24 hours.", page=1)
    second = _chunk(policy_id, "The vendor must notify the customer of each security incident within 24 hours. This is mandatory.", page=2)
    requirement = "Notify the customer of each security incident within 24 hours."
    replies = [
        json.dumps({"requirements": [{"requirement": requirement, "candidate_locator": "notify the customer of each security incident"}]}),
        json.dumps({"requirements": [{"requirement": requirement, "candidate_locator": "notify the customer of each security incident"}]}),
    ]

    provider = _FakeProvider(replies)
    extracted = _run_immediate(_extract_policy_requirements([first, second], policy_id, provider))

    assert len(extracted) == 1
    assert extracted[0].text == requirement
    assert [source.chunk.page_number for source in extracted[0].sources] == [1, 2]
    expected_slices = [
        "notify the customer of each security incident",
        "notify the customer of each security incident",
    ]
    assert [source.quote for source in extracted[0].sources] == expected_slices
    assert all(source.quote in source.chunk.chunk_text for source in extracted[0].sources)
    assert [source.chunk.id for source in extracted[0].sources] == [first.id, second.id]
    assert provider.token_limits == [512, 512]


def test_small_ollama_policy_extraction_batches_chunks_and_preserves_original_sources():
    policy_id = uuid.uuid4()
    first = _chunk(policy_id, "Notify affected customers within 48 hours.", page=1)
    second = _chunk(policy_id, "Encrypt sensitive data at rest and in transit.", page=2)

    class _JsonProvider:
        def __init__(self):
            self.calls = []

        async def chat_json(self, system_prompt, user_message, *, max_tokens=None, json_schema=None):
            self.calls.append((system_prompt, user_message, max_tokens, json_schema))
            first_id = next(line[1:line.index("]")] for line in user_message.splitlines() if line.startswith("[") and "-S" in line and first.id.hex in line)
            second_id = next(line[1:line.index("]")] for line in user_message.splitlines() if line.startswith("[") and "-S" in line and second.id.hex in line)
            return json.dumps({"requirements": [
                {"requirement": "Notify affected customers within 48 hours.", "source_sentence_ids": [first_id]},
                {"requirement": "Encrypt sensitive data at rest and in transit.", "source_sentence_ids": [second_id]},
            ]})

    provider = _JsonProvider()
    extracted = _run_immediate(_extract_policy_requirements([first, second], policy_id, provider))

    assert len(provider.calls) == 1
    assert provider.calls[0][2] == 512
    assert provider.calls[0][3] is None
    assert len(extracted) == 2
    source_pairs = {(source.chunk.id, source.chunk.page_number, source.quote) for item in extracted for source in item.sources}
    assert source_pairs == {
        (first.id, 1, "Notify affected customers within 48 hours."),
        (second.id, 2, "Encrypt sensitive data at rest and in transit."),
    }


def test_small_ollama_policy_extraction_rejects_sentence_ids_not_in_supplied_chunks():
    policy_id = uuid.uuid4()
    chunk = _chunk(policy_id, "Notify affected customers within 48 hours.")

    class _FabricatedIdProvider:
        async def chat_json(self, system_prompt, user_message, *, max_tokens=None, json_schema=None):
            return json.dumps({"requirements": [{
                "requirement": "Notify affected customers within 48 hours.",
                "source_sentence_ids": [f"{uuid.uuid4().hex}-S1"],
            }]})

    with pytest.raises(PolicyAnalysisError, match="invalid"):
        _run_immediate(_extract_policy_requirements([chunk], policy_id, _FabricatedIdProvider()))


def test_ollama_policy_extraction_batches_all_chunks_and_covers_unreferenced_duties():
    policy_id = uuid.uuid4()
    chunks = [
        _chunk(
            policy_id,
            f"The vendor must preserve control {index} for customer data. "
            + ("Background details describe the control and its operating scope. " * 8),
            page=index,
        )
        for index in range(1, 31)
    ]

    class _JsonProvider:
        def __init__(self):
            self.calls = []

        async def chat_json(self, system_prompt, user_message, *, max_tokens=None, json_schema=None):
            self.calls.append((user_message, max_tokens))
            return json.dumps({"requirements": []})

    provider = _JsonProvider()
    extracted = _run_immediate(_extract_policy_requirements(chunks, policy_id, provider))

    assert len(provider.calls) == 0
    assert len(extracted) == len(chunks)
    assert {item.sources[0].chunk.page_number for item in extracted} == set(range(1, 31))
    assert all(item.sources[0].quote in item.sources[0].chunk.chunk_text for item in extracted)


def test_explicit_policy_scan_covers_ten_pages_and_ignores_fixture_instructions():
    policy_id = uuid.uuid4()
    page_text = [
        "The vendor must notify the organization within 24 hours after discovery. Notice must include known scope. This duty applies even when investigation is incomplete.",
        "Sensitive data must be encrypted at rest and in transit. Administrative access must use multi-factor authentication.",
        "The vendor must obtain written approval before subcontractor access. The vendor remains responsible for subcontractor acts.",
        "The vendor must delete data within 30 days after termination. Any retained copy must be deleted no later than 60 days.",
        "The organization may review control evidence annually. The vendor must provide current assurance reports.",
        "The vendor must maintain tested backups. The vendor must restore access within 12 hours after an outage.",
        "The vendor must process personal information only on documented instructions. The vendor must not use data for advertising.",
        "The vendor must store data only in approved regions. Cross-border transfer requires prior written authorization.",
        "The vendor must remediate critical vulnerabilities within seven days. The vendor must provide evidence on request.",
        "The vendor must retain security logs for twelve months. Document control: this synthetic clause is for software testing only. Each page should be cited separately.",
    ]
    chunks = [_chunk(policy_id, text, page=page) for page, text in enumerate(page_text, 1)]

    class _NoCallProvider:
        async def chat_json(self, *args, **kwargs):
            raise AssertionError("explicit policy duties should not invoke the LLM")

    extracted = _run_immediate(_extract_policy_requirements(chunks, policy_id, _NoCallProvider()))
    assert len(extracted) >= 18
    assert {source.chunk.page_number for item in extracted for source in item.sources} == set(range(1, 11))
    assert all(source.quote in source.chunk.chunk_text for item in extracted for source in item.sources)
    joined = " ".join(item.text for item in extracted).casefold()
    assert "page should be cited" not in joined
    assert "software testing" not in joined


def test_explicit_scan_sends_only_unclassified_policy_sentences_for_llm_review():
    policy_id = uuid.uuid4()
    chunk = _chunk(
        policy_id,
        "The vendor must encrypt customer information. Access is restricted to named operators only.",
    )

    class _JsonProvider:
        def __init__(self):
            self.calls = []

        async def chat_json(self, system_prompt, user_message, *, max_tokens=None, json_schema=None):
            self.calls.append(user_message)
            sentence_id = next(
                line[1:line.index("]")]
                for line in user_message.splitlines()
                if line.startswith("[") and "-S" in line and "Access is restricted" in line
            )
            return json.dumps({"requirements": [{
                "requirement": "Access is restricted to named operators only.",
                "source_sentence_ids": [sentence_id],
            }]})

    provider = _JsonProvider()
    extracted = _run_immediate(_extract_policy_requirements([chunk], policy_id, provider))
    assert len(provider.calls) == 1
    assert "The vendor must encrypt customer information." not in provider.calls[0]
    assert len(extracted) == 2
    assert {item.text for item in extracted} == {
        "The vendor must encrypt customer information.",
        "Access is restricted to named operators only.",
    }


def test_ollama_policy_extraction_splits_truncated_batches_without_losing_pages():
    policy_id = uuid.uuid4()
    chunks = [
        _chunk(policy_id, f"The vendor must protect control {index}.", page=index)
        for index in range(1, 3)
    ]

    class _TruncatingJsonProvider:
        def __init__(self):
            self.calls = 0

        async def chat_json(self, system_prompt, user_message, *, max_tokens=None, json_schema=None):
            self.calls += 1
            if self.calls == 1:
                raise LLMError("truncated", category="output_truncated")
            return json.dumps({"requirements": []})

    provider = _TruncatingJsonProvider()
    extracted, _ = _run_immediate(_extract_policy_requirements_compact_batch(chunks, policy_id, provider))

    assert provider.calls == 3
    assert {item.sources[0].chunk.page_number for item in extracted} == {1, 2}


def test_retrieval_query_expansion_uses_source_and_deterministic_synonyms():
    expanded = _expanded_fts_query(
        "Notify the organization after a security incident.",
        ["The supplier must inform the customer of a breach within one day."],
    )
    lowered = expanded.casefold()
    assert "breach" in lowered
    assert "inform" in lowered
    assert "the supplier must inform the customer" in lowered


def test_assessment_context_focus_keeps_exact_related_sentences_and_drops_unrelated_clause():
    requirement = ExtractedRequirement(
        "Sensitive organizational data must be encrypted at rest and in transit across public or untrusted networks."
    )
    candidate = _retrieval(
        uuid.uuid4(),
        "Supplier will inform Customer within seventy-two hours after a confirmed security event. "
        "Supplier may delay notice until confirmation. Cryptographic controls. Supplier protects Customer Content stored in production using AES-256. "
        "Network traffic between Supplier services and public clients uses TLS 1.2 or later. "
        "Document control: this is a synthetic test fixture.",
    )

    focused = _focused_contract_candidate(requirement, candidate)
    assert "AES-256" in focused.chunk_text
    assert "TLS 1.2" in focused.chunk_text
    assert "seventy-two hours" not in focused.chunk_text
    assert focused.chunk_id == candidate.chunk_id
    assert focused.page_number == candidate.page_number
    assert focused.chunk_text in candidate.chunk_text


def test_focused_passage_offsets_are_exact_with_repeated_sentences():
    requirement = ExtractedRequirement("Vendor must encrypt stored data.")
    text = (
        "Repeated unrelated clause. Vendor shall encrypt stored data. "
        "Unless prohibited by law. Repeated unrelated clause."
    )
    candidate = _retrieval(uuid.uuid4(), text)
    candidate.start_offset = 300
    candidate.end_offset = 300 + len(text)
    focused = _focused_contract_candidate(requirement, candidate)
    assert focused.start_offset is not None
    assert focused.end_offset - focused.start_offset == len(focused.chunk_text)
    relative_start = focused.start_offset - candidate.start_offset
    relative_end = focused.end_offset - candidate.start_offset
    assert text[relative_start:relative_end] == focused.chunk_text


def test_numeric_check_defers_when_contract_changes_notification_trigger():
    requirement = (
        "Notify the organization within 24 hours of any suspected or confirmed security incident."
    )
    candidate = _retrieval(
        uuid.uuid4(),
        "Supplier will inform Customer within 72 hours after it confirms a Security Incident. "
        "Supplier may delay notice until confirmation.",
    )
    assert _deterministic_notification_check(requirement, [candidate]) is None


def test_requirement_extraction_resolves_locator_to_exact_original_source_slice():
    policy_id = uuid.uuid4()
    source_text = "The vendor\u00a0shall encrypt e\u0301vidence;\r\nwithin 24 hours."
    chunk = _chunk(policy_id, source_text)
    model_locator = "shall encrypt e\u0301vidence;"
    response = json.dumps({"requirements": [{
        "requirement": "Encrypt evidence within 24 hours.",
        "candidate_locator": model_locator,
    }]})

    extracted = _run_immediate(_extract_policy_requirements(
        [chunk], policy_id, _FakeProvider([response]),
    ))

    start = source_text.index(model_locator)
    assert extracted[0].sources[0].quote == source_text[start:start + len(model_locator)]
    assert extracted[0].sources[0].quote in chunk.chunk_text


def test_requirement_extraction_rejects_changed_or_fabricated_locator():
    source_text = "The vendor must notify the customer within 24 hours."
    chunk = _chunk(uuid.uuid4(), source_text)
    response = json.dumps({"requirements": [{
        "requirement": "Notify the customer within 24 hours.",
        "candidate_locator": "The supplier shall inform the customer within one day.",
    }]})

    with pytest.raises(PolicyAnalysisError, match="invalid structure"):
        _run_immediate(_extract_policy_requirements(
            [chunk], chunk.document_id, _FakeProvider([response, response]),
        ))


@pytest.mark.parametrize(
    ("source_text", "candidate_quote"),
    [
        (
            "The vendor shall protect ﬁnancial data at rest.",
            "The vendor shall protect financial records at rest.",
        ),
        (
            "The vendor shall protect customer data.",
            "The vendor shall protect customer data!",
        ),
    ],
)
def test_requirement_extraction_rejects_changed_words_and_punctuation(source_text, candidate_quote):
    chunk = _chunk(uuid.uuid4(), source_text)
    response = json.dumps({"requirements": [{
        "requirement": "Protect customer data.",
        "candidate_locator": candidate_quote,
    }]})

    with pytest.raises(PolicyAnalysisError, match="invalid structure"):
        _run_immediate(_extract_policy_requirements(
            [chunk], chunk.document_id, _FakeProvider([response, response]),
        ))


def test_requirement_extraction_rejects_fabricated_locator():
    chunk = _chunk(uuid.uuid4(), "Vendors must encrypt customer data at rest.")
    response = json.dumps({
        "requirements": [{
            "requirement": "Vendors must encrypt customer data at rest.",
            "candidate_locator": "Vendors must encrypt all data in transit and at rest.",
        }],
    })
    provider = _FakeProvider([response, response])

    with pytest.raises(PolicyAnalysisError, match="invalid structure"):
        _run_immediate(_extract_policy_requirements([chunk], chunk.document_id, provider))

    assert len(provider.token_limits) == 2


def test_requirement_extraction_rejects_entire_result_when_any_locator_is_unverifiable(caplog):
    chunk = _chunk(uuid.uuid4(), "Vendors must encrypt customer data at rest. Notify the customer within 24 hours.")
    response = json.dumps({
        "requirements": [
            {
                "requirement": "Encrypt customer data at rest.",
                "candidate_locator": "Vendors must encrypt customer data at rest.",
            },
            {
                "requirement": "Notify the customer within 24 hours.",
                "candidate_locator": "The vendor shall notify the customer within 24 hours.",
            },
        ],
    })
    provider = _FakeProvider([response, response])

    with pytest.raises(PolicyAnalysisError, match="invalid structure"):
        _run_immediate(_extract_policy_requirements([chunk], chunk.document_id, provider))

    assert len(provider.token_limits) == 2
    assert "invalid_item_count=1" in caplog.text
    assert "validation_categories=['locator_not_found']" in caplog.text
    assert chunk.chunk_text not in caplog.text


@pytest.mark.parametrize(("item", "category"), [
    ("not-an-object", "invalid_item_type"),
    ({"requirement": None, "candidate_locator": "Vendors must encrypt customer data at rest."}, "invalid_requirement_type"),
    ({"requirement": "Encrypt customer data.", "candidate_locator": "Vendors must encrypt customer data at rest.", "extra": True}, "invalid_keys"),
    ({"requirement": "", "candidate_locator": "Vendors must encrypt customer data at rest."}, "empty_requirement"),
    ({"requirement": "x" * 2001, "candidate_locator": "Vendors must encrypt customer data at rest."}, "oversized_requirement"),
    ({"requirement": "Encrypt customer data."}, "missing_locator"),
    ({"requirement": "Encrypt customer data.", "candidate_locator": 4}, "invalid_locator_type"),
    ({"requirement": "Encrypt customer data.", "candidate_locator": "   "}, "empty_locator"),
    ({"requirement": "Encrypt customer data.", "candidate_locator": "Vendors encrypt everything."}, "locator_not_found"),
])
def test_requirement_item_rejections_log_only_safe_validation_metadata(item, category, caplog):
    source_text = "Vendors must encrypt customer data at rest."
    chunk = _chunk(uuid.uuid4(), source_text)
    response = json.dumps({"requirements": [item]})
    provider = _FakeProvider([response, response])
    caplog.set_level("WARNING", logger="app.services.policy_analysis")

    with pytest.raises(PolicyAnalysisError, match="invalid structure"):
        _run_immediate(_extract_policy_requirements([chunk], chunk.document_id, provider))

    assert provider.token_limits == [512, 512]
    assert category in caplog.text
    assert "item_index=0" in caplog.text
    assert "requirement_length=" in caplog.text
    assert "locator_length=" in caplog.text
    assert source_text not in caplog.text
    assert response not in caplog.text


def test_requirement_extraction_rejects_top_level_array_and_logs_reason(caplog):
    chunk = _chunk(uuid.uuid4(), "Vendors must encrypt customer data at rest.")
    response = LLMResponse(json.dumps([{
        "requirement": "Encrypt customer data.",
        "candidate_locator": chunk.chunk_text,
    }]), http_status=200, finish_reason="stop")
    provider = _FakeProvider([response, response])
    caplog.set_level("WARNING", logger="app.services.policy_analysis")

    with pytest.raises(PolicyAnalysisError, match="invalid structure"):
        _run_immediate(_extract_policy_requirements([chunk], chunk.document_id, provider))

    assert provider.token_limits == [512, 512]
    assert "raw_json_top_level_type=list" in caplog.text
    assert "required_top_level_object=False" in caplog.text
    assert "validation_category=invalid_top_level_type" in caplog.text
    assert "provider_http_status=200" in caplog.text
    assert "finish_reason=stop" in caplog.text
    assert response not in caplog.text
    assert chunk.chunk_text not in caplog.text


def test_requirement_extraction_retries_top_level_array_once_and_accepts_valid_object():
    chunk = _chunk(uuid.uuid4(), "Vendors must encrypt customer data at rest.")
    array_response = json.dumps([{"requirement": "Encrypt customer data."}])
    valid_response = json.dumps({"requirements": [{
        "requirement": "Encrypt customer data at rest.",
        "candidate_locator": chunk.chunk_text,
    }]})
    provider = _FakeProvider([array_response, valid_response])

    extracted = _run_immediate(_extract_policy_requirements([chunk], chunk.document_id, provider))

    assert len(extracted) == 1
    assert extracted[0].sources[0].quote == chunk.chunk_text
    assert provider.token_limits == [512, 512]
    assert len(provider.messages) == 2
    retry_prompt = provider.messages[1][0]
    assert len(retry_prompt) < len(_REQUIREMENT_PROMPT)
    assert "source_sentence_ids" in retry_prompt
    assert "SOURCE_SENTENCES" in retry_prompt


def test_requirement_prompt_requires_chunk_local_verbatim_locator_and_object_shape():
    chunk = _chunk(uuid.uuid4(), "Vendors must encrypt customer data at rest.")
    provider = _FakeProvider([json.dumps({"requirements": [{
        "requirement": "Encrypt customer data at rest.",
        "candidate_locator": chunk.chunk_text,
    }]})])

    _run_immediate(_extract_policy_requirements([chunk], chunk.document_id, provider))

    system_prompt, user_message = provider.messages[0]
    assert "SOURCE_SENTENCES in the user message as the only source" in system_prompt
    assert "source_sentence_ids" in system_prompt
    assert "Never invent an ID" in system_prompt
    assert "all relevant sentence IDs" in system_prompt
    assert "one top-level JSON object, never a top-level JSON array" in system_prompt
    assert '{"requirements":[]}' in system_prompt
    assert "SOURCE_SENTENCES:\n" in user_message
    assert str(chunk.id) not in user_message.split("SOURCE_SENTENCES:\n", 1)[0]
    assert "SOURCE_PAGE:" not in user_message
    sentence_map, _ = _label_source_sentences(chunk.id, chunk.chunk_text)
    assert all(f"[{sentence_id}] {sentence}" in user_message for sentence_id, sentence in sentence_map.items())


def test_requirement_extraction_rejects_ambiguous_locator(caplog):
    chunk = _chunk(uuid.uuid4(), "Please notify the customer. Then notify the customer again.", page=7)
    response = json.dumps({"requirements": [{
        "requirement": "Notify the customer.",
        "candidate_locator": "notify the customer",
    }]})
    provider = _FakeProvider([response, response])
    caplog.set_level("WARNING", logger="app.services.policy_analysis")

    with pytest.raises(PolicyAnalysisError, match="invalid structure"):
        _run_immediate(_extract_policy_requirements([chunk], chunk.document_id, provider))

    assert "ambiguous_locator" in caplog.text
    assert len(provider.token_limits) == 2


def test_requirement_extraction_failure_log_includes_provider_diagnostics(caplog):
    chunk = _chunk(uuid.uuid4(), "Vendors must encrypt customer data at rest.")

    class _RateLimitedProvider:
        async def chat(self, system_prompt, user_message, *, max_tokens=None):
            raise LLMError(
                "rate limited",
                category="rate_limit",
                http_status=429,
                cause_type=None,
                provider_error_code="rate_limit_exceeded",
                rate_limit_headers={"remaining_requests": "0"},
            )

    caplog.set_level("WARNING", logger="app.services.policy_analysis")
    with pytest.raises(PolicyAnalysisError):
        _run_immediate(_extract_policy_requirements(
            [chunk], chunk.document_id, _RateLimitedProvider(),
        ))

    assert "category=rate_limit" in caplog.text
    assert "http_status=429" in caplog.text
    assert "provider_error_code=rate_limit_exceeded" in caplog.text
    assert "rate_limit_headers={'remaining_requests': '0'}" in caplog.text
    assert chunk.chunk_text not in caplog.text


def test_requirement_extraction_waits_for_reset_then_retries_once():
    chunk = _chunk(uuid.uuid4(), "Vendors must encrypt customer data at rest.")
    success = json.dumps({"requirements": [{
        "requirement": "Encrypt customer data at rest.",
        "candidate_locator": chunk.chunk_text,
    }]})

    class _RateThenSuccess:
        def __init__(self):
            self.calls = 0

        async def chat(self, system_prompt, user_message, *, max_tokens=None):
            self.calls += 1
            assert max_tokens == 512
            if self.calls == 1:
                raise LLMError(
                    "rate limited", category="rate_limit", http_status=429,
                    rate_limit_headers={"reset_tokens": "53.632s"},
                )
            return success

    provider = _RateThenSuccess()
    sleep = AsyncMock()
    with patch("app.services.policy_analysis.asyncio.sleep", sleep):
        result = _run_immediate(_extract_policy_requirements(
            [chunk], chunk.document_id, provider,
        ))

    assert len(result) == 1
    assert provider.calls == 2
    sleep.assert_awaited_once_with(53.632)


def test_requirement_extraction_does_not_loop_on_repeated_rate_limit():
    chunk = _chunk(uuid.uuid4(), "Vendors must encrypt customer data at rest.")

    class _AlwaysRateLimited:
        def __init__(self):
            self.calls = 0

        async def chat(self, system_prompt, user_message, *, max_tokens=None):
            self.calls += 1
            raise LLMError(
                "rate limited", category="rate_limit", http_status=429,
                rate_limit_headers={"reset_tokens": "1s"},
            )

    provider = _AlwaysRateLimited()
    sleep = AsyncMock()
    with patch("app.services.policy_analysis.asyncio.sleep", sleep):
        with pytest.raises(PolicyAnalysisError, match="no analysis was saved"):
            _run_immediate(_extract_policy_requirements(
                [chunk], chunk.document_id, provider,
            ))

    assert provider.calls == 2
    sleep.assert_awaited_once_with(1.0)


def test_requirement_extraction_rejects_provider_truncation_without_saving(caplog):
    chunk = _chunk(uuid.uuid4(), "Vendors must encrypt customer data at rest.")

    class _TruncatedProvider:
        async def chat(self, system_prompt, user_message, *, max_tokens=None):
            raise LLMError("output truncated", category="output_truncated")

    caplog.set_level("WARNING", logger="app.services.policy_analysis")
    with pytest.raises(PolicyAnalysisError, match="no analysis was saved"):
        _run_immediate(_extract_policy_requirements(
            [chunk], chunk.document_id, _TruncatedProvider(),
        ))

    assert "category=output_truncated" in caplog.text
    assert chunk.chunk_text not in caplog.text


def test_requirement_extraction_splits_truncated_input_and_keeps_obligations(caplog):
    first_requirement = "Vendors must encrypt customer data at rest."
    second_requirement = "Vendors must notify customers within 24 hours."
    source_text = f"{first_requirement} {'Background context. ' * 18}{second_requirement}"
    chunk = _chunk(uuid.uuid4(), source_text)

    class _TruncatesLargeInput:
        def __init__(self):
            self.calls = 0
            self.segments = []

        async def chat(self, system_prompt, user_message, *, max_tokens=None):
            self.calls += 1
            assert max_tokens == 512
            segment = user_message.split("SOURCE_SENTENCES:\n", 1)[1]
            self.segments.append(segment)
            if self.calls == 1:
                raise LLMError("output truncated", category="output_truncated")
            items = []
            for requirement in (first_requirement, second_requirement):
                if requirement in segment:
                    items.append({"requirement": requirement, "candidate_locator": requirement})
            return json.dumps({"requirements": items})

    provider = _TruncatesLargeInput()
    caplog.set_level("WARNING", logger="app.services.policy_analysis")
    result = _run_immediate(_extract_policy_requirements(
        [chunk], chunk.document_id, provider,
    ))

    assert {item.text for item in result} == {first_requirement, second_requirement}
    assert all(source.chunk.id == chunk.id for item in result for source in item.sources)
    assert provider.calls > 2
    assert "splitting source chunk" in caplog.text


def test_requirement_extraction_fails_if_any_split_remains_truncated():
    requirement = "Vendors must encrypt customer data at rest."
    source_text = f"{requirement} {'Background context. ' * 18}Vendor must notify within one day."
    chunk = _chunk(uuid.uuid4(), source_text)

    class _PartiallyTruncatedProvider:
        def __init__(self):
            self.calls = 0

        async def chat(self, system_prompt, user_message, *, max_tokens=None):
            self.calls += 1
            if self.calls == 2:
                return json.dumps({"requirements": [{
                    "requirement": requirement,
                    "candidate_locator": requirement,
                }]})
            raise LLMError("output truncated", category="output_truncated")

    provider = _PartiallyTruncatedProvider()
    with pytest.raises(PolicyAnalysisError, match="no analysis was saved"):
        _run_immediate(_extract_policy_requirements(
            [chunk], chunk.document_id, provider,
        ))

    assert provider.calls > 2


def test_requirement_extraction_accepts_a_single_json_code_fence():
    chunk = _chunk(uuid.uuid4(), "Vendors must encrypt customer data at rest.")
    response = "```json\n" + json.dumps({
        "requirements": [{
            "requirement": "Vendors must encrypt customer data at rest.",
            "candidate_locator": chunk.chunk_text,
        }],
    }) + "\n```"

    result = _run_immediate(_extract_policy_requirements([chunk], chunk.document_id, _FakeProvider([response])))

    assert len(result) == 1
    assert result[0].sources[0].quote == chunk.chunk_text


def test_requirement_extraction_accepts_json_object_encoded_as_json_string():
    chunk = _chunk(uuid.uuid4(), "Vendors must encrypt customer data at rest.")
    payload = json.dumps({
        "requirements": [{
            "requirement": "Vendors must encrypt customer data at rest.",
            "candidate_locator": chunk.chunk_text,
        }],
    })
    response = json.dumps(payload)

    result = _run_immediate(_extract_policy_requirements(
        [chunk], chunk.document_id, _FakeProvider([response]),
    ))

    assert len(result) == 1
    assert result[0].sources[0].quote == chunk.chunk_text
    assert _parse_json_object(json.dumps("not a JSON object")) is None


def test_requirement_extraction_retries_invalid_format_once_and_revalidates_exact_quote():
    chunk = _chunk(uuid.uuid4(), "Vendors must encrypt customer data at rest.")
    valid_response = json.dumps({
        "requirements": [{
            "requirement": "Vendors must encrypt customer data at rest.",
            "candidate_locator": chunk.chunk_text,
        }],
    })
    provider = _FakeProvider(["unparseable model output", valid_response])

    result = _run_immediate(
        _extract_policy_requirements([chunk], chunk.document_id, provider),
    )

    assert len(result) == 1
    assert result[0].sources[0].quote == chunk.chunk_text
    assert len(provider.token_limits) == 2


def test_requirement_extraction_prefers_fenced_json_over_shape_example_in_prose():
    chunk = _chunk(uuid.uuid4(), "Vendors must encrypt customer data at rest.")
    payload = json.dumps({
        "requirements": [{
            "requirement": "Vendors must encrypt customer data at rest.",
            "candidate_locator": chunk.chunk_text,
        }],
    })
    response = (
        'Expected shape: {"requirements": []}\n'
        f"Here is the extraction:\n```json\n{payload}\n```\n"
    )

    result = _run_immediate(_extract_policy_requirements(
        [chunk], chunk.document_id, _FakeProvider([response]),
    ))

    assert len(result) == 1
    assert result[0].sources[0].quote == chunk.chunk_text


def test_requirement_extraction_recovers_one_complete_json_object_from_model_wrapper():
    chunk = _chunk(uuid.uuid4(), "Vendors must encrypt customer data at rest.")
    payload = json.dumps({
        "requirements": [{
            "requirement": "Vendors must encrypt customer data at rest.",
            "candidate_locator": chunk.chunk_text,
        }],
    })

    result = _run_immediate(_extract_policy_requirements(
        [chunk], chunk.document_id, _FakeProvider([f"Here is the requested JSON:\n{payload}\nEnd."]),
    ))

    assert len(result) == 1
    assert result[0].sources[0].quote == chunk.chunk_text


@pytest.mark.parametrize("response", [
    "{\"requirements\":[",
    "not json",
    "",
])
def test_requirement_extraction_reports_malformed_json(response, caplog):
    chunk = _chunk(uuid.uuid4(), "Vendors must encrypt customer data at rest.")

    with pytest.raises(PolicyAnalysisError, match="invalid structure"):
        _run_immediate(_extract_policy_requirements(
            [chunk], chunk.document_id, _FakeProvider([response, response]),
        ))

    assert "response_length=" in caplog.text
    assert chunk.chunk_text not in caplog.text


def test_requirement_extraction_logs_safe_structure_for_unparseable_response(caplog):
    chunk = _chunk(uuid.uuid4(), "Vendors must encrypt customer data at rest.")
    response = "Model response omitted JSON; private source text must not appear here."

    with pytest.raises(PolicyAnalysisError, match="invalid structure"):
        _run_immediate(_extract_policy_requirements(
            [chunk], chunk.document_id, _FakeProvider([response, response]),
        ))

    assert "starts_with_object=False" in caplog.text
    assert "markdown_fence=False" in caplog.text
    assert "required_top_level_object=False" in caplog.text
    assert "has_requirements_key=False" in caplog.text
    assert "finish_reason=unavailable_from_chat_interface" in caplog.text
    assert response not in caplog.text
    assert chunk.chunk_text not in caplog.text


@pytest.mark.parametrize("response", [
    json.dumps({"requirements": "not-an-array"}),
    json.dumps({"requirements": [{"requirement": "A", "candidate_locator": "A", "extra": True}]}),
    json.dumps({"items": []}),
])
def test_requirement_extraction_rejects_unexpected_response_shapes(response):
    chunk = _chunk(uuid.uuid4(), "Vendors must encrypt customer data at rest.")

    with pytest.raises(PolicyAnalysisError, match="invalid structure"):
        _run_immediate(_extract_policy_requirements(
            [chunk], chunk.document_id, _FakeProvider([response, response]),
        ))


def test_requirement_extraction_rejects_empty_requirement_set():
    chunk = _chunk(uuid.uuid4(), "Administrative policy introduction.")

    with pytest.raises(PolicyAnalysisError, match="No policy requirements"):
        _run_immediate(_extract_policy_requirements(
            [chunk], chunk.document_id, _FakeProvider([json.dumps({"requirements": []})]),
        ))


@pytest.mark.asyncio
async def test_partial_assessment_keeps_only_valid_candidate_citations():
    document_id = uuid.uuid4()
    chunk_id = uuid.uuid4()
    candidate = _retrieval(document_id, "Vendor encrypts data in transit.", chunk_id=chunk_id)
    payload = {
        "status": "PARTIAL",
        "contract_commitment": "The vendor encrypts data in transit.",
        "matching_elements": "Transit encryption is addressed.",
        "gap_summary": "Encryption at rest is not established by the excerpt.",
        "explanation": "The excerpt covers only transit encryption.",
        "recommended_action": "Clarify encryption at rest.",
        "confidence": 0.8,
        "cited_chunk_ids": [str(chunk_id), str(uuid.uuid4())],
    }
    provider = _FakeProvider([json.dumps(payload)])
    result = await _llm_assessment(
        "The vendor must encrypt data at rest and in transit.",
        [candidate],
        provider,
        [],
    )

    assert result.status == "PARTIAL"
    assert provider.token_limits == [512]
    assert result.severity == "HIGH"
    assert len(result.contract_citations) == 1
    assert result.contract_citations[0]["chunk_id"] == chunk_id


@pytest.mark.asyncio
async def test_conclusive_llm_status_without_valid_citation_downgrades_to_review():
    candidate = _retrieval(uuid.uuid4(), "Vendor encrypts data in transit.")
    payload = {
        "status": "COMPLIANT",
        "contract_commitment": "Encryption is specified.",
        "matching_elements": "Encryption.",
        "gap_summary": "",
        "explanation": "Claimed compliance.",
        "recommended_action": "Review.",
        "confidence": 0.9,
        "cited_chunk_ids": [str(uuid.uuid4())],
    }
    result = await _llm_assessment("Require encryption.", [candidate], _FakeProvider([json.dumps(payload)]), [])

    assert result.status == "NEEDS_REVIEW"
    assert result.contract_citations == []
    assert result.severity == "UNASSESSED"


@pytest.mark.parametrize("assessment_path", ["single", "batch"])
@pytest.mark.parametrize(("requirement_text", "contract_text", "model_status", "expected_status"), [
    (
        "The notice must include the known impact and containment actions, if available.",
        "The Provider will share material information then known and provide updates as its investigation progresses.",
        "COMPLIANT", "NEEDS_REVIEW",
    ),
    (
        "The vendor may retain data only where retention is required by applicable law.",
        "Archived copies may be retained under the ordinary backup rotation schedule.",
        "NEEDS_REVIEW", "NON_COMPLIANT",
    ),
    (
        "The vendor must use TLS 1.2 or higher.",
        "The service uses TLS 1.1 or higher and may use stronger versions where supported.",
        "PARTIAL", "NON_COMPLIANT",
    ),
    (
        "The vendor must protect company information transmitted over public or untrusted networks using TLS version 1.2 or higher.",
        "The Provider will use TLS version 1.1 or higher to protect Customer information transmitted over public networks.",
        "PARTIAL", "NON_COMPLIANT",
    ),
    (
        "If the reviewer cannot determine whether a contract requirement is met, record the uncertainty for further review rather than assume compliance.",
        "The Provider will notify Customer of a security incident within 48 hours.",
        "COMPLIANT", "NEEDS_REVIEW",
    ),
])
def test_semantic_evidence_status_safeguards(
    assessment_path, requirement_text, contract_text, model_status, expected_status,
):
    document_id = uuid.uuid4()
    candidate = _retrieval(document_id, contract_text)
    if assessment_path == "single":
        payload = {
            "status": model_status,
            "contract_commitment": "The cited contract clause states a related commitment.",
            "matching_elements": "The cited text is relevant to the assessment.",
            "gap_summary": "No gap identified.",
            "explanation": "The cited text supports the proposed assessment.",
            "recommended_action": "Maintain the control.",
            "confidence": 0.9,
            "cited_chunk_ids": [str(candidate.chunk_id)],
        }
        result = _run_immediate(_llm_assessment(
            requirement_text, [candidate], _FakeProvider([json.dumps(payload)]), [],
        ))
    else:
        item = _batch_item(requirement_text, document_id, contract_text, candidate.chunk_id)
        response = {
            "assessments": [{
                "requirement_index": 1,
                "status": model_status,
                "confidence": 0.9,
                "cited_excerpt_indexes": [1],
                "contract_commitment": "The cited contract clause states a related commitment.",
                "matching_elements": "The cited text is relevant to the assessment.",
                "gap_summary": "No gap identified.",
                "explanation": "The cited text supports the proposed assessment.",
                "recommended_action": "Maintain the control.",
            }],
        }
        result = _run_immediate(_llm_assessment_batch_request(
            [item], _FakeProvider([json.dumps(response)]),
        ))[item[0].model_id]

    assert result.status == expected_status
    if "reviewer" in requirement_text.casefold():
        # The only retrieved clause is unrelated vendor language, so it must
        # not be retained as support for reviewer guidance.
        assert result.contract_citations == []
        assert result.method == "reviewer_instruction"
    else:
        assert len(result.contract_citations) == 1
        assert result.contract_citations[0]["chunk_id"] == candidate.chunk_id
        if expected_status != model_status:
            assert result.explanation


def test_incident_guard_preserves_clear_paraphrases_without_keyword_overlap():
    candidate = _retrieval(
        uuid.uuid4(),
        "The supplier will report the consequences and steps taken to isolate affected systems.",
    )
    status, reason = _assessment_status_guard(
        "The notice must include the known impact and containment actions, if available.",
        [candidate], "COMPLIANT",
    )
    assert status == "COMPLIANT"
    assert reason is None


@pytest.mark.parametrize(("requirement_text", "contract_text", "proposed", "expected"), [
    (
        "The notice must include the known impact and containment actions, if available.",
        "The Provider will share material information then known and provide updates as its investigation progresses.",
        "COMPLIANT", "NEEDS_REVIEW",
    ),
    (
        "The vendor may retain data only where retention is required by applicable law.",
        "Archived copies may be retained under the ordinary backup rotation schedule.",
        "NEEDS_REVIEW", "NON_COMPLIANT",
    ),
    (
        "The vendor must use TLS 1.2 or higher.",
        "The service uses TLS 1.1 or higher and may use stronger versions where supported.",
        "PARTIAL", "NON_COMPLIANT",
    ),
    (
        "The vendor must protect company information transmitted over public or untrusted networks using TLS version 1.2 or higher.",
        "The Provider will use TLS version 1.1 or higher to protect Customer information transmitted over public networks.",
        "PARTIAL", "NON_COMPLIANT",
    ),
    (
        "If the reviewer cannot determine whether a contract requirement is met, record the uncertainty for further review rather than assume compliance.",
        "The Provider will notify Customer of a security incident within 48 hours.",
        "COMPLIANT", "NEEDS_REVIEW",
    ),
])
def test_four_assessment_status_guards(requirement_text, contract_text, proposed, expected):
    candidate = _retrieval(uuid.uuid4(), contract_text)
    status, reason = _assessment_status_guard(requirement_text, [candidate], proposed)
    assert status == expected
    assert reason


def _batch_item(text, document_id, chunk_text, chunk_id=None):
    requirement = ExtractedRequirement(text=text)
    candidate = _retrieval(document_id, chunk_text, chunk_id=chunk_id)
    return requirement, [candidate], []


def _batch_result(requirement_index, excerpt_index, status="PARTIAL"):
    return {
        "requirement_index": requirement_index,
        "status": status,
        "confidence": 0.7,
        "cited_excerpt_indexes": [excerpt_index],
    }


@pytest.mark.asyncio
async def test_batch_assesses_multiple_requirements_in_one_call_with_scoped_citations():
    document_id = uuid.uuid4()
    first = _batch_item("Encrypt sensitive data.", document_id, "Vendor encrypts data in transit.")
    second = _batch_item("Notify within 48 hours.", document_id, "Vendor provides incident notice within 24 hours.")
    response = json.dumps({"assessments": [
        _batch_result(1, 1),
        _batch_result(2, 2),
    ]})
    provider = _FakeProvider([response])

    results = await _llm_assessments_batch([first, second], provider)

    assert len(provider.token_limits) == 1
    assert provider.token_limits == [768]
    assert set(results) == {first[0].model_id, second[0].model_id}
    assert results[first[0].model_id].contract_citations[0]["chunk_id"] == first[1][0].chunk_id
    assert results[second[0].model_id].contract_citations[0]["chunk_id"] == second[1][0].chunk_id
    assert results[first[0].model_id].contract_citations[0]["quoted_text"] == first[1][0].chunk_text
    assert results[first[0].model_id].contract_commitment == ""
    assert results[first[0].model_id].matching_elements == ""
    assert results[first[0].model_id].gap_summary == "Cited evidence supports only part of the requirement."
    assert results[first[0].model_id].explanation == "Cited evidence supports only part of the requirement."
    assert '"cited_excerpt_indexes"' in provider.messages[0][0]


@pytest.mark.asyncio
async def test_batch_ollama_compact_json_is_normalized_and_strictly_cited():
    document_id = uuid.uuid4()
    first = _batch_item("Encrypt sensitive data.", document_id, "Vendor encrypts data in transit.")
    second = _batch_item("Notify within 48 hours.", document_id, "Vendor gives notice within 24 hours.")

    class _JsonProvider(_FakeProvider):
        def __init__(self, responses):
            super().__init__(responses)
            self.schema = None

        async def chat_json(self, system_prompt, user_message, *, max_tokens=None, json_schema=None):
            self.token_limits.append(max_tokens)
            self.messages.append((system_prompt, user_message))
            self.schema = json_schema
            return json.dumps({"a": [
                {"i": 1, "s": "P", "f": 0.7, "c": [1], "k": "Vendor encrypts data in transit.", "m": "Transit encryption is present.", "g": "At-rest encryption is not stated.", "x": "The excerpt supports transit encryption only.", "r": "Confirm encryption at rest."},
                {"i": 2, "s": "C", "f": 0.9, "c": [2], "k": "Vendor gives notice within 24 hours.", "m": "The timing is within the 48-hour limit.", "g": "No material timing gap is shown.", "x": "The cited notice period meets the stated limit.", "r": "Confirm the incident trigger."},
            ]})

    provider = _JsonProvider([])
    results = await _llm_assessments_batch([first, second], provider)

    assert provider.token_limits == [768]
    assert provider.schema["properties"]["a"]["minItems"] == 2
    assert provider.schema["properties"]["a"]["maxItems"] == 2
    assert '"a"' in provider.messages[0][0]
    assert results[first[0].model_id].status == "PARTIAL"
    assert results[first[0].model_id].contract_citations[0]["chunk_id"] == first[1][0].chunk_id
    assert results[first[0].model_id].contract_commitment == "Vendor encrypts data in transit."
    assert results[first[0].model_id].gap_summary == "At-rest encryption is not stated."
    assert results[first[0].model_id].recommended_action == "Confirm encryption at rest."
    assert results[second[0].model_id].status == "COMPLIANT"
    assert results[second[0].model_id].contract_citations[0]["chunk_id"] == second[1][0].chunk_id


@pytest.mark.asyncio
async def test_batch_ollama_compact_fabricated_and_cross_requirement_indexes_fail_closed():
    document_id = uuid.uuid4()
    first = _batch_item("Encrypt sensitive data.", document_id, "Vendor encrypts data in transit.")
    second = _batch_item("Notify within 48 hours.", document_id, "Vendor gives notice within 24 hours.")

    class _JsonProvider:
        async def chat_json(self, system_prompt, user_message, *, max_tokens=None, json_schema=None):
            return json.dumps({"a": [
                {"i": 1, "s": "C", "f": 0.9, "c": [999]},
                {"i": 2, "s": "C", "f": 0.9, "c": [1]},
            ]})

    results = await _llm_assessments_batch([first, second], _JsonProvider())
    assert results[first[0].model_id].status == "NEEDS_REVIEW"
    assert results[first[0].model_id].contract_citations == []
    assert results[first[0].model_id].contract_commitment
    assert results[first[0].model_id].matching_elements
    assert results[first[0].model_id].recommended_action
    assert results[second[0].model_id].status == "NEEDS_REVIEW"
    assert results[second[0].model_id].contract_citations == []
    assert results[second[0].model_id].contract_commitment
    assert results[second[0].model_id].matching_elements
    assert results[second[0].model_id].recommended_action


@pytest.mark.asyncio
async def test_batch_ollama_compact_invalid_schema_fails_closed():
    item = _batch_item("Encrypt sensitive data.", uuid.uuid4(), "Vendor encrypts data in transit.")

    class _JsonProvider:
        async def chat_json(self, system_prompt, user_message, *, max_tokens=None, json_schema=None):
            return json.dumps({"a": [{"i": 1, "s": "COMPLIANT", "f": 0.9, "c": [1]}]})

    result = await _llm_assessments_batch([item], _JsonProvider())
    assert result[item[0].model_id].status == "NEEDS_REVIEW"
    assert result[item[0].model_id].contract_citations == []


@pytest.mark.asyncio
async def test_assessment_requests_are_bounded_and_cover_every_item():
    document_id = uuid.uuid4()
    items = [
        _batch_item(f"Requirement {index}.", document_id, f"Contract clause {index}.")
        for index in range(8)
    ]

    class _BatchProvider:
        def __init__(self):
            self.calls = []

        async def chat(self, system_prompt, user_message, *, max_tokens=None):
            self.calls.append((user_message, max_tokens))
            payload = json.loads(user_message.removeprefix("ASSESSMENTS:\n"))
            return json.dumps({"assessments": [
                _batch_result(index, index)
                for index in range(1, len(payload["requirements"]) + 1)
            ]})

    provider = _BatchProvider()
    assessments = await _llm_assessments_batch(items, provider)

    assert len(provider.calls) == 3
    assert all(limit == 768 for _, limit in provider.calls)
    assert len(assessments) == len(items)


@pytest.mark.asyncio
async def test_gemini_assessment_batches_run_with_bounded_concurrency():
    document_id = uuid.uuid4()
    items = [
        _batch_item(f"Requirement {index}.", document_id, f"Contract clause {index}.")
        for index in range(8)
    ]

    class _ConcurrentGeminiFake:
        supports_concurrent_requests = True

        def __init__(self):
            self.active = 0
            self.maximum_active = 0
            self.calls = 0

        async def chat_json(self, system_prompt, user_message, *, max_tokens=None, json_schema=None):
            self.active += 1
            self.calls += 1
            self.maximum_active = max(self.maximum_active, self.active)
            try:
                await asyncio.sleep(0.01)
                payload = json.loads(user_message.removeprefix("ASSESSMENTS:\n"))
                return json.dumps({"a": [
                    {"i": index, "s": "P", "f": 0.7, "c": item["allowed_excerpt_indexes"],
                     "k": "Contract states the clause.", "m": "The clause is present.",
                     "g": "A detail remains uncertain.", "x": "The excerpt supports the duty in part.",
                     "r": "Confirm the remaining term."}
                    for index, item in enumerate(payload["requirements"], start=1)
                ]})
            finally:
                self.active -= 1

    provider = _ConcurrentGeminiFake()
    results = await _llm_assessments_batch(items, provider)

    assert provider.calls == 3
    assert provider.maximum_active == 2
    assert len(results) == len(items)


@pytest.mark.asyncio
async def test_batch_includes_shared_excerpt_once_with_requirement_scoped_ids():
    document_id = uuid.uuid4()
    first = _batch_item("Encrypt sensitive data.", document_id, "Vendor encrypts data in transit.")
    shared_chunk = first[1][0]
    second = _batch_item(
        "Protect data during transfer.", document_id, shared_chunk.chunk_text,
        chunk_id=shared_chunk.chunk_id,
    )
    response = json.dumps({"assessments": [
        _batch_result(1, 1),
        _batch_result(2, 1),
    ]})
    provider = _FakeProvider([response])

    await _llm_assessments_batch([first, second], provider)

    prompt = json.loads(provider.messages[0][1].removeprefix("ASSESSMENTS:\n"))
    assert len(prompt["excerpts"]) == 1
    assert prompt["excerpts"][0]["excerpt_index"] == 1
    assert "chunk_id" not in prompt["excerpts"][0]
    assert [item["allowed_excerpt_indexes"] for item in prompt["requirements"]] == [
        [1], [1],
    ]
    assert provider.token_limits == [768]


@pytest.mark.asyncio
async def test_batch_missing_evidence_does_not_make_an_llm_call():
    provider = _FakeProvider([])
    assert await _llm_assessments_batch([], provider) == {}
    assert provider.token_limits == []


@pytest.mark.asyncio
async def test_batch_fabricated_source_id_fails_closed():
    item = _batch_item("Encrypt sensitive data.", uuid.uuid4(), "Vendor encrypts data in transit.")
    result = _batch_result(1, 999, status="COMPLIANT")
    assessments = await _llm_assessments_batch(
        [item], _FakeProvider([json.dumps({"assessments": [result]})])
    )
    assert assessments[item[0].model_id].status == "NEEDS_REVIEW"
    assert assessments[item[0].model_id].contract_citations == []


@pytest.mark.asyncio
async def test_batch_rejects_evidence_from_another_requirement():
    document_id = uuid.uuid4()
    first = _batch_item("Encrypt sensitive data.", document_id, "Vendor encrypts data in transit.")
    second = _batch_item("Notify within 48 hours.", document_id, "Vendor gives notice within 24 hours.")
    response = json.dumps({"assessments": [
        _batch_result(1, 2, status="COMPLIANT"),
        _batch_result(2, 2),
    ]})
    results = await _llm_assessments_batch([first, second], _FakeProvider([response]))
    assert results[first[0].model_id].status == "NEEDS_REVIEW"
    assert results[first[0].model_id].contract_citations == []
    assert results[second[0].model_id].status == "PARTIAL"


@pytest.mark.asyncio
@pytest.mark.parametrize("malformed", ["not-json", "invalid-index", "invalid-status", "invalid-confidence"])
async def test_batch_malformed_model_response_fails_closed(malformed):
    item = _batch_item("Encrypt sensitive data.", uuid.uuid4(), "Vendor encrypts data in transit.")
    if malformed == "not-json":
        response = "not-json"
    else:
        result = _batch_result(1, 1)
        if malformed == "invalid-index":
            result["requirement_index"] = "1"
        elif malformed == "invalid-status":
            result["status"] = []
        else:
            result["confidence"] = "high"
        response = json.dumps({"assessments": [result]})
    results = await _llm_assessments_batch([item], _FakeProvider([response]))
    assert results[item[0].model_id].status == "NEEDS_REVIEW"
    assert results[item[0].model_id].method == "llm_invalid"


@pytest.mark.asyncio
async def test_batch_partial_failure_keeps_valid_sibling_and_reviews_missing_item():
    document_id = uuid.uuid4()
    valid = _batch_item("Encrypt sensitive data.", document_id, "Vendor encrypts data in transit.")
    missing = _batch_item("Notify within 48 hours.", document_id, "Vendor gives notice within 24 hours.")
    response = json.dumps({"assessments": [
        _batch_result(1, 1),
    ]})
    results = await _llm_assessments_batch([valid, missing], _FakeProvider([response]))
    assert results[valid[0].model_id].status == "PARTIAL"
    assert results[missing[0].model_id].status == "NEEDS_REVIEW"


@pytest.mark.asyncio
async def test_unique_requirement_queries_are_embedded_once_in_one_batch():
    requirements = [
        ExtractedRequirement(text="Encrypt sensitive data."),
        ExtractedRequirement(text="Notify within 48 hours."),
        ExtractedRequirement(text="Encrypt sensitive data."),
    ]
    vectors = np.zeros((2, 384), dtype=np.float32)
    vectors[:, 0] = 1.0

    with patch("app.services.policy_analysis.embed_texts_async", new=AsyncMock(return_value=vectors)) as embed_mock:
        result = await _embed_unique_requirement_queries(requirements)

    embed_mock.assert_awaited_once_with([
        "Encrypt sensitive data.", "Notify within 48 hours.",
    ])
    assert list(result) == ["Encrypt sensitive data.", "Notify within 48 hours."]
    assert result["Encrypt sensitive data."].shape == (384,)
    assert result["Encrypt sensitive data."][0] == 1.0


def test_risk_category_and_severity_are_separate_from_compliance_status():
    category = _risk_category("The vendor must notify the customer of each breach within 24 hours.")
    assert category == "Breach notification and incident response"
    assert _severity_rubric("NEEDS_REVIEW", category, "") == (
        "UNASSESSED",
        "Evidence is ambiguous or insufficient, so impact severity is not assessed. Missing retrieval alone is not treated as a violation.",
    )

    severity, explanation = _severity_rubric("NON_COMPLIANT", category, "Vendor may leave customer data unencrypted.")
    assert severity == "CRITICAL"
    assert "explicitly permits" in explanation


@pytest.mark.asyncio
async def test_policy_analysis_assesses_contracts_independently_and_persists_sources():
    policy_id, compliant_contract_id, empty_contract_id = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    policy_text = "Vendors must notify the customer of each security incident within 24 hours."
    policy_chunk = _chunk(policy_id, policy_text)
    compliant_chunk = _retrieval(
        compliant_contract_id,
        "Vendor shall notify Customer of each security incident within 12 hours of discovery.",
    )
    documents = [
        Document(id=policy_id, name="policy.pdf", doc_type=DocumentType.policy, metadata_={}),
        Document(id=compliant_contract_id, name="compliant.pdf", doc_type=DocumentType.vendor_contract, metadata_={}),
        Document(id=empty_contract_id, name="empty.pdf", doc_type=DocumentType.vendor_contract, metadata_={}),
    ]

    class _Result:
        def __init__(self, rows):
            self.rows = rows

        def scalars(self):
            return self

        def all(self):
            return self.rows

    session = AsyncMock()
    page_rows = [
        DocumentPage(document_id=policy_id, page_number=1, raw_text=policy_text),
        DocumentPage(document_id=compliant_contract_id, page_number=1, raw_text=compliant_chunk.chunk_text),
    ]
    source_chunk_rows = [
        policy_chunk,
        PolicyChunk(
            id=compliant_chunk.chunk_id, document_id=compliant_contract_id,
            page_number=1, chunk_index=0, chunk_text=compliant_chunk.chunk_text,
            start_offset=None, end_offset=None,
        ),
    ]
    session.execute = AsyncMock(side_effect=[
        _Result(documents), _Result([policy_chunk]),
        _Result(page_rows), _Result(source_chunk_rows),
        _Result(page_rows), _Result(source_chunk_rows),
    ])
    session.add = MagicMock()
    session.add_all = MagicMock(side_effect=lambda records: [session.add(record) for record in records])
    session.flush = AsyncMock()
    vendor_transaction = SimpleNamespace(
        start=AsyncMock(), is_active=True, commit=AsyncMock(), rollback=AsyncMock()
    )
    session.begin_nested = MagicMock(return_value=vendor_transaction)
    extraction = json.dumps({"requirements": [{"requirement": policy_text, "candidate_locator": policy_text}]})
    class _CommitCheckedProvider(_FakeProvider):
        async def chat(self, system_prompt, user_message, *, max_tokens=None):
            assert session.commit.await_count == 1
            return await super().chat(system_prompt, user_message, max_tokens=max_tokens)

    provider = _CommitCheckedProvider([extraction])

    query_vector = np.zeros(384, dtype=np.float32)
    with patch(
        "app.services.policy_analysis._embed_unique_requirement_queries",
        new=AsyncMock(return_value={policy_text: query_vector}),
    ) as embed_mock, patch(
        "app.services.policy_analysis.hybrid_search",
        side_effect=[[compliant_chunk], []],
    ) as search_mock:
        analysis_id = await create_policy_analysis(
            policy_document_id=policy_id,
            contract_document_ids=[compliant_contract_id, empty_contract_id],
            top_k=5,
            session=session,
            llm_provider=provider,
        )

    added = [call.args[0] for call in session.add.call_args_list]
    findings = [record for record in added if isinstance(record, Finding)]
    assert analysis_id
    session.commit.assert_awaited_once()
    assert len(findings) == 2
    assert {finding.compliance_status for finding in findings} == {"COMPLIANT", "NEEDS_REVIEW"}
    assert vendor_transaction.start.await_count == 2
    assert vendor_transaction.commit.await_count == 2
    assert any(
        getattr(record, "chunk_id", None) == compliant_chunk.chunk_id
        for record in added
    )
    assert all(finding.policy_requirement_id is not None for finding in findings)
    evidence_links = [record for record in added if isinstance(record, EvidenceLink)]
    assert len(evidence_links) == 3
    assert all(link.mapping_status == "UNAVAILABLE" for link in evidence_links)
    assert all(link.start_offset is None and link.end_offset is None for link in evidence_links)
    embed_mock.assert_awaited_once()
    assert [call.kwargs["document_id_filter"] for call in search_mock.await_args_list] == [
        compliant_contract_id,
        empty_contract_id,
    ]
    assert all(call.kwargs["query_embedding"] is query_vector for call in search_mock.await_args_list)


@pytest.mark.asyncio
async def test_requirement_embedding_failure_uses_existing_vendor_failure_persistence():
    policy_id, contract_id = uuid.uuid4(), uuid.uuid4()
    policy_chunk = _chunk(policy_id, "The vendor must encrypt sensitive data.")
    requirement = ExtractedRequirement(
        text="Encrypt sensitive data.",
        sources=[PolicySource(chunk=policy_chunk, quote=policy_chunk.chunk_text)],
    )
    documents = [
        Document(id=policy_id, name="policy.pdf", doc_type=DocumentType.policy, metadata_={}),
        Document(id=contract_id, name="contract.pdf", doc_type=DocumentType.vendor_contract, metadata_={}),
    ]

    class _Result:
        def __init__(self, rows):
            self.rows = rows

        def scalars(self):
            return self

        def all(self):
            return self.rows

    session = AsyncMock()
    session.execute = AsyncMock(side_effect=[_Result(documents), _Result([policy_chunk])])
    session.add = MagicMock()
    session.add_all = MagicMock(side_effect=lambda records: [session.add(record) for record in records])
    session.flush = AsyncMock()
    transaction = SimpleNamespace(
        start=AsyncMock(), is_active=True, commit=AsyncMock(), rollback=AsyncMock()
    )
    session.begin_nested = MagicMock(return_value=transaction)

    with patch(
        "app.services.policy_analysis._extract_policy_requirements",
        new=AsyncMock(return_value=[requirement]),
    ), patch(
        "app.services.policy_analysis._embed_unique_requirement_queries",
        new=AsyncMock(side_effect=RuntimeError("private embedding detail")),
    ) as embed_mock:
        await create_policy_analysis(
            policy_document_id=policy_id,
            contract_document_ids=[contract_id],
            top_k=5,
            session=session,
            llm_provider=_FakeProvider([]),
        )

    records = [call.args[0] for call in session.add.call_args_list]
    batch = next(record for record in records if isinstance(record, AnalysisBatch))
    run = next(record for record in records if isinstance(record, AnalysisRun))
    assert batch.status == "failed"
    assert run.status == AnalysisStatus.failed
    assert "RuntimeError" in run.error_message
    assert "private embedding detail" not in run.error_message
    assert not any(isinstance(record, Finding) for record in records)
    embed_mock.assert_awaited_once()
    transaction.start.assert_awaited_once()
    transaction.rollback.assert_awaited_once()


def _assessment_response(count):
    detail = {
        "status": "NEEDS_REVIEW",
        "confidence": 0.4,
        "cited_excerpt_indexes": [1],
        "contract_commitment": "The excerpt describes a control.",
        "matching_elements": "Some wording is present.",
        "gap_summary": "The scope requires review.",
        "explanation": "The requirement needs human interpretation.",
        "recommended_action": "Review the source clause.",
    }
    return json.dumps({"assessments": [
        {"requirement_index": index, **detail} for index in range(1, count + 1)
    ]})


def _analysis_fake_session(policy_id, contract_id, policy_chunk):
    session = AsyncMock()
    session.execute = AsyncMock(side_effect=[
        _RowsResult([
            Document(id=policy_id, name="policy.pdf", doc_type=DocumentType.policy, metadata_={}),
            Document(id=contract_id, name="contract.pdf", doc_type=DocumentType.vendor_contract, metadata_={}),
        ]),
        _RowsResult([policy_chunk]),
    ])
    session.add = MagicMock()
    session.add_all = MagicMock(side_effect=lambda rows: [session.add(row) for row in rows])
    session.flush = AsyncMock()
    transaction = SimpleNamespace(
        start=AsyncMock(), is_active=True, commit=AsyncMock(), rollback=AsyncMock()
    )
    session.begin_nested = MagicMock(return_value=transaction)
    return session, transaction


@pytest.mark.asyncio
async def test_mixed_assessment_failures_preserve_results_and_mark_batch_partial():
    policy_id, contract_id = uuid.uuid4(), uuid.uuid4()
    policy_chunk = _chunk(policy_id, "Policy requires a review of security controls.")
    contract_clause = "Vendor shall notify customer of each security incident within 12 hours of discovery."
    candidate = _retrieval(contract_id, contract_clause)
    requirements = [
        ExtractedRequirement(
            "Vendor shall notify the customer of each security incident within 24 hours.",
            sources=[PolicySource(policy_chunk, policy_chunk.chunk_text)],
        ),
        *[
            ExtractedRequirement(
                f"The vendor shall safeguard customer information control {index}.",
                sources=[PolicySource(policy_chunk, policy_chunk.chunk_text)],
            )
            for index in range(1, 5)
        ],
    ]

    class _Provider:
        supports_concurrent_requests = False

        def __init__(self):
            self.calls = 0

        async def chat(self, *_args, **_kwargs):
            self.calls += 1
            if self.calls == 1:
                return _assessment_response(3)
            raise LLMError("safe public error", category="provider_unavailable")

    provider = _Provider()
    session, transaction = _analysis_fake_session(policy_id, contract_id, policy_chunk)
    with patch(
        "app.services.policy_analysis._extract_policy_requirements",
        new=AsyncMock(return_value=requirements),
    ), patch(
        "app.services.policy_analysis._embed_unique_requirement_queries",
        new=AsyncMock(return_value={item.text: np.zeros(384, dtype=np.float32) for item in requirements}),
    ), patch(
        "app.services.policy_analysis.hybrid_search",
        new=AsyncMock(return_value=[candidate]),
    ), patch(
        "app.services.policy_analysis.validate_evidence_mappings",
        new=AsyncMock(side_effect=lambda _session, evidence: evidence),
    ):
        await create_policy_analysis(
            policy_document_id=policy_id,
            contract_document_ids=[contract_id],
            top_k=5,
            session=session,
            llm_provider=provider,
        )

    rows = [call.args[0] for call in session.add.call_args_list]
    findings = [row for row in rows if isinstance(row, Finding)]
    batch = next(row for row in rows if isinstance(row, AnalysisBatch))
    run = next(row for row in rows if isinstance(row, AnalysisRun))
    assert len(findings) == 5
    assert sum(row.evaluation_method == "deterministic" for row in findings) == 1
    assert sum(row.evaluation_method == "llm" for row in findings) == 3
    assert sum(row.evaluation_method == "llm_error" for row in findings) == 1
    assert all(row.compliance_status != "COMPLIANT" for row in findings if row.evaluation_method == "llm_error")
    assert run.status == AnalysisStatus.completed
    assert run.error_message == "1 of 5 requirement assessments failed or returned invalid responses."
    assert batch.status == "partial"
    assert "1 of 5" in batch.error_message
    assert len([row for row in rows if isinstance(row, EvidenceLink)]) >= 5
    assert transaction.commit.await_count == 1


@pytest.mark.asyncio
async def test_all_llm_assessments_failing_persist_review_findings_and_fail_run():
    policy_id, contract_id = uuid.uuid4(), uuid.uuid4()
    policy_chunk = _chunk(policy_id, "Policy requires the vendor to safeguard customer records.")
    candidate = _retrieval(contract_id, "Vendor maintains administrative and technical safeguards.")
    requirements = [
        ExtractedRequirement(
            f"The vendor shall safeguard customer records control {index}.",
            sources=[PolicySource(policy_chunk, policy_chunk.chunk_text)],
        )
        for index in (1, 2)
    ]

    class _Provider:
        async def chat(self, *_args, **_kwargs):
            raise LLMError("safe public error", category="network_timeout")

    session, transaction = _analysis_fake_session(policy_id, contract_id, policy_chunk)
    with patch(
        "app.services.policy_analysis._extract_policy_requirements",
        new=AsyncMock(return_value=requirements),
    ), patch(
        "app.services.policy_analysis._embed_unique_requirement_queries",
        new=AsyncMock(return_value={item.text: np.zeros(384, dtype=np.float32) for item in requirements}),
    ), patch(
        "app.services.policy_analysis.hybrid_search",
        new=AsyncMock(return_value=[candidate]),
    ), patch(
        "app.services.policy_analysis.validate_evidence_mappings",
        new=AsyncMock(side_effect=lambda _session, evidence: evidence),
    ):
        await create_policy_analysis(
            policy_document_id=policy_id,
            contract_document_ids=[contract_id],
            top_k=5,
            session=session,
            llm_provider=_Provider(),
        )

    rows = [call.args[0] for call in session.add.call_args_list]
    findings = [row for row in rows if isinstance(row, Finding)]
    batch = next(row for row in rows if isinstance(row, AnalysisBatch))
    run = next(row for row in rows if isinstance(row, AnalysisRun))
    assert len(findings) == 2
    assert all(row.evaluation_method == "llm_error" for row in findings)
    assert all(row.compliance_status == "NEEDS_REVIEW" for row in findings)
    assert all("network_timeout" in row.explanation for row in findings)
    assert all("safe public error" not in row.explanation for row in findings)
    assert run.status == AnalysisStatus.failed
    assert "All 2 requirement assessments failed" in run.error_message
    assert batch.status == "failed"
    assert "2 of 2" in batch.error_message
    assert len([row for row in rows if isinstance(row, EvidenceLink)]) == 2
    assert transaction.commit.await_count == 1


@pytest.mark.asyncio
async def test_real_async_session_transaction_savepoint_commit_and_rollback(monkeypatch):
    """A vendor savepoint commits or rolls back without ending the outer transaction."""
    import sqlalchemy.ext.asyncio.session as async_session_module

    async def direct_greenlet_spawn(fn, *args, **kwargs):
        # Use SQLAlchemy's real AsyncSessionTransaction wrapper against a real
        # synchronous SQLite Session, avoiding an additional async DB driver.
        return fn(*args, **kwargs)

    monkeypatch.setattr(async_session_module, "greenlet_spawn", direct_greenlet_spawn)
    sync_session = Session()
    sync_session.begin()
    outer_transaction = sync_session.get_transaction()
    async_session_proxy = SimpleNamespace(sync_session=sync_session)

    committed = AsyncSessionTransaction(async_session_proxy, nested=True)
    await committed.start()
    assert committed.is_active
    await committed.commit()
    assert outer_transaction.is_active

    rolled_back = AsyncSessionTransaction(async_session_proxy, nested=True)
    await rolled_back.start()
    assert rolled_back.is_active
    original_error = RuntimeError("simulated contract failure")
    await _rollback_vendor_savepoint(rolled_back, original_error)

    assert outer_transaction.is_active
    # Starting another savepoint confirms the failed contract's cleanup did
    # not leave the shared outer transaction unusable.
    next_contract = AsyncSessionTransaction(async_session_proxy, nested=True)
    await next_contract.start()
    assert next_contract.is_active
    await next_contract.rollback()
    assert sync_session.in_transaction()
    sync_session.rollback()


@pytest.mark.asyncio
async def test_vendor_savepoint_rollback_failure_preserves_original_error(caplog):
    original_error = ValueError("original contract failure")
    transaction = SimpleNamespace(
        is_active=True,
        rollback=AsyncMock(side_effect=RuntimeError("savepoint rollback failed")),
    )

    with pytest.raises(ValueError, match="original contract failure") as raised:
        await _rollback_vendor_savepoint(transaction, original_error)

    assert isinstance(raised.value.__cause__, RuntimeError)
    assert "original_error_type=ValueError" in caplog.text
    assert "cleanup_error_type=RuntimeError" in caplog.text
    transaction.rollback.assert_awaited_once()


@pytest_asyncio.fixture
async def api_client():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as client:
        yield client


@pytest.mark.asyncio
async def test_policy_analysis_route_accepts_multiple_contracts_and_returns_persisted_citations(api_client):
    policy_id, contract_a, contract_b = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    analysis_id = uuid.uuid4()
    requirement_id, finding_id, policy_chunk_id, contract_chunk_id = (uuid.uuid4() for _ in range(4))
    session = AsyncMock()

    async def session_override():
        yield session

    app.dependency_overrides[get_session] = session_override
    detail = {
        "analysis_id": analysis_id,
        "policy_document_id": policy_id,
        "policy_name": "Policy.pdf",
        "created_at": "2026-10-22T00:00:00Z",
        "status": "completed",
        "vendor_count": 2,
        "finding_count": 1,
        "counts": {"compliant": 0, "partial": 0, "needs_review": 0, "non_compliant": 1, "critical": 0, "high": 1, "medium": 0, "low": 0, "unassessed": 0},
        "vendors": [{
            "analysis_run_id": uuid.uuid4(),
            "contract_document_id": contract_a,
            "contract_name": "Vendor A.pdf",
            "status": "completed",
            "error_message": None,
            "findings": [{
                "finding_id": finding_id,
                "policy_requirement_id": requirement_id,
                "requirement_text": "Encrypt personal data at rest.",
                "compliance_status": "NON_COMPLIANT",
                "risk_category": "Data security and encryption",
                "severity": "HIGH",
                "risk_explanation": "A cited control gap affects data security.",
                "contract_commitment": "No at-rest commitment was cited.",
                "matching_elements": "",
                "gap_summary": "At-rest encryption is not established by retrieved evidence.",
                "explanation": "Manual review is recommended.",
                "recommended_action": "Clarify encryption requirements.",
                "confidence": 0.8,
                "method": "llm",
                "policy_citations": [{"document_id": policy_id, "chunk_id": policy_chunk_id, "page_number": 2, "quoted_text": "Encrypt personal data at rest.", "document_type": "policy", "document_name": "Policy.pdf"}],
                "contract_citations": [{"document_id": contract_a, "chunk_id": contract_chunk_id, "page_number": 4, "quoted_text": "Vendor protects data during transmission.", "document_type": "vendor_contract", "document_name": "Vendor A.pdf"}],
            }],
        }, {
            "analysis_run_id": uuid.uuid4(),
            "contract_document_id": contract_b,
            "contract_name": "Vendor B.pdf",
            "status": "completed",
            "error_message": None,
            "findings": [],
        }],
    }

    try:
        with patch("app.api.routes.policy_analyses.create_policy_analysis", new=AsyncMock(return_value=analysis_id)) as create_mock, \
             patch("app.api.routes.policy_analyses.get_policy_analysis_detail", new=AsyncMock(return_value=detail)):
            response = await api_client.post("/api/policy-analyses", json={
                "policy_document_id": str(policy_id),
                "contract_document_ids": [str(contract_a), str(contract_b)],
                "top_k": 5,
            })
        assert response.status_code == 201
        create_mock.assert_awaited_once()
        assert create_mock.await_args.kwargs["contract_document_ids"] == [contract_a, contract_b]
        body = response.json()
        finding = body["vendors"][0]["findings"][0]
        assert finding["compliance_status"] == "NON_COMPLIANT"
        assert finding["policy_citations"][0]["page_number"] == 2
        assert finding["contract_citations"][0]["chunk_id"] == str(contract_chunk_id)
        assert body["vendors"][1]["findings"] == []
    finally:
        app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_queue_analysis_persists_running_batch_and_schedules_worker(api_client):
    policy_id, contract_id = uuid.uuid4(), uuid.uuid4()
    policy = Document(id=policy_id, name="policy.pdf", doc_type=DocumentType.policy, metadata_={})
    contract = Document(id=contract_id, name="contract.pdf", doc_type=DocumentType.vendor_contract, metadata_={})

    class _Rows:
        def __init__(self, rows):
            self.rows = rows

        def scalars(self):
            return self

        def all(self):
            return self.rows

        def scalar_one_or_none(self):
            return self.rows[0] if self.rows else None

    session = AsyncMock()
    session.add = MagicMock()
    session.add_all = MagicMock(side_effect=lambda records: [session.add(record) for record in records])
    session.execute = AsyncMock(side_effect=[_Rows([policy, contract]), _Rows([uuid.uuid4()])])
    async def session_override():
        yield session

    app.dependency_overrides[get_session] = session_override
    try:
        with patch("app.api.routes.policy_analyses._run_policy_analysis_job", new=AsyncMock()) as worker:
            response = await api_client.post("/api/policy-analyses/jobs", json={
                "policy_document_id": str(policy_id),
                "contract_document_ids": [str(contract_id)],
                "top_k": 5,
            })
        assert response.status_code == 202
        assert response.json()["status"] == "running"
        analysis_id = uuid.UUID(response.json()["analysis_id"])
        session.add.assert_called_once()
        session.commit.assert_awaited_once()
        worker.assert_awaited_once_with(analysis_id, policy_id, [contract_id], 5)
    finally:
        app.dependency_overrides.clear()


def test_running_batch_status_is_exposed_as_running():
    assert _batch_status(SimpleNamespace(status="running")) == "running"


@pytest.mark.asyncio
async def test_policy_analysis_route_times_out_with_actionable_error_and_rolls_back(api_client):
    policy_id, contract_id = uuid.uuid4(), uuid.uuid4()
    session = AsyncMock()

    async def session_override():
        yield session

    app.dependency_overrides[get_session] = session_override
    try:
        with patch(
            "app.api.routes.policy_analyses.create_policy_analysis",
            new=AsyncMock(side_effect=asyncio.TimeoutError),
        ):
            response = await api_client.post("/api/policy-analyses", json={
                "policy_document_id": str(policy_id),
                "contract_document_ids": [str(contract_id)],
                "top_k": 5,
            })

        assert response.status_code == 504
        assert "4-minute processing limit" in response.json()["detail"]
        session.rollback.assert_awaited_once()
        session.commit.assert_not_awaited()
    finally:
        app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_policy_analysis_route_does_not_log_exception_message(api_client, caplog):
    policy_id, contract_id = uuid.uuid4(), uuid.uuid4()
    session = AsyncMock()

    async def session_override():
        yield session

    app.dependency_overrides[get_session] = session_override
    caplog.set_level("ERROR", logger="app.api.routes.policy_analyses")
    sensitive_detail = "private document excerpt and database credential"
    sensitive_cause = "private SQL parameter and password"
    try:
        raise ValueError(sensitive_cause)
    except ValueError as cause:
        original_error = RuntimeError(sensitive_detail)
        original_error.__cause__ = cause
    try:
        with patch(
            "app.api.routes.policy_analyses.create_policy_analysis",
            new=AsyncMock(side_effect=original_error),
        ):
            response = await api_client.post("/api/policy-analyses", json={
                "policy_document_id": str(policy_id),
                "contract_document_ids": [str(contract_id)],
                "top_k": 5,
            })

        assert response.status_code == 500
        assert "RuntimeError" in caplog.text
        assert '"relation":"original","exception_type":"RuntimeError"' in caplog.text
        assert '"relation":"cause","exception_type":"ValueError"' in caplog.text
        assert '"filename":"policy_analyses.py"' in caplog.text
        assert '"function":"create_analysis"' in caplog.text
        assert '"line":' in caplog.text
        assert sensitive_detail not in caplog.text
        assert sensitive_cause not in caplog.text
        session.rollback.assert_awaited_once()
    finally:
        app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_policy_analysis_route_logs_rollback_failure_chain_without_messages(api_client, caplog):
    policy_id, contract_id = uuid.uuid4(), uuid.uuid4()
    session = AsyncMock()

    async def session_override():
        yield session

    app.dependency_overrides[get_session] = session_override
    caplog.set_level("ERROR", logger="app.api.routes.policy_analyses")
    original_error = RuntimeError("private original exception message")
    rollback_error = LookupError("private rollback exception message")
    session.rollback.side_effect = rollback_error
    try:
        with patch(
            "app.api.routes.policy_analyses.create_policy_analysis",
            new=AsyncMock(side_effect=original_error),
        ):
            with pytest.raises(LookupError):
                await api_client.post("/api/policy-analyses", json={
                    "policy_document_id": str(policy_id),
                    "contract_document_ids": [str(contract_id)],
                    "top_k": 5,
                })

        assert "error_type=RuntimeError" in caplog.text
        assert "rollback_error_type=LookupError" in caplog.text
        assert '"relation":"original","exception_type":"RuntimeError"' in caplog.text
        assert '"relation":"original","exception_type":"LookupError"' in caplog.text
        assert "private original exception message" not in caplog.text
        assert "private rollback exception message" not in caplog.text
        session.rollback.assert_awaited_once()
    finally:
        app.dependency_overrides.clear()

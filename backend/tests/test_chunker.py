"""Structure-aware chunker tests using an explicit controlled token counter."""

from __future__ import annotations

import re

import pytest

from app.services.chunker import ChunkTokenizerUnavailableError, chunk_pages


DOC_ID = "00000000-0000-0000-0000-000000000001"


def controlled_tokenizer(text: str) -> int:
    """Deterministic test tokenizer; production uses the MiniLM tokenizer."""
    return len(re.findall(r"\w+|[^\w\s]", text)) + 2  # include two special tokens


def assert_offsets_are_exact(raw_by_page: dict[int, str], chunks):
    for chunk in chunks:
        assert chunk.start_offset >= 0
        assert chunk.end_offset > chunk.start_offset
        assert raw_by_page[chunk.page_number][chunk.start_offset:chunk.end_offset] == chunk.chunk_text


def test_groups_related_sentences_and_respects_paragraph_boundaries():
    text = (
        "The supplier must encrypt stored data. It must also restrict access.\n\n"
        "The supplier must notify the customer. Notice must include incident details."
    )
    chunks = chunk_pages(DOC_ID, [(1, text)], token_counter=controlled_tokenizer, max_tokens=15)
    assert len(chunks) == 2
    assert "restrict access" in chunks[0].chunk_text
    assert "incident details" in chunks[1].chunk_text
    assert "\n\n" not in chunks[0].chunk_text
    assert_offsets_are_exact({1: text}, chunks)


def test_sentence_wrapped_across_pdf_lines_is_not_split_as_paragraph():
    text = "The vendor shall protect confidential information\nfor the full term of the agreement."
    chunks = chunk_pages(DOC_ID, [(1, text)], token_counter=controlled_tokenizer, max_tokens=30)
    assert len(chunks) == 1
    assert "information\nfor" in chunks[0].chunk_text
    assert_offsets_are_exact({1: text}, chunks)


def test_long_paragraph_splits_at_sentence_boundaries():
    sentences = [f"Requirement {index} applies to all covered records." for index in range(1, 9)]
    text = " ".join(sentences)
    chunks = chunk_pages(DOC_ID, [(2, text)], token_counter=controlled_tokenizer, max_tokens=23)
    assert len(chunks) > 1
    assert all(chunk.chunk_text.endswith(".") for chunk in chunks[:-1])
    assert all(controlled_tokenizer(chunk.chunk_text) <= 23 for chunk in chunks)
    assert_offsets_are_exact({2: text}, chunks)


def test_oversized_sentence_splits_at_whitespace_without_truncation():
    words = [f"term{index}" for index in range(24)]
    text = " ".join(words)  # A single sentence/paragraph with no punctuation.
    chunks = chunk_pages(DOC_ID, [(1, text)], token_counter=controlled_tokenizer, max_tokens=8)
    assert len(chunks) > 1
    assert " ".join(chunk.chunk_text for chunk in chunks) == text
    assert all(controlled_tokenizer(chunk.chunk_text) <= 8 for chunk in chunks)
    assert_offsets_are_exact({1: text}, chunks)


def test_punctuation_and_common_abbreviations_do_not_create_false_sentences():
    text = "Dr. Smith reviewed section 4.2 and the U.S.C. clause, e.g. notice terms. It is acceptable."
    chunks = chunk_pages(DOC_ID, [(1, text)], token_counter=controlled_tokenizer, max_tokens=40)
    assert len(chunks) == 1
    assert chunks[0].chunk_text == text
    assert_offsets_are_exact({1: text}, chunks)


def test_numbered_clause_marker_stays_attached_when_long_clause_is_split():
    text = (
        "1. The vendor shall preserve each security record for five years and "
        "must provide complete copies to the customer upon request."
    )
    chunks = chunk_pages(DOC_ID, [(1, text)], token_counter=controlled_tokenizer, max_tokens=10)
    assert len(chunks) > 1
    assert chunks[0].chunk_text.startswith("1.")
    assert chunks[0].chunk_text != "1."
    assert "preserve" in " ".join(chunk.chunk_text for chunk in chunks)
    assert "upon request." in " ".join(chunk.chunk_text for chunk in chunks)
    assert_offsets_are_exact({1: text}, chunks)


def test_empty_pages_are_skipped_without_loading_or_claiming_a_tokenizer():
    assert chunk_pages(DOC_ID, [(1, ""), (2, " \n ")], token_counter=None) == []


def test_nonempty_page_fails_explicitly_when_tokenizer_is_unavailable():
    with pytest.raises(ChunkTokenizerUnavailableError, match="tokenizer is unavailable"):
        chunk_pages(DOC_ID, [(1, "Some actual page content.")], token_counter=None)


def test_configuration_cannot_raise_chunk_target_above_200_tokens():
    from pydantic import ValidationError
    from app.core.config import Settings

    with pytest.raises(ValidationError, match="chunk_max_tokens"):
        Settings(_env_file=None, chunk_max_tokens=201)


def test_every_non_whitespace_source_character_is_covered_exactly_once():
    text = "1. Obligations apply.\n\n• Exception: public records are excluded.\n2. Notify within 24 hours."
    chunks = chunk_pages(DOC_ID, [(1, text)], token_counter=controlled_tokenizer, max_tokens=8)
    covered = [False] * len(text)
    for chunk in chunks:
        assert_offsets_are_exact({1: text}, [chunk])
        for position in range(chunk.start_offset, chunk.end_offset):
            covered[position] = True
    assert all(covered[index] for index, char in enumerate(text) if not char.isspace())


def test_pages_are_chunked_independently_and_offsets_restart_per_page():
    pages = [(4, "Page four has its own content."), (5, "Page five starts independently.")]
    chunks = chunk_pages(DOC_ID, pages, token_counter=controlled_tokenizer, max_tokens=30)
    assert [chunk.page_number for chunk in chunks] == [4, 5]
    assert chunks[0].start_offset == 0
    assert chunks[1].start_offset == 0
    assert [chunk.chunk_index for chunk in chunks] == [0, 1]
    assert_offsets_are_exact(dict(pages), chunks)


def test_every_chunk_obeys_token_limit_and_has_no_overlap():
    text = " ".join(f"Sentence{index} has several words." for index in range(20))
    chunks = chunk_pages(DOC_ID, [(1, text)], token_counter=controlled_tokenizer, max_tokens=15)
    assert all(controlled_tokenizer(chunk.chunk_text) <= 15 for chunk in chunks)
    assert all(left.end_offset <= right.start_offset for left, right in zip(chunks, chunks[1:]))
    assert_offsets_are_exact({1: text}, chunks)


def test_realistic_numbered_contract_sections_split_without_detaching_exceptions():
    text = (
        "CLAUSEGUARD SAMPLE TEST DOCUMENT\nPage 2\n"
        "2. Data handling\n"
        "2.1 Return and deletion. Within 30 calendar days after termination of the services, "
        "the Provider will delete Customer information from its active production environment. "
        "This deletion obligation does not apply to archival copies retained under the Provider's "
        "ordinary backup rotation schedule.\n"
        "3. Assurance\n"
        "The Provider maintains an internal information-security program and conducts periodic reviews "
        "of its technical and organizational safeguards. The Provider may, at its discretion, share a "
        "general description of its security program with the Customer.\n"
        "4. Subcontractors\n"
        "The Provider may engage subcontractors to support delivery of the services and remains "
        "responsible for their performance under this Agreement.\n"
        "5. General\n"
        "This Agreement is the complete agreement between the parties regarding the services."
    )
    chunks = chunk_pages(DOC_ID, [(2, text)], token_counter=controlled_tokenizer, max_tokens=200)

    assert len(chunks) == 4
    deletion, assurance, subcontractors, general = [chunk.chunk_text for chunk in chunks]
    assert "2. Data handling" in deletion and "2.1 Return and deletion" in deletion
    assert "ordinary backup rotation schedule" in deletion
    assert "3. Assurance" in assurance and "periodic reviews" in assurance
    assert "4. Subcontractors" in subcontractors and "remains responsible" in subcontractors
    assert "5. General" in general and "complete agreement" in general
    assert all(
        not ("3. Assurance" in chunk and "4. Subcontractors" in chunk)
        for chunk in (deletion, assurance, subcontractors, general)
    )
    assert all(controlled_tokenizer(chunk.chunk_text) <= 200 for chunk in chunks)
    assert_offsets_are_exact({2: text}, chunks)


def test_realistic_page_one_keeps_tls_exception_and_incident_conditions_with_their_clauses():
    text = (
        "1. Information security\n"
        "1.1 Encryption of stored information. The Provider will encrypt Customer confidential "
        "information stored on Provider-managed production databases using AES-256 encryption.\n"
        "1.2 Network transmission. The Provider will use TLS version 1.1 or higher to protect "
        "Customer information transmitted over public networks. The Provider may use stronger "
        "protocol versions where supported by the receiving system.\n"
        "1.3 Security incidents. The Provider will notify the Customer in writing of a confirmed "
        "security incident affecting Customer information within 72 hours after the Provider confirms "
        "the incident. The Provider will share material information then known and provide updates as "
        "its investigation progresses."
    )
    chunks = chunk_pages(DOC_ID, [(1, text)], token_counter=controlled_tokenizer, max_tokens=200)

    assert len(chunks) == 3
    assert "1. Information security" in chunks[0].chunk_text
    assert "1.1 Encryption" in chunks[0].chunk_text
    assert "1.2 Network transmission" in chunks[1].chunk_text
    assert "TLS version 1.1 or higher" in chunks[1].chunk_text
    assert "where supported by the receiving system" in chunks[1].chunk_text
    assert "1.3 Security incidents" in chunks[2].chunk_text
    assert "within 72 hours after the Provider confirms" in chunks[2].chunk_text
    assert "provide updates as its investigation progresses" in chunks[2].chunk_text
    assert all(controlled_tokenizer(chunk.chunk_text) <= 200 for chunk in chunks)
    assert_offsets_are_exact({1: text}, chunks)


def test_structural_chunk_offsets_remain_usable_for_exact_word_highlighting():
    text = (
        "2. Data handling\n2.1 Return and deletion. The Provider will delete records. "
        "This deletion obligation does not apply to archival copies retained under the Provider's "
        "ordinary backup rotation schedule.\n3. Assurance\nThe Provider conducts periodic reviews."
    )
    chunks = chunk_pages(DOC_ID, [(2, text)], token_counter=controlled_tokenizer, max_tokens=200)
    quote = "archival copies retained under the Provider's ordinary backup rotation schedule."
    start = text.index(quote)
    end = start + len(quote)
    containing = next(chunk for chunk in chunks if chunk.start_offset <= start and end <= chunk.end_offset)

    assert text[start:end] == quote
    assert text[containing.start_offset:containing.end_offset] == containing.chunk_text
    word_spans = [match.span() for match in re.finditer(r"\S+", quote)]
    for relative_start, relative_end in word_spans:
        word_start, word_end = start + relative_start, start + relative_end
        assert containing.start_offset <= word_start < word_end <= containing.end_offset
        assert text[word_start:word_end] == quote[relative_start:relative_end]


def test_numbered_heading_variants_separate_topics_and_keep_backup_exception_attached():
    text = (
        "Section 2. Data handling\n"
        "2.1 data deletion. The Provider shall delete Customer information within 30 days.\n"
        "Except for archival backup copies, which may remain only until the ordinary rotation "
        "cycle expires, the Provider shall keep those copies protected and then delete them.\n"
        "3. assurance. The Provider will obtain an independent security assessment each year. "
        "The assessor must be independent of the Provider.\n"
        "4. subcontractors. The Provider may appoint subcontractors to deliver the services. "
        "The Provider remains responsible for their performance under this Agreement.\n"
        "5. transport security. The Provider shall use TLS version 1.2 or stronger. "
        "TLS 1.3 may be used where supported by the receiving system."
    )

    chunks = chunk_pages(DOC_ID, [(2, text)], token_counter=controlled_tokenizer, max_tokens=200)

    assert len(chunks) == 4
    deletion, assurance, subcontractors, transport = [chunk.chunk_text for chunk in chunks]
    assert "Section 2. Data handling" in deletion and "2.1 data deletion" in deletion
    assert "Except for archival backup copies" in deletion
    assert "ordinary rotation cycle expires" in deletion
    assert "3. assurance" in assurance and "assessor must be independent" in assurance
    assert "4. subcontractors" in subcontractors and "remains responsible" in subcontractors
    assert "5. transport security" in transport and "TLS version 1.2 or stronger" in transport
    assert "where supported by the receiving system" in transport
    assert all(controlled_tokenizer(chunk.chunk_text) <= 200 for chunk in chunks)
    assert_offsets_are_exact({2: text}, chunks)


def test_unambiguous_unnumbered_headings_split_sections_but_not_conditions():
    text = (
        "Data Deletion\n"
        "The Provider shall delete Customer information after termination.\n"
        "Backup copies may be retained only for the ordinary rotation period; however, "
        "they remain subject to the same confidentiality safeguards.\n"
        "Assurance\n"
        "The Provider conducts annual independent security assessments.\n"
        "Subcontractors\n"
        "The Provider may use subcontractors and remains responsible for their acts.\n"
        "Transport Security\n"
        "The Provider shall use TLS 1.2 or higher. Stronger protocols may be used where "
        "supported by the receiving system."
    )

    chunks = chunk_pages(DOC_ID, [(1, text)], token_counter=controlled_tokenizer, max_tokens=200)

    assert len(chunks) == 4
    deletion, assurance, subcontractors, transport = [chunk.chunk_text for chunk in chunks]
    assert "Data Deletion" in deletion
    assert "Backup copies may be retained" in deletion
    assert "however, they remain subject" in deletion
    assert "Assurance" in assurance and "annual independent" in assurance
    assert "Subcontractors" in subcontractors and "remains responsible" in subcontractors
    assert "Transport Security" in transport and "TLS 1.2 or higher" in transport
    assert "where supported by the receiving system" in transport
    assert all(controlled_tokenizer(chunk.chunk_text) <= 200 for chunk in chunks)
    assert_offsets_are_exact({1: text}, chunks)


def test_condition_and_exception_labels_are_not_misclassified_as_unrelated_headings():
    text = (
        "Encryption\n"
        "The Provider shall encrypt stored data using AES-256.\n"
        "Exceptions:\n"
        "If a legacy system cannot support AES-256, the Provider shall document the limitation, "
        "apply equivalent safeguards, and obtain written approval before use.\n"
        "The exception ends when the system supports the required encryption.\n"
        "Access Control\n"
        "The Provider shall restrict access to authorized personnel."
    )

    chunks = chunk_pages(DOC_ID, [(1, text)], token_counter=controlled_tokenizer, max_tokens=200)

    assert len(chunks) == 2
    assert "Exceptions:" in chunks[0].chunk_text
    assert "If a legacy system cannot support AES-256" in chunks[0].chunk_text
    assert "The exception ends" in chunks[0].chunk_text
    assert "Access Control" in chunks[1].chunk_text
    assert_offsets_are_exact({1: text}, chunks)


def test_single_whitespace_delimited_item_over_limit_fails_instead_of_truncating():
    huge = "x" * 20
    with pytest.raises(ChunkTokenizerUnavailableError, match="single whitespace-delimited token"):
        chunk_pages(DOC_ID, [(1, huge)], token_counter=lambda _: 11, max_tokens=10)

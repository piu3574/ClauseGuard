import test from "node:test";
import assert from "node:assert/strict";
import { evidenceWordRectsForMany, getValidatedEvidenceWords } from "./pdfHighlights.js";

const fixture = {
  rawText: "Policy requires prompt notice.",
  wordMap: [
    { text: "Policy", start_offset: 0, end_offset: 6, bbox: [0, 0, 25, 10] },
    { text: "requires", start_offset: 7, end_offset: 15, bbox: [27, 0, 60, 10] },
    { text: "prompt", start_offset: 16, end_offset: 22, bbox: [62, 0, 88, 10] },
    { text: "notice.", start_offset: 23, end_offset: 30, bbox: [90, 0, 125, 10] },
  ],
  pageGeometry: {
    width: 200, height: 300,
    rotation_matrix: [1, 0, 0, 1, 0, 0],
  },
  selectedDocumentId: "policy-doc-1",
  selectedPageNumber: 2,
  evidence: {
    document_id: "policy-doc-1",
    page_number: 2,
    quoted_text: "requires prompt notice.",
    start_offset: 7,
    end_offset: 30,
    mapping_status: "VALIDATED",
  },
};

test("returns only exact mapped words for validated evidence", () => {
  const result = getValidatedEvidenceWords(fixture);
  assert.equal(result.reason, "");
  assert.deepEqual(result.words.map((word) => word.text), ["requires", "prompt", "notice."]);
});

test("unavailable mapping returns text-only reason", () => {
  const result = getValidatedEvidenceWords({
    ...fixture,
    evidence: { ...fixture.evidence, mapping_status: "UNAVAILABLE" },
  });
  assert.deepEqual(result.words, []);
  assert.match(result.reason, /no validated PDF location/i);
});

test("invalid offsets do not create highlights", () => {
  for (const offsets of [
    { start_offset: -1, end_offset: 10 },
    { start_offset: 10, end_offset: 10 },
    { start_offset: 0, end_offset: 999 },
    { start_offset: 0.5, end_offset: 5 },
  ]) {
    const result = getValidatedEvidenceWords({
      ...fixture,
      evidence: { ...fixture.evidence, ...offsets },
    });
    assert.deepEqual(result.words, []);
    assert.match(result.reason, /offsets are missing or invalid/i);
  }
});

test("document and page mismatches do not create highlights", () => {
  const wrongDocument = getValidatedEvidenceWords({
    ...fixture,
    evidence: { ...fixture.evidence, document_id: "contract-doc-9" },
  });
  const wrongPage = getValidatedEvidenceWords({
    ...fixture,
    evidence: { ...fixture.evidence, page_number: 3 },
  });
  assert.deepEqual(wrongDocument.words, []);
  assert.deepEqual(wrongPage.words, []);
  assert.match(wrongDocument.reason, /different document or page/i);
});

test("quote mismatch and incomplete word map fail closed", () => {
  const wrongQuote = getValidatedEvidenceWords({
    ...fixture,
    evidence: { ...fixture.evidence, quoted_text: "wrong passage" },
  });
  const incompleteMap = getValidatedEvidenceWords({
    ...fixture,
    wordMap: fixture.wordMap.slice(0, 2),
  });
  assert.deepEqual(wrongQuote.words, []);
  assert.deepEqual(incompleteMap.words, []);
  assert.match(wrongQuote.reason, /does not exactly match/i);
  assert.match(incompleteMap.reason, /no reliable word location/i);
});

test("multiple validated citations on one page keep distinct evidence and deduplicate overlap", () => {
  const first = fixture.evidence;
  const second = {
    ...fixture.evidence,
    quoted_text: "prompt notice.",
    start_offset: 16,
    end_offset: 30,
  };
  const result = evidenceWordRectsForMany({
    ...fixture,
    evidences: [first, second, { ...first, mapping_status: "UNAVAILABLE" }],
    viewport: { width: 200, height: 300 },
  });
  assert.equal(result.reason, "");
  assert.deepEqual(result.rects.map(({ word }) => word.text), ["requires", "prompt", "notice."]);
});

test("multiple citation aggregation fails closed when only mappings are invalid", () => {
  const result = evidenceWordRectsForMany({
    ...fixture,
    evidences: [{ ...fixture.evidence, end_offset: 999 }],
    viewport: { width: 200, height: 300 },
  });
  assert.deepEqual(result.rects, []);
  assert.match(result.reason, /no exact, validated evidence/i);
});

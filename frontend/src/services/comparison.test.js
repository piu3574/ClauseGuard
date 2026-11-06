import assert from "node:assert/strict";
import test from "node:test";
import {
  citationPageNumber,
  comparisonResultFromPersistedFinding,
  findPersistedFinding,
  findUniqueQuoteRange,
  sourceLabel,
  uniqueCitations,
} from "./comparison.js";

test("deduplicates repeated chunks without conflating different source documents", () => {
  const citations = [
    { document_id: "policy-1", chunk_id: "chunk-1", quoted_text: "first copy" },
    { document_id: "policy-1", chunk_id: "chunk-1", quoted_text: "duplicate copy" },
    { document_id: "policy-2", chunk_id: "chunk-1", quoted_text: "another source" },
  ];

  assert.deepEqual(uniqueCitations(citations), [citations[0], citations[2]]);
});

test("ignores invalid citation containers and entries", () => {
  assert.deepEqual(uniqueCitations(null), []);
  assert.deepEqual(uniqueCitations([null, "citation", { document_id: "doc", quoted_text: "text" }]), [
    { document_id: "doc", quoted_text: "text" },
  ]);
});

test("locates an exact quote only when it occurs once in the returned page text", () => {
  assert.equal(findUniqueQuoteRange("prefix exact clause suffix", "exact clause"), 7);
  assert.equal(findUniqueQuoteRange("clause and clause", "clause"), -1);
  assert.equal(findUniqueQuoteRange("aaaa", "aaa"), -1);
  assert.equal(findUniqueQuoteRange("similar clause text", "different wording"), -1);
  assert.equal(findUniqueQuoteRange("source text", "   "), -1);
});

test("keeps citation page numbers only when they are positive integers", () => {
  assert.equal(citationPageNumber({ page_number: 4 }), 4);
  assert.equal(citationPageNumber({ page_number: "6" }), 6);
  assert.equal(citationPageNumber({ page_number: 0 }), null);
  assert.equal(citationPageNumber({ page_number: 2.5 }), null);
  assert.equal(citationPageNumber({}), null);
});

test("prefers loaded and listed document names before citation metadata", () => {
  const citation = { document_id: "doc-1", document_name: "From citation.pdf" };
  assert.equal(sourceLabel(citation, [{ id: "doc-1", name: "Listed.pdf" }], "Loaded.pdf"), "Loaded.pdf");
  assert.equal(sourceLabel(citation, [{ id: "doc-1", name: "Listed.pdf" }]), "Listed.pdf");
  assert.equal(sourceLabel(citation, []), "From citation.pdf");
  assert.equal(sourceLabel({ document_id: "missing" }, []), "Document name unavailable");
});

test("recovers a persisted finding by id without pairing citations by array index", () => {
  const analysis = {
    vendors: [
      {
        analysis_run_id: "run-a",
        contract_name: "Vendor A.pdf",
        findings: [
          {
            finding_id: "finding-1",
            compliance_status: "NON_COMPLIANT",
            risk_category: "Data security and encryption",
            severity: "HIGH",
            confidence: 0.8,
            method: "llm",
            gap_summary: "Encryption at rest is missing.",
            explanation: "Retrieved excerpts cover transit only.",
            policy_citations: [{ document_id: "policy-1", page_number: 2, quoted_text: "Encrypt at rest." }],
            contract_citations: [{ document_id: "contract-9", page_number: 11, quoted_text: "Encrypt in transit." }],
          },
        ],
      },
    ],
  };

  const { finding, vendor } = findPersistedFinding(analysis, "finding-1");
  const result = comparisonResultFromPersistedFinding(finding, vendor);
  assert.equal(result.verdict, "NON_COMPLIANT");
  assert.equal(result.risk_category, "Data security and encryption");
  assert.equal(result.severity, "HIGH");
  assert.equal(result.confidence, 0.8);
  assert.equal(result.method, "llm");
  assert.equal(result.summary, "Encryption at rest is missing.");
  assert.equal(result.analysis_run_id, "run-a");
  assert.equal(result.policy_citations[0].document_id, "policy-1");
  assert.equal(result.contract_citations[0].document_id, "contract-9");
  assert.deepEqual(findPersistedFinding(analysis, "missing"), { finding: null, vendor: null });
});

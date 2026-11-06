import assert from "node:assert/strict";
import test from "node:test";
import { filterFindings, findingComparisonHref } from "./analysisFilters.js";

const findings = [
  { finding_id: "f1", requirement_text: "Encrypt personal data at rest", compliance_status: "NON_COMPLIANT", severity: "HIGH", risk_category: "Data security and encryption", contract_document_id: "vendor-a" },
  { finding_id: "f2", requirement_text: "Notify after an incident", compliance_status: "NEEDS_REVIEW", severity: "UNASSESSED", risk_category: "Breach notification and incident response", contract_document_id: "vendor-b" },
];

test("filters findings by combined query, status, severity, category, and vendor", () => {
  assert.deepEqual(filterFindings(findings, {
    query: "personal data",
    status: "NON_COMPLIANT",
    severity: "HIGH",
    category: "Data security and encryption",
    vendor: "vendor-a",
  }).map((finding) => finding.finding_id), ["f1"]);
  assert.deepEqual(filterFindings(findings, { status: "COMPLIANT" }), []);
});

test("builds direct per-finding comparison route from persisted IDs", () => {
  assert.equal(findingComparisonHref("batch-1", "finding-2"), "/analysis/batches/batch-1/findings/finding-2");
});
export function uniqueCitations(value) {
  if (!Array.isArray(value)) return [];
  const seen = new Set();
  return value.filter((citation) => {
    if (!citation || typeof citation !== "object") return false;
    const key = citation.chunk_id
      ? `${citation.document_id || "document"}|${citation.chunk_id}`
      : [citation.document_id, citation.page_number, citation.quoted_text].join("|");
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  });
}

export function findUniqueQuoteRange(pageText, quote) {
  if (typeof pageText !== "string" || !pageText || typeof quote !== "string" || !quote.trim()) return -1;
  const start = pageText.indexOf(quote);
  return start >= 0 && pageText.indexOf(quote, start + 1) < 0 ? start : -1;
}

export function citationPageNumber(citation) {
  const raw = citation?.page_number;
  if (raw == null || raw === "") return null;
  const page = Number(raw);
  return Number.isInteger(page) && page > 0 ? page : null;
}

export function citationPageMetadata(document, expectedDocumentId, citation, pageNumber) {
  if (!document || expectedDocumentId == null || citation?.document_id == null) return null;
  if (String(document.id) !== String(expectedDocumentId)
    || String(citation.document_id) !== String(expectedDocumentId)
    || citationPageNumber(citation) !== pageNumber
    || !Number.isInteger(pageNumber) || pageNumber < 1
    || !Array.isArray(document.pages)) return null;
  return document.pages.find((page) => page?.page_number === pageNumber) || null;
}

export function sourceLabel(citation, documents = [], loadedName) {
  if (typeof loadedName === "string" && loadedName.trim()) return loadedName;
  const listed = Array.isArray(documents)
    ? documents.find((item) => String(item?.id) === String(citation?.document_id))
    : null;
  if (typeof listed?.name === "string" && listed.name.trim()) return listed.name;
  if (typeof citation?.document_name === "string" && citation.document_name.trim()) {
    return citation.document_name;
  }
  return "Document name unavailable";
}

export function findPersistedFinding(analysis, findingId) {
  if (!analysis || findingId == null || findingId === "") return { finding: null, vendor: null };
  const wanted = String(findingId);
  for (const vendor of analysis.vendors || []) {
    const finding = (vendor.findings || []).find((item) => String(item?.finding_id) === wanted);
    if (finding) return { finding, vendor };
  }
  return { finding: null, vendor: null };
}

export function comparisonResultFromPersistedFinding(finding, vendor = {}) {
  if (!finding || typeof finding !== "object") return null;
  return {
    ...finding,
    verdict: finding.compliance_status,
    summary: finding.gap_summary || finding.explanation || "",
    finding_id: finding.finding_id,
    analysis_run_id: finding.analysis_run_id || vendor.analysis_run_id,
    contract_document_id: finding.contract_document_id || vendor.contract_document_id,
    contract_name: finding.contract_name || vendor.contract_name,
  };
}

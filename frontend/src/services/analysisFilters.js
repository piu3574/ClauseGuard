export function filterFindings(findings, filters = {}) {
  const query = (filters.query || "").trim().toLowerCase();
  return (Array.isArray(findings) ? findings : []).filter((finding) => {
    const haystack = [
      finding.requirement_text,
      finding.summary,
      finding.gap_summary,
      finding.explanation,
      finding.contract_commitment,
      finding.contract_name,
    ].filter((value) => typeof value === "string").join(" ").toLowerCase();
    return (!query || haystack.includes(query))
      && (!filters.status || finding.compliance_status === filters.status)
      && (!filters.severity || finding.severity === filters.severity)
      && (!filters.category || finding.risk_category === filters.category)
      && (!filters.vendor || finding.contract_document_id === filters.vendor);
  });
}

export function findingComparisonHref(analysisId, findingId) {
  return `/analysis/batches/${encodeURIComponent(analysisId)}/findings/${encodeURIComponent(findingId)}`;
}
import { useCallback, useEffect, useMemo, useState } from "react";
import { Link, useOutletContext, useParams } from "react-router-dom";
import { ArrowLeft, ArrowRight, RefreshCw, Search, Columns2 } from "lucide-react";
import Notice from "../components/Notice.jsx";
import PageHeading from "../components/PageHeading.jsx";
import StatusBadge from "../components/StatusBadge.jsx";
import { api } from "../services/api.js";
import { filterFindings, findingComparisonHref } from "../services/analysisFilters.js";
import { shouldPollAnalysis } from "../services/analysisStatus.js";

const STATUS_OPTIONS = ["COMPLIANT", "PARTIAL", "NEEDS_REVIEW", "NON_COMPLIANT"];
const SEVERITY_OPTIONS = ["CRITICAL", "HIGH", "MEDIUM", "LOW", "UNASSESSED"];

function getFindings(analysis) {
  return (analysis?.vendors || []).flatMap((vendor) => (vendor.findings || []).map((finding) => ({
    ...finding,
    contract_document_id: vendor.contract_document_id,
    contract_name: vendor.contract_name,
    analysis_run_id: vendor.analysis_run_id,
    vendor_status: vendor.status,
  })));
}

export default function PolicyAnalysisDetailPage() {
  const { analysisId } = useParams();
  const { documents } = useOutletContext();
  const [analysis, setAnalysis] = useState(null);
  const [loadState, setLoadState] = useState("loading");
  const [error, setError] = useState("");
  const [query, setQuery] = useState("");
  const [statusFilter, setStatusFilter] = useState("");
  const [severityFilter, setSeverityFilter] = useState("");
  const [categoryFilter, setCategoryFilter] = useState("");
  const [vendorFilter, setVendorFilter] = useState("");

  const loadAnalysis = useCallback(async () => {
    setLoadState("loading");
    setError("");
    try {
      const data = await api.getPolicyAnalysis(analysisId);
      setAnalysis(data);
      setLoadState("ready");
    } catch (requestError) {
      setError(requestError.message);
      setLoadState("error");
    }
  }, [analysisId]);

  useEffect(() => { loadAnalysis(); }, [loadAnalysis]);

  useEffect(() => {
    if (!shouldPollAnalysis(analysis?.status)) return undefined;
    let active = true;
    const timer = window.setInterval(async () => {
      try {
        const data = await api.getPolicyAnalysis(analysisId);
        if (active) setAnalysis(data);
      } catch {
        // Keep showing the persisted running state; the user can also refresh manually.
      }
    }, 2500);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, [analysis?.status, analysisId]);

  const findings = useMemo(() => getFindings(analysis), [analysis]);
  const requirementCount = new Set(findings.map((finding) => finding.policy_requirement_id || finding.requirement_text).filter(Boolean)).size;
  const categories = [...new Set(findings.map((item) => item.risk_category).filter(Boolean))].sort();
  const vendors = analysis?.vendors || [];
  const filtered = filterFindings(findings, {
    query,
    status: statusFilter,
    severity: severityFilter,
    category: categoryFilter,
    vendor: vendorFilter,
  });

  if (loadState === "loading") {
    return <div className="loading-panel"><span className="spinner" /> Loading persisted findings…</div>;
  }
  if (loadState === "error" || !analysis) {
    return (
      <div className="page-stack page-stack-narrow">
        <PageHeading eyebrow="Policy assessment" title="Analysis unavailable" description="The saved analysis could not be loaded." />
        <Notice variant="error">{error || "No persisted analysis was returned."}</Notice>
        <button className="button button-secondary self-start" type="button" onClick={loadAnalysis}><RefreshCw size={15} /> Retry</button>
      </div>
    );
  }

  return (
    <div className="page-stack">
      <div className="result-topline">
        <Link className="back-link" to="/app"><ArrowLeft size={15} /> Overview</Link>
        <span className={`batch-status batch-${analysis.status}`}>{analysis.status}</span>
      </div>
      <PageHeading
        eyebrow="Policy analysis"
        title={analysis.policy_name || "Policy assessment"}
        description={analysis.status === "running"
          ? "The backend is processing policy requirements and contract evidence. Saved findings will appear here as soon as the analysis finishes."
          : `${requirementCount} requirements assessed · ${analysis.finding_count} findings across ${analysis.vendor_count} selected contract${analysis.vendor_count === 1 ? "" : "s"}.`}
        action={<button className="button button-outline" type="button" onClick={loadAnalysis}><RefreshCw size={15} /> Refresh</button>}
      />
      <p className="policy-analysis-created">Saved {formatCreatedAt(analysis.created_at)}</p>

      {analysis.status !== "completed" && <Notice variant={analysis.status === "failed" ? "error" : "info"}>{analysis.status === "running" ? "Analysis is still processing. This page refreshes automatically and your saved result will appear here." : analysis.status === "partial" ? "Analysis finished with some assessments unavailable. Successful and deterministic findings are preserved; failed assessments are marked for review." : "Analysis did not complete successfully. Any saved findings remain available below."}{analysis.error_message ? ` ${analysis.error_message}` : ""}</Notice>}

      <SummaryMetrics counts={analysis.counts} />

      <div className="analysis-comparison-entry">
        <div><strong>Review the source PDFs together</strong><p>Browse every finding and navigate between its policy and contract evidence.</p></div>
        <Link className="button button-outline" to={`/analysis/batches/${analysisId}/compare`}><Columns2 size={15} /> View comparisons</Link>
      </div>

      <section className="finding-filter-section" aria-label="Filter findings">
        <label className="filter-search"><Search size={16} /><input value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Search requirements, gaps, or vendors" aria-label="Search findings" /></label>
        <label className="filter-select"><span>Status</span><select value={statusFilter} onChange={(event) => setStatusFilter(event.target.value)}><option value="">All statuses</option>{STATUS_OPTIONS.map((value) => <option key={value}>{value}</option>)}</select></label>
        <label className="filter-select"><span>Severity</span><select value={severityFilter} onChange={(event) => setSeverityFilter(event.target.value)}><option value="">All severities</option>{SEVERITY_OPTIONS.map((value) => <option key={value}>{value}</option>)}</select></label>
        <label className="filter-select"><span>Category</span><select value={categoryFilter} onChange={(event) => setCategoryFilter(event.target.value)}><option value="">All categories</option>{categories.map((value) => <option key={value}>{value}</option>)}</select></label>
        <label className="filter-select"><span>Vendor</span><select value={vendorFilter} onChange={(event) => setVendorFilter(event.target.value)}><option value="">All vendors</option>{vendors.map((vendor) => <option key={vendor.contract_document_id} value={vendor.contract_document_id}>{vendor.contract_name}</option>)}</select></label>
      </section>

      <section className="finding-list-section" aria-labelledby="finding-list-title">
        <div className="section-heading-row"><div><p className="eyebrow">Evidence-backed findings</p><h2 id="finding-list-title" className="section-title">Requirements ({filtered.length})</h2></div></div>
        {vendors.filter((vendor) => vendor.status === "failed").map((vendor) => (
          <Notice key={vendor.analysis_run_id} variant="error">{vendor.contract_name}: this vendor run could not complete all assessments. {vendor.findings?.length ? `${vendor.findings.length} saved findings remain available for review; failed model responses were not treated as compliant.` : "No findings were saved for this run."}</Notice>
        ))}
        {filtered.length ? (
          <div className="policy-finding-list">
            {filtered.map((finding) => <FindingRow key={finding.finding_id} finding={finding} analysisId={analysisId} />)}
          </div>
        ) : (
          <div className="empty-panel"><h2>No matching findings</h2><p>Adjust the search or filters. No findings are fabricated for an empty result.</p></div>
        )}
      </section>
    </div>
  );
}

function formatCreatedAt(value) {
  if (!value) return "time unavailable";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? "time unavailable" : date.toLocaleString();
}

function SummaryMetrics({ counts = {} }) {
  const metrics = [
    ["Compliant", counts.compliant, "summary-compliant"],
    ["Partial", counts.partial, "summary-partial"],
    ["Needs review", counts.needs_review, "summary-review"],
    ["Non-compliant", counts.non_compliant, "summary-noncompliant"],
  ];
  return (
    <section className="policy-summary-grid" aria-label="Compliance status counts">
      {metrics.map(([label, value, color]) => <article className="policy-summary-card" key={label}><span className={`summary-dot ${color}`} /><p>{label}</p><strong>{Number.isFinite(value) ? value : 0}</strong></article>)}
      <article className="policy-risk-summary">
        <p className="eyebrow">Risk severity</p>
        <div>{[["Critical", counts.critical], ["High", counts.high], ["Medium", counts.medium], ["Low", counts.low], ["Unassessed", counts.unassessed]].map(([label, value]) => <span key={label}>{label} <strong>{Number.isFinite(value) ? value : 0}</strong></span>)}</div>
      </article>
    </section>
  );
}

function FindingRow({ finding, analysisId }) {
  const status = finding.compliance_status || "NEEDS_REVIEW";
  const policyCitations = Array.isArray(finding.policy_citations) ? finding.policy_citations : [];
  const contractCitations = Array.isArray(finding.contract_citations) ? finding.contract_citations : [];
  const hasReviewerGuidance = status !== "COMPLIANT" && Boolean(finding.recommended_action);
  return (
    <article className="policy-finding-row">
      <div className="policy-finding-main">
        <div className="policy-finding-badges"><StatusBadge verdict={status} />{finding.severity && <span className={`risk-pill risk-${String(finding.severity).toLowerCase()}`}>{finding.severity} risk</span>}{finding.risk_category && <span className="category-pill">{finding.risk_category}</span>}</div>
        <p className="finding-section-kicker">Policy requirement</p>
        <h3>{finding.requirement_text || "Requirement text unavailable"}</h3>
        <div className="finding-readable-summary">
          <section className="finding-summary-block"><h4>Contract interpretation</h4><p>{finding.contract_commitment || "No clear contract commitment was identified."}</p></section>
          <section className="finding-summary-block"><h4>Why this status</h4><p>{finding.explanation || finding.gap_summary || "No explanation was returned."}</p></section>
        </div>
        <div className="finding-evidence-grid">
          <EvidenceSummary title="Policy evidence" citations={policyCitations} empty="No policy evidence was attached." />
          <EvidenceSummary title="Contract evidence" citations={contractCitations} empty="No relevant contract evidence was returned. This is not proof that the contract contains no such clause." />
        </div>
        {hasReviewerGuidance && <p className="finding-review-guidance"><strong>Reviewer guidance</strong>{finding.recommended_action}</p>}
      </div>
      <Link className="button button-outline finding-open-link" to={findingComparisonHref(analysisId, finding.finding_id)}><span>Compare evidence</span><ArrowRight size={15} /></Link>
    </article>
  );
}

function EvidenceSummary({ title, citations, empty }) {
  return (
    <section className="finding-evidence-summary" aria-label={title}>
      <h4>{title}</h4>
      {citations.length ? <ul>{citations.map((citation, index) => <li key={`${citation.document_id}-${citation.page_number}-${citation.chunk_id || index}`}><span>Page {citation.page_number || "unavailable"}</span><blockquote>{citation.quoted_text || "No quotation was returned."}</blockquote></li>)}</ul> : <p>{empty}</p>}
    </section>
  );
}

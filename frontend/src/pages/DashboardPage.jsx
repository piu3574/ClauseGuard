import { Link, useOutletContext } from "react-router-dom";
import { ArrowRight, FileCheck2, Files, FileText, Plus, RefreshCw } from "lucide-react";
import Notice from "../components/Notice.jsx";
import PageHeading from "../components/PageHeading.jsx";

function formatDate(value) {
  if (!value) return "Date unavailable";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? "Date unavailable" : new Intl.DateTimeFormat(undefined, { dateStyle: "medium" }).format(date);
}

export default function DashboardPage() {
  const { documents, documentsStatus, documentsError, refreshDocuments, analyses, analysesStatus, analysesError, readOnly } = useOutletContext();
  const policies = documents.filter((document) => document.doc_type === "policy");
  const contracts = documents.filter((document) => document.doc_type === "vendor_contract");
  const recentDocuments = [...documents]
    .sort((left, right) => new Date(right.uploaded_at || 0) - new Date(left.uploaded_at || 0))
    .slice(0, 4);
  const assessmentTotals = analyses.reduce((totals, analysis) => {
    const counts = analysis.counts || {};
    totals.compliant += Number(counts.compliant) || 0;
    totals.review += (Number(counts.partial) || 0) + (Number(counts.needs_review) || 0);
    totals.gaps += Number(counts.non_compliant) || 0;
    return totals;
  }, { compliant: 0, review: 0, gaps: 0 });

  return (
    <div className="page-stack">
      <PageHeading
        eyebrow="Compliance workspace"
        title="Evidence before opinion."
        description="Compare a policy requirement with contract language and keep every assessment tied to its source."
        action={!readOnly && <Link className="button button-primary" to="/analysis/new"><Plus size={17} /> New analysis</Link>}
      />
      <section className="welcome-strip" aria-label="Workspace guidance">
        <div className="welcome-icon"><FileCheck2 size={21} aria-hidden="true" /></div>
        <div>
          <p className="welcome-title">A clear route from policy to proof</p>
          <p className="welcome-copy">{readOnly ? "Browse the preloaded source documents and saved assessments." : "Add your source documents, prepare them for retrieval, then assess a specific obligation."}</p>
        </div>
        <Link className="text-link welcome-link" to="/documents">Manage documents <ArrowRight size={15} /></Link>
      </section>

      {documentsError && <Notice variant="error">{documentsError}</Notice>}

      <section aria-labelledby="library-metrics-heading">
        <div className="section-heading-row">
          <div><p className="eyebrow">Your library</p><h2 id="library-metrics-heading" className="section-title">Document coverage</h2></div>
          <button className="button button-subtle" type="button" onClick={refreshDocuments} disabled={documentsStatus === "loading"}>
            <RefreshCw size={15} className={documentsStatus === "loading" ? "animate-spin" : ""} /> Refresh
          </button>
        </div>
        {documentsStatus === "loading" || analysesStatus === "loading" ? (
          <div className="metric-grid" aria-label="Loading workspace counts">{[1, 2, 3, 4, 5, 6].map((item) => <div className="metric-skeleton" key={item} />)}</div>
        ) : documentsStatus === "error" ? (
          <div className="inline-empty">Document totals are unavailable until the API connection is restored.</div>
        ) : (
          <div className="metric-grid workspace-metric-grid">
            <MetricCard label="All documents" value={documents.length} Icon={Files} />
            <MetricCard label="Policy sources" value={policies.length} Icon={FileCheck2} tone="mint" />
            <MetricCard label="Vendor contracts" value={contracts.length} Icon={FileText} tone="amber" />
            <MetricCard label="Compliant findings" value={analysesStatus === "error" ? "—" : assessmentTotals.compliant} Icon={FileCheck2} tone="mint" />
            <MetricCard label="Needs review" value={analysesStatus === "error" ? "—" : assessmentTotals.review} Icon={RefreshCw} />
            <MetricCard label="Non-compliant" value={analysesStatus === "error" ? "—" : assessmentTotals.gaps} Icon={FileText} tone="amber" />
          </div>
        )}
      </section>

      <section className="recent-section" aria-labelledby="recent-documents-heading">
        <div className="section-heading-row">
          <div><p className="eyebrow">Recently added</p><h2 id="recent-documents-heading" className="section-title">Latest documents</h2></div>
          <Link className="text-link" to="/documents">View library <ArrowRight size={15} /></Link>
        </div>
        {documentsStatus === "loading" ? (
          <div className="loading-row"><span className="spinner" /> Loading documents…</div>
        ) : documentsStatus === "error" ? (
          <div className="inline-empty">Could not load documents. Use refresh after the backend is available.</div>
        ) : recentDocuments.length === 0 ? (
          <div className="empty-panel">
            <div className="empty-symbol"><Files size={22} /></div>
            <h3>Your document library is empty</h3>
            <p>{readOnly ? "Approved sample documents will appear here." : "Upload a policy and a vendor contract to begin a source-grounded review."}</p>
            <Link className="button button-secondary" to="/documents">{readOnly ? "Browse documents" : "Add documents"} <ArrowRight size={15} /></Link>
          </div>
        ) : (
          <div className="document-table-wrap">
            <table className="document-table">
              <thead><tr><th scope="col">Document</th><th scope="col">Type</th><th scope="col">Pages</th><th scope="col">Added</th></tr></thead>
              <tbody>
                {recentDocuments.map((document) => (
                  <tr key={document.id}>
                    <td><div className="table-name"><span className="file-glyph"><FileText size={16} /></span><span className="truncate-name">{document.name}</span></div></td>
                    <td><span className={`type-pill ${document.doc_type === "policy" ? "type-policy" : "type-contract"}`}>{document.doc_type === "policy" ? "Policy" : "Contract"}</span></td>
                    <td>{Number.isFinite(document.page_count) ? document.page_count : "—"}</td>
                    <td>{formatDate(document.uploaded_at)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      <section className="recent-section" aria-labelledby="recent-analyses-heading">
        <div className="section-heading-row">
          <div><p className="eyebrow">Persisted runs</p><h2 id="recent-analyses-heading" className="section-title">Recent policy analyses</h2></div>
          <Link className="text-link" to="/history">View history <ArrowRight size={15} /></Link>
        </div>
        {analysesError && <Notice variant="error">{analysesError}</Notice>}
        {analysesStatus === "loading" ? (
          <div className="loading-row"><span className="spinner" /> Loading saved analyses…</div>
        ) : analysesStatus === "error" ? (
          <div className="inline-empty">Saved analyses are unavailable while the API is disconnected.</div>
        ) : analyses.length === 0 ? (
          <div className="inline-empty">No policy-wide analysis runs have been saved yet.</div>
        ) : (
          <div className="analysis-history-list">
            {analyses.slice(0, 3).map((analysis) => (
              <Link className="analysis-history-row" key={analysis.analysis_id} to={`/analysis/batches/${analysis.analysis_id}`}>
                <span className="history-row-icon"><FileCheck2 size={17} /></span>
                <span className="history-row-main"><strong>{analysis.policy_name}</strong><small>{analysis.vendor_count} vendor{analysis.vendor_count === 1 ? "" : "s"} · {analysis.finding_count} findings</small></span>
                <span className={`batch-status batch-${analysis.status}`}>{analysis.status}</span>
                <ArrowRight size={15} />
              </Link>
            ))}
          </div>
        )}
      </section>
    </div>
  );
}

function MetricCard({ label, value, Icon, tone = "plain" }) {
  return (
    <article className="metric-card">
      <div className={`metric-icon metric-${tone}`}><Icon size={18} aria-hidden="true" /></div>
      <div><p>{label}</p><strong>{value}</strong></div>
    </article>
  );
}

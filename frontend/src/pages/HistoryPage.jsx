import { Link, useOutletContext } from "react-router-dom";
import { ArrowRight, History, RefreshCw } from "lucide-react";
import Notice from "../components/Notice.jsx";
import PageHeading from "../components/PageHeading.jsx";

function formatDate(value) {
  const date = new Date(value || "");
  return Number.isNaN(date.getTime()) ? "—" : new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" }).format(date);
}

export default function HistoryPage() {
  const { analyses, analysesStatus, analysesError, refreshAnalyses, readOnly } = useOutletContext();

  return (
    <div className="page-stack">
      <PageHeading
        eyebrow="Persisted assessments"
        title="Analysis history"
        description="Open a saved policy assessment and review findings by vendor."
        action={<button className="button button-outline" type="button" onClick={refreshAnalyses} disabled={analysesStatus === "loading"}><RefreshCw size={15} /> Refresh</button>}
      />
      {analysesError && <Notice variant="error">{analysesError}</Notice>}
      {analysesStatus === "loading" ? (
        <div className="loading-panel"><span className="spinner" /> Loading persisted analyses…</div>
      ) : analysesStatus === "error" ? (
        <div className="empty-panel"><h2>Analysis history is unavailable</h2><p>Could not load persisted analyses from the backend.</p><button className="button button-secondary" type="button" onClick={refreshAnalyses}>Try again</button></div>
      ) : analyses.length === 0 ? (
        <div className="empty-panel history-empty">
          <div className="empty-symbol"><History size={22} /></div>
          <h2>No policy-wide analyses yet</h2>
          <p>Completed policy analyses will appear here. No sample history is shown.</p>
          {!readOnly && <Link className="button button-primary" to="/analysis/new">Analyze a policy <ArrowRight size={15} /></Link>}
        </div>
      ) : (
        <div className="analysis-history-list">
          {analyses.map((analysis) => (
            <Link className="analysis-history-row" key={analysis.analysis_id} to={`/analysis/batches/${analysis.analysis_id}`}>
              <span className="history-row-icon"><History size={18} /></span>
              <span className="history-row-main"><strong>{analysis.policy_name}</strong><small>{formatDate(analysis.created_at)} · {analysis.vendor_count} vendor{analysis.vendor_count === 1 ? "" : "s"} · {analysis.finding_count} findings</small></span>
              <span className={`batch-status batch-${analysis.status}`}>{analysis.status}</span>
              <ArrowRight size={16} />
            </Link>
          ))}
        </div>
      )}
    </div>
  );
}

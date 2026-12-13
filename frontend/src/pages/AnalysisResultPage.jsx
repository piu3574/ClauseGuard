import { Link, useLocation } from "react-router-dom";
import { ArrowLeft, ArrowRight, BadgeCheck, ClipboardCheck, Columns2, FileSearch, Gauge, RotateCcw } from "lucide-react";
import CitationPanel from "../components/CitationPanel.jsx";
import Notice from "../components/Notice.jsx";
import PageHeading from "../components/PageHeading.jsx";
import StatusBadge from "../components/StatusBadge.jsx";

const percentFormat = new Intl.NumberFormat(undefined, { style: "percent", maximumFractionDigits: 0 });

export default function AnalysisResultPage() {
  const location = useLocation();
  const result = location.state?.result;
  const requirement = location.state?.requirement;

  if (!result || typeof result !== "object") {
    return (
      <div className="page-stack page-stack-narrow">
        <PageHeading eyebrow="Assessment result" title="No result to display" description="This requirement result is shown from the completed analysis response and is not kept in this page after navigation state is lost." />
        <Notice variant="info">Run a new requirement analysis to view its response, or open a saved policy analysis from history when you need a persisted finding.</Notice>
        <Link className="button button-primary self-start" to="/analysis/new">New analysis <ArrowRight size={16} /></Link>
      </div>
    );
  }

  const confidence = typeof result.confidence === "number" && Number.isFinite(result.confidence)
    ? percentFormat.format(result.confidence)
    : "Not provided";
  const verdict = typeof result.verdict === "string" ? result.verdict : "Unknown status";

  return (
    <div className="page-stack">
      <div className="result-topline">
        <Link className="back-link" to="/app"><ArrowLeft size={15} /> Overview</Link>
        <Link className="button button-primary" to="/analysis/new"><RotateCcw size={15} /> New analysis</Link>
      </div>

      <section className={`result-hero result-${verdict.toLowerCase().replaceAll("_", "-")}`} aria-labelledby="result-title">
        <div className="result-hero-top">
          <p className="eyebrow">Assessment complete</p>
          <div className="result-hero-actions">
            <StatusBadge verdict={result.verdict} />
            <Link className="button button-compare-evidence" to="/analysis/compare" state={{ result, requirement }}>
              <Columns2 size={16} /> Compare Evidence
            </Link>
          </div>
        </div>
        <h1 id="result-title">{result.summary || "No summary was returned."}</h1>
        <p className="result-explanation">{result.explanation || "No explanation was returned by the backend."}</p>
        <div className="result-details">
          <ResultDetail Icon={Gauge} label="Model confidence" value={confidence} note="As returned by the evaluator" />
          <ResultDetail Icon={BadgeCheck} label="Evaluation method" value={result.method || "Not provided"} />
          <ResultDetail Icon={ClipboardCheck} label="Finding reference" value={shortId(result.finding_id)} mono />
        </div>
      </section>

      {requirement && (
        <section className="requirement-context">
          <span className="requirement-mark"><FileSearch size={16} /></span>
          <div><p className="eyebrow">Requirement assessed</p><p>{requirement}</p></div>
        </section>
      )}

      <div className="result-reference-row">
        <span>Analysis run <code>{result.analysis_run_id || "Not provided"}</code></span>
        <span>Finding <code>{result.finding_id || "Not provided"}</code></span>
      </div>

      <div className="evidence-grid">
        <CitationPanel title="Policy citations" citations={result.policy_citations} emptyText="No policy citation was returned for this analysis." />
        <CitationPanel title="Contract citations" citations={result.contract_citations} emptyText="No contract citation was returned. The backend did not provide a source to display here." />
      </div>
    </div>
  );
}

function ResultDetail({ Icon, label, value, note, mono = false }) {
  return (
    <div className="result-detail">
      <span className="result-detail-icon"><Icon size={16} aria-hidden="true" /></span>
      <div><span>{label}</span><strong className={mono ? "mono-value" : ""}>{value}</strong>{note && <small>{note}</small>}</div>
    </div>
  );
}

function shortId(value) {
  if (typeof value !== "string" || !value) return "Not provided";
  return `${value.slice(0, 8)}…${value.slice(-4)}`;
}

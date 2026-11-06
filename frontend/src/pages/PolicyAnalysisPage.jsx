import { useState } from "react";
import { Link, useNavigate, useOutletContext } from "react-router-dom";
import { ArrowRight, FileCheck2, FileText, ShieldCheck } from "lucide-react";
import Notice from "../components/Notice.jsx";
import PageHeading from "../components/PageHeading.jsx";
import { api } from "../services/api.js";

export default function PolicyAnalysisPage() {
  const { documents, documentsStatus, documentsError, refreshAnalyses } = useOutletContext();
  const navigate = useNavigate();
  const policies = documents.filter((document) => document.doc_type === "policy");
  const contracts = documents.filter((document) => document.doc_type === "vendor_contract");
  const [policyId, setPolicyId] = useState("");
  const [contractIds, setContractIds] = useState([]);
  const [topK, setTopK] = useState("5");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");
  const selectedPolicy = policies.find((document) => document.id === policyId);

  function toggleContract(id) {
    setContractIds((selected) => selected.includes(id)
      ? selected.filter((item) => item !== id)
      : [...selected, id]);
  }

  async function handleSubmit(event) {
    event.preventDefault();
    if (submitting) return;
    setError("");
    const parsedTopK = Number(topK);
    if (!policyId || !contractIds.length) {
      setError("Select one policy and at least one vendor contract.");
      return;
    }
    if (!Number.isInteger(parsedTopK) || parsedTopK < 1 || parsedTopK > 20) {
      setError("Chunks per requirement must be a whole number between 1 and 20.");
      return;
    }

    setSubmitting(true);
    try {
      const analysis = await api.queuePolicyAnalysis({
        policy_document_id: policyId,
        contract_document_ids: contractIds,
        top_k: parsedTopK,
      });
      await refreshAnalyses();
      navigate(`/analysis/batches/${analysis.analysis_id}`, { state: { analysis } });
    } catch (requestError) {
      setError(requestError.message);
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className="page-stack pa-page">
      <header className="pa-heading">
        <div className="pa-heading-copy">
          <p className="pa-eyebrow">Policy-wide analysis <span>•</span> Workspace</p>
          <h1>Assess contract coverage</h1>
          <p>Review one policy against selected vendor contracts. Each vendor is assessed independently using source-linked evidence.</p>
        </div>
        <div className="pa-heading-mark"><ShieldCheck size={18} /><span>Evidence-led review</span></div>
      </header>
      {error && <Notice variant="error">{error}</Notice>}
      {documentsError && <Notice variant="error">{documentsError}</Notice>}
      {documentsStatus === "loading" ? (
        <div className="loading-panel"><span className="spinner" /> Loading saved documents…</div>
      ) : documentsStatus === "error" ? (
        <div className="empty-panel"><h2>Documents could not be loaded</h2><p>Reconnect to the API before creating an analysis.</p></div>
      ) : !policies.length || !contracts.length ? (
        <div className="empty-panel">
          <div className="empty-symbol"><FileCheck2 size={22} /></div>
          <h2>Policy and contract sources are needed</h2>
          <p>Upload and prepare at least one policy and one vendor contract before starting.</p>
          <Link className="button button-primary" to="/documents">Manage documents <ArrowRight size={15} /></Link>
        </div>
      ) : (
        <form className="pa-builder" onSubmit={handleSubmit}>
          <div className="pa-builder-head">
            <div><p className="pa-builder-kicker">Assessment setup</p><h2>Choose your source documents</h2></div>
            <span className="pa-selection-count">{contractIds.length} of {contracts.length} vendors selected</span>
          </div>

          <div className="pa-source-grid">
            <section className="pa-section pa-policy-section" aria-labelledby="policy-source-heading">
              <div className="pa-section-heading">
                <span className="pa-step">01</span>
                <div><h3 id="policy-source-heading">Policy source</h3><p>Choose the policy whose requirements you want to review.</p></div>
              </div>
              <label className="pa-field-label" htmlFor="policy-document"><span>Source document</span><span>{policies.length} available</span></label>
              <div className="pa-policy-card">
                <span className="pa-document-icon pa-policy-icon"><FileCheck2 size={19} aria-hidden="true" /></span>
                <span className="pa-document-copy">
                  <strong title={selectedPolicy?.name || "Choose a policy document"}>{selectedPolicy?.name || "Choose a policy document"}</strong>
                  <small>{selectedPolicy ? `${selectedPolicy.page_count ?? "—"} pages · Policy source` : "Requirements are extracted from its prepared text."}</small>
                </span>
                <span className="pa-type-badge pa-policy-badge">Policy</span>
                <select id="policy-document" className="pa-policy-select" aria-label="Policy source document" required value={policyId} onChange={(event) => setPolicyId(event.target.value)} disabled={submitting}>
                  <option value="">Choose a policy</option>
                  {policies.map((document) => <option key={document.id} value={document.id}>{document.name} ({document.page_count ?? "?"} pages)</option>)}
                </select>
              </div>
            </section>

            <section className="pa-section pa-contract-section" aria-labelledby="contracts-heading">
              <div className="pa-section-heading pa-contract-heading">
                <span className="pa-step">02</span>
                <div><h3 id="contracts-heading">Vendor contracts</h3><p>Each selected contract is assessed independently.</p></div>
                <span className="pa-count-badge">{contractIds.length} selected</span>
              </div>
              <fieldset className="pa-contract-grid">
                <legend className="pa-sr-only">Select vendor contracts to assess</legend>
                {contracts.map((document) => {
                  const selected = contractIds.includes(document.id);
                  return (
                    <label className={`pa-contract-card${selected ? " pa-contract-selected" : ""}`} key={document.id}>
                      <input className="pa-contract-checkbox" type="checkbox" checked={selected} onChange={() => toggleContract(document.id)} disabled={submitting} aria-label={`Select ${document.name}`} />
                      <span className="pa-document-icon pa-contract-icon"><FileText size={18} aria-hidden="true" /></span>
                      <span className="pa-contract-copy">
                        <strong title={document.name}>{document.name}</strong>
                        <span className="pa-contract-meta"><small>{document.page_count ?? "—"} pages</small><span className="pa-type-badge">Vendor contract</span></span>
                      </span>
                    </label>
                  );
                })}
              </fieldset>
            </section>
          </div>

          <section className="pa-retrieval-row" aria-labelledby="retrieval-heading">
            <div className="pa-retrieval-copy"><span className="pa-step">03</span><div><h3 id="retrieval-heading">Evidence retrieval</h3><p>Candidate excerpts retrieved per requirement and vendor.</p></div></div>
            <label className="pa-depth-control" htmlFor="top-k"><span>Chunks per retrieval</span><input id="top-k" type="number" min={1} max={20} step={1} value={topK} onChange={(event) => setTopK(event.target.value)} required disabled={submitting} /></label>
          </section>

          <footer className="pa-form-footer">
            <div className="pa-evidence-note"><ShieldCheck size={18} aria-hidden="true" /><span><strong>Evidence stays attached</strong><small>Findings retain links to the source pages and retrieved excerpts.</small></span></div>
            <div className="pa-submit-area">
              {submitting && <span className="pa-progress" role="status" aria-live="polite"><span className="spinner" /> Starting analysis…</span>}
              <button className="button button-primary pa-submit-button" type="submit" disabled={submitting || !policyId || !contractIds.length}>
                {submitting ? <>Starting analysis…</> : <>Run policy analysis <ArrowRight size={17} /></>}
              </button>
            </div>
          </footer>
          {submitting && (
            <p className="pa-progress-detail">The analysis will continue in its saved results page and can be reopened from history.</p>
          )}
        </form>
      )}
      <div className="single-requirement-note">
        Need to assess one manually written clause? <Link className="text-link" to="/analysis/requirement">Use single-requirement analysis <ArrowRight size={14} /></Link>
      </div>
    </div>
  );
}

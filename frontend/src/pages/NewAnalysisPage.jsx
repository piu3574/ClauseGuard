import { useState } from "react";
import { Link, useNavigate, useOutletContext } from "react-router-dom";
import { ArrowLeft, ArrowRight, FileCheck2, FileText, ShieldCheck } from "lucide-react";
import Notice from "../components/Notice.jsx";
import PageHeading from "../components/PageHeading.jsx";
import { api } from "../services/api.js";

export default function NewAnalysisPage() {
  const { documents, documentsStatus, documentsError, refreshDocuments } = useOutletContext();
  const navigate = useNavigate();
  const policyDocuments = documents.filter((document) => document.doc_type === "policy");
  const contractDocuments = documents.filter((document) => document.doc_type === "vendor_contract");
  const [policyId, setPolicyId] = useState("");
  const [contractId, setContractId] = useState("");
  const [requirement, setRequirement] = useState("");
  const [topK, setTopK] = useState("5");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");

  async function handleSubmit(event) {
    event.preventDefault();
    if (submitting) return;
    setError("");
    if (!policyId || !contractId) {
      setError("Select one policy and one vendor contract before continuing.");
      return;
    }
    if (requirement.trim().length < 10 || requirement.length > 4000) {
      setError("Enter a requirement between 10 and 4,000 characters.");
      return;
    }
    const parsedTopK = Number(topK);
    if (!Number.isInteger(parsedTopK) || parsedTopK < 1 || parsedTopK > 20) {
      setError("Chunks per source must be a whole number between 1 and 20.");
      return;
    }

    setSubmitting(true);
    const requestBody = {
      policy_document_id: policyId,
      contract_document_id: contractId,
      requirement_text: requirement.trim(),
      top_k: parsedTopK,
    };

    try {
      const result = await api.analyze(requestBody);
      navigate("/analysis/result", { state: { result, requirement: requestBody.requirement_text } });
    } catch (requestError) {
      setError(requestError.message);
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className="page-stack page-stack-narrow">
      <Link className="back-link" to="/app"><ArrowLeft size={15} /> Overview</Link>
      <PageHeading eyebrow="New assessment" title="Evaluate a requirement" description="Choose source documents and state the obligation you want to assess." />

      {error && <Notice variant="error">{error}</Notice>}
      {documentsError && <Notice variant="error">{documentsError}</Notice>}
      {documentsStatus === "loading" ? (
        <div className="loading-panel"><span className="spinner" /> Loading saved documents…</div>
      ) : documentsStatus === "error" ? (
        <div className="empty-panel">
          <div className="empty-symbol"><FileText size={21} /></div>
          <h3>Documents could not be loaded</h3>
          <p>Connect to the backend before starting an analysis.</p>
          <button className="button button-secondary" type="button" onClick={refreshDocuments}>Try again</button>
        </div>
      ) : policyDocuments.length === 0 || contractDocuments.length === 0 ? (
        <div className="empty-panel setup-panel">
          <div className="empty-symbol"><FileCheck2 size={22} /></div>
          <h3>Two source types are needed</h3>
          <p>{policyDocuments.length === 0 && contractDocuments.length === 0
            ? "Add at least one policy and one vendor contract before evaluating a requirement."
            : policyDocuments.length === 0
              ? "Add a policy document to pair with an existing contract."
              : "Add a vendor contract to pair with an existing policy."}</p>
          <Link className="button button-primary" to="/documents">Go to documents <ArrowRight size={15} /></Link>
        </div>
      ) : (
        <form className="analysis-form" onSubmit={handleSubmit}>
          <section className="form-section" aria-labelledby="source-selection-heading">
            <div className="form-section-heading">
              <span className="step-number">01</span>
              <div><h2 id="source-selection-heading">Select evidence sources</h2><p>Only saved documents are available for selection.</p></div>
            </div>
            <div className="form-grid">
              <DocumentSelect id="policy-document" label="Policy document" Icon={FileCheck2} value={policyId} onChange={setPolicyId} documents={policyDocuments} placeholder="Choose a policy" />
              <DocumentSelect id="contract-document" label="Vendor contract" Icon={FileText} value={contractId} onChange={setContractId} documents={contractDocuments} placeholder="Choose a contract" />
            </div>
          </section>

          <section className="form-section" aria-labelledby="requirement-heading">
            <div className="form-section-heading">
              <span className="step-number">02</span>
              <div><h2 id="requirement-heading">Write the policy requirement</h2><p>Use the exact obligation you need compared against the selected contract.</p></div>
            </div>
            <label className="field-label" htmlFor="requirement-text">Requirement text <span className="required-mark">Required</span></label>
            <textarea
              id="requirement-text"
              name="requirement_text"
              rows="5"
              minLength={10}
              maxLength={4000}
              required
              value={requirement}
              onChange={(event) => setRequirement(event.target.value)}
              placeholder="Example: The vendor must notify the customer of a security incident within 24 hours of discovery."
            />
            <div className="field-footnote"><span>Be specific about the required action, timing, or threshold.</span><span className="character-count">{requirement.length} / 4,000</span></div>
          </section>

          <section className="form-section form-section-last" aria-labelledby="retrieval-heading">
            <div className="form-section-heading">
              <span className="step-number">03</span>
              <div><h2 id="retrieval-heading">Evidence retrieval</h2><p>Set how many relevant chunks to retrieve per source.</p></div>
            </div>
            <label className="field-label topk-label" htmlFor="top-k">Chunks per source</label>
            <input id="top-k" className="topk-input" name="top_k" type="number" min={1} max={20} step={1} value={topK} onChange={(event) => setTopK(event.target.value)} required />
            <span className="field-footnote">Choose between 1 and 20. Default: 5.</span>
          </section>

          <div className="form-submit-row">
            <span className="privacy-note"><ShieldCheck size={15} /> Results use only the sources retrieved for this request.</span>
            <button className="button button-primary button-submit" type="submit" disabled={submitting || !requirement.trim() || !policyId || !contractId}>
              {submitting ? <><span className="spinner spinner-light" /> Evaluating…</> : <>Run analysis <ArrowRight size={16} /></>}
            </button>
          </div>
        </form>
      )}
    </div>
  );
}

function DocumentSelect({ id, label, Icon, value, onChange, documents, placeholder }) {
  return (
    <label className="select-field" htmlFor={id}>
      <span className="field-label">{label}</span>
      <span className="select-wrap">
        <Icon aria-hidden="true" size={17} />
        <select id={id} required value={value} onChange={(event) => onChange(event.target.value)}>
          <option value="">{placeholder}</option>
          {documents.map((document) => <option key={document.id} value={document.id}>{document.name} ({document.page_count ?? "?"} pages)</option>)}
        </select>
      </span>
      <span className="select-count">{documents.length} available</span>
    </label>
  );
}

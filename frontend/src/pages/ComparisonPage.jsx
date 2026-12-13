import { useEffect, useState } from "react";
import { Link, useLocation, useOutletContext, useParams } from "react-router-dom";
import { ArrowLeft, BookOpenText, FileText, Info, Quote } from "lucide-react";
import Notice from "../components/Notice.jsx";
import PageHeading from "../components/PageHeading.jsx";
import StatusBadge from "../components/StatusBadge.jsx";
import EvidencePdfViewer from "../components/EvidencePdfViewer.jsx";
import { api } from "../services/api.js";
import {
  citationPageNumber,
  citationPageMetadata,
  comparisonResultFromPersistedFinding,
  findPersistedFinding,
  findUniqueQuoteRange,
  sourceLabel,
  uniqueCitations,
} from "../services/comparison.js";

export default function ComparisonPage() {
  const location = useLocation();
  const { analysisId, findingId } = useParams();
  const [persistedAnalysis, setPersistedAnalysis] = useState(null);
  const [persistedStatus, setPersistedStatus] = useState(analysisId ? "loading" : "idle");
  const [persistedError, setPersistedError] = useState("");
  const context = useOutletContext() || {};
  const documents = Array.isArray(context.documents) ? context.documents : [];
  const readOnly = context.readOnly === true;

  useEffect(() => {
    let current = true;
    if (!analysisId) {
      setPersistedStatus("idle");
      return () => { current = false; };
    }
    setPersistedStatus("loading");
    api.getPolicyAnalysis(analysisId).then((analysis) => {
      if (!current) return;
      setPersistedAnalysis(analysis);
      setPersistedStatus("ready");
    }).catch((error) => {
      if (!current) return;
      setPersistedError(error.message);
      setPersistedStatus("error");
    });
    return () => { current = false; };
  }, [analysisId]);

  const { finding: persistedFinding, vendor: persistedVendor } = findPersistedFinding(persistedAnalysis, findingId);
  const result = persistedFinding
    ? comparisonResultFromPersistedFinding(persistedFinding, persistedVendor)
    : location.state?.result;
  const requirement = persistedFinding?.requirement_text || location.state?.requirement;
  const policyCitations = uniqueCitations(result?.policy_citations);
  const contractCitations = uniqueCitations(result?.contract_citations);
  const policyDocumentId = persistedAnalysis?.policy_document_id
    ?? result?.policy_document_id
    ?? null;
  const contractDocumentId = persistedVendor?.contract_document_id
    ?? result?.contract_document_id
    ?? null;
  const [policyIndex, setPolicyIndex] = useState(0);
  const [contractIndex, setContractIndex] = useState(0);

  useEffect(() => {
    setPolicyIndex(0);
    setContractIndex(0);
  }, [analysisId, findingId, result?.finding_id]);

  if (analysisId && persistedStatus === "loading") {
    return <div className="loading-panel"><span className="spinner" /> Loading saved finding and evidence…</div>;
  }

  if (analysisId && persistedStatus === "error") {
    return (
      <div className="page-stack page-stack-narrow">
        <PageHeading eyebrow="Evidence comparison" title="Finding unavailable" description="The persisted analysis could not be loaded." />
        <Notice variant="error">{persistedError}</Notice>
        <Link className="button button-secondary self-start" to={`/analysis/batches/${analysisId}`}>Back to analysis</Link>
      </div>
    );
  }

  if (analysisId && persistedStatus === "ready" && !persistedFinding) {
    return (
      <div className="page-stack page-stack-narrow">
        <PageHeading eyebrow="Evidence comparison" title="Finding unavailable" description="This finding is not part of the saved analysis." />
        <Link className="button button-secondary self-start" to={`/analysis/batches/${analysisId}`}>Back to analysis</Link>
      </div>
    );
  }

  if (!result || typeof result !== "object") {
    return (
      <div className="page-stack page-stack-narrow">
        <PageHeading eyebrow="Evidence comparison" title="No analysis to compare" description="The comparison view needs the original analysis response or a saved finding." />
        <Notice variant="info">Open Compare Evidence from a completed requirement result, or open a finding from a saved policy analysis. This route cannot reconstruct a result from missing navigation state alone.</Notice>
        {!readOnly && <Link className="button button-primary self-start" to="/analysis/new">New analysis</Link>}
      </div>
    );
  }

  const selectedPolicy = policyCitations[policyIndex] ?? policyCitations[0] ?? null;
  const selectedContract = contractCitations[contractIndex] ?? contractCitations[0] ?? null;

  return (
    <div className="page-stack comparison-page">
      <div className="comparison-topline">
        {analysisId
          ? <Link className="back-link" to={`/analysis/batches/${analysisId}`}><ArrowLeft size={15} /> Back to assessment</Link>
          : <Link className="back-link" to="/analysis/result" state={{ result, requirement }}><ArrowLeft size={15} /> Back to assessment</Link>}
        <StatusBadge verdict={result.verdict} />
      </div>

      <PageHeading
        eyebrow="Evidence comparison"
        title="Policy vs. contract"
        description={requirement || "Requirement text was not included with this analysis result."}
      />

      {persistedAnalysis && (
        <section className="comparison-summary" aria-label="Saved analysis details">
          <span className="comparison-summary-icon"><Info size={18} /></span>
          <div>
            <p className="eyebrow">Saved analysis · {persistedAnalysis.status}</p>
            <p><strong>Policy:</strong> {persistedAnalysis.policy_name || "Name unavailable"} <span aria-hidden="true">·</span> <strong>Vendor contract:</strong> {result.contract_name || "Name unavailable"}</p>
            <p className="comparison-meta-date">Saved {formatCreatedAt(persistedAnalysis.created_at)}</p>
          </div>
        </section>
      )}

      {result.summary && (
        <section className="comparison-summary" aria-label="Original analysis summary">
          <span className="comparison-summary-icon"><Info size={18} /></span>
          <div><p className="eyebrow">Assessment summary</p><p>{result.summary}</p></div>
        </section>
      )}

      <Notice variant="info">
        These are independent retrieved citations from the original response. The backend does not return matched policy-to-contract clause pairs; selecting evidence on one side does not imply it matches the item on the other.
      </Notice>

      <div className="comparison-grid">
        <EvidencePane
          side="policy"
          title="Policy requirement"
          citations={policyCitations}
          selectedIndex={policyIndex}
          onSelect={setPolicyIndex}
          selectedCitation={selectedPolicy}
          documents={documents}
          expectedDocumentId={policyDocumentId}
        />
        <EvidencePane
          side="contract"
          title="Vendor contract"
          citations={contractCitations}
          selectedIndex={contractIndex}
          onSelect={setContractIndex}
          selectedCitation={selectedContract}
          documents={documents}
          expectedDocumentId={contractDocumentId}
        />
      </div>

      <section className={`comparison-assessment assessment-${verdictTone(result.verdict)}`} aria-labelledby="comparison-assessment-heading">
        <div className="comparison-assessment-heading">
          <p className="eyebrow">Original backend assessment</p>
          <h2 id="comparison-assessment-heading">{result.verdict || "Unknown verdict"}</h2>
        </div>
        <p>{result.explanation || "The backend did not return an explanation."}</p>
        <p className="comparison-caveat">This view presents the original assessment and retrieved evidence. It does not independently validate the verdict or assert a one-to-one citation match.</p>
      </section>

      {result.risk_category && (
        <section className="finding-assessment-detail" aria-label="Finding risk and remediation">
          <div className="finding-assessment-header">
            <span className="category-pill">{result.risk_category}</span>
            <span className={`risk-pill risk-${String(result.severity || "unassessed").toLowerCase()}`}>{result.severity || "UNASSESSED"} severity</span>
          </div>
          <div className="finding-assessment-grid">
            <AssessmentFact title="Risk basis" value={result.risk_explanation} />
            <AssessmentFact title="Contract commitment" value={result.contract_commitment} />
            <AssessmentFact title="What matches" value={result.matching_elements} />
            <AssessmentFact title="Gap or uncertainty" value={result.gap_summary} />
            <AssessmentFact title="Recommended next step" value={result.recommended_action} />
            <AssessmentFact title="Confidence" value={typeof result.confidence === "number" ? `${Math.round(result.confidence * 100)}%` : "Not provided"} />
            <AssessmentFact title="Evaluation method" value={result.method} />
          </div>
          <p className="comparison-caveat">Severity is a rubric-based risk classification, separate from compliance status; it is not a calibrated probability or guarantee of legal compliance.</p>
        </section>
      )}

      <section className="comparison-notes" aria-label="Comparison details">
        <article className="comparison-note-card">
          <span className="note-index">01</span>
          <p className="eyebrow">Policy expectation</p>
          <h2>What the requirement says</h2>
          <p>{requirement || "Requirement text is unavailable in the current result state."}</p>
        </article>
        <article className="comparison-note-card">
          <span className="note-index">02</span>
          <p className="eyebrow">Contract coverage</p>
          <h2>What retrieval returned</h2>
          {contractCitations.length === 0 ? (
            <p>No relevant contract evidence was returned. This is a retrieval limitation, not proof that the contract contains no such clause.</p>
          ) : (
            <p>{contractCitations.length} distinct contract citation{contractCitations.length === 1 ? " was" : "s were"} returned. Review each source and page; the backend did not identify exact matched pairs or independently label clause-level support.</p>
          )}
        </article>
        <article className="comparison-note-card">
          <span className="note-index">03</span>
          <p className="eyebrow">Recommended next step</p>
          <h2>Resolve what remains uncertain</h2>
          <p>{result.recommended_action || nextStep(result.verdict, contractCitations.length > 0)}</p>
        </article>
      </section>

      <div className="comparison-footer-actions">
        {analysisId
          ? <Link className="button button-outline" to={`/analysis/batches/${analysisId}`}><ArrowLeft size={15} /> Return to result</Link>
          : <Link className="button button-outline" to="/analysis/result" state={{ result, requirement }}><ArrowLeft size={15} /> Return to result</Link>}
        {!readOnly && <Link className="button button-primary" to="/analysis/new">New analysis</Link>}
      </div>
    </div>
  );
}

function EvidencePane({ side, title, citations, selectedIndex, onSelect, selectedCitation, documents, expectedDocumentId }) {
  const [pageState, setPageState] = useState({ status: "idle", name: "", text: "", message: "", document: null });
  const [pdfPreviewOpen, setPdfPreviewOpen] = useState(false);
  const citation = selectedCitation;
  const quote = typeof citation?.quoted_text === "string" ? citation.quoted_text : "";
  const pageNumber = citationPageNumber(citation);

  useEffect(() => {
    let current = true;
    if (!citation?.document_id) {
      setPageState({
        status: "unavailable",
        name: typeof citation?.document_name === "string" ? citation.document_name : "",
        text: "",
        message: "Source page details are unavailable for this citation.",
        document: null,
      });
      return () => { current = false; };
    }

    setPageState({
      status: "loading",
      name: typeof citation?.document_name === "string" ? citation.document_name : "",
      text: "",
      message: "",
      document: null,
    });
    api.getDocument(citation.document_id).then((document) => {
      if (!current) return;
      const loadedName = typeof document.name === "string" ? document.name : "";
      if (!pageNumber) {
        setPageState({
          status: "unavailable",
          name: loadedName,
          text: "",
          message: "Source page details are unavailable for this citation.",
          document,
        });
        return;
      }
      const page = Array.isArray(document.pages)
        ? document.pages.find((item) => item.page_number === pageNumber)
        : null;
      const pageText = typeof page?.raw_text === "string" ? page.raw_text : "";
      const hasPageText = Boolean(pageText.trim());
      setPageState({
        status: hasPageText ? "ready" : "unavailable",
        name: loadedName,
        text: pageText,
        document,
        message: !page
          ? "The cited page was not present in the document response."
          : "This page has no extracted text available to display.",
      });
    }).catch(() => {
      if (!current) return;
      setPageState({
        status: "error",
        name: typeof citation?.document_name === "string" ? citation.document_name : "",
        text: "",
        message: "Could not load page text. The original citation is still shown below.",
        document: null,
      });
    });

    return () => { current = false; };
  }, [citation?.document_id, citation?.document_name, pageNumber]);

  const quoteStart = findUniqueQuoteRange(pageState.text, quote);
  const documentName = sourceLabel(citation, documents, pageState.name);
  const sideName = side === "policy" ? "Policy" : "Contract";
  const expectedDocumentMatches = expectedDocumentId != null && citation?.document_id != null
    && String(expectedDocumentId) === String(citation.document_id);
  const pageMetadata = expectedDocumentMatches
    ? citationPageMetadata(pageState.document, expectedDocumentId, citation, pageNumber)
    : null;

  return (
    <section className={`comparison-pane comparison-pane-${side}`} aria-labelledby={`${side}-evidence-heading`}>
      <header className="comparison-pane-heading">
        <div className={`comparison-pane-icon pane-icon-${side}`}><FileText size={18} aria-hidden="true" /></div>
        <div><p className="eyebrow">{sideName} evidence</p><h2 id={`${side}-evidence-heading`}>{title}</h2></div>
        <span className="comparison-count">{citations.length}</span>
      </header>

      {citations.length === 0 ? (
        <div className="comparison-empty" role="status">
          <p className="eyebrow">No {sideName.toLowerCase()} citation returned</p>
          {side === "contract"
            ? <p>No relevant contract evidence was retrieved for this analysis. That does not prove the contract contains no relevant clause.</p>
            : <p>The analysis response did not include a policy citation. Review the requirement text and source document directly.</p>}
        </div>
      ) : (
        <>
          <div className="evidence-switcher" role="tablist" aria-label={`${sideName} evidence citations`}>
            {citations.map((item, index) => {
              const itemPage = citationPageNumber(item);
              return (
              <button
                key={citationKey(item, index)}
                type="button"
                role="tab"
                aria-selected={selectedIndex === index}
                aria-controls={`${side}-citation-panel`}
                className={`evidence-tab${selectedIndex === index ? " evidence-tab-active" : ""}`}
                onClick={() => {
                  onSelect(index);
                  setPdfPreviewOpen(true);
                }}
              >
                <span>{itemPage ? `Page ${itemPage}` : "Page unavailable"}</span>
                <small>{index + 1} / {citations.length}</small>
              </button>
              );
            })}
          </div>

          <div id={`${side}-citation-panel`} role="tabpanel" className="comparison-citation-body">
            <div className="comparison-source-meta">
              <span><FileText size={14} aria-hidden="true" />{documentName}</span>
              <span><BookOpenText size={14} aria-hidden="true" />{pageNumber ? `Page ${pageNumber}` : "Page unavailable"}</span>
              <span className="comparison-doc-type">{citation.document_type || sideName}</span>
              <span className="comparison-doc-id">Document {citation.document_id || "not provided"}</span>
              <span className="comparison-chunk-id">Chunk {citation.chunk_id || "not provided"}</span>
            </div>

            <div className="returned-quote">
              <div className="quote-label"><Quote size={14} aria-hidden="true" /> Citation returned by analysis</div>
              <blockquote>{quote || "No quotation was returned for this citation."}</blockquote>
              <p className="citation-limit-note">Displayed verbatim from the response. Backend citation excerpts are capped at 500 characters.</p>
            </div>

            <div className="page-text-block">
              <div className="page-text-heading">
                <strong>Extracted source page</strong>
                <span>{pageNumber ? `Page ${pageNumber}` : "Page unavailable"}</span>
              </div>
              {pageState.status === "loading" ? (
                <div className="comparison-page-state" role="status"><span className="spinner" /> Loading extracted page text…</div>
              ) : pageState.status === "ready" ? (
                <p className="source-page-text">{quoteStart >= 0 ? <>{pageState.text.slice(0, quoteStart)}<mark className="source-quote-match">{pageState.text.slice(quoteStart, quoteStart + quote.length)}</mark>{pageState.text.slice(quoteStart + quote.length)}</> : pageState.text}</p>
              ) : (
                <p className="comparison-page-state" role="status">{pageState.message}</p>
              )}
              {pageState.status === "ready" && quote && quoteStart < 0 && (
                <p className="match-note">The returned quote could not be located exactly once in this extracted page, so no text range is highlighted.</p>
              )}
              <p className="extracted-source-note">The extracted text view retains its existing exact-quote behavior. Original PDF highlights below require validated offsets and stored word coordinates.</p>
            </div>

            <details className="comparison-pdf-preview" onToggle={(event) => setPdfPreviewOpen(event.currentTarget.open)}>
              <summary>Open original {sideName.toLowerCase()} PDF and validated highlight</summary>
              {pdfPreviewOpen && (!expectedDocumentMatches ? (
                <p className="comparison-pdf-fallback" role="status">The citation does not identify the expected {sideName.toLowerCase()} document, so its PDF cannot be matched safely.</p>
              ) : !pageNumber ? (
                <p className="comparison-pdf-fallback" role="status">This citation has no valid page number. Its quote is shown above; no PDF page was selected.</p>
              ) : (
                <EvidencePdfViewer
                  className={`evidence-pdf-${side}`}
                  documentId={expectedDocumentId}
                  documentName={documentName}
                  selectedPageNumber={pageNumber}
                  rawText={pageMetadata?.raw_text}
                  wordMap={pageMetadata?.word_map}
                  pageGeometry={pageMetadata?.page_geometry}
                  evidence={citation}
                />
              ))}
            </details>
          </div>
        </>
      )}
    </section>
  );
}

function citationKey(citation, index) {
  return `${citation.document_id || "document"}-${citation.chunk_id || "chunk"}-${citation.page_number ?? "page"}-${index}`;
}

function verdictTone(verdict) {
  if (verdict === "COMPLIANT") return "compliant";
  if (verdict === "NON_COMPLIANT") return "noncompliant";
  return "review";
}

function nextStep(verdict, hasContractEvidence) {
  if (!hasContractEvidence) {
    return "Review the contract directly or broaden the requirement/search context. Retrieved evidence was empty, which is not proof that the clause is absent.";
  }
  if (verdict === "NON_COMPLIANT") {
    return "Review the cited pages with the contract owner and address the gap described in the original assessment. Confirm the exact obligation and scope before proposing revisions.";
  }
  if (verdict === "COMPLIANT") {
    return "Confirm that the cited language covers the intended parties, scope, and timing before relying on the assessment.";
  }
  return "Ask the contract owner or legal reviewer to clarify the unresolved scope or obligation; the retrieved excerpts may not establish the complete position.";
}

function AssessmentFact({ title, value }) {
  return (
    <div className="finding-assessment-fact">
      <h3>{title}</h3>
      <p>{value || "No detail was returned for this field."}</p>
    </div>
  );
}

function formatCreatedAt(value) {
  if (!value) return "time unavailable";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? "time unavailable" : date.toLocaleString();
}

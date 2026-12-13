import { useEffect, useMemo, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { ArrowLeft, FileText, Info } from "lucide-react";
import EvidencePdfViewer from "../components/EvidencePdfViewer.jsx";
import Notice from "../components/Notice.jsx";
import PageHeading from "../components/PageHeading.jsx";
import StatusBadge from "../components/StatusBadge.jsx";
import { api } from "../services/api.js";
import { citationPageNumber } from "../services/comparison.js";

function collectFindings(analysis, vendorId) {
  return (analysis?.vendors || [])
    .filter((vendor) => vendorId == null || String(vendor.contract_document_id) === String(vendorId))
    .flatMap((vendor) => (vendor.findings || []).map((finding) => ({
      ...finding,
      contract_document_id: vendor.contract_document_id,
      contract_name: vendor.contract_name,
    })));
}

function citationsFor(findings, side, expectedDocumentId) {
  return findings.flatMap((finding) => {
    const citations = side === "policy" ? finding.policy_citations : finding.contract_citations;
    return (Array.isArray(citations) ? citations : []).map((citation) => ({
      ...citation,
      finding_id: finding.finding_id,
      requirement_text: finding.requirement_text,
    })).filter((citation) => expectedDocumentId != null
      && String(citation.document_id) === String(expectedDocumentId));
  });
}

function firstEvidencePage(finding, side, documentId) {
  return citationPageNumber(citationsFor([finding], side, documentId)[0]) || 1;
}

function loadState() {
  return { status: "loading", document: null, error: "" };
}

export default function AnalysisComparisonPage() {
  const { analysisId } = useParams();
  const [analysis, setAnalysis] = useState(null);
  const [analysisState, setAnalysisState] = useState("loading");
  const [error, setError] = useState("");
  const [vendorId, setVendorId] = useState("");
  const [selectedFindingId, setSelectedFindingId] = useState("");
  const [policyPage, setPolicyPage] = useState(1);
  const [contractPage, setContractPage] = useState(1);
  const [policyDocument, setPolicyDocument] = useState(loadState);
  const [contractDocument, setContractDocument] = useState(loadState);

  useEffect(() => {
    let active = true;
    api.getPolicyAnalysis(analysisId).then((data) => {
      if (!active) return;
      setAnalysis(data);
      setVendorId((current) => current || String(data.vendors?.[0]?.contract_document_id || ""));
      setAnalysisState("ready");
    }).catch((requestError) => {
      if (!active) return;
      setError(requestError.message);
      setAnalysisState("error");
    });
    return () => { active = false; };
  }, [analysisId]);

  const vendors = analysis?.vendors || [];
  const activeVendor = vendors.find((vendor) => String(vendor.contract_document_id) === String(vendorId)) || vendors[0];
  const findings = useMemo(() => collectFindings(analysis, activeVendor?.contract_document_id), [analysis, activeVendor?.contract_document_id]);
  const selectedFinding = findings.find((finding) => String(finding.finding_id) === String(selectedFindingId)) || findings[0];
  const policyDocumentId = analysis?.policy_document_id;
  const contractDocumentId = activeVendor?.contract_document_id;
  const policyEvidence = useMemo(() => citationsFor(findings, "policy", policyDocumentId), [findings, policyDocumentId]);
  const contractEvidence = useMemo(() => citationsFor(findings, "contract", contractDocumentId), [findings, contractDocumentId]);

  useEffect(() => {
    if (!findings.length) {
      setSelectedFindingId("");
      return;
    }
    if (!findings.some((finding) => String(finding.finding_id) === String(selectedFindingId))) {
      const first = findings[0];
      setSelectedFindingId(String(first.finding_id));
      setPolicyPage(firstEvidencePage(first, "policy", policyDocumentId));
      setContractPage(firstEvidencePage(first, "contract", activeVendor?.contract_document_id));
    }
  }, [findings, selectedFindingId, policyDocumentId, activeVendor?.contract_document_id]);

  useEffect(() => {
    let active = true;
    if (!policyDocumentId) {
      setPolicyDocument({ status: "error", document: null, error: "The saved analysis does not identify a policy document." });
      return () => { active = false; };
    }
    setPolicyDocument(loadState());
    api.getDocument(policyDocumentId).then((document) => {
      if (active) setPolicyDocument({ status: "ready", document, error: "" });
    }).catch((requestError) => {
      if (active) setPolicyDocument({ status: "error", document: null, error: requestError.message });
    });
    return () => { active = false; };
  }, [policyDocumentId]);

  useEffect(() => {
    let active = true;
    if (!contractDocumentId) {
      setContractDocument({ status: "error", document: null, error: "The selected vendor run does not identify a contract document." });
      return () => { active = false; };
    }
    setContractDocument(loadState());
    api.getDocument(contractDocumentId).then((document) => {
      if (active) setContractDocument({ status: "ready", document, error: "" });
    }).catch((requestError) => {
      if (active) setContractDocument({ status: "error", document: null, error: requestError.message });
    });
    return () => { active = false; };
  }, [contractDocumentId]);

  function selectFinding(finding) {
    setSelectedFindingId(String(finding.finding_id));
    setPolicyPage(firstEvidencePage(finding, "policy", policyDocumentId));
    setContractPage(firstEvidencePage(finding, "contract", activeVendor?.contract_document_id));
  }

  if (analysisState === "loading") return <div className="loading-panel"><span className="spinner" /> Loading saved analysis…</div>;
  if (analysisState === "error" || !analysis) {
    return <div className="page-stack page-stack-narrow"><PageHeading eyebrow="PDF comparison" title="Analysis unavailable" description="The saved analysis could not be loaded." /><Notice variant="error">{error}</Notice><Link className="button button-secondary self-start" to={`/analysis/batches/${analysisId}`}>Back to analysis</Link></div>;
  }

  return (
    <div className="page-stack analysis-comparison-page">
      <div className="result-topline"><Link className="back-link" to={`/analysis/batches/${analysisId}`}><ArrowLeft size={15} /> Back to findings</Link><span className="batch-status">{analysis.status}</span></div>
      <PageHeading eyebrow="Evidence comparison" title="Policy and contract" description="Select a finding to open its evidence pages. All validated citations for this policy and contract remain highlighted as you navigate." />

      {vendors.length > 1 && <label className="analysis-comparison-vendor"><span>Vendor contract</span><select value={String(activeVendor?.contract_document_id || "")} onChange={(event) => { setVendorId(event.target.value); setSelectedFindingId(""); }} aria-label="Select vendor contract">{vendors.map((vendor) => <option key={vendor.contract_document_id} value={vendor.contract_document_id}>{vendor.contract_name}</option>)}</select></label>}

      {findings.length === 0 ? <Notice variant="info">This vendor run has no saved findings to compare.</Notice> : (
        <>
          <section className="analysis-comparison-finding-list" aria-label="All findings in this vendor analysis">
            <div className="analysis-comparison-list-heading"><div><p className="eyebrow">All findings · {findings.length}</p><p>Select a requirement to navigate both PDF panels.</p></div><div className="comparison-highlight-legend" aria-label="Highlight legend"><span><i className="legend-policy" /> Policy evidence</span><span><i className="legend-contract" /> Contract evidence</span></div></div>
            <div className="analysis-comparison-finding-buttons">
              {findings.map((finding, index) => (
                <button key={finding.finding_id} type="button" className={`analysis-comparison-finding${String(selectedFinding?.finding_id) === String(finding.finding_id) ? " selected" : ""}`} aria-pressed={String(selectedFinding?.finding_id) === String(finding.finding_id)} onClick={() => selectFinding(finding)}>
                  <span className="comparison-finding-index">{String(index + 1).padStart(2, "0")}</span><span className="comparison-finding-copy"><strong>{finding.requirement_text || "Requirement text unavailable"}</strong><small>{finding.contract_citations?.length || 0} contract · {finding.policy_citations?.length || 0} policy citations</small></span><StatusBadge verdict={finding.compliance_status} />
                </button>
              ))}
            </div>
          </section>

          {selectedFinding && <section className="analysis-comparison-selected" aria-live="polite">
            <div><p className="eyebrow">Selected requirement</p><h2>{selectedFinding.requirement_text || "Requirement text unavailable"}</h2><p>{selectedFinding.explanation || selectedFinding.gap_summary || "No explanation was saved."}</p></div>
            <div className="analysis-comparison-selected-status"><StatusBadge verdict={selectedFinding.compliance_status} />{selectedFinding.severity && <span className={`risk-pill risk-${String(selectedFinding.severity).toLowerCase()}`}>{selectedFinding.severity}</span>}</div>
          </section>}

          <div className="analysis-comparison-viewers">
            <ComparisonPdfPanel side="policy" title={analysis.policy_name || policyDocument.document?.name || "Organizational policy"} documentState={policyDocument} documentId={policyDocumentId} page={policyPage} onPageChange={setPolicyPage} evidence={policyEvidence} />
            <ComparisonPdfPanel side="contract" title={activeVendor?.contract_name || contractDocument.document?.name || "Vendor contract"} documentState={contractDocument} documentId={contractDocumentId} page={contractPage} onPageChange={setContractPage} evidence={contractEvidence} />
          </div>

          <Notice variant="info"><Info size={15} /> Only evidence with validated source offsets and reliable word coordinates is highlighted. Quotes with unavailable mappings remain visible in the finding details; they are never positioned by text search.</Notice>
        </>
      )}
    </div>
  );
}

function ComparisonPdfPanel({ side, title, documentState, documentId, page, onPageChange, evidence }) {
  const pageNumber = Number.isInteger(page) ? page : 1;
  const pageMetadata = documentState.document?.pages?.find((item) => item.page_number === pageNumber);
  const sideTitle = side === "policy" ? "Policy PDF" : "Contract PDF";
  return (
    <section className={`analysis-comparison-pdf analysis-comparison-pdf-${side}`} aria-label={sideTitle}>
      <header><span className={`comparison-pane-icon pane-icon-${side}`}><FileText size={17} /></span><div><p className="eyebrow">{sideTitle}</p><h2>{title}</h2></div><span className="comparison-count">{evidence.length} citations</span></header>
      {documentState.status === "loading" ? <div className="comparison-page-state" role="status"><span className="spinner" /> Loading document pages…</div>
        : documentState.status === "error" ? <div className="comparison-empty" role="status"><p>The source PDF or its page mappings could not be loaded.</p><small>{documentState.error}</small>{evidence.length > 0 && <EvidenceQuoteList evidence={evidence} />}</div>
          : <EvidencePdfViewer className={`evidence-pdf-${side}`} documentId={documentId} documentName={title} selectedPageNumber={pageNumber} onSelectedPageChange={onPageChange} rawText={pageMetadata?.raw_text} wordMap={pageMetadata?.word_map} pageGeometry={pageMetadata?.page_geometry} evidenceList={evidence} />}
    </section>
  );
}

function EvidenceQuoteList({ evidence }) {
  return <ul className="comparison-quote-list">{evidence.map((item, index) => <li key={`${item.finding_id}-${item.document_id}-${item.page_number}-${item.start_offset}-${index}`}><span>Page {citationPageNumber(item) || "unavailable"} · {item.mapping_status || "UNAVAILABLE"}</span><blockquote>{item.quoted_text || "No quotation was saved."}</blockquote></li>)}</ul>;
}

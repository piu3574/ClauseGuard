import { useRef, useState } from "react";
import { Link, useOutletContext } from "react-router-dom";
import { ArrowRight, FileText, RefreshCw, Upload, Workflow } from "lucide-react";
import Notice from "../components/Notice.jsx";
import PageHeading from "../components/PageHeading.jsx";
import { api } from "../services/api.js";

function formatDate(value) {
  const date = new Date(value || "");
  return Number.isNaN(date.getTime()) ? "—" : new Intl.DateTimeFormat(undefined, { dateStyle: "medium" }).format(date);
}

export default function DocumentsPage() {
  const { documents, documentsStatus, documentsError, refreshDocuments, readOnly } = useOutletContext();
  const [kind, setKind] = useState("policy");
  const [file, setFile] = useState(null);
  const [uploading, setUploading] = useState(false);
  const [processingId, setProcessingId] = useState("");
  const [notice, setNotice] = useState(null);
  const fileInput = useRef(null);

  async function handleUpload(event) {
    event.preventDefault();
    if (!file || uploading) return;
    setUploading(true);
    setNotice(null);
    try {
      const created = await api.uploadDocument(kind, file);
      setNotice({ variant: "success", message: `${created.name || file.name} was uploaded and text was extracted.` });
      setFile(null);
      if (fileInput.current) fileInput.current.value = "";
      await refreshDocuments();
    } catch (error) {
      setNotice({ variant: "error", message: error.message });
    } finally {
      setUploading(false);
    }
  }

  async function handleProcess(document) {
    if (processingId) return;
    setProcessingId(document.id);
    setNotice(null);
    try {
      const result = await api.processDocument(document.id);
      setNotice({ variant: "success", message: `${document.name}: ${result.chunks_created} searchable chunks created.` });
    } catch (error) {
      setNotice({ variant: "error", message: error.message });
    } finally {
      setProcessingId("");
    }
  }

  return (
    <div className="page-stack">
      <PageHeading
        eyebrow="Source library"
        title="Documents"
        description={readOnly ? "Browse the preloaded policy and contract PDFs." : "Upload policy and contract PDFs, then prepare them for evidence retrieval."}
        action={!readOnly && <Link className="button button-primary" to="/analysis/new"><ArrowRight size={16} /> Start analysis</Link>}
      />

      {readOnly && <Notice variant="info">This public demo is read-only. Uploading and document preparation are disabled.</Notice>}

      {notice && <Notice variant={notice.variant} onDismiss={() => setNotice(null)}>{notice.message}</Notice>}
      {documentsError && <Notice variant="error">{documentsError}</Notice>}

      {!readOnly && <section className="upload-layout" aria-labelledby="upload-heading">
        <div className="upload-intro">
          <p className="eyebrow">Add source</p>
          <h2 id="upload-heading">Bring a document into the review.</h2>
          <p>ClauseGuard accepts PDF files and extracts page-level text for citation. Scanned image-only PDFs are not supported.</p>
        </div>
        <form className="upload-form" onSubmit={handleUpload}>
          <fieldset className="type-fieldset">
            <legend>Document type</legend>
            <div className="segmented-control">
              <button type="button" className={kind === "policy" ? "segment-active" : ""} onClick={() => setKind("policy")} aria-pressed={kind === "policy"}>Policy</button>
              <button type="button" className={kind === "contract" ? "segment-active" : ""} onClick={() => setKind("contract")} aria-pressed={kind === "contract"}>Vendor contract</button>
            </div>
          </fieldset>
          <label className={`file-drop${file ? " file-drop-selected" : ""}`} htmlFor="document-file">
            <span className="upload-icon"><Upload size={20} /></span>
            <span className="file-drop-copy"><strong>{file ? file.name : "Choose a PDF to upload"}</strong><span>{file ? `${(file.size / (1024 * 1024)).toFixed(2)} MB` : "PDF format only"}</span></span>
            <span className="button button-outline file-choose">Browse</span>
            <input ref={fileInput} id="document-file" type="file" accept="application/pdf,.pdf" onChange={(event) => setFile(event.target.files?.[0] || null)} disabled={uploading} />
          </label>
          <div className="upload-actions">
            <span className="quiet-note">Maximum size and PDF validation are enforced by the backend.</span>
            <button className="button button-primary" type="submit" disabled={!file || uploading}>
              {uploading ? <><span className="spinner spinner-light" /> Uploading</> : <><Upload size={16} /> Upload document</>}
            </button>
          </div>
        </form>
      </section>}

      <section className="library-section" aria-labelledby="library-heading">
        <div className="section-heading-row">
          <div><p className="eyebrow">Persisted sources</p><h2 id="library-heading" className="section-title">Document library</h2></div>
          <button className="button button-subtle" type="button" onClick={refreshDocuments} disabled={documentsStatus === "loading"}>
            <RefreshCw size={15} className={documentsStatus === "loading" ? "animate-spin" : ""} /> Refresh
          </button>
        </div>

        {documentsStatus === "loading" ? (
          <div className="loading-row"><span className="spinner" /> Loading documents…</div>
        ) : documentsStatus === "error" ? (
          <div className="inline-empty">The document list could not be loaded. Confirm the backend is running, then refresh.</div>
        ) : documents.length === 0 ? (
          <div className="empty-panel empty-panel-compact">
            <div className="empty-symbol"><FileText size={21} /></div>
            <h3>No documents yet</h3>
            <p>{readOnly ? "No approved demo documents are available." : "Upload a policy and a vendor contract above. Your sources will appear here when saved by the backend."}</p>
          </div>
        ) : (
          <div className="library-list">
            {documents.map((document) => (
              <article className="library-row" key={document.id}>
                <span className="library-file-icon"><FileText size={19} /></span>
                <div className="library-document-name">
                  <strong title={document.name}>{document.name}</strong>
                  <span>{document.page_count ?? "—"} pages <span aria-hidden="true">·</span> Added {formatDate(document.uploaded_at)}</span>
                </div>
                <span className={`type-pill ${document.doc_type === "policy" ? "type-policy" : "type-contract"}`}>{document.doc_type === "policy" ? "Policy" : "Contract"}</span>
                {!readOnly && <button className="button button-outline process-button" type="button" onClick={() => handleProcess(document)} disabled={Boolean(processingId)}>
                  {processingId === document.id ? <><span className="spinner" /> Processing</> : <><Workflow size={15} /> Prepare</>}
                </button>}
              </article>
            ))}
          </div>
        )}
      </section>
      <div className="helper-band"><span className="helper-check">✓</span><span>Preparing a document creates searchable chunks. It does not create an analysis or a compliance verdict.</span></div>
    </div>
  );
}

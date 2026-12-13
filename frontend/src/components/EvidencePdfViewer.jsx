import { useEffect, useMemo, useRef, useState } from "react";
import { pdfjsLib } from "../services/pdfjs.js";
import { evidenceWordRects, evidenceWordRectsForMany } from "../services/pdfHighlights.js";
import { documentPdfUrl } from "../services/apiUrls.js";

/**
 * Reusable single-document PDF viewer. Evidence is highlighted only when its
 * source identity, canonical offsets, word offsets, and page geometry validate.
 */
export default function EvidencePdfViewer({
  pdfUrl,
  documentId,
  documentName = "PDF document",
  selectedPageNumber = 1,
  wordMap,
  rawText,
  pageGeometry,
  evidence,
  evidenceList,
  onSelectedPageChange,
  evidenceDocumentId,
  evidencePageNumber,
  evidenceStartOffset,
  evidenceEndOffset,
  evidenceMappingStatus,
  evidenceQuote,
  className = "",
}) {
  const canvasRef = useRef(null);
  const [pageNumber, setPageNumber] = useState(selectedPageNumber);
  const [zoom, setZoom] = useState(1);
  const [pageCount, setPageCount] = useState(null);
  const [renderState, setRenderState] = useState({ status: "loading", message: "Loading PDF…" });
  const [rendered, setRendered] = useState(null);
  const sourceEvidence = useMemo(() => {
    const value = { ...(evidence || {}) };
    if (evidenceDocumentId !== undefined) value.document_id = evidenceDocumentId;
    if (evidencePageNumber !== undefined) value.page_number = evidencePageNumber;
    if (evidenceStartOffset !== undefined) value.start_offset = evidenceStartOffset;
    if (evidenceEndOffset !== undefined) value.end_offset = evidenceEndOffset;
    if (evidenceMappingStatus !== undefined) value.mapping_status = evidenceMappingStatus;
    if (evidenceQuote !== undefined) value.quoted_text = evidenceQuote;
    return Object.keys(value).length ? value : null;
  }, [evidence, evidenceDocumentId, evidencePageNumber, evidenceStartOffset,
    evidenceEndOffset, evidenceMappingStatus, evidenceQuote]);

  const resolvedPdfUrl = useMemo(() => {
    if (typeof pdfUrl === "string" && pdfUrl.trim()) return pdfUrl;
    if (documentId != null && String(documentId)) {
      return documentPdfUrl(documentId);
    }
    return "";
  }, [pdfUrl, documentId]);

  useEffect(() => {
    setPageNumber(selectedPageNumber);
  }, [selectedPageNumber, documentId, pdfUrl]);

  useEffect(() => {
    let active = true;
    let loadingTask;
    let pageProxy;
    setRendered(null);
    if (!resolvedPdfUrl) {
      setPageCount(null);
      setRenderState({ status: "error", message: "A PDF URL or document ID is required." });
      return undefined;
    }
    if (!Number.isInteger(pageNumber) || pageNumber < 1) {
      setRenderState({ status: "error", message: "The requested PDF page number is invalid." });
      return undefined;
    }

    setPageCount(null);
    setRenderState({ status: "loading", message: "Loading PDF page…" });
    loadingTask = pdfjsLib.getDocument({ url: resolvedPdfUrl });
    (async () => {
      try {
        const pdf = await loadingTask.promise;
        if (!active) return;
        setPageCount(pdf.numPages);
        if (pageNumber > pdf.numPages) {
          setRenderState({
            status: "error",
            message: `Page ${pageNumber} is outside this document (1–${pdf.numPages}).`,
          });
          return;
        }
        pageProxy = await pdf.getPage(pageNumber);
        if (!active) return;
        // Leave rotation unspecified so PDF.js applies the PDF's /Rotate once.
        const viewport = pageProxy.getViewport({ scale: zoom });
        const canvas = document.createElement("canvas");
        const outputScale = window.devicePixelRatio || 1;
        canvas.width = Math.ceil(viewport.width * outputScale);
        canvas.height = Math.ceil(viewport.height * outputScale);
        canvas.style.width = `${viewport.width}px`;
        canvas.style.height = `${viewport.height}px`;
        const context = canvas.getContext("2d", { alpha: false });
        const transform = outputScale === 1 ? null : [outputScale, 0, 0, outputScale, 0, 0];
        await pageProxy.render({ canvasContext: context, viewport, transform }).promise;
        if (!active) return;

        const visibleCanvas = canvasRef.current;
        if (visibleCanvas) {
          visibleCanvas.width = canvas.width;
          visibleCanvas.height = canvas.height;
          visibleCanvas.style.width = `${viewport.width}px`;
          visibleCanvas.style.height = `${viewport.height}px`;
          visibleCanvas.getContext("2d", { alpha: false }).drawImage(canvas, 0, 0);
        }
        setRendered({ viewport, pageNumber, documentId: documentId == null ? null : String(documentId) });
        setRenderState({ status: "ready", message: "" });
      } catch (error) {
        if (!active) return;
        setRendered(null);
        setRenderState({
          status: "error",
          message: error?.name === "MissingPDFException"
            ? "The original PDF could not be found."
            : "The PDF page could not be loaded or rendered.",
        });
      }
    })();

    return () => {
      active = false;
      try { pageProxy?.cleanup(); } catch { /* PDF.js cleanup is best effort. */ }
      loadingTask?.destroy();
    };
  }, [resolvedPdfUrl, pageNumber, zoom, documentId]);

  const matchingPage = rendered?.pageNumber === pageNumber;
  const matchingDocument = rendered?.documentId === (documentId == null ? null : String(documentId));
  const evidenceItems = Array.isArray(evidenceList) ? evidenceList : sourceEvidence ? [sourceEvidence] : [];
  const currentPageEvidence = evidenceItems.filter((item) => Number(item?.page_number) === pageNumber);
  const displayPageGeometry = matchingPage ? pageGeometry : null;
  const highlightResult = rendered && displayPageGeometry
    ? (Array.isArray(evidenceList) ? evidenceWordRectsForMany({
      rawText,
      wordMap,
      pageGeometry: displayPageGeometry,
      selectedDocumentId: documentId,
      selectedPageNumber: pageNumber,
      evidences: currentPageEvidence,
      viewport: rendered.viewport,
    }) : evidenceWordRects({
      rawText,
      wordMap,
      pageGeometry: displayPageGeometry,
      selectedDocumentId: documentId,
      selectedPageNumber: pageNumber,
      evidence: sourceEvidence,
      viewport: rendered.viewport,
      }))
    : { rects: [], reason: evidenceItems.length && !currentPageEvidence.length
      ? "Navigate to the evidence page to see its precise PDF highlight."
      : "Precise PDF highlighting is unavailable for this page." };
  const canHighlight = renderState.status === "ready" && matchingPage && matchingDocument
    && highlightResult.rects.length > 0;

  function changePage(delta) {
    const next = Math.max(1, Math.min(pageCount || pageNumber + delta, pageNumber + delta));
    setPageNumber(next);
    onSelectedPageChange?.(next);
  }

  function changeZoom(delta) {
    setZoom((current) => Math.max(0.5, Math.min(3, Math.round((current + delta) * 100) / 100)));
  }

  return (
    <section className={`evidence-pdf-viewer ${className}`.trim()} aria-label={`${documentName} PDF viewer`}>
      <header className="evidence-pdf-toolbar">
        <div className="evidence-pdf-document-name" title={documentName}>{documentName}</div>
        <div className="evidence-pdf-controls">
          <button type="button" onClick={() => changePage(-1)} disabled={pageNumber <= 1 || renderState.status === "loading"} aria-label="Previous PDF page">‹</button>
          <label className="evidence-pdf-page-control">
            <span className="sr-only">PDF page number</span>
            <input
              type="number" min="1" max={pageCount || undefined} value={pageNumber}
              onChange={(event) => {
                const next = event.target.value === "" ? "" : Number(event.target.value);
                setPageNumber(next);
                if (Number.isInteger(next) && next > 0) onSelectedPageChange?.(next);
              }}
              onBlur={() => {
                const next = !Number.isInteger(pageNumber) || pageNumber < 1 ? 1 : pageCount && pageNumber > pageCount ? pageCount : pageNumber;
                setPageNumber(next);
                onSelectedPageChange?.(next);
              }}
              aria-label="PDF page number"
            />
            <span>/ {pageCount ?? "—"}</span>
          </label>
          <button type="button" onClick={() => changePage(1)} disabled={pageCount == null || pageNumber >= pageCount || renderState.status === "loading"} aria-label="Next PDF page">›</button>
          <span className="evidence-pdf-control-divider" aria-hidden="true" />
          <button type="button" onClick={() => changeZoom(-0.25)} disabled={zoom <= 0.5} aria-label="Zoom out">−</button>
          <span className="evidence-pdf-zoom-value">{Math.round(zoom * 100)}%</span>
          <button type="button" onClick={() => changeZoom(0.25)} disabled={zoom >= 3} aria-label="Zoom in">+</button>
        </div>
      </header>

      {renderState.status === "error" && <p className="evidence-pdf-error" role="alert">{renderState.message}</p>}
      {renderState.status === "loading" && <p className="evidence-pdf-loading" role="status">{renderState.message}</p>}

      {evidenceItems.length > 0 && (!canHighlight || renderState.status !== "ready") && (
        <div className="evidence-pdf-fallback" role="status">
          {(currentPageEvidence.length ? currentPageEvidence : evidenceItems).slice(0, 5).map((item, index) => item.quoted_text && <blockquote key={`${item.document_id}-${item.page_number}-${item.start_offset}-${index}`}>{item.quoted_text}</blockquote>)}
          <p>{renderState.status === "ready" ? highlightResult.reason : "Precise PDF highlighting is unavailable until the source page loads."}</p>
        </div>
      )}

      <div className="evidence-pdf-scroll">
        <div className="evidence-pdf-page" style={rendered?.viewport ? {
          width: `${rendered.viewport.width}px`, height: `${rendered.viewport.height}px`,
        } : undefined}>
          <canvas ref={canvasRef} aria-label={`PDF page ${pageNumber}`} />
          {canHighlight && highlightResult.rects.map(({ word, rect }) => (
            <div
              className="evidence-pdf-word-highlight"
              key={`${word.start_offset}-${word.end_offset}`}
              aria-label={`Validated evidence word: ${word.text}`}
              title={word.text}
              style={{
                left: `${rect.left}px`, top: `${rect.top}px`,
                width: `${rect.width}px`, height: `${rect.height}px`,
              }}
            />
          ))}
        </div>
      </div>
    </section>
  );
}

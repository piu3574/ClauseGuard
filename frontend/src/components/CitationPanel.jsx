import { BookOpenText, FileText, Hash } from "lucide-react";

export default function CitationPanel({ title, citations, emptyText }) {
  const safeCitations = Array.isArray(citations) ? citations : [];

  return (
    <section className="evidence-section" aria-labelledby={`evidence-${title.replaceAll(" ", "-").toLowerCase()}`}>
      <div className="evidence-heading">
        <div>
          <p className="eyebrow">Source evidence</p>
          <h2 id={`evidence-${title.replaceAll(" ", "-").toLowerCase()}`}>{title}</h2>
        </div>
        <span className="count-chip">{safeCitations.length} {safeCitations.length === 1 ? "source" : "sources"}</span>
      </div>
      {safeCitations.length === 0 ? (
        <p className="empty-evidence">{emptyText}</p>
      ) : (
        <div className="citation-list">
          {safeCitations.map((citation, index) => (
            <article className="citation-item" key={`${citation.chunk_id || "source"}-${index}`}>
              <div className="citation-meta">
                <span><FileText aria-hidden="true" size={14} /> {citation.document_type || "Document"}</span>
                {Number.isFinite(citation.page_number) && (
                  <span><BookOpenText aria-hidden="true" size={14} /> Page {citation.page_number}</span>
                )}
                {citation.chunk_id && (
                  <span className="citation-chunk"><Hash aria-hidden="true" size={13} /> {citation.chunk_id}</span>
                )}
              </div>
              <blockquote>{citation.quoted_text || "No quoted text was provided for this citation."}</blockquote>
            </article>
          ))}
        </div>
      )}
    </section>
  );
}
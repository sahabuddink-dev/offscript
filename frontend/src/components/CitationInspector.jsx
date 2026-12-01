import React from "react";

export default function CitationInspector({ citation, onClose, onViewDocument }) {
  if (!citation) return null;

  const status =
    citation.verification_status ||
    citation.claim_status ||
    (citation.is_supported === false ? "unsupported" : "verified");

  const isVerified = status === "verified" || status === "fully_supported";
  const isFlagged = status === "unsupported" || status === "flagged" || status === "unsupported_numbers";

  const getStatusBadge = () => {
    if (isVerified) {
      return <span className="citation-badge badge-verified">✓ Verified by Document Evidence</span>;
    }
    if (isFlagged) {
      return (
        <span className="citation-badge badge-flagged">
          ⚠️ Discrepancy Flagged: Number/Date Mismatch
        </span>
      );
    }
    return <span className="citation-badge badge-partial">⚡ Partially Supported by Context</span>;
  };

  const locationText = citation.page_start
    ? `Page ${citation.page_start}${citation.page_end && citation.page_end !== citation.page_start ? `–${citation.page_end}` : ""}`
    : citation.section_path || "Document Content";

  return (
    <aside className="citation-inspector-drawer" aria-label="Citation Inspector">
      <div className="inspector-header">
        <div className="inspector-title-row">
          <span className="inspector-index">[S{citation.citation_index ?? citation.index ?? 1}]</span>
          <h3>Source Evidence Inspector</h3>
        </div>
        <button
          type="button"
          className="inspector-close-btn"
          onClick={onClose}
          aria-label="Close citation inspector"
        >
          ×
        </button>
      </div>

      <div className="inspector-body">
        {/* Verification Status */}
        <div className="inspector-section">
          <label className="inspector-label">Verification Assessment</label>
          <div className="inspector-status-container">{getStatusBadge()}</div>
        </div>

        {/* Source Document */}
        <div className="inspector-section">
          <label className="inspector-label">Origin File</label>
          <div className="inspector-doc-card">
            <span className="inspector-doc-icon">📄</span>
            <div className="inspector-doc-meta">
              <strong className="inspector-doc-name">{citation.document_filename || "Document"}</strong>
              <span className="inspector-doc-sub">
                {locationText} • {citation.content_type || "paragraph"}
              </span>
            </div>
          </div>
        </div>

        {/* Authoritative Text Chunk */}
        <div className="inspector-section">
          <label className="inspector-label">Authoritative PostgreSQL Text Snippet</label>
          <div className="inspector-chunk-text">
            {citation.evidence_snippet || citation.snippet || citation.text || "No snippet text available."}
          </div>
        </div>

        {/* Metadata Details */}
        <div className="inspector-meta-grid">
          <div>
            <span className="meta-k">Chunk ID:</span>
            <span className="meta-v">
              {citation.chunk_id ? `${citation.chunk_id.slice(0, 8)}…` : "N/A"}
            </span>
          </div>
          <div>
            <span className="meta-k">Content Type:</span>
            <span className="meta-v">{citation.content_type || "text"}</span>
          </div>
          {citation.element_ids && citation.element_ids.length > 0 && (
            <div>
              <span className="meta-k">Element ID:</span>
              <span className="meta-v">{citation.element_ids[0]}</span>
            </div>
          )}
          {citation.score != null && (
            <div>
              <span className="meta-k">Relevance:</span>
              <span className="meta-v">{(citation.score * 100).toFixed(1)}%</span>
            </div>
          )}
        </div>

        {/* Open Full Content */}
        <div className="inspector-actions">
          <button
            type="button"
            className="button button-secondary inspector-full-btn"
            onClick={() => {
              if (onViewDocument && citation.doc_id) {
                onViewDocument(citation.doc_id, citation.document_filename);
              }
            }}
          >
            View Extracted Document Structure →
          </button>
        </div>
      </div>
    </aside>
  );
}

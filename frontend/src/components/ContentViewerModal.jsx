import React, { useEffect, useState } from "react";
import { getErrorMessage } from "../services/apiClient.js";
import { getExtractedContent } from "../services/documentService.js";

export default function ContentViewerModal({ document, onClose, onProcessRequested }) {
  const [contentList, setContentList] = useState([]);
  const [status, setStatus] = useState("loading");
  const [filterType, setFilterType] = useState("all");
  const [searchQuery, setSearchQuery] = useState("");
  const [error, setError] = useState("");

  useEffect(() => {
    let isMounted = true;

    async function loadContent() {
      setStatus("loading");
      setError("");
      try {
        const data = await getExtractedContent(document.id);
        if (isMounted) {
          setContentList(data.items || []);
          setStatus(data.status || "not_started");
        }
      } catch (err) {
        if (isMounted) {
          setError(getErrorMessage(err));
          setStatus("failed");
        }
      }
    }

    if (document?.id) {
      loadContent();
    }

    return () => {
      isMounted = false;
    };
  }, [document?.id]);

  const availableTypes = [
    "all",
    ...Array.from(new Set(contentList.map((item) => item.content_type).filter(Boolean))),
  ];

  const extractDisplayText = (rawContent) => {
    if (rawContent == null) return "";
    if (typeof rawContent === "string") return rawContent;
    if (typeof rawContent !== "object") return String(rawContent);

    if (typeof rawContent.text === "string") return rawContent.text;
    if (typeof rawContent.description === "string") return rawContent.description;

    if (Array.isArray(rawContent.headers) || Array.isArray(rawContent.rows)) {
      const lines = [];
      if (Array.isArray(rawContent.headers) && rawContent.headers.length > 0) {
        lines.push(rawContent.headers.join(" | "));
      }
      if (Array.isArray(rawContent.rows)) {
        for (const row of rawContent.rows) {
          lines.push(Array.isArray(row) ? row.join(" | ") : String(row));
        }
      }
      return lines.join("\n");
    }

    if (Array.isArray(rawContent.cells)) {
      return rawContent.cells
        .map((cell) => (cell && typeof cell === "object" ? cell.value ?? "" : cell ?? ""))
        .join(" | ");
    }

    if (typeof rawContent.reference === "string") {
      const extras = [];
      if (rawContent.chart_type) extras.push(rawContent.chart_type);
      if (Array.isArray(rawContent.series) && rawContent.series.length > 0) {
        extras.push(`Series: ${rawContent.series.join(", ")}`);
      }
      return extras.length > 0
        ? `${rawContent.reference} (${extras.join(" • ")})`
        : rawContent.reference;
    }

    if (typeof rawContent.name === "string") {
      return rawContent.max_row != null
        ? `Sheet: ${rawContent.name} (${rawContent.max_row} rows × ${rawContent.max_column ?? "?"} cols)`
        : rawContent.name;
    }

    return JSON.stringify(rawContent, null, 2);
  };

  const filteredItems = contentList.filter((item) => {
    const matchesType = filterType === "all" || item.content_type === filterType;
    const textValue = extractDisplayText(item.content);
    const matchesSearch =
      !searchQuery.trim() ||
      textValue.toLowerCase().includes(searchQuery.toLowerCase().trim());
    return matchesType && matchesSearch;
  });

  const renderContentBody = (item) => {
    const type = item.content_type?.toLowerCase() || "";
    const raw = item.content;

    if (
      type.includes("table") &&
      raw &&
      typeof raw === "object" &&
      (Array.isArray(raw.headers) || Array.isArray(raw.rows))
    ) {
      const headers = Array.isArray(raw.headers) ? raw.headers : [];
      const rows = Array.isArray(raw.rows) ? raw.rows : [];
      return (
        <div className="content-table-wrapper">
          <table className="chat-table">
            {headers.length > 0 && (
              <thead>
                <tr>
                  {headers.map((h, i) => (
                    <th key={i}>{String(h ?? "")}</th>
                  ))}
                </tr>
              </thead>
            )}
            <tbody>
              {rows.map((row, rIdx) => (
                <tr key={rIdx}>
                  {(Array.isArray(row) ? row : [row]).map((cell, cIdx) => (
                    <td key={cIdx}>{String(cell ?? "")}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      );
    }

    const text = extractDisplayText(raw);

    if (type.includes("table")) {
      return (
        <div className="content-table-wrapper">
          <pre className="content-text-pre">{text}</pre>
        </div>
      );
    }

    if (type.includes("heading") || type.includes("title")) {
      return <h4 className="content-heading-text">{text}</h4>;
    }

    return <p className="content-paragraph-text">{text}</p>;
  };

  const renderLocationTag = (item) => {
    if (item.page_number) return `Page ${item.page_number}`;
    if (item.slide_number) return `Slide ${item.slide_number}`;
    if (item.sheet_name) {
      return item.cell_reference
        ? `Sheet: ${item.sheet_name} (${item.cell_reference})`
        : `Sheet: ${item.sheet_name}`;
    }
    return null;
  };

  return (
    <div
      className="modal-backdrop"
      role="presentation"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <section
        className="content-viewer-panel"
        role="dialog"
        aria-modal="true"
        aria-labelledby="viewer-title"
      >
        <div className="viewer-header">
          <div className="viewer-title-row">
            <div>
              <p className="eyebrow">EXTRACTED CONTENT VIEWER</p>
              <h2 id="viewer-title">{document.filename}</h2>
            </div>
            <div style={{ display: "flex", alignItems: "center", gap: "10px" }}>
              <span className={`status-pill status-${document.status || status}`}>
                {document.status || status}
              </span>
              <button
                type="button"
                className="close-button"
                onClick={onClose}
                aria-label="Close extracted content viewer"
              >
                ×
              </button>
            </div>
          </div>

          <div className="viewer-controls">
            <div className="viewer-search-box">
              <input
                type="search"
                className="input-text"
                placeholder="Filter extracted text…"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
              />
            </div>
            {availableTypes.length > 2 && (
              <div className="viewer-type-tabs">
                {availableTypes.map((t) => (
                  <button
                    key={t}
                    type="button"
                    className={`type-tab ${filterType === t ? "is-active" : ""}`}
                    onClick={() => setFilterType(t)}
                  >
                    {t === "all" ? "All" : t}
                  </button>
                ))}
              </div>
            )}
          </div>
        </div>

        <div className="viewer-body">
          {status === "loading" ? (
            <div className="state-card" role="status">
              Loading extracted content…
            </div>
          ) : error ? (
            <div className="feedback feedback-error" role="alert">
              <span>{error}</span>
            </div>
          ) : contentList.length === 0 ? (
            <div className="state-card empty-state">
              <div className="empty-icon" aria-hidden="true">▤</div>
              <h3>No extracted content yet</h3>
              <p>
                {status === "queued" || status === "processing"
                  ? "This document is currently being processed. Chunks will appear shortly."
                  : "This document has not been processed yet."}
              </p>
              {status !== "processing" && status !== "queued" && onProcessRequested && (
                <button
                  type="button"
                  className="button button-primary"
                  style={{ marginTop: "14px" }}
                  onClick={() => onProcessRequested(document)}
                >
                  Start Processing Now
                </button>
              )}
            </div>
          ) : filteredItems.length === 0 ? (
            <div className="state-card empty-state">
              <h3>No matching items</h3>
              <p>Try clearing your filter or search keywords.</p>
            </div>
          ) : (
            <div className="extracted-items-list">
              {filteredItems.map((item, index) => {
                const loc = renderLocationTag(item);
                return (
                  <article key={item.id || index} className="extracted-item-card">
                    <header className="item-meta-bar">
                      <span className="item-type-badge">{item.content_type || "text"}</span>
                      {loc && <span className="item-location-badge">{loc}</span>}
                      <span className="item-order-badge">#{item.content_order ?? index + 1}</span>
                    </header>
                    <div className="item-content-body">{renderContentBody(item)}</div>
                  </article>
                );
              })}
            </div>
          )}
        </div>
      </section>
    </div>
  );
}

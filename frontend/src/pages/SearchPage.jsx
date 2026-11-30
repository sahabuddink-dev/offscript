import React, { useEffect, useState } from "react";
import ContentViewerModal from "../components/ContentViewerModal.jsx";
import { getErrorMessage } from "../services/apiClient.js";
import { fetchDocuments } from "../services/documentService.js";
import { queryHybrid } from "../services/retrievalService.js";

export default function SearchPage() {
  const [query, setQuery] = useState("");
  const [topK, setTopK] = useState(5);
  const [selectedDocIds, setSelectedDocIds] = useState([]);
  const [documents, setDocuments] = useState([]);
  const [loadingDocs, setLoadingDocs] = useState(false);

  // Search execution state
  const [searching, setSearching] = useState(false);
  const [resultsData, setResultsData] = useState(null);
  const [searchError, setSearchError] = useState("");
  const [hasSearched, setHasSearched] = useState(false);

  // Expanded score details per chunk
  const [expandedChunkIds, setExpandedChunkIds] = useState(new Set());

  // Modal to view full document content
  const [viewingDoc, setViewingDoc] = useState(null);

  // Load documents for the filter dropdown
  useEffect(() => {
    async function loadDocs() {
      setLoadingDocs(true);
      try {
        const docs = await fetchDocuments();
        setDocuments(docs);
      } catch (err) {
        console.error("Failed to load documents for search filter:", err);
      } finally {
        setLoadingDocs(false);
      }
    }
    loadDocs();
  }, []);

  const handleSearch = async (e) => {
    if (e) e.preventDefault();
    if (!query.trim()) return;

    setSearching(true);
    setSearchError("");
    setHasSearched(true);

    try {
      const data = await queryHybrid({
        query: query.trim(),
        documentIds: selectedDocIds.length > 0 ? selectedDocIds : null,
        topK: Number(topK),
      });
      setResultsData(data);
    } catch (err) {
      setSearchError(getErrorMessage(err));
      setResultsData(null);
    } finally {
      setSearching(false);
    }
  };

  const toggleDocFilter = (docId) => {
    setSelectedDocIds((prev) =>
      prev.includes(docId) ? prev.filter((id) => id !== docId) : [...prev, docId],
    );
  };

  const toggleExpandScore = (chunkId) => {
    setExpandedChunkIds((prev) => {
      const next = new Set(prev);
      if (next.has(chunkId)) {
        next.delete(chunkId);
      } else {
        next.add(chunkId);
      }
      return next;
    });
  };

  const renderLocation = (res) => {
    const parts = [];
    if (res.page_start) {
      parts.push(
        res.page_end && res.page_end !== res.page_start
          ? `Pages ${res.page_start}–${res.page_end}`
          : `Page ${res.page_start}`,
      );
    }
    if (res.section_path && res.section_path !== "root") {
      parts.push(res.section_path);
    }
    if (res.content_type) {
      parts.push(res.content_type);
    }
    return parts.join(" • ");
  };

  return (
    <div className="page-content">
      <section className="page-heading">
        <div>
          <p className="eyebrow">HYBRID RAG RETRIEVAL</p>
          <h1>Search Knowledge Base</h1>
          <p className="subtitle">
            Dense semantic search (ChromaDB) + Sparse full-text keyword search (PostgreSQL) fused with RRF & cross-encoder reranking.
          </p>
        </div>
      </section>

      {/* Search Input Box & Controls */}
      <div className="search-control-panel">
        <form onSubmit={handleSearch} className="search-form">
          <div className="search-input-wrap">
            <span className="search-lens-icon" aria-hidden="true">🔍</span>
            <input
              type="search"
              className="search-main-input"
              placeholder="Ask a question or search for concepts, keywords, or tables…"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              autoFocus
            />
            {query && (
              <button
                type="button"
                className="search-clear-btn"
                onClick={() => setQuery("")}
                aria-label="Clear query"
              >
                ×
              </button>
            )}
            <button
              type="submit"
              className="button button-primary search-action-btn"
              disabled={searching || !query.trim()}
            >
              {searching ? "Searching…" : "Search"}
            </button>
          </div>

          {/* Filter Bar */}
          <div className="search-filters-bar">
            <div className="filter-group">
              <span className="filter-label">Limit:</span>
              <select
                className="select-dropdown"
                value={topK}
                onChange={(e) => setTopK(Number(e.target.value))}
              >
                <option value={3}>Top 3</option>
                <option value={5}>Top 5</option>
                <option value={10}>Top 10</option>
                <option value={15}>Top 15</option>
              </select>
            </div>

            <div className="filter-group doc-scope-group">
              <span className="filter-label">Scope:</span>
              <button
                type="button"
                className={`scope-pill ${selectedDocIds.length === 0 ? "is-active" : ""}`}
                onClick={() => setSelectedDocIds([])}
              >
                All Documents ({documents.length})
              </button>
              {documents.slice(0, 5).map((d) => {
                const isSelected = selectedDocIds.includes(d.id);
                return (
                  <button
                    key={d.id}
                    type="button"
                    className={`scope-pill ${isSelected ? "is-active" : ""}`}
                    onClick={() => toggleDocFilter(d.id)}
                    title={d.filename}
                  >
                    {d.filename.length > 20 ? `${d.filename.slice(0, 18)}…` : d.filename}
                  </button>
                );
              })}
              {documents.length > 5 && (
                <span className="filter-more-tag">+{documents.length - 5} more in library</span>
              )}
            </div>
          </div>
        </form>
      </div>

      {/* Latency Telemetry Banner */}
      {resultsData?.latencies && (
        <div className="telemetry-bar">
          <div className="telemetry-item">
            <span className="telemetry-label">Total Latency:</span>
            <span className="telemetry-val highlight">{resultsData.latencies.total_ms.toFixed(1)} ms</span>
          </div>
          <div className="telemetry-item">
            <span className="telemetry-label">Embedding:</span>
            <span className="telemetry-val">{resultsData.latencies.embed_ms.toFixed(1)} ms</span>
          </div>
          <div className="telemetry-item">
            <span className="telemetry-label">Dense:</span>
            <span className="telemetry-val">{resultsData.latencies.dense_ms.toFixed(1)} ms</span>
          </div>
          <div className="telemetry-item">
            <span className="telemetry-label">Sparse (FTS):</span>
            <span className="telemetry-val">{resultsData.latencies.sparse_ms.toFixed(1)} ms</span>
          </div>
          <div className="telemetry-item">
            <span className="telemetry-label">RRF Fusion:</span>
            <span className="telemetry-val">{resultsData.latencies.fusion_ms.toFixed(1)} ms</span>
          </div>
          <div className="telemetry-item">
            <span className="telemetry-label">Reranker:</span>
            <span className="telemetry-val">{resultsData.latencies.rerank_ms.toFixed(1)} ms</span>
          </div>
          <div className="telemetry-item">
            <span className="telemetry-label">PostgreSQL Fetch:</span>
            <span className="telemetry-val">{resultsData.latencies.db_fetch_ms.toFixed(1)} ms</span>
          </div>
        </div>
      )}

      {/* Search Error Display */}
      {searchError && (
        <div className="feedback feedback-error" role="alert" style={{ marginTop: "20px" }}>
          <span>{searchError}</span>
          <button type="button" onClick={() => setSearchError("")} aria-label="Dismiss error">
            ×
          </button>
        </div>
      )}

      {/* Results Section */}
      <section className="search-results-section" aria-live="polite">
        {searching ? (
          <div className="state-card" role="status">
            Retrieving & reranking authoritative chunks…
          </div>
        ) : !hasSearched ? (
          <div className="state-card empty-state">
            <div className="empty-icon" aria-hidden="true">⚡</div>
            <h3>Ready for search</h3>
            <p>Enter any query above to run dense semantic & sparse lexical search with reciprocal rank fusion.</p>
          </div>
        ) : resultsData && resultsData.results?.length === 0 ? (
          <div className="state-card empty-state">
            <div className="empty-icon" aria-hidden="true">∅</div>
            <h3>No matching chunks found</h3>
            <p>Try rephrasing your search keywords or broadening the document scope filter.</p>
          </div>
        ) : resultsData?.results ? (
          <div className="results-list">
            <div className="results-header-row">
              <span className="results-summary">
                Found {resultsData.total_candidates} candidate chunks across stages • Top {resultsData.results.length} reranked results
              </span>
            </div>

            {resultsData.results.map((res, index) => {
              const isScoreExpanded = expandedChunkIds.has(res.chunk_id);
              const loc = renderLocation(res);

              return (
                <article key={res.chunk_id || index} className="result-card">
                  <header className="result-card-header">
                    <div className="result-source-meta">
                      <span className="result-rank-badge">#{index + 1}</span>
                      <button
                        type="button"
                        className="result-filename-link"
                        onClick={() => {
                          const doc = documents.find((d) => d.id === res.doc_id) || {
                            id: res.doc_id,
                            filename: res.document_filename || "Document",
                          };
                          setViewingDoc(doc);
                        }}
                      >
                        {res.document_filename || "Source Document"}
                      </button>
                      {loc && <span className="result-loc-tag">{loc}</span>}
                    </div>

                    <div className="result-score-badges">
                      <span className="score-badge main-score" title="Reranker relevance score">
                        Score: {(res.rerank_score ?? res.score).toFixed(4)}
                      </span>
                      <button
                        type="button"
                        className="score-toggle-btn"
                        onClick={() => toggleExpandScore(res.chunk_id)}
                        aria-expanded={isScoreExpanded}
                      >
                        {isScoreExpanded ? "Hide Provenance ▲" : "Provenance ▼"}
                      </button>
                    </div>
                  </header>

                  {/* Authoritative PostgreSQL Text */}
                  <div className="result-text-body">
                    <p>{res.text}</p>
                  </div>

                  {/* Multi-Stage Provenance Breakdown */}
                  {isScoreExpanded && (
                    <div className="provenance-panel">
                      <div className="provenance-grid">
                        <div className="provenance-item">
                          <dt>RRF Rank / Score</dt>
                          <dd>
                            {res.rrf_rank ? `#${res.rrf_rank}` : "—"} (
                            {res.rrf_score !== null && res.rrf_score !== undefined
                              ? Number(res.rrf_score).toFixed(4)
                              : "—"}
                            )
                          </dd>
                        </div>
                        <div className="provenance-item">
                          <dt>Dense Rank / Score</dt>
                          <dd>
                            {res.dense_rank ? `#${res.dense_rank}` : "N/A"}{" "}
                            {res.dense_score !== null && res.dense_score !== undefined
                              ? `(${Number(res.dense_score).toFixed(3)})`
                              : ""}
                          </dd>
                        </div>
                        <div className="provenance-item">
                          <dt>Sparse (FTS) Rank / Score</dt>
                          <dd>
                            {res.sparse_rank ? `#${res.sparse_rank}` : "N/A"}{" "}
                            {res.sparse_score !== null && res.sparse_score !== undefined
                              ? `(${Number(res.sparse_score).toFixed(3)})`
                              : ""}
                          </dd>
                        </div>
                        <div className="provenance-item">
                          <dt>Chunk ID</dt>
                          <dd className="id-value">{res.chunk_id}</dd>
                        </div>
                      </div>
                    </div>
                  )}
                </article>
              );
            })}
          </div>
        ) : null}
      </section>

      {/* Extracted Content Viewer Modal */}
      {viewingDoc && (
        <ContentViewerModal
          document={viewingDoc}
          onClose={() => setViewingDoc(null)}
        />
      )}
    </div>
  );
}

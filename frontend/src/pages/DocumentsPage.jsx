import React, { useCallback, useEffect, useRef, useState } from "react";
import ContentViewerModal from "../components/ContentViewerModal.jsx";
import ShareModal from "../components/ShareModal.jsx";
import { useAuth } from "../context/AuthContext.jsx";
import { getErrorMessage } from "../services/apiClient.js";
import {
  deleteDocument,
  downloadDocument,
  fetchDocuments,
  processDocument,
  uploadDocument,
} from "../services/documentService.js";

const ACCEPTED_TYPES = ".pdf,.docx,.xlsx,.pptx,.txt";

function formatFileSize(size) {
  if (!size && size !== 0) return "0 B";
  if (size < 1024) return `${size} B`;
  if (size < 1024 * 1024) return `${(size / 1024).toFixed(1)} KB`;
  if (size < 1024 * 1024 * 1024) return `${(size / (1024 * 1024)).toFixed(1)} MB`;
  return `${(size / (1024 * 1024 * 1024)).toFixed(1)} GB`;
}

function formatDate(value) {
  if (!value) return "—";
  return new Intl.DateTimeFormat(undefined, {
    dateStyle: "medium",
    timeStyle: "short",
  }).format(new Date(value));
}

export default function DocumentsPage() {
  const { user } = useAuth();
  const fileInput = useRef(null);

  const [documents, setDocuments] = useState([]);
  const [loading, setLoading] = useState(true);
  const [uploading, setUploading] = useState(false);
  const [dragging, setDragging] = useState(false);

  // Modals state
  const [viewingContentDoc, setViewingContentDoc] = useState(null);
  const [sharingDoc, setSharingDoc] = useState(null);
  const [selectedDetailsDoc, setSelectedDetailsDoc] = useState(null);

  // In-flight actions
  const [actionInProgressId, setActionInProgressId] = useState(null);
  const [actionType, setActionType] = useState(""); // "deleting" | "processing" | "downloading"

  // Feedback state
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");

  // Search/filter in doc list
  const [filterQuery, setFilterQuery] = useState("");

  const loadDocuments = useCallback(async (silent = false) => {
    if (!silent) setLoading(true);
    try {
      const docs = await fetchDocuments();
      setDocuments(docs);
    } catch (err) {
      if (!silent) setError(getErrorMessage(err));
    } finally {
      if (!silent) setLoading(false);
    }
  }, []);

  // Initial load
  useEffect(() => {
    loadDocuments();
  }, [loadDocuments]);

  // Live status polling: poll while any document is 'queued' or 'processing'
  useEffect(() => {
    const hasActiveProcessing = documents.some(
      (d) => d.status === "queued" || d.status === "processing",
    );

    if (!hasActiveProcessing) return;

    const interval = setInterval(() => {
      loadDocuments(true);
    }, 2500);

    return () => clearInterval(interval);
  }, [documents, loadDocuments]);

  // Upload handling
  const handleUploadFiles = async (fileList) => {
    const files = Array.from(fileList);
    if (!files.length) return;

    setUploading(true);
    setError("");
    setNotice("");

    const outcomes = await Promise.allSettled(
      files.map((file) => uploadDocument(file)),
    );

    const successful = outcomes.filter((o) => o.status === "fulfilled");
    const failed = outcomes.filter((o) => o.status === "rejected");

    await loadDocuments(true);
    setUploading(false);

    if (successful.length > 0) {
      setNotice(
        `${successful.length} file${successful.length === 1 ? "" : "s"} uploaded. You can now process them for hybrid search.`,
      );
    }
    if (failed.length > 0) {
      setError(failed.map((f) => getErrorMessage(f.reason)).join(" "));
    }
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setDragging(false);
    if (e.dataTransfer?.files) {
      handleUploadFiles(e.dataTransfer.files);
    }
  };

  // Process / Reprocess action
  const handleProcessDocument = async (doc) => {
    setActionInProgressId(doc.id);
    setActionType("processing");
    setError("");
    setNotice("");

    try {
      await processDocument(doc.id);
      setNotice(`Processing started for "${doc.filename}". Live indexing is in progress.`);
      // Optimistically update status to 'queued'
      setDocuments((prev) =>
        prev.map((d) => (d.id === doc.id ? { ...d, status: "queued" } : d)),
      );
      // Refresh documents
      await loadDocuments(true);
    } catch (err) {
      setError(getErrorMessage(err));
    } finally {
      setActionInProgressId(null);
      setActionType("");
    }
  };

  // Download action
  const handleDownload = async (doc) => {
    setActionInProgressId(doc.id);
    setActionType("downloading");
    setError("");

    try {
      await downloadDocument(doc.id, doc.filename);
    } catch (err) {
      setError(getErrorMessage(err));
    } finally {
      setActionInProgressId(null);
      setActionType("");
    }
  };

  // Delete action
  const handleDelete = async (doc) => {
    if (!window.confirm(`Delete "${doc.filename}" permanently? This will remove its indexed chunks.`)) {
      return;
    }

    setActionInProgressId(doc.id);
    setActionType("deleting");
    setError("");
    setNotice("");

    try {
      await deleteDocument(doc.id);
      setNotice(`"${doc.filename}" was deleted.`);
      if (selectedDetailsDoc?.id === doc.id) setSelectedDetailsDoc(null);
      if (viewingContentDoc?.id === doc.id) setViewingContentDoc(null);
      await loadDocuments(true);
    } catch (err) {
      setError(getErrorMessage(err));
    } finally {
      setActionInProgressId(null);
      setActionType("");
    }
  };

  // Filtered documents
  const filteredDocs = documents.filter((doc) => {
    if (!filterQuery.trim()) return true;
    const q = filterQuery.toLowerCase().trim();
    return (
      doc.filename?.toLowerCase().includes(q) ||
      doc.file_type?.toLowerCase().includes(q) ||
      doc.status?.toLowerCase().includes(q)
    );
  });

  const renderStatusBadge = (status) => {
    const s = status?.toLowerCase() || "uploaded";
    if (s === "processing") {
      return (
        <span className="status-pill status-processing">
          <span className="pulsing-dot" aria-hidden="true" />
          Processing…
        </span>
      );
    }
    if (s === "queued") {
      return <span className="status-pill status-queued">Queued</span>;
    }
    if (s === "completed") {
      return <span className="status-pill status-completed">Indexed</span>;
    }
    if (s === "failed") {
      return <span className="status-pill status-failed">Failed</span>;
    }
    return <span className="status-pill status-uploaded">{status || "Uploaded"}</span>;
  };

  return (
    <div className="page-content">
      <section className="page-heading">
        <div>
          <p className="eyebrow">DOCUMENT WORKSPACE</p>
          <h1>Enterprise Documents</h1>
          <p className="subtitle">
            Upload, extract structure, and index files for hybrid RAG retrieval.
          </p>
        </div>
        <div style={{ display: "flex", gap: "10px", alignItems: "center" }}>
          <span className="document-count">
            {documents.length} {documents.length === 1 ? "document" : "documents"}
          </span>
          <button
            className="button button-secondary"
            type="button"
            onClick={() => loadDocuments(false)}
            disabled={loading}
          >
            Refresh
          </button>
        </div>
      </section>

      {/* Upload Drag & Drop Panel */}
      <section
        className={`upload-panel ${dragging ? "is-dragging" : ""}`}
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={(e) => {
          if (!e.currentTarget.contains(e.relatedTarget)) {
            setDragging(false);
          }
        }}
        onDrop={handleDrop}
        aria-label="Upload documents"
      >
        <input
          ref={fileInput}
          className="visually-hidden"
          type="file"
          accept={ACCEPTED_TYPES}
          multiple
          onChange={(e) => {
            handleUploadFiles(e.target.files);
            e.target.value = "";
          }}
        />
        <div className="upload-icon" aria-hidden="true">↑</div>
        <div className="upload-copy">
          <h2>{uploading ? "Uploading files…" : "Upload new documents"}</h2>
          <p>Drag and drop files here, or choose from your computer.</p>
          <span>PDF, DOCX, XLSX, PPTX, and TXT supported</span>
        </div>
        <button
          className="button button-primary"
          type="button"
          disabled={uploading}
          onClick={() => fileInput.current?.click()}
        >
          {uploading ? "Uploading…" : "Browse files"}
        </button>
      </section>

      {/* Global Notifications */}
      {error && (
        <div className="feedback feedback-error" role="alert">
          <span>{error}</span>
          <button type="button" onClick={() => setError("")} aria-label="Dismiss error">
            ×
          </button>
        </div>
      )}
      {notice && (
        <div className="feedback feedback-success" role="status">
          <span>{notice}</span>
          <button type="button" onClick={() => setNotice("")} aria-label="Dismiss message">
            ×
          </button>
        </div>
      )}

      {/* Documents Table Section */}
      <section className="documents-section" aria-labelledby="documents-heading">
        <div className="section-heading">
          <div>
            <h2 id="documents-heading">Document Library</h2>
            <p>Manage processing, inspect extracted elements, and share access.</p>
          </div>
          {documents.length > 4 && (
            <div style={{ maxWidth: "260px" }}>
              <input
                type="search"
                className="input-text"
                placeholder="Filter library…"
                value={filterQuery}
                onChange={(e) => setFilterQuery(e.target.value)}
              />
            </div>
          )}
        </div>

        {loading ? (
          <div className="state-card" role="status">Loading document library…</div>
        ) : documents.length === 0 ? (
          <div className="state-card empty-state">
            <div className="empty-icon" aria-hidden="true">▤</div>
            <h3>No documents uploaded yet</h3>
            <p>Upload your first document above to start building your searchable intelligence library.</p>
          </div>
        ) : filteredDocs.length === 0 ? (
          <div className="state-card empty-state">
            <h3>No documents match "{filterQuery}"</h3>
            <p>Try clearing your search term.</p>
          </div>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th scope="col">Document</th>
                  <th scope="col">Type</th>
                  <th scope="col">Size</th>
                  <th scope="col">Uploaded</th>
                  <th scope="col">Index Status</th>
                  <th scope="col"><span className="visually-hidden">Actions</span></th>
                </tr>
              </thead>
              <tbody>
                {filteredDocs.map((doc) => {
                  const isBusy = actionInProgressId === doc.id;
                  const isOwner = !doc.owner_id || doc.owner_id === user?.id;

                  return (
                    <tr key={doc.id}>
                      <td>
                        <button
                          className="document-name"
                          type="button"
                          onClick={() => setSelectedDetailsDoc(doc)}
                        >
                          <span className="file-icon" aria-hidden="true">
                            {doc.file_type?.toUpperCase().slice(0, 3) || "DOC"}
                          </span>
                          <span title={doc.filename}>{doc.filename}</span>
                        </button>
                      </td>
                      <td className="muted-cell">{doc.file_type?.toUpperCase()}</td>
                      <td className="muted-cell">{formatFileSize(doc.file_size)}</td>
                      <td className="muted-cell">{formatDate(doc.created_at)}</td>
                      <td>{renderStatusBadge(doc.status)}</td>
                      <td>
                        <div className="row-actions">
                          {/* Process / Reprocess Action */}
                          {doc.status !== "processing" && doc.status !== "queued" && (
                            <button
                              className="text-button"
                              type="button"
                              disabled={isBusy}
                              onClick={() => handleProcessDocument(doc)}
                            >
                              {doc.status === "completed"
                                ? "Reprocess"
                                : doc.status === "failed"
                                ? "Retry"
                                : "Process"}
                            </button>
                          )}

                          {/* Extracted Content Viewer */}
                          <button
                            className="text-button"
                            type="button"
                            onClick={() => setViewingContentDoc(doc)}
                          >
                            Content
                          </button>

                          {/* Download original document */}
                          <button
                            className="text-button"
                            type="button"
                            disabled={isBusy && actionType === "downloading"}
                            onClick={() => handleDownload(doc)}
                          >
                            Download
                          </button>

                          {/* Share with colleague (owners only) */}
                          {isOwner && (
                            <button
                              className="text-button"
                              type="button"
                              onClick={() => setSharingDoc(doc)}
                            >
                              Share
                            </button>
                          )}

                          {/* Delete (owners only) */}
                          {isOwner && (
                            <button
                              className="text-button text-danger"
                              type="button"
                              disabled={isBusy && actionType === "deleting"}
                              onClick={() => handleDelete(doc)}
                            >
                              {isBusy && actionType === "deleting" ? "Deleting…" : "Delete"}
                            </button>
                          )}
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* Metadata Details Modal */}
      {selectedDetailsDoc && (
        <div
          className="modal-backdrop"
          role="presentation"
          onMouseDown={(e) => {
            if (e.target === e.currentTarget) setSelectedDetailsDoc(null);
          }}
        >
          <section
            className="details-panel"
            role="dialog"
            aria-modal="true"
            aria-labelledby="details-heading"
          >
            <div className="details-heading">
              <div>
                <p className="eyebrow">DOCUMENT METADATA</p>
                <h2 id="details-heading">{selectedDetailsDoc.filename}</h2>
              </div>
              <button
                className="close-button"
                type="button"
                onClick={() => setSelectedDetailsDoc(null)}
                aria-label="Close document details"
              >
                ×
              </button>
            </div>
            <dl className="details-list">
              <div><dt>File type</dt><dd>{selectedDetailsDoc.file_type?.toUpperCase()}</dd></div>
              <div><dt>File size</dt><dd>{formatFileSize(selectedDetailsDoc.file_size)}</dd></div>
              <div><dt>Status</dt><dd>{renderStatusBadge(selectedDetailsDoc.status)}</dd></div>
              <div><dt>Uploaded</dt><dd>{formatDate(selectedDetailsDoc.created_at)}</dd></div>
              <div><dt>Last updated</dt><dd>{formatDate(selectedDetailsDoc.updated_at)}</dd></div>
              <div><dt>Document ID</dt><dd className="id-value">{selectedDetailsDoc.id}</dd></div>
            </dl>
            <div style={{ display: "flex", justifyContent: "flex-end", gap: "10px", marginTop: "18px" }}>
              <button
                type="button"
                className="button button-secondary"
                onClick={() => {
                  const doc = selectedDetailsDoc;
                  setSelectedDetailsDoc(null);
                  setViewingContentDoc(doc);
                }}
              >
                View Content
              </button>
              <button
                type="button"
                className="button button-primary"
                onClick={() => handleDownload(selectedDetailsDoc)}
              >
                Download Original
              </button>
            </div>
          </section>
        </div>
      )}

      {/* Extracted Content Viewer Modal */}
      {viewingContentDoc && (
        <ContentViewerModal
          document={viewingContentDoc}
          onClose={() => setViewingContentDoc(null)}
          onProcessRequested={(doc) => {
            setViewingContentDoc(null);
            handleProcessDocument(doc);
          }}
        />
      )}

      {/* Share Document Modal */}
      {sharingDoc && (
        <ShareModal
          document={sharingDoc}
          onClose={() => setSharingDoc(null)}
          onShareSuccess={() => {
            setNotice(`"${sharingDoc.filename}" shared successfully.`);
          }}
        />
      )}
    </div>
  );
}

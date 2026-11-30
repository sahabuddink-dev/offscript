import React, { useState } from "react";
import { getErrorMessage } from "../services/apiClient.js";
import { shareDocument } from "../services/documentService.js";

export default function ShareModal({ document, onClose, onShareSuccess }) {
  const [email, setEmail] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError("");
    setNotice("");

    if (!email.trim()) {
      setError("Please enter an email address.");
      return;
    }

    setLoading(true);
    try {
      await shareDocument(document.id, email.trim());
      setNotice(`Access granted to ${email.trim()}.`);
      setEmail("");
      if (onShareSuccess) onShareSuccess();
    } catch (err) {
      setError(getErrorMessage(err));
    } finally {
      setLoading(false);
    }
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
        className="details-panel"
        role="dialog"
        aria-modal="true"
        aria-labelledby="share-heading"
      >
        <div className="details-heading">
          <div>
            <p className="eyebrow">SHARE DOCUMENT</p>
            <h2 id="share-heading">{document.filename}</h2>
          </div>
          <button
            type="button"
            className="close-button"
            onClick={onClose}
            aria-label="Close share dialog"
          >
            ×
          </button>
        </div>

        <p className="subtitle" style={{ marginTop: "12px" }}>
          Grant another user read access to this document. They will be able to view, search, and download it.
        </p>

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
            <button type="button" onClick={() => setNotice("")} aria-label="Dismiss notice">
              ×
            </button>
          </div>
        )}

        <form onSubmit={handleSubmit} style={{ marginTop: "16px" }}>
          <div className="form-group">
            <label htmlFor="share-email">Colleague's registered email</label>
            <input
              id="share-email"
              type="email"
              className="input-text"
              required
              placeholder="colleague@company.com"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
            />
          </div>

          <div style={{ display: "flex", justifyContent: "flex-end", gap: "10px", marginTop: "18px" }}>
            <button type="button" className="button button-secondary" onClick={onClose}>
              Cancel
            </button>
            <button type="submit" className="button button-primary" disabled={loading}>
              {loading ? "Sharing…" : "Share Access"}
            </button>
          </div>
        </form>
      </section>
    </div>
  );
}

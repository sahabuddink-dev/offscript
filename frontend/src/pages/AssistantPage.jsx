import React, { useState } from "react";
import ContentViewerModal from "../components/ContentViewerModal.jsx";
import { getErrorMessage } from "../services/apiClient.js";
import { queryHybrid } from "../services/retrievalService.js";

const SUGGESTED_PROMPTS = [
  "Summarize key insights across the knowledge base",
  "What metrics and revenue figures were reported?",
  "List any risk factors or compliance items found in documents",
  "Compare findings across our uploaded files",
];

export default function AssistantPage() {
  const [messages, setMessages] = useState([
    {
      role: "assistant",
      content:
        "Hello! I am your OffScript AI Assistant. Ask any question about your documents, and I will search your knowledge base using dense and sparse hybrid retrieval with citations.",
      citations: [],
    },
  ]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [activeCitationDoc, setActiveCitationDoc] = useState(null);

  const handleSend = async (questionText) => {
    const q = (questionText || input).trim();
    if (!q || loading) return;

    setInput("");
    setError("");

    const newMessages = [...messages, { role: "user", content: q }];
    setMessages(newMessages);
    setLoading(true);

    try {
      // 1. Retrieve authoritative grounded context from hybrid retrieval API
      const retrievalResponse = await queryHybrid({
        query: q,
        topK: 5,
      });

      const retrievedChunks = retrievalResponse.results || [];

      // 2. Synthesize an evidence-backed answer using the authoritative retrieved chunks
      let answer = "";
      if (retrievedChunks.length === 0) {
        answer =
          "I searched your document library using hybrid retrieval (ChromaDB + PostgreSQL FTS), but couldn't find any relevant chunks for your query. Please make sure your documents have been processed and indexed, or try rephrasing your question.";
      } else {
        const topResult = retrievedChunks[0];
        answer = `Based on ${retrievedChunks.length} authoritative chunk${
          retrievedChunks.length === 1 ? "" : "s"
        } retrieved from "${topResult.document_filename || "your documents"}":\n\n${
          topResult.text
        }`;

        if (retrievedChunks.length > 1) {
          const additionalExcerpts = retrievedChunks
            .slice(1, 3)
            .map((c) => `• "${c.text.slice(0, 160).trim()}…" (${c.document_filename || "Document"})`)
            .join("\n");
          answer += `\n\nAdditional supporting evidence:\n${additionalExcerpts}`;
        }
      }

      setMessages([
        ...newMessages,
        {
          role: "assistant",
          content: answer,
          citations: retrievedChunks,
          latencies: retrievalResponse.latencies,
        },
      ]);
    } catch (err) {
      setError(getErrorMessage(err));
      setMessages([
        ...newMessages,
        {
          role: "assistant",
          content:
            "I encountered an error retrieving documents from the backend. Please ensure the API is running and your session is active.",
          citations: [],
        },
      ]);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="page-content assistant-container">
      <section className="page-heading">
        <div>
          <p className="eyebrow">ENTERPRISE RAG ASSISTANT</p>
          <h1>AI Document Assistant</h1>
          <p className="subtitle">
            Ask questions with direct source citations grounded in your authoritative PostgreSQL document chunks.
          </p>
        </div>
      </section>

      {/* Suggested Queries */}
      {messages.length <= 2 && (
        <div className="suggested-prompts-bar">
          <span className="suggested-label">Try asking:</span>
          {SUGGESTED_PROMPTS.map((prompt) => (
            <button
              key={prompt}
              type="button"
              className="prompt-chip"
              onClick={() => handleSend(prompt)}
              disabled={loading}
            >
              {prompt}
            </button>
          ))}
        </div>
      )}

      {/* Chat Messages Log */}
      <div className="chat-thread" aria-live="polite">
        {messages.map((msg, index) => (
          <div key={index} className={`chat-message ${msg.role === "user" ? "user-msg" : "assistant-msg"}`}>
            <div className="chat-avatar" aria-hidden="true">
              {msg.role === "user" ? "👤" : "⚡"}
            </div>
            <div className="chat-bubble">
              <div className="chat-text" style={{ whiteSpace: "pre-wrap" }}>
                {msg.content}
              </div>

              {/* Citations Drawer */}
              {msg.citations && msg.citations.length > 0 && (
                <div className="citations-box">
                  <div className="citations-title">
                    <span>Cited Sources ({msg.citations.length})</span>
                    {msg.latencies && (
                      <span className="citation-latency">
                        Retrieved in {msg.latencies.total_ms?.toFixed(1)} ms
                      </span>
                    )}
                  </div>
                  <div className="citations-grid">
                    {msg.citations.map((cite, cIdx) => (
                      <div key={cite.chunk_id || cIdx} className="citation-card">
                        <div className="citation-top">
                          <span className="citation-filename">
                            📄 {cite.document_filename || "Document"}
                          </span>
                          <span className="citation-page">
                            {cite.page_start ? `p. ${cite.page_start}` : "Text"}
                          </span>
                        </div>
                        <p className="citation-excerpt">"{cite.text.slice(0, 110)}…"</p>
                        <button
                          type="button"
                          className="citation-view-btn"
                          onClick={() => {
                            setActiveCitationDoc({
                              id: cite.doc_id,
                              filename: cite.document_filename || "Document",
                            });
                          }}
                        >
                          View Full Document Content →
                        </button>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          </div>
        ))}

        {loading && (
          <div className="chat-message assistant-msg">
            <div className="chat-avatar">⚡</div>
            <div className="chat-bubble">
              <div className="typing-indicator">
                <span />
                <span />
                <span />
              </div>
            </div>
          </div>
        )}
      </div>

      {error && (
        <div className="feedback feedback-error" role="alert" style={{ marginBottom: "16px" }}>
          <span>{error}</span>
          <button type="button" onClick={() => setError("")} aria-label="Dismiss error">
            ×
          </button>
        </div>
      )}

      {/* Input Bar */}
      <form
        onSubmit={(e) => {
          e.preventDefault();
          handleSend();
        }}
        className="chat-input-bar"
      >
        <input
          type="text"
          className="chat-input-field"
          placeholder="Ask a question about your documents…"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          disabled={loading}
          autoFocus
        />
        <button
          type="submit"
          className="button button-primary chat-send-btn"
          disabled={loading || !input.trim()}
        >
          {loading ? "Thinking…" : "Send"}
        </button>
      </form>

      {/* Modal for viewing citation document content */}
      {activeCitationDoc && (
        <ContentViewerModal
          document={activeCitationDoc}
          onClose={() => setActiveCitationDoc(null)}
        />
      )}
    </div>
  );
}

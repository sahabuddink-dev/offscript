import React, { useEffect, useRef, useState } from "react";
import CitationInspector from "../components/CitationInspector.jsx";
import ContentViewerModal from "../components/ContentViewerModal.jsx";
import MarkdownContent from "../components/MarkdownContent.jsx";
import { getErrorMessage } from "../services/apiClient.js";
import {
  createSession,
  deleteSession,
  getSession,
  listSessions,
  streamChatMessage,
} from "../services/chatService.js";
import { fetchDocuments } from "../services/documentService.js";

const SUGGESTED_PROMPTS = [
  "Summarize key insights across our knowledge base",
  "What revenue, profit, or metrics were reported?",
  "List any risk factors or compliance items found in documents",
  "Compare findings across our uploaded files",
];

export default function AssistantPage() {
  const [sessions, setSessions] = useState([]);
  const [activeSessionId, setActiveSessionId] = useState(null);
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [streamStatus, setStreamStatus] = useState(null);
  const [error, setError] = useState("");
  const [lastPrompt, setLastPrompt] = useState("");

  // Citation inspector and document viewer state
  const [activeCitation, setActiveCitation] = useState(null);
  const [activeModalDoc, setActiveModalDoc] = useState(null);

  // Document filter state
  const [availableDocs, setAvailableDocs] = useState([]);
  const [selectedDocId, setSelectedDocId] = useState("");

  // Sidebar toggle state (for responsive screens)
  const [sidebarOpen, setSidebarOpen] = useState(true);

  const abortControllerRef = useRef(null);
  const messagesEndRef = useRef(null);

  // Auto scroll to bottom
  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages, streamStatus]);

  // Load available documents for filtering
  useEffect(() => {
    fetchDocuments()
      .then((docs) => setAvailableDocs(docs || []))
      .catch((err) => console.warn("Failed to load documents for filter:", err));
  }, []);

  // Load sessions on mount
  useEffect(() => {
    loadSessions();
  }, []);

  const loadSessions = async () => {
    try {
      const items = await listSessions();
      setSessions(items);
      if (items.length > 0) {
        // Load first session by default if none active
        if (!activeSessionId) {
          selectSession(items[0].id);
        }
      } else {
        // Automatically create a new session
        handleNewChat();
      }
    } catch (err) {
      console.warn("Failed to load chat sessions:", err);
    }
  };

  const selectSession = async (sessionId) => {
    if (loading && abortControllerRef.current) {
      abortControllerRef.current.abort();
    }
    setActiveSessionId(sessionId);
    setError("");
    setActiveCitation(null);
    try {
      const sessionData = await getSession(sessionId);
      setMessages(sessionData.messages || []);
    } catch (err) {
      setError(getErrorMessage(err));
    }
  };

  const handleNewChat = async () => {
    if (loading && abortControllerRef.current) {
      abortControllerRef.current.abort();
    }
    setError("");
    try {
      const newSession = await createSession("New Conversation");
      setSessions((prev) => [newSession, ...prev]);
      setActiveSessionId(newSession.id);
      setMessages([]);
      setActiveCitation(null);
    } catch (err) {
      setError(getErrorMessage(err));
    }
  };

  const handleDeleteSession = async (e, sessionId) => {
    e.stopPropagation();
    if (!window.confirm("Are you sure you want to delete this conversation?")) return;

    try {
      await deleteSession(sessionId);
      const remaining = sessions.filter((s) => s.id !== sessionId);
      setSessions(remaining);
      if (activeSessionId === sessionId) {
        if (remaining.length > 0) {
          selectSession(remaining[0].id);
        } else {
          handleNewChat();
        }
      }
    } catch (err) {
      setError(getErrorMessage(err));
    }
  };

  const handleStopStream = () => {
    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
      abortControllerRef.current = null;
    }
    setLoading(false);
    setStreamStatus(null);
  };

  const handleSend = async (questionText) => {
    const q = (questionText || input).trim();
    if (!q || loading) return;

    if (!activeSessionId) {
      try {
        const created = await createSession(q.slice(0, 50));
        setActiveSessionId(created.id);
        setSessions((prev) => [created, ...prev]);
      } catch (err) {
        setError(getErrorMessage(err));
        return;
      }
    }

    setInput("");
    setError("");
    setLastPrompt(q);
    setLoading(true);
    setStreamStatus({ stage: "starting", message: "Connecting to grounded pipeline..." });

    // 1. Optimistically append user message & placeholder assistant response
    const userMsg = {
      role: "user",
      content: q,
      created_at: new Date().toISOString(),
    };

    const assistantPlaceholder = {
      role: "assistant",
      content: "",
      citations: [],
      verification_status: null,
      latencies: null,
      streaming: true,
    };

    setMessages((prev) => [...prev, userMsg, assistantPlaceholder]);

    // Setup AbortController
    const abortController = new AbortController();
    abortControllerRef.current = abortController;

    const docFilters = selectedDocId ? [selectedDocId] : null;

    let accumulatedText = "";
    let receivedCitations = [];
    let receivedStatus = null;

    try {
      await streamChatMessage({
        sessionId: activeSessionId,
        content: q,
        documentIds: docFilters,
        topK: 5,
        signal: abortController.signal,
        onStatus: (statusObj) => {
          setStreamStatus(statusObj);
        },
        onDelta: (tokenText) => {
          accumulatedText += tokenText;
          setMessages((prev) => {
            const copy = [...prev];
            const last = copy[copy.length - 1];
            if (last && last.role === "assistant") {
              last.content = accumulatedText;
            }
            return copy;
          });
        },
        onCitations: (citeObj) => {
          receivedCitations = citeObj.citations || [];
          receivedStatus = citeObj.status;
          setMessages((prev) => {
            const copy = [...prev];
            const last = copy[copy.length - 1];
            if (last && last.role === "assistant") {
              last.citations = receivedCitations;
              last.verification_status = receivedStatus;
            }
            return copy;
          });
        },
        onDone: (doneObj) => {
          setMessages((prev) => {
            const copy = [...prev];
            const last = copy[copy.length - 1];
            if (last && last.role === "assistant") {
              last.streaming = false;
              last.latencies = doneObj.latencies;
              if (doneObj.retrieval_query) {
                last.retrieval_query = doneObj.retrieval_query;
              }
              if (doneObj.original_query !== undefined) {
                last.original_query = doneObj.original_query;
              }
              if (doneObj.rewritten_query !== undefined) {
                last.rewritten_query = doneObj.rewritten_query;
              }
              if (doneObj.degraded_mode) {
                last.degraded_mode = true;
              }
            }
            return copy;
          });
          // Update session title in list if it was a new conversation
          setSessions((prev) =>
            prev.map((s) =>
              s.id === activeSessionId && (s.title === "New Conversation" || !s.title)
                ? { ...s, title: q.slice(0, 50) }
                : s,
            ),
          );
        },
        onError: (streamErr) => {
          if (streamErr.name !== "AbortError") {
            setError(streamErr.message || "Streaming failed.");
          }
        },
      });
    } catch (err) {
      if (err.name !== "AbortError") {
        setError(getErrorMessage(err));
        setMessages((prev) => {
          const copy = [...prev];
          const last = copy[copy.length - 1];
          if (last && last.role === "assistant" && !last.content) {
            last.content =
              "⚠️ Failed to receive response from backend assistant. Please verify the server is running and retry.";
            last.streaming = false;
          }
          return copy;
        });
      }
    } finally {
      setLoading(false);
      setStreamStatus(null);
      abortControllerRef.current = null;
    }
  };

  const handleSelectCitation = (citationIndex, msgCitations) => {
    if (!msgCitations || msgCitations.length === 0) return;
    const found =
      msgCitations.find((c) => c.index === citationIndex) ||
      msgCitations[citationIndex - 1] ||
      msgCitations[0];
    if (found) {
      setActiveCitation(found);
    }
  };

  return (
    <div className="page-content assistant-full-layout">
      {/* Sidebar: Conversation Sessions */}
      <aside className={`assistant-sidebar ${sidebarOpen ? "open" : "collapsed"}`}>
        <div className="sidebar-top">
          <button
            type="button"
            className="button button-primary new-chat-btn"
            onClick={handleNewChat}
          >
            <span>+</span> New Conversation
          </button>
        </div>

        <div className="sidebar-session-list">
          <div className="sidebar-section-label">Past Conversations</div>
          {sessions.length === 0 ? (
            <div className="no-sessions-hint">No past conversations</div>
          ) : (
            sessions.map((s) => (
              <div
                key={s.id}
                className={`session-nav-item ${s.id === activeSessionId ? "active" : ""}`}
                onClick={() => selectSession(s.id)}
              >
                <div className="session-nav-info">
                  <span className="session-nav-title">{s.title || "Untitled Chat"}</span>
                  <span className="session-nav-date">
                    {s.created_at ? new Date(s.created_at).toLocaleDateString() : ""}
                  </span>
                </div>
                <button
                  type="button"
                  className="session-delete-btn"
                  title="Delete conversation"
                  onClick={(e) => handleDeleteSession(e, s.id)}
                >
                  🗑️
                </button>
              </div>
            ))
          )}
        </div>
      </aside>

      {/* Main Chat Workspace */}
      <main className="assistant-main-workspace">
        {/* Workspace Top Header */}
        <section className="assistant-header-bar">
          <div className="header-bar-left">
            <button
              type="button"
              className="sidebar-toggle-btn"
              onClick={() => setSidebarOpen((prev) => !prev)}
              title={sidebarOpen ? "Collapse sidebar" : "Expand sidebar"}
            >
              ☰
            </button>
            <div>
              <p className="eyebrow">ENTERPRISE RAG ASSISTANT • GEMINI + POSTGRESQL + CHROMADB</p>
              <h1 className="assistant-title">AI Knowledge Assistant</h1>
            </div>
          </div>

          {/* Document Scope Filter */}
          <div className="assistant-header-right">
            <label className="doc-filter-label" htmlFor="doc-filter-select">
              Document Scope:
            </label>
            <select
              id="doc-filter-select"
              className="input-select doc-filter-dropdown"
              value={selectedDocId}
              onChange={(e) => setSelectedDocId(e.target.value)}
              disabled={loading}
            >
              <option value="">All Accessible Documents</option>
              {availableDocs.map((doc) => (
                <option key={doc.id} value={doc.id}>
                  📄 {doc.filename}
                </option>
              ))}
            </select>
          </div>
        </section>

        {/* Suggested Queries Bar */}
        {messages.length === 0 && (
          <div className="suggested-prompts-bar">
            <span className="suggested-label">Suggested Queries:</span>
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

        {/* Live Chat Message Feed */}
        <div className="chat-thread" aria-live="polite">
          {messages.length === 0 ? (
            <div className="chat-empty-state">
              <div className="empty-state-icon">⚡</div>
              <h3>Grounded Enterprise RAG Assistant</h3>
              <p>
                Ask questions against your uploaded documents. Every answer is strictly synthesized
                from retrieved PostgreSQL chunks and verified with source citations.
              </p>
            </div>
          ) : (
            messages.map((msg, index) => {
              const isAssistant = msg.role === "assistant";
              return (
                <div
                  key={msg.id || index}
                  className={`chat-message ${isAssistant ? "assistant-msg" : "user-msg"}`}
                >
                  <div className="chat-avatar" aria-hidden="true">
                    {isAssistant ? "⚡" : "👤"}
                  </div>

                  <div className="chat-bubble">
                    {/* Assistant Message Content with Markdown & Inline Citations */}
                    {isAssistant ? (
                      <div>
                        {(msg.degraded_mode || msg.verification_status === "degraded" || msg.token_usage?.degraded_mode) && (
                          <div className="feedback feedback-error" role="alert" style={{ marginBottom: "10px" }}>
                            <span>⚠️ Degraded Mode: LLM generation failed; showing explicit error notice rather than unverified output.</span>
                          </div>
                        )}
                        <MarkdownContent
                          content={msg.content}
                          onSelectCitation={(citeIdx) => handleSelectCitation(citeIdx, msg.citations)}
                        />
                        {(msg.retrieval_query || msg.original_query || msg.token_usage?.original_query) && (() => {
                          const origQ = msg.original_query || msg.token_usage?.original_query || msg.retrieval_query;
                          const rewQ = msg.rewritten_query ?? msg.token_usage?.rewritten_query ?? (msg.retrieval_query && msg.retrieval_query !== origQ ? msg.retrieval_query : null);
                          return (
                            <div className="query-debug-line" style={{ marginTop: "8px", fontSize: "12px", color: "#6e7a72" }}>
                              <span><strong>Original query:</strong> <code>{origQ}</code></span>
                              {" • "}
                              <span>
                                <strong>Rewritten query:</strong>{" "}
                                <code>{rewQ || "(unchanged)"}</code>
                              </span>
                            </div>
                          );
                        })()}

                        {msg.streaming && (
                          <div className="live-stream-status">
                            <span className="pulse-dot" />
                            <span>
                              {streamStatus?.stage === "retrieving"
                                ? "Searching knowledge base..."
                                : streamStatus?.stage === "generating"
                                  ? "Synthesizing verified response..."
                                  : "Streaming..."}
                            </span>
                          </div>
                        )}

                        {/* Citations Grid */}
                        {msg.citations && msg.citations.length > 0 && (
                          <div className="citations-box">
                            <div className="citations-title">
                              <span>Cited Sources ({msg.citations.length})</span>
                              {msg.latencies && (
                                <span className="citation-latency">
                                  Retrieval: {msg.latencies.retrieval_ms?.toFixed(0)}ms • Total:{" "}
                                  {msg.latencies.total_ms?.toFixed(0)}ms
                                </span>
                              )}
                            </div>

                            <div className="citations-grid">
                              {msg.citations.map((cite, cIdx) => (
                                <div
                                  key={cite.chunk_id || cIdx}
                                  className="citation-card"
                                  onClick={() => setActiveCitation(cite)}
                                  role="button"
                                  tabIndex={0}
                                  title="Click to inspect source chunk evidence"
                                >
                                  <div className="citation-top">
                                    <span className="citation-pill-badge">[S{cite.citation_index ?? cite.index ?? cIdx + 1}]</span>
                                    <span className="citation-filename" title={cite.document_filename}>
                                      📄 {cite.document_filename || "Document"}
                                    </span>
                                    <span className="citation-page">
                                      {cite.page_start ? `p. ${cite.page_start}` : cite.content_type || "chunk"}
                                    </span>
                                  </div>
                                  <p className="citation-excerpt">
                                    "{(cite.evidence_snippet || cite.snippet || cite.text || "…").slice(0, 140)}"
                                  </p>
                                  <div className="citation-card-footer">
                                    <span className="inspect-link">Inspect Evidence →</span>
                                  </div>
                                </div>
                              ))}
                            </div>
                          </div>
                        )}
                      </div>
                    ) : (
                      <div className="chat-text">{msg.content}</div>
                    )}
                  </div>
                </div>
              );
            })
          )}

          {/* Typing / Retrieval indicator while waiting for first token */}
          {loading && !messages[messages.length - 1]?.content && (
            <div className="chat-message assistant-msg">
              <div className="chat-avatar">⚡</div>
              <div className="chat-bubble">
                <div className="stream-loading-row">
                  <div className="typing-indicator">
                    <span />
                    <span />
                    <span />
                  </div>
                  <span className="stream-loading-msg">
                    {streamStatus?.message || "Retrieving evidence from knowledge base..."}
                  </span>
                </div>
              </div>
            </div>
          )}

          <div ref={messagesEndRef} />
        </div>

        {/* Error Notification Bar with Retry Action */}
        {error && (
          <div className="feedback feedback-error assistant-error-alert" role="alert">
            <span className="error-text">⚠️ {error}</span>
            <div className="error-actions">
              {lastPrompt && (
                <button
                  type="button"
                  className="retry-btn"
                  onClick={() => handleSend(lastPrompt)}
                  disabled={loading}
                >
                  Retry
                </button>
              )}
              <button
                type="button"
                className="dismiss-btn"
                onClick={() => setError("")}
                aria-label="Dismiss error"
              >
                ×
              </button>
            </div>
          </div>
        )}

        {/* Query Input Bar */}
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
            placeholder={
              selectedDocId
                ? "Ask a question scoped to the selected document…"
                : "Ask anything about your documents with verified source citations…"
            }
            value={input}
            onChange={(e) => setInput(e.target.value)}
            disabled={loading}
            autoFocus
          />

          {loading ? (
            <button
              type="button"
              className="button button-secondary chat-stop-btn"
              onClick={handleStopStream}
              title="Stop generating"
            >
              ⏹ Stop
            </button>
          ) : (
            <button
              type="submit"
              className="button button-primary chat-send-btn"
              disabled={loading || !input.trim()}
            >
              Send
            </button>
          )}
        </form>
      </main>

      {/* Slide-out Citation Inspector Drawer */}
      {activeCitation && (
        <CitationInspector
          citation={activeCitation}
          onClose={() => setActiveCitation(null)}
          onViewDocument={(docId, filename) => {
            setActiveModalDoc({ id: docId, filename });
          }}
        />
      )}

      {/* Full Document Structured Content Viewer Modal */}
      {activeModalDoc && (
        <ContentViewerModal
          document={activeModalDoc}
          onClose={() => setActiveModalDoc(null)}
        />
      )}
    </div>
  );
}

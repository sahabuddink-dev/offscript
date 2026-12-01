import apiClient, { BASE_URL, ensureFreshAccessToken } from "./apiClient.js";

/**
 * List chat sessions belonging exclusively to the authenticated user.
 */
export async function listSessions() {
  const response = await apiClient.get("/api/chat/sessions");
  return response.data?.sessions || [];
}

/**
 * Create a new chat session.
 */
export async function createSession(title = "New Conversation") {
  const response = await apiClient.post("/api/chat/sessions", { title });
  return response.data;
}

/**
 * Fetch a session and its complete message history.
 */
export async function getSession(sessionId) {
  const response = await apiClient.get(`/api/chat/sessions/${sessionId}`);
  return response.data;
}

/**
 * Delete a chat session.
 */
export async function deleteSession(sessionId) {
  await apiClient.delete(`/api/chat/sessions/${sessionId}`);
}

/**
 * Non-streaming message post: runs retrieval -> generation -> citation verification -> saves.
 */
export async function postChatMessage(sessionId, { content, document_ids = null, top_k = 5 }) {
  const response = await apiClient.post(`/api/chat/sessions/${sessionId}/messages`, {
    content,
    document_ids,
    top_k,
  });
  return response.data;
}

/**
 * Real-time SSE streaming of assistant tokens and citations.
 *
 * Calls callbacks:
 * - onStatus({ stage, message, candidate_count })
 * - onDelta(tokenText)
 * - onCitations({ citations, status })
 * - onDone({ message_id, latencies })
 * - onError(error)
 */
export async function streamChatMessage({
  sessionId,
  content,
  documentIds = null,
  topK = 5,
  onStatus,
  onDelta,
  onCitations,
  onDone,
  onError,
  signal,
}) {
  const token = await ensureFreshAccessToken();
  const headers = {
    "Content-Type": "application/json",
  };
  if (token) {
    headers.Authorization = `Bearer ${token}`;
  }

  const response = await fetch(`${BASE_URL}/api/chat/sessions/${sessionId}/messages/stream`, {
    method: "POST",
    headers,
    body: JSON.stringify({
      content,
      document_ids: documentIds,
      top_k: topK,
    }),
    signal,
  });

  if (!response.ok) {
    let errorDetail = `Request failed (${response.status})`;
    try {
      const errJson = await response.json();
      if (errJson.detail) {
        errorDetail = typeof errJson.detail === "string" ? errJson.detail : JSON.stringify(errJson.detail);
      }
    } catch {
      // ignore
    }
    const err = new Error(errorDetail);
    if (onError) onError(err);
    throw err;
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const blocks = buffer.split("\n\n");
      buffer = blocks.pop() || "";

      for (const block of blocks) {
        if (!block.trim()) continue;
        const lines = block.split("\n");
        let eventType = "message";
        let dataStr = "";

        for (const line of lines) {
          if (line.startsWith("event: ")) {
            eventType = line.slice(7).trim();
          } else if (line.startsWith("data: ")) {
            dataStr = line.slice(6);
          }
        }

        if (!dataStr) continue;

        try {
          const parsed = JSON.parse(dataStr);
          if (eventType === "status" && onStatus) {
            onStatus(parsed);
          } else if (eventType === "delta" && onDelta) {
            onDelta(parsed.text);
          } else if (eventType === "citations" && onCitations) {
            onCitations(parsed);
          } else if (eventType === "done" && onDone) {
            onDone(parsed);
          } else if (eventType === "error" && onError) {
            onError(new Error(parsed.message || "Streaming failed"));
          }
        } catch (e) {
          console.warn("Error parsing SSE event:", e, dataStr);
        }
      }
    }
  } catch (streamErr) {
    if (streamErr.name === "AbortError") {
      return; // cancelled by user
    }
    if (onError) onError(streamErr);
    throw streamErr;
  }
}

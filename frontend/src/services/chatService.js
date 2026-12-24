import apiClient from "./apiClient.js";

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
 * Post a chat message: runs retrieval -> generation -> citation verification -> saves.
 */
export async function postChatMessage(sessionId, { content, document_ids = null, top_k = 5 }) {
  const response = await apiClient.post(`/api/chat/sessions/${sessionId}/messages`, {
    content,
    document_ids,
    top_k,
  });
  return response.data;
}

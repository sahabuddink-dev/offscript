import apiClient from "./apiClient.js";

export async function queryHybrid({ query, documentIds = null, topK = 5 }) {
  const payload = {
    query: query.trim(),
    top_k: topK,
  };

  if (documentIds && documentIds.length > 0) {
    payload.document_ids = documentIds;
  }

  const { data } = await apiClient.post("/api/retrieval/query", payload);
  return data;
}

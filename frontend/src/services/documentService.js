import apiClient from "./apiClient.js";

export async function fetchDocuments() {
  const { data } = await apiClient.get("/api/documents/");
  return data.documents || [];
}

export async function getDocument(documentId) {
  const { data } = await apiClient.get(`/api/documents/${documentId}`);
  return data;
}

export async function uploadDocument(file) {
  const formData = new FormData();
  formData.append("file", file);
  const { data } = await apiClient.post("/api/documents/upload", formData);
  return data;
}

export async function deleteDocument(documentId) {
  const { data } = await apiClient.delete(`/api/documents/${documentId}`);
  return data;
}

export async function downloadDocument(documentId, filename) {
  const response = await apiClient.get(`/api/documents/${documentId}/download`, {
    responseType: "blob",
  });

  const blob = new Blob([response.data], {
    type: response.headers["content-type"] || "application/octet-stream",
  });
  const downloadUrl = window.URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = downloadUrl;
  link.setAttribute("download", filename || "document");
  document.body.appendChild(link);
  link.click();
  link.remove();
  window.URL.revokeObjectURL(downloadUrl);
}

export async function processDocument(documentId) {
  const { data } = await apiClient.post(`/api/documents/${documentId}/process`);
  return data;
}

export async function getProcessingStatus(documentId) {
  const { data } = await apiClient.get(`/api/documents/${documentId}/processing`);
  return data;
}

export async function getExtractedContent(documentId) {
  const { data } = await apiClient.get(`/api/documents/${documentId}/content`);
  return data;
}

export async function shareDocument(documentId, sharedWithEmail) {
  const { data } = await apiClient.post(`/api/documents/${documentId}/share`, {
    shared_with_email: sharedWithEmail.trim().toLowerCase(),
  });
  return data;
}

const configuredApiBase = import.meta.env?.VITE_API_BASE_URL;

export const API_BASE_URL = (configuredApiBase || "/api").replace(/\/+$/, "");

export function documentPdfUrl(documentId, apiBaseUrl = API_BASE_URL) {
  if (documentId == null || !String(documentId)) return "";
  const base = String(apiBaseUrl || "/api").replace(/\/+$/, "");
  return `${base}/documents/${encodeURIComponent(documentId)}/pdf`;
}

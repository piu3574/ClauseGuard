const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || "/api").replace(/\/+$/, "");

export class ApiError extends Error {
  constructor(message, status = 0) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

async function request(path, options = {}, timeoutMs = 45000) {
  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), timeoutMs);

  try {
    const response = await fetch(`${API_BASE_URL}${path}`, {
      ...options,
      signal: controller.signal,
    });
    const text = await response.text();
    let payload;

    if (text) {
      try {
        payload = JSON.parse(text);
      } catch {
        payload = undefined;
      }
    }

    if (!response.ok) {
      const detail = typeof payload?.detail === "string" ? payload.detail : "The request was rejected.";
      if (response.status === 504 && detail) {
        throw new ApiError(detail, response.status);
      }
      if (response.status >= 500) {
        throw new ApiError(`The server could not complete the request (${response.status}).`, response.status);
      }
      throw new ApiError(detail, response.status);
    }

    if (!payload) {
      throw new ApiError("The server returned an unreadable response.", response.status);
    }
    return payload;
  } catch (error) {
    if (error instanceof ApiError) throw error;
    if (error.name === "AbortError") {
      throw new ApiError("The request timed out. Check backend stage logs; if no request-received entry appears, check the browser-to-backend connection.");
    }
    throw new ApiError("Could not reach ClauseGuard. Check that the backend is running.");
  } finally {
    window.clearTimeout(timeout);
  }
}

export const api = {
  health: () => request("/health", {}, 10000),
  listDocuments: () => request("/documents"),
  getDocument: (id) => request(`/documents/${encodeURIComponent(id)}`),
  uploadDocument: (kind, file) => {
    const form = new FormData();
    form.append("file", file);
    return request(`/documents/${kind}`, { method: "POST", body: form }, 120000);
  },
  processDocument: (id) => request(`/documents/${encodeURIComponent(id)}/process`, { method: "POST" }, 120000),
  analyze: (body) => request("/analyses", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  }, 120000),
  listPolicyAnalyses: () => request("/policy-analyses"),
  getPolicyAnalysis: (id) => request(`/policy-analyses/${encodeURIComponent(id)}`, {}, 60000),
  createPolicyAnalysis: (body) => request("/policy-analyses", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  }, 270000),
  queuePolicyAnalysis: (body) => request("/policy-analyses/jobs", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  }, 30000),
};

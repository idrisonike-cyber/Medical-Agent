// Tiny fetch wrapper around the FastAPI backend. Paths are relative so the Vite
// dev proxy (see vite.config.js) forwards them to :8000.

async function req(path, options = {}) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      detail = (await res.json()).detail || detail;
    } catch {
      /* non-JSON error body */
    }
    throw new Error(`${res.status}: ${detail}`);
  }
  return res.json();
}

export const api = {
  patients: () => req("/api/patients"),
  insight: (patient_ref, audience) =>
    req("/api/insights", {
      method: "POST",
      body: JSON.stringify({ patient_ref, audience }),
    }),
  submitReview: (patient_ref, audience, force_review = true) =>
    req("/api/reviews", {
      method: "POST",
      body: JSON.stringify({ patient_ref, audience, force_review }),
    }),
  pendingReviews: () => req("/api/reviews/pending"),
  reviewDetail: (id) => req(`/api/reviews/${id}`),
  decide: (id, decision) =>
    req(`/api/reviews/${id}/decision`, {
      method: "POST",
      body: JSON.stringify(decision),
    }),
  evalReport: () => req("/api/eval/report"),
  traces: () => req("/api/traces"),
  traceDetail: (id) => req(`/api/traces/${id}`),
};

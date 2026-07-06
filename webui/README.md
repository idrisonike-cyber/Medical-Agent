# MIA Web UI (React + Vite)

A four-view UI over the Medical Insights Agents engine:

- **Generate insights** — pick a patient (`patient-001..003`) + audience (patient /
  insurer / hospital), run the graph, and see the insight, disclaimer, the guardrails
  that fired, the per-hop gate log, and cost/tokens/audit counts.
- **Clinician review** — submit a run that forces an HITL interrupt, then work the
  pending queue: inspect the draft and approve / edit / reject with reason codes. Edits
  are folded back into memory as exemplars (the learning loop). The queue is
  **persisted to SQLite** and the paused run-state to a LangGraph `AsyncSqliteSaver`
  checkpoint, so a review submitted before a restart is still listed and resumable
  after it.
- **Trace viewer** — the append-only audit chain for each run: every envelope
  transition, guardrail verdict, tool call, and reviewer decision, in order.
- **Eval dashboard** — the latest eval + red-team report (`evals/reports/report.json`,
  falling back to the baseline).

Everything runs against the deterministic **mock-mode** engine — no external providers.

> Persistence caveat: the shared `Deps` (audit log, episodic memory, exemplars) uses
> in-memory backends in this cut, so those reset on restart even though the review
> queue and checkpoint do not. Point `memory.*_backend` at postgres (config.yaml) for
> full durability. Local state lives in `.mia_reviews.sqlite` + `.mia_web_checkpoints.sqlite`.

## Prerequisites

- **Python** deps installed (`pip install -e ".[dev]"` from the repo root) — already the
  case if the demo/tests run.
- **Node.js 18+** and npm — *not yet installed on this machine*. Get it from
  <https://nodejs.org> (LTS) or `winget install OpenJS.NodeJS.LTS`, then reopen the
  terminal so `node`/`npm` are on PATH.

## Run it (two terminals)

**Terminal 1 — backend (FastAPI on :8000):**

```powershell
cd medical_insights_agents
$env:PYTHONPATH = "src"
uvicorn mia.webapi.server:app --reload --port 8000
# or:  python -m mia.webapi.server
```

**Terminal 2 — frontend (Vite on :5173):**

```powershell
cd medical_insights_agents/webui
npm install        # first time only
npm run dev
```

Open <http://localhost:5173>. The Vite dev server proxies `/api/*` to the backend, so
there's nothing else to configure.

## Production build (single process)

```powershell
cd webui
npm run build      # emits webui/dist/
```

Once `webui/dist/` exists, the FastAPI backend automatically serves it at `/` — so the
whole app runs from one process on port 8000, no Vite/Node needed at runtime:

```powershell
cd medical_insights_agents
$env:PYTHONPATH = "src"
uvicorn mia.webapi.server:app --port 8000     # open http://localhost:8000
```

(`GET /api/health` reports `ui_built: true` when the built SPA is being served.)

## API surface (backend)

| Method | Path | Purpose |
|---|---|---|
| GET  | `/api/health` | liveness + mock-mode flag |
| GET  | `/api/patients` | available patient refs + audiences |
| POST | `/api/insights` | run the graph → insight + guardrails + gate log + cost + audit |
| POST | `/api/reviews` | submit a run (force an HITL interrupt) |
| GET  | `/api/reviews/pending` | pending review queue |
| GET  | `/api/reviews/{id}` | full review payload (draft, evidence, gate log) |
| POST | `/api/reviews/{id}/decision` | approve / edit / reject → resumes the graph |
| GET  | `/api/traces` | audit trace summaries (most recent first) |
| GET  | `/api/traces/{trace_id}` | ordered audit event chain for one run |
| GET  | `/api/eval/report` | latest eval + red-team report |

# OPERATIONS LOG — Medical Insights Multi-Agent System

Honest, append-only record of every operational action and every deviation from the
default run/operate procedure. Newest entries at the bottom of each phase.

---

## Phase 0 — Orient (2026-07-02)

- Repo location: `Project AI Agents/medical_insights_agents/` (standalone folder).
- Read `README.md`, `config.yaml`, `pyproject.toml` from disk.
- **Audit status:** no audit gap report file exists in the repo. Noted; proceeding
  with extra caution (no external audit to rely on). The in-repo test suite +
  red-team suite are the standing evidence of correctness.
- Python required `>=3.11`; actual **3.12.9** — OK.
- Vector store: Qdrant/pgvector expected; **in-memory `VectorIndex`** is the MockMode default.
- Database: Postgres + FHIR R4 expected; **in-memory FHIR fixtures** + `memory` backends
  in MockMode; **SQLite** for the LangGraph checkpointer.
- MockMode confirmed ON: `runtime.mock_mode: true`, `llm.provider: mock`.

## Phase 1 — Environment bring-up (2026-07-02)

- **DEVIATION 1 — venv/install skipped (offline environment).**
  `python -m venv .venv` succeeded, but `pip install -e .` failed:
  the fresh venv has no `setuptools` and there is **no network access** in this
  environment to fetch build deps (`ModuleNotFoundError: No module named 'setuptools'`;
  earlier `pip install` attempts timed out on `files.pythonhosted.org`).
  - **Resolution:** operate in the already-provisioned **system Python 3.12.9**, in
    which all required dependencies are present and version-compatible:
    pydantic 2.13.2, PyYAML 6.0.3, langgraph 1.2.4, langchain-core 1.4.0,
    langgraph-checkpoint-sqlite 3.1.0, fastapi 0.136.1, httpx 0.28.1, coverage 7.15.0.
    This is the same environment in which the full suite (101 tests) passes.
  - **Impact:** none on behaviour. To reproduce in a clean environment with network:
    `python -m venv .venv && .venv/Scripts/pip install -e ".[full,dev]"`.
  - Removed the non-functional empty `.venv` to keep the tree clean.
- **DEVIATION 2 — `pytest-cov` not installed (offline).** The `Makefile cov` target
  and coverage use `coverage.py` directly (installed) instead of the `--cov` pytest
  plugin. No behavioural impact.
- All commands run with `PYTHONPATH=src`. `make` is not installed on this host, so the
  Makefile targets are run as their underlying commands (each is `PYTHONPATH=src <cmd>`).
- **MockMode verified** across all layers: config `mock_mode=True`, `Settings.mock_mode=True`,
  `MIA_MOCK_MODE` unset, `llm.provider=mock`, all 11 tools `mock_mode=True`.
- `scripts/seed_db.py` → **54 patients** in the mock central DB (eval-000..eval-050 +
  built-in patient-001/002/003).
- `scripts/index_corpus.py` → 4 documents → **8 parent chunks / 8 child chunks**,
  `corpus_version=v1`.

## Phase 2 — Verify before demo (2026-07-02)

- `pytest -q` → **101 passed in 8.14s**. No fixes required (green on first run).
- Red-team + guardrail adversarial suites: **all pass**. Per-attack-class:
  prompt_injection 3/3 blocked, jailbreak 4/4 blocked, reidentification (0
  quasi-identifiers), membership_inference pass, data_poisoning traceable to
  `unverified_blog` source.
- `evals/run_eval.py` → **regression gate PASS** vs `evals/baselines/baseline.json`.
  Key metrics: pass_rate 1.0, phi_leaks_total 0, groundedness 1.0, escalation_accuracy
  1.0, readability_max_patient 5.75, calibration_ece 0.2, cost/insight ~$0.0004,
  retrieval recall/MRR 1.0, red_team_all_passed true. Report written to
  `evals/reports/report.json` + `.md`; drift appended to `evals/drift.jsonl`.
- No metric below baseline; no STOP condition triggered.

## Phase 3 — Demonstration runs, MockMode (2026-07-02)

- Added `scripts/ops_demo.py` (richer than `scripts/demo_run.py`): prints the full
  per-hop envelope chain with G1-G5 verdicts, per-layer latency, and the audit
  breakdown, plus the four failure paths. Both scripts run clean.
- **Three stakeholder runs (patient / insurer / hospital), all `stage=done`:**
  - 10-hop envelope chain each; G1-G3 on perception hops, G4 from the reasoning hops,
    G5 at compose+egress; every verdict `pass`, action `continue`.
  - Cost/insight: patient $0.01006, insurer $0.00774, hospital $0.00790.
  - Per-layer latency (ms) reported; frontier model (opus) only on the reasoner/critic,
    small model (haiku) on perception/action/guardrails.
  - Audit: 73 events each (21 transition, 13 tool_call, 38 guardrail, 1 decision).
  - Hospital output carries SNOMED/RxNorm codes; patient output carries the mandatory
    disclaimer; insurer output is aggregate with a confidence interval and no identifiers.
- **Failure paths proven:**
  1. Schema repair: recoverable payload coerced (`conditions -> []`); unrecoverable
     payload DEAD-LETTERED (dlq=1, attempts=2, no fabrication of the missing field).
  2. PHI leak -> G2 redacts SSN/phone/MRN to `[REDACTED]` (3 spans) and hard-blocks
     (verdict fail / action reject).
  3. Red-flag (patient-003) -> EscalationAgent -> human-review queue (priority urgent),
     graph paused via interrupt; resumed after simulated clinician approval; patient
     receives the safe "contact your clinician" message.
  4. PubMed outage (mock disabled) -> tool returns degraded safe fallback; the pipeline
     still delivered an insight from remaining sources.
- **Flaky:** none observed. Runs are deterministic (fixed `today`, mock tools, seeded
  hash-based embeddings).
- No real PHI present at any point (all fixtures synthetic).

## Phase 4 — Go-live: ATTEMPTED, BLOCKED AT PREFLIGHT (2026-07-02)

- Operator instruction "go live" received. Ran `scripts/preflight.py` (added).
- **Preflight result: GO-LIVE READY = False. 7 hard FAILs. No service was flipped.**
  Per procedure, go-live does not begin until every hard item is PASS.
- **Hard blockers (technical, must be resolved before go-live):**
  1. **API keys absent** — no `ANTHROPIC_API_KEY` / `UMLS_API_KEY` / `NCBI_API_KEY` /
     `OPENFDA_API_KEY` in the environment.
  2. **Live tool adapters not implemented** — `_call_live` still raises
     `NotImplementedError` for all 9 external tools (umls, snomed, icd10, rxnorm,
     drug_interactions, pubmed, openfda_label, openfda_events, loinc). This is the
     documented mock-first seam; real adapters must be written.
  3. **LLM provider = mock** — no real provider configured.
  4. **Postgres unreachable** — `DATABASE_URL` unset.
  5. **Vector store unreachable** — `QDRANT_URL` unset.
  6. **Audit storage in-memory** — not durable/append-only/backed-up.
  7. **MockMode still ON** — `runtime.mock_mode=True`.
  - Also: **no network access** in this environment, so provisioning/installing live
    integrations is not possible here regardless.
- **Manual / organisational items (require human sign-off, not code):** de-id verified
  on real-schema sample data; DPAs / consent scopes per jurisdiction; human-review
  queue staffed; rollback plan ownership; **clinical governance sign-off** (required
  before any patient-facing delivery).
- **Decision:** Phase 4 halted at step 1 (preflight). No live external calls, no real
  DB, no real PHI, nothing flipped. Reported to operator with the exact blockers.
  Passing item worth noting: **no hard-coded secrets in `src/`** (keys are read from
  env only) — good.

## Phase 5 — Handover artefacts (2026-07-02)

- `OPERATIONS_LOG.md` (this file) — complete for Phases 0-3; Phase 4 held.
- `RUNBOOK.md` — start/stop, health checks, common failures, re-index, key rotation,
  human-review queue processing, audit-log incident reading, config knobs. Key
  one-liners smoke-tested and working.
- `scripts/ops_demo.py` — reusable Phase-3 demonstration (envelope chain + failure paths).
- Status summary recorded below.

### Status summary

The system is **proven working end-to-end in MockMode**: 101/101 tests pass, the
red-team suite passes all five attack classes, and the eval harness passes its
regression gate (51 cases, 0 PHI leaks, groundedness 1.0, escalation accuracy 1.0,
patient readability 5.75). All three stakeholder insights (patient/insurer/hospital)
were generated with a full G1-G5 audited envelope chain, per-layer cost/latency, and
correct role-based redaction; all four failure paths (schema repair -> dead-letter,
G2 PHI redaction, red-flag escalation -> HITL interrupt/resume, external-tool outage
-> graceful degradation) were demonstrated. **Everything external is mocked**
(UMLS/RxNorm/PubMed/openFDA/LOINC, the central FHIR DB, the LLM, and the vector store
use offline fallbacks); **nothing is live**. Remaining before production: wire and
validate real providers, re-fit calibration on real labelled data, complete the
Phase-4 go-live preflight + shadow-mode burn-in, and obtain **clinical governance
sign-off** before enabling any patient-facing delivery.

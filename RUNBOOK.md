# RUNBOOK — Medical Insights Multi-Agent System

Operational reference for running, monitoring, and troubleshooting the system.
All commands assume `cd medical_insights_agents` and `export PYTHONPATH=src`
(PowerShell: `$env:PYTHONPATH="src"`). `make` targets are shown with their
underlying command since `make` may be absent on Windows.

> Decision support only, NOT a medical device. Patient-facing delivery requires
> clinical governance sign-off — it is an organisational decision, not a toggle.

---

## 1. Start / stop

**MockMode (offline, default).** There is no long-running server for the core
pipeline; runs are invoked per request.

```bash
# one-off insight (patient | insurer | hospital)
python -c "import asyncio; from mia.graph import run_request; from mia.layers.base import Deps; \
from mia.envelopes import Audience; from datetime import date; \
print(asyncio.run(run_request(Deps(today=date(2025,7,1)), 'patient-001', Audience.PATIENT))['final']['text'])"

# full demonstration (3 stakeholders + failure paths)
python scripts/ops_demo.py          # or: python scripts/demo_run.py
```

**HITL review API (FastAPI).** Start when clinician review is needed:

```bash
python -c "import uvicorn; from mia.hitl.api import create_app; from mia.hitl import ReviewService; \
from mia.layers.base import Deps; uvicorn.run(create_app(ReviewService(Deps())), host='127.0.0.1', port=8000)"
# stop: Ctrl-C
```

Endpoints: `POST /requests`, `GET /reviews/pending`, `GET /reviews/{id}`,
`POST /reviews/{id}/decision`.

**Checkpointer.** LangGraph state persists to `.mia_checkpoints.sqlite`
(config `runtime.checkpoint_path`). Delete it to reset resumable-run state.

## 2. Health checks

```bash
python -m pytest -q                         # full suite (expect: 101 passed)
python -m pytest tests/redteam -q           # red-team (expect: 6 passed)
python evals/run_eval.py --stamp $(date +%F)  # eval + regression gate (expect: PASS)
python -c "from mia.config import get_settings as g; s=g(); \
print('mock_mode', s.mock_mode, '| provider', s.section('llm.provider'))"   # expect: True | mock
```

Green suite + `regression gate: PASS` + `mock_mode True` = healthy.

## 3. Common failures and fixes

| Symptom | Likely cause | Fix |
|---|---|---|
| `ModuleNotFoundError: mia` | `PYTHONPATH` not set | `export PYTHONPATH=src` |
| `regression gate FAILED` | a metric dropped vs baseline, or PHI leaked | Do NOT tune numbers. Read `evals/reports/report.json`, diagnose the failing metric, fix the code, re-run. Only `--update-baseline` after a legitimate, reviewed improvement |
| A run halts at `stage=halted` | G2/G3 hard block (PHI/injection) or G4 bounce | Inspect `state['gate_log']` for the failing hop + verdict; this is usually correct guardrail behaviour, not a bug |
| Run never returns / pending forever | HITL interrupt awaiting a decision | Resolve via the review API (`/reviews/pending` then `/decision`) |
| `pip install` fails offline | no network | Use a pre-provisioned env; deps: pydantic, PyYAML, langgraph, langchain-core, langgraph-checkpoint-sqlite, fastapi, httpx |

## 4. Re-index the corpus

```bash
python scripts/index_corpus.py              # rebuild the RAG index (prints chunk counts)
python scripts/run_freshness_watch.py       # flag stale/superseded chunks, bump corpus_version
```

Every delivered insight records the `corpus_version` it was generated from
(see `deps.delivered[*].corpus_version`). After a re-index, the version bumps
(v1 -> v2) and stale sources are demoted in retrieval scoring.

## 5. Rotate keys (live mode only)

Keys are read from environment variables only — never hard-coded (verify with
`grep -rn "api_key\|API_KEY\|secret" src/` → should return only env lookups).

```
1. Provision the new key in the secrets manager / env.
2. Set the new env var (e.g. UMLS_API_KEY, NCBI_API_KEY, OPENFDA_API_KEY).
3. Run the smoke test for that tool (Phase 4 go-live procedure).
4. Revoke the old key upstream.
5. Log the rotation (who/when) in OPERATIONS_LOG.md.
```

No process restart is needed in MockMode (no keys used).

## 6. Process the human-review queue

```bash
# list pending
curl -s localhost:8000/reviews/pending | python -m json.tool
# inspect one (envelope chain + evidence + gate log)
curl -s localhost:8000/reviews/<review_id>
# decide: approve | edit | reject with reason codes
curl -s -X POST localhost:8000/reviews/<review_id>/decision \
  -H 'content-type: application/json' \
  -d '{"action":"approve","reviewer":"dr_x","reason_codes":["accurate"]}'
```

- **approve / edit** -> the (edited) text is delivered and stored as a curated
  few-shot exemplar (learning loop); future runs retrieve it.
- **reject** -> insight withheld, an eval case is auto-minted from the rejection.
- Every decision appends a reviewer audit entry (who / when / what changed).

## 7. Read the audit log for an incident

The audit log is append-only, keyed by `trace_id` (constant across a request).

```python
from mia.layers.base import Deps
deps = Deps()
# ... run or reload ...
for e in deps.audit.for_trace(trace_id):
    print(e.at, e.kind, e.actor, e.verdict, e.detail)
```

Event kinds: `transition` (agent hops), `guardrail` (G1-G5 verdicts + reasons),
`tool_call` (with request/response **hashes**, not bodies), `escalation`,
`decision` (delivery + reviewer actions), `dead_letter`. For an incident: pull the
`trace_id`, read the full chain, identify the hop where a guardrail failed or a tool
degraded, and cross-reference the delivered `corpus_version`.

## 8. Configuration knobs (config.yaml)

- `runtime.mock_mode` — **keep true** until go-live.
- `guardrails.*` thresholds — lab ranges, `max_stripped_fraction`, readability grade,
  numeric tolerance. Change here, not in code.
- `rag.chunking.*` / `rag.retrieval.*` — chunk sizes, RRF, rerank top-n, staleness.
- `hitl.qa_sample_rate` — fraction of clean runs sampled for QA review (default 0.05).
- `memory.phi_readable_layers` — which layers may touch the re-id map (perception, action).

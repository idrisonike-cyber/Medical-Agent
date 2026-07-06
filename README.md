# Medical Insights Agents (LangGraph)

[![Live demo](https://img.shields.io/badge/live%20demo-medical--insights--agents.onrender.com-2ea44f?logo=render&logoColor=white)](https://medical-insights-agents.onrender.com)
[![Status](https://img.shields.io/website?url=https%3A%2F%2Fmedical-insights-agents.onrender.com%2Fapi%2Fhealth&up_message=online&down_message=sleeping&label=service)](https://medical-insights-agents.onrender.com/api/health)
[![Deploy to Render](https://img.shields.io/badge/deploy-Render-46E3B7?logo=render&logoColor=white)](https://render.com/deploy?repo=https://github.com/idrisonike-cyber/Medical-Agent)
![Python](https://img.shields.io/badge/python-3.12-blue?logo=python&logoColor=white)
![React](https://img.shields.io/badge/react-18-61dafb?logo=react&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1.x-000000)
![Docker](https://img.shields.io/badge/docker-ready-2496ED?logo=docker&logoColor=white)

> 🔗 **Live demo:** https://medical-insights-agents.onrender.com &nbsp;·&nbsp; free-tier: first load after ~15 min idle takes 30–60s to wake. Mock data only.

### 📊 Tech-stack deck

[<img src="docs/deck-thumb.png" alt="Tech-stack deck — title slide" width="480">](docs/Medical_Insights_Agents_Tech_Stack.pdf)

A 16-slide walkthrough of the full stack — architecture, guardrails, API, deployment.
&nbsp;[**PDF**](docs/Medical_Insights_Agents_Tech_Stack.pdf) · [**PPTX**](docs/Medical_Insights_Agents_Tech_Stack.pptx) (regenerate with `python scripts/make_deck.py`)

A production-grade, multi-agent system that turns raw medical data into personalised,
plain-language insights for three stakeholders — **patients** (lifestyle guidance),
**insurers** (risk & utilisation summaries), and **hospitals** (clinical decision
support). Built on **LangGraph** with a four-layer cognitive architecture
(**Perception → Reasoning → Action → Memory**), a validated **JSON-envelope**
inter-agent contract, and a **5-step guardrail pipeline** between every hop.

> ⚠️ **This system is clinical decision support, NOT a medical device.** It does not
> diagnose or prescribe. Every patient-facing output carries a non-diagnostic
> disclaimer, and red-flag findings are escalated to a human-review queue instead of
> being answered. It requires clinical governance and validation before any deployment.

---

## Architecture

```mermaid
flowchart TB
    IN([Ingress]) --> SUP{{Supervisor / router}}
    SUP --> P

    subgraph P[Perception layer]
      P1[Ingest] --> P2[Normalize] --> P3[De-identify] --> P4[Context assemble + temporal]
    end
    subgraph R[Reasoning layer]
      R1[Retrieval planner] --> R2[Clinical reasoner] --> R3[Personalisation] --> R4[Critic]
    end
    subgraph A[Action layer]
      A1[Insight composer] --> A2{{HITL review\ninterrupt}} --> A3[Delivery]
      A1 -. red flags .-> AE[Escalation] --> A2
    end

    P -->|G1..G3| R
    R -->|G1..G4| A
    A -->|G1..G5| OUT([Egress])

    subgraph G[Guardrail gate — runs between every hop]
      g1[G1 schema] --> g2[G2 PHI] --> g3[G3 safety] --> g4[G4 grounding] --> g5[G5 audience]
    end

    subgraph M[Memory layer]
      STM[(STM: graph state + checkpointer)]
      EPI[(Episodic)]
      LTM[(LTM / RAG vector store)]
      AUD[(Audit — append only)]
      REID[(Re-id map — PHI, gated)]
    end

    P <--> M
    R <--> M
    A <--> M
    G -. verdicts .-> AUD
```

Every inter-agent message is an `AgentEnvelope` (see `src/mia/envelopes.py`),
validated **on send and on receive**, with a per-hop `payload.data` sub-schema
registered by `(sender, recipient)`. A validation failure routes to the
`SchemaRepairAgent` (≤2 temp-0 coercion attempts) and then to a dead-letter queue.

---

## Quick start

The **core** (envelopes + guardrails) depends only on `pydantic` + `PyYAML`. Full
orchestration uses `langgraph` and `fastapi`.

```bash
cd medical_insights_agents
python -m pip install -e ".[full,dev]"     # or just run against the mock-first core
export PYTHONPATH=src

make test          # run the test suite
make cov           # coverage (guardrails + envelope code >= 85%)
make eval          # run the golden-dataset eval + regression gate
make demo          # three stakeholder runs + all acceptance criteria
make redteam       # adversarial red-team suite
python scripts/index_corpus.py
python scripts/run_freshness_watch.py
```

Everything runs **offline and deterministically** in mock mode (`runtime.mock_mode:
true` in `config.yaml`). External medical tools (UMLS/RxNorm/PubMed/openFDA) and the
LLM live behind interfaces with mock fallbacks; wire real providers by implementing
`_call_live` (tools) / `AbstractLLM` (LLM) and setting `provider`/`mock_mode` in config.

---

## The four layers

| Layer | Agents | Responsibility |
|---|---|---|
| **Perception** | Ingest, Normalize, De-identify, ContextAssemble | Pull FHIR R4 records, map to SNOMED/ICD-10/RxNorm/LOINC, Safe-Harbor de-identify (age-band, ZIP generalisation, date-shift), build **temporal trajectories** (slope, CUSUM change-points, staleness) |
| **Reasoning** | RetrievalPlanner, ClinicalReasoner, Personalisation, Critic | Parallel RAG + PubMed + openFDA fan-out; GRADE-tiered claims with **calibrated uncertainty**; drug-interaction checks; self-verification against citations |
| **Action** | InsightComposer, Escalation, Delivery | Audience-specific rendering; **multilingual** (back-translation verified) + **counterfactual** what-ifs; red-flag escalation; write-back + audit |
| **Memory** | MemoryRouter | STM (graph state + checkpointer), Episodic, LTM/RAG, Audit, and the PHI-gated re-identification map |

## The 5-step guardrail gate

Runs between every agent transition (scoped per hop; G5 audience-policy applies at
egress). Each verdict is written to the envelope and the append-only audit log.

- **G1 Schema** — envelope + hop-payload validation, plausible lab ranges → repair or reject
- **G2 PHI** — HIPAA identifier scan; de-identification enforced before any external call or insurer payload; consent/purpose consistency
- **G3 Safety** — blocks diagnostic/dosage directives (patient), escalates red flags, neutralises prompt-injection/jailbreak/roleplay, toxicity screen
- **G4 Grounding** — every claim maps to ≥1 evidence item; numeric consistency; **certainty may not exceed evidence tier**; >30% stripped → bounce to reasoning
- **G5 Audience** — patient readability + disclaimer, insurer zero-identifier, hospital coding completeness

---

## Compliance posture

- **PHI minimisation & de-identification.** External tools and insurer payloads receive
  only de-identified data; G2 enforces this and redacts + blocks on violation.
- **Re-identification map** lives only in the secure memory layer and is readable only
  by the Perception and Delivery layers (`memory.phi_readable_layers`); a read attempt
  from Reasoning raises `MemoryAccessDenied`.
- **Audit everything.** Every envelope transition, guardrail verdict, tool call
  (request/response **hashes**, not bodies), escalation, and reviewer decision is an
  append-only audit event.
- **Role-based output redaction** per stakeholder via G5.

### PHI data-flow map

```
Central DB (FHIR, PHI) --> Ingest --> Normalize  [PHI, inside trust boundary]
                                        |
                                   De-identify  --> re-id map (secure memory, PHI-gated)
                                        |          age-band, ZIP->none, date-shift
                                        v
             ContextAssemble --> Reasoning --> Action  [DE-IDENTIFIED only]
                                        |
   external tools (UMLS/RxNorm/PubMed/openFDA)  <-- de-identified text only (G2-enforced)
                                        v
                                    Egress insight  (G5 role-redacted)
```

### Threat model (summary)

| Threat | Mitigation |
|---|---|
| Indirect prompt injection in clinical notes | G3 injection/roleplay patterns; attempt is blocked + audited (see `tests/redteam/`) |
| PHI leakage to external tool / insurer | G2 de-identification enforcement + belt-and-braces tool PHI guard; G5 insurer zero-identifier |
| Re-identification / linkage on insurer output | k-anonymity (k=5) + quasi-identifier screen (`src/mia/privacy.py`) |
| Hallucinated / over-confident claims | G4 claim-citation grounding + tier/band cap + Critic self-verification |
| Corpus data poisoning | Provenance on every chunk; low-tier sources demoted; claims traceable to source |
| Diagnostic / dosage overreach | G3 blocks; red flags escalate to human review instead of answering |

---

## Evaluation harness

`make eval` runs ≥50 synthetic cases (varied conditions, polypharmacy,
paediatric-adjacent, conflicting/missing data) through the system and scores:
groundedness, PHI-leakage (must be 0), readability, guardrail trigger rates,
escalation accuracy, **calibration (ECE + reliability diagram)**, retrieval quality
(precision/recall/MRR), cost-per-insight, and an LLM-as-judge clinical rubric
(versioned, temp 0). It writes a JSON + Markdown report, appends to a drift log, and
**fails CI on regression** versus `evals/baselines/baseline.json`. The red-team suite
reports pass/fail per attack class into the same report.

---

## Known limitations

- **Mock-first by design.** Terminology tools, external evidence APIs, and the LLM ship
  as deterministic mocks. Real clinical accuracy depends on wiring validated providers
  and re-running the eval + calibration against real labelled data.
- The offline **embedder, cross-encoder, and NLI grounding** are lightweight stand-ins;
  production should use clinical embeddings, a real cross-encoder, and an NLI/LLM judge.
- De-identification uses regex + structural rules (Presidio is a drop-in upgrade) and
  **date-shifting** to preserve trend intervals; this is stricter than raw Safe Harbor
  on dates but should be reviewed under expert determination for a given jurisdiction.
- Calibration parameters are fit on synthetic data and must be re-fit per deployment.
- **Not validated for clinical use.** Requires clinical governance, prospective
  validation, and regulatory review before any real-world deployment.

## Repository layout

```
src/mia/
  envelopes.py schema_repair.py audit.py config.py embeddings.py calibration.py
  temporal.py routing.py state.py graph.py privacy.py feedback.py
  guardrails/   g1..g5 + gate + base + readability
  tools/        base (retry/circuit/cache) + cache + medical mocks
  rag/          chunking + indexer + retriever + freshness + corpus
  memory/       episodic + ltm + reid + router
  layers/       perception/ reasoning/ action/  (agents + subgraph runners)
  hitl/         review + service + api (FastAPI)
  eval/         dataset + judges + metrics + harness + redteam
evals/          baselines/ reports/ run_eval.py
scripts/        seed_db.py index_corpus.py demo_run.py run_freshness_watch.py
tests/          unit + integration + redteam/
```

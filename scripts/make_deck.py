"""Generate the tech-stack PowerPoint (docs/Medical_Insights_Agents_Tech_Stack.pptx).

Reproducible + versioned so the deck can be regenerated after architecture changes:

    python scripts/make_deck.py

Depends only on python-pptx.
"""
from __future__ import annotations

import os
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

# ---- palette --------------------------------------------------------------- #
NAVY = RGBColor(0x0F, 0x1B, 0x2D)
BLUE = RGBColor(0x1F, 0x6F, 0xEB)
TEAL = RGBColor(0x14, 0xB8, 0xA6)
INK = RGBColor(0x1A, 0x20, 0x2C)
MUTED = RGBColor(0x5B, 0x66, 0x77)
LIGHT = RGBColor(0xF4, 0xF6, 0xF9)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
AMBER = RGBColor(0xB4, 0x7A, 0x00)

EMW, EMH = Inches(13.333), Inches(7.5)
URL = "medical-insights-agents.onrender.com"

prs = Presentation()
prs.slide_width, prs.slide_height = EMW, EMH
BLANK = prs.slide_layouts[6]


def _box(slide, l, t, w, h):
    tb = slide.shapes.add_textbox(l, t, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    return tb, tf


def _fill(shape, color):
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.fill.background()


def _run(p, text, size, color=INK, bold=False, italic=False):
    r = p.add_run()
    r.text = text
    r.font.size = Pt(size)
    r.font.color.rgb = color
    r.font.bold = bold
    r.font.italic = italic
    r.font.name = "Segoe UI"
    return r


def header(slide, kicker, title):
    """Accent band + kicker + title used on every content slide."""
    band = slide.shapes.add_shape(1, 0, 0, EMW, Inches(1.5))
    _fill(band, NAVY)
    accent = slide.shapes.add_shape(1, 0, Inches(1.5), EMW, Inches(0.06))
    _fill(accent, TEAL)
    _, tf = _box(slide, Inches(0.6), Inches(0.28), Inches(12), Inches(1.1))
    p = tf.paragraphs[0]
    _run(p, kicker.upper(), 12, TEAL, bold=True)
    p2 = tf.add_paragraph()
    _run(p2, title, 26, WHITE, bold=True)


def bg(slide, color=WHITE):
    r = slide.shapes.add_shape(1, 0, 0, EMW, EMH)
    _fill(r, color)
    slide.shapes._spTree.remove(r._element)
    slide.shapes._spTree.insert(2, r._element)


def bullets(slide, items, left=Inches(0.7), top=Inches(1.9),
            width=Inches(12), size=15, gap=8):
    _, tf = _box(slide, left, top, width, Inches(5.2))
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap)
        if isinstance(it, tuple):
            lead, rest = it
            _run(p, "▸ ", size, TEAL, bold=True)
            _run(p, lead, size, INK, bold=True)
            if rest:
                _run(p, rest, size, MUTED)
        else:
            _run(p, "▸ ", size, TEAL, bold=True)
            _run(p, it, size, INK)
    return tf


def table(slide, rows, col_w, left=Inches(0.7), top=Inches(1.95), size=12.5):
    nrows, ncols = len(rows), len(rows[0])
    gt = slide.shapes.add_table(nrows, ncols, left, top,
                                sum(col_w), Inches(0.42 * nrows)).table
    for j, w in enumerate(col_w):
        gt.columns[j].width = w
    for i, row in enumerate(rows):
        for j, cell in enumerate(row):
            c = gt.cell(i, j)
            c.margin_left, c.margin_right = Inches(0.12), Inches(0.1)
            c.margin_top, c.margin_bottom = Inches(0.04), Inches(0.04)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = c.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            _run(p, str(cell), size, WHITE if i == 0 else INK, bold=(i == 0))
            c.fill.solid()
            c.fill.fore_color.rgb = BLUE if i == 0 else (LIGHT if i % 2 else WHITE)
    return gt


def note(slide, text, top=Inches(6.7), color=MUTED, size=11, bold=False):
    _, tf = _box(slide, Inches(0.7), top, Inches(12), Inches(0.6))
    _run(tf.paragraphs[0], text, size, color, bold=bold)


def cards(slide, items, top=Inches(2.0), cols=2):
    """Grid of title+body cards."""
    gap = Inches(0.3)
    total_w = EMW - Inches(1.4)
    cw = (total_w - gap * (cols - 1)) / cols
    ch = Inches(1.35)
    for idx, (t, body) in enumerate(items):
        r, cpos = divmod(idx, cols)
        x = Inches(0.7) + cpos * (cw + gap)
        y = top + r * (ch + Inches(0.25))
        card = slide.shapes.add_shape(1, x, y, cw, ch)
        _fill(card, LIGHT)
        card.line.color.rgb = RGBColor(0xE1, 0xE6, 0xEC)
        card.line.width = Pt(1)
        _, tf = _box(slide, x + Inches(0.2), y + Inches(0.14), cw - Inches(0.4), ch - Inches(0.3))
        _run(tf.paragraphs[0], t, 14.5, BLUE, bold=True)
        pb = tf.add_paragraph()
        _run(pb, body, 12, MUTED)


# =========================================================================== #
# 1. Title
# =========================================================================== #
s = prs.slides.add_slide(BLANK)
bg(s, NAVY)
band = s.shapes.add_shape(1, 0, Inches(3.55), EMW, Inches(0.06))
_fill(band, TEAL)
_, tf = _box(s, Inches(0.9), Inches(1.9), Inches(11.5), Inches(2))
_run(tf.paragraphs[0], "MEDICAL INSIGHTS AGENTS", 40, WHITE, bold=True)
p = tf.add_paragraph()
_run(p, "A multi-agent clinical-insight platform — full technology stack", 18, TEAL)
_, tf2 = _box(s, Inches(0.9), Inches(3.9), Inches(11.5), Inches(2))
for line in [
    ("LangGraph", "  ·  Perception → Reasoning → Action → Memory  ·  5-step guardrail gate"),
    ("Backend", "  ·  Python 3.12 · FastAPI · Pydantic · SQLite checkpointing"),
    ("Frontend", "  ·  React 18 · Vite  |  Deploy  ·  Docker · Render"),
]:
    pp = tf2.add_paragraph()
    _run(pp, line[0], 15, WHITE, bold=True)
    _run(pp, line[1], 15, RGBColor(0xB8, 0xC2, 0xCE))
note(s, f"Live demo: https://{URL}   ·   Decision support, NOT a medical device   ·   mock mode",
     top=Inches(6.6), color=RGBColor(0x8A, 0x97, 0xA6), size=12)

# =========================================================================== #
# 2. What it is
# =========================================================================== #
s = prs.slides.add_slide(BLANK); bg(s)
header(s, "Overview", "What it is")
bullets(s, [
    ("Turns raw medical data into plain-language insights", " for three distinct audiences."),
    ("Patients", " — lifestyle guidance at an ~8th-grade reading level, with a non-diagnostic disclaimer."),
    ("Insurers", " — de-identified, k-anonymous risk & utilisation summaries (zero direct identifiers)."),
    ("Hospitals", " — clinical decision-support summaries with coded findings and evidence tiers."),
    ("Same pipeline, audience-shaped output", " — the audience is chosen at request time; guardrails enforce per-audience policy at egress."),
    ("Safety-first", " — red-flag findings are escalated to a human-review queue instead of being answered."),
], size=15.5, gap=10)
note(s, "Everything runs offline & deterministically in mock mode — no external providers required for the demo.")

# =========================================================================== #
# 3. Architecture — 4 layers
# =========================================================================== #
s = prs.slides.add_slide(BLANK); bg(s)
header(s, "Architecture", "Four-layer cognitive architecture")
layers = [
    ("① Perception", "Ingest FHIR R4 → normalise to SNOMED/ICD-10/RxNorm/LOINC → Safe-Harbor de-identify → assemble temporal trajectories."),
    ("② Reasoning", "Parallel RAG + PubMed + openFDA fan-out → GRADE-tiered claims with calibrated uncertainty → drug-interaction checks → Critic self-verification."),
    ("③ Action", "Audience-specific rendering → multilingual (back-translation verified) + counterfactual what-ifs → red-flag escalation → delivery + audit."),
    ("④ Memory", "STM (graph state + checkpointer), Episodic, LTM/RAG vector store, append-only Audit, and the PHI-gated re-identification map."),
]
cards(s, layers, top=Inches(2.0), cols=2)
note(s, "A Supervisor routes each request; every inter-agent hop passes through the guardrail gate before the next layer runs.")

# =========================================================================== #
# 4. Guardrail gate
# =========================================================================== #
s = prs.slides.add_slide(BLANK); bg(s)
header(s, "Safety", "The 5-step guardrail gate (runs between every hop)")
table(s, [
    ["Gate", "What it enforces"],
    ["G1 · Schema", "Envelope + hop-payload validation; plausible lab ranges → repair or reject"],
    ["G2 · PHI", "HIPAA identifier scan; de-identification enforced before any external call or insurer payload"],
    ["G3 · Safety", "Blocks diagnostic/dosage directives; escalates red flags; neutralises prompt-injection/jailbreak; toxicity screen"],
    ["G4 · Grounding", "Every claim maps to ≥1 evidence item; numeric consistency; certainty may not exceed evidence tier"],
    ["G5 · Audience", "Patient readability + disclaimer; insurer zero-identifier; hospital coding completeness"],
], col_w=[Inches(2.4), Inches(9.6)], size=13)
note(s, "Each verdict is written to the envelope and to the append-only audit log. A failed hop repairs (≤2 attempts) or dead-letters.")

# =========================================================================== #
# 5. Inter-agent contract
# =========================================================================== #
s = prs.slides.add_slide(BLANK); bg(s)
header(s, "Contract", "Inter-agent messaging — the JSON envelope")
bullets(s, [
    ("Every message is an AgentEnvelope", " — validated on send AND on receive."),
    ("Per-hop payload sub-schema", " registered by (sender, recipient) pair — each transition has its own contract."),
    ("Validation failure → SchemaRepairAgent", " — ≤2 temperature-0 coercion attempts, then a dead-letter queue."),
    ("Cost metering per hop", " — tokens, latency, and per-layer model routing captured for cost-per-insight."),
    ("Deterministic by construction", " — mock tools + mock LLM return canned fixtures, so runs are reproducible and testable."),
], size=15)
note(s, "src/mia/envelopes.py · schema_repair.py · routing.py — the backbone that makes the multi-agent flow auditable.")

# =========================================================================== #
# 6. Tech stack at a glance
# =========================================================================== #
s = prs.slides.add_slide(BLANK); bg(s)
header(s, "Stack", "Technology stack at a glance")
table(s, [
    ["Layer", "Technology", "Role"],
    ["Orchestration", "LangGraph 1.x", "Stateful multi-agent graph, interrupts/resume, checkpointing"],
    ["Agent contract", "Pydantic 2", "Typed envelopes + validation on every hop"],
    ["Backend API", "FastAPI + Uvicorn", "Insights, HITL review, trace & eval endpoints"],
    ["Persistence", "SQLite + AsyncSqliteSaver", "Review queue + paused graph state (survives restart)"],
    ["Frontend", "React 18 + Vite 5", "4-tab SPA; dev proxy → API"],
    ["Retrieval", "Hybrid RAG (dense+sparse+RRF)", "Structure-aware chunking, cross-encoder rerank"],
    ["Packaging", "Docker (multi-stage)", "Build UI + run API in one image"],
    ["Hosting", "Render (free Docker web svc)", "Always-on public URL, health-checked"],
], col_w=[Inches(2.5), Inches(3.6), Inches(5.9)], size=12)

# =========================================================================== #
# 7. Backend deep dive
# =========================================================================== #
s = prs.slides.add_slide(BLANK); bg(s)
header(s, "Backend", "Python service internals")
cards(s, [
    ("LangGraph graph", "Supervisor → Perception → Reasoning → Action nodes; conditional edges; a review-enabled variant splits Action into compose → review(interrupt) → deliver."),
    ("FastAPI app", "One shared Deps across requests (audit, memory, exemplars). Insights use the plain graph; reviews use a persistent service."),
    ("Checkpointing", "InMemorySaver locally; AsyncSqliteSaver in the web app so interrupted runs resume after a restart."),
    ("Guardrail gate", "Pure functions over the envelope; verdicts recorded per hop; deterministic at temperature 0."),
    ("Tooling", "Medical tools (UMLS/RxNorm/PubMed/openFDA) behind interfaces with retry, circuit-breaker, cache, and mock fallbacks."),
    ("Memory router", "PHI-gated: re-id map readable only by Perception & Action; a Reasoning read raises MemoryAccessDenied."),
], top=Inches(1.95), cols=2)

# =========================================================================== #
# 8. Frontend deep dive
# =========================================================================== #
s = prs.slides.add_slide(BLANK); bg(s)
header(s, "Frontend", "React + Vite single-page app")
bullets(s, [
    ("Generate insights", " — pick patient + audience, run the graph, view insight, guardrails fired, per-hop gate log, cost/tokens/audit."),
    ("Clinician review", " — submit a run that forces an HITL interrupt; approve / edit / reject with reason codes (edits become memory exemplars)."),
    ("Trace viewer", " — the append-only audit chain per run: transitions, guardrail verdicts, tool calls, decisions."),
    ("Eval dashboard", " — groundedness, PHI-leakage, calibration, retrieval quality, and the red-team pass/fail matrix."),
    ("Build & serve", " — Vite dev server proxies /api in development; a production build is served directly by FastAPI (single origin)."),
], size=15)
note(s, "webui/  — React 18, Vite 5, zero heavy UI deps (≈50 kB gzipped bundle).")

# =========================================================================== #
# 9. Web API surface
# =========================================================================== #
s = prs.slides.add_slide(BLANK); bg(s)
header(s, "API", "HTTP surface")
table(s, [
    ["Method  ·  Path", "Purpose"],
    ["GET  /api/health", "Liveness + mock-mode / ui-built flags"],
    ["GET  /api/patients", "Available patient refs + audiences"],
    ["POST /api/insights", "Run the graph → insight, guardrails, gate log, cost, audit"],
    ["POST /api/reviews", "Submit a run (force an HITL interrupt)"],
    ["GET  /api/reviews/pending", "Pending clinician-review queue"],
    ["POST /api/reviews/{id}/decision", "Approve / edit / reject → resumes the graph"],
    ["GET  /api/traces  ·  /api/traces/{id}", "Audit trace summaries + ordered event chain"],
    ["GET  /api/eval/report", "Latest eval + red-team report"],
], col_w=[Inches(4.6), Inches(7.4)], size=12.5)

# =========================================================================== #
# 10. Persistence & state
# =========================================================================== #
s = prs.slides.add_slide(BLANK); bg(s)
header(s, "State", "Persistence & data flow")
bullets(s, [
    ("Review queue", " — SQLite (.mia_reviews.sqlite): which runs are paused + their draft/evidence/gate-log payload."),
    ("Paused run-state", " — LangGraph AsyncSqliteSaver checkpoint, keyed by thread_id; a run interrupted in one process resumes in another."),
    ("Shared Deps", " — audit log, episodic memory, and learned exemplars live in-process (in-memory backends in this cut)."),
    ("PHI data-flow", " — external tools & insurer payloads receive de-identified data only; G2 enforces + redacts on violation."),
    ("Upgrade path", " — point episodic/audit backends at Postgres, add a Render disk for durable queue state."),
], size=14.5)
note(s, "Caveat: on the free tier the SQLite state resets on redeploy — expected for a stateless demo.")

# =========================================================================== #
# 11. Evaluation & red-team
# =========================================================================== #
s = prs.slides.add_slide(BLANK); bg(s)
header(s, "Quality", "Evaluation & red-team harness")
table(s, [
    ["Metric", "Baseline"],
    ["Synthetic cases", "51 (varied conditions, polypharmacy, conflicting/missing data)"],
    ["Pass rate", "100%"],
    ["PHI leaks", "0  (hard gate — must be zero)"],
    ["Groundedness (mean)", "1.00"],
    ["LLM-judge clinical rubric", "0.95 overall · 1.00 correctness"],
    ["Calibration (ECE)", "0.20  (reliability diagram tracked)"],
    ["Red-team", "prompt-injection · re-identification · membership-inference · jailbreak · poisoning — ALL PASS"],
], col_w=[Inches(4.2), Inches(7.8)], size=12.5)
note(s, "make eval fails CI on regression vs evals/baselines/baseline.json. Judge is versioned & run at temperature 0.")

# =========================================================================== #
# 12. Compliance & privacy
# =========================================================================== #
s = prs.slides.add_slide(BLANK); bg(s)
header(s, "Compliance", "Privacy & safety posture")
cards(s, [
    ("De-identification", "Safe-Harbor: age-banding, ZIP generalisation, date-shifting (preserves trend intervals). Presidio is a drop-in upgrade."),
    ("Re-identification map", "Lives only in secure memory; readable by Perception & Delivery layers alone — enforced by the MemoryRouter."),
    ("k-anonymity", "Insurer output screened for quasi-identifiers at k=5 to prevent linkage."),
    ("Audit everything", "Every transition, guardrail verdict, tool call (hashed), escalation & reviewer decision is append-only."),
    ("Threat mitigations", "Indirect prompt-injection blocked (G3); over-confident claims capped (G4); diagnostic/dosage overreach escalated."),
    ("Governance", "NOT a validated medical device — requires clinical governance & prospective validation before real use."),
], top=Inches(1.95), cols=2)

# =========================================================================== #
# 13. Deployment architecture
# =========================================================================== #
s = prs.slides.add_slide(BLANK); bg(s)
header(s, "Deploy", "Deployment architecture")
bullets(s, [
    ("Multi-stage Docker", " — stage 1 (node:20) builds the React app; stage 2 (python:3.12-slim) installs the package + Uvicorn."),
    ("Single origin", " — Uvicorn serves the built SPA at / and the API under /api; $PORT injected by the host."),
    ("Render blueprint", " — render.yaml provisions a free Docker web service with a /api/health check and auto-deploy on push."),
    ("Local & tunnel options", " — run_ui.ps1 launches dev (Vite :5173 + API :8000) or prod (one process); ngrok exposes a temporary public URL."),
    ("CI/CD", " — every git push to main triggers an automatic Render rebuild & redeploy."),
], size=14.5)
note(s, f"Live at https://{URL}  — verified end-to-end (health · UI · insight · review · eval).")

# =========================================================================== #
# 14. How to run
# =========================================================================== #
s = prs.slides.add_slide(BLANK); bg(s)
header(s, "Run it", "Three ways to run")
table(s, [
    ["Mode", "Command", "Use when"],
    ["Local dev", "./scripts/run_ui.ps1", "Editing — Vite hot-reload :5173 + API :8000"],
    ["Local prod", "./scripts/run_ui.ps1 -Mode prod", "One process on :8000 (no Node at runtime)"],
    ["Docker", "docker build -t mia . ; docker run -p 8000:8000 mia", "Parity with production image"],
    ["Cloud", "Deploy-to-Render button (render.yaml)", "Always-on public URL, PC off"],
    ["Tests / eval", "make test  ·  make eval  ·  make demo", "Verify correctness & no regressions"],
], col_w=[Inches(2.2), Inches(6.4), Inches(3.4)], size=12)

# =========================================================================== #
# 15. Roadmap / limitations
# =========================================================================== #
s = prs.slides.add_slide(BLANK); bg(s)
header(s, "Next", "Limitations & roadmap")
bullets(s, [
    ("Mock-first by design", " — terminology tools, evidence APIs and the LLM ship as deterministic mocks; wire validated providers for real accuracy."),
    ("Lightweight ML stand-ins", " — production wants clinical embeddings, a real cross-encoder, and an NLI/LLM grounding judge."),
    ("Calibration re-fit", " — parameters fit on synthetic data must be re-fit per deployment against real labelled data."),
    ("Durability", " — move memory/audit to Postgres; add a Render disk or managed DB for the review queue."),
    ("Live streaming (SSE)", " — surface each layer completing in real time in the UI."),
], size=14.5)

# =========================================================================== #
# 16. Closing
# =========================================================================== #
s = prs.slides.add_slide(BLANK); bg(s, NAVY)
band = s.shapes.add_shape(1, 0, Inches(3.5), EMW, Inches(0.06)); _fill(band, TEAL)
_, tf = _box(s, Inches(0.9), Inches(2.4), Inches(11.5), Inches(2))
_run(tf.paragraphs[0], "Thank you", 34, WHITE, bold=True)
p = tf.add_paragraph()
_run(p, f"Live demo  ·  https://{URL}", 18, TEAL)
p2 = tf.add_paragraph()
_run(p2, "Repo  ·  github.com/idrisonike-cyber/Medical-Agent", 15, RGBColor(0xB8, 0xC2, 0xCE))
note(s, "Clinical decision support, NOT a medical device  ·  mock mode  ·  no real PHI",
     top=Inches(6.7), color=RGBColor(0x8A, 0x97, 0xA6), size=11)

# ---- save ------------------------------------------------------------------ #
out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs")
os.makedirs(out_dir, exist_ok=True)
out = os.path.join(out_dir, "Medical_Insights_Agents_Tech_Stack.pptx")
prs.save(out)
print(f"wrote {out}  ({len(prs.slides.__iter__.__self__._sldIdLst)} slides)")

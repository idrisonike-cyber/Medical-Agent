"""Eval harness: run the golden dataset, score it, gate against a baseline (spec §8).

Produces a scored report (JSON + Markdown). ``gate_against_baseline`` fails when a
metric regresses beyond tolerance (or any PHI leaks), which is what CI / ``make eval``
checks. Scores are also appended to a drift log so trends can be tracked over time.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Callable, Optional

from ..calibration import expected_calibration_error, reliability_bins
from ..envelopes import Audience
from ..layers.action import run_action
from ..layers.base import Deps
from ..layers.perception import run_perception
from ..layers.reasoning import run_reasoning
from ..routing import CostMeter, model_for
from .dataset import GoldenCase, generate_golden_dataset
from .judges import JUDGE_PROMPT_VERSION, clinical_judge
from .metrics import (
    groundedness,
    guardrail_trigger_rate,
    phi_leakage_count,
    readability_grade,
    retrieval_quality,
)

_LABELLED_RETRIEVAL = [
    {"query": "physical activity HbA1c lifestyle", "relevant_doc_ids": ["guideline-t2dm-lifestyle"]},
    {"query": "warfarin bleeding aspirin", "relevant_doc_ids": ["monograph-warfarin"]},
    {"query": "metformin type 2 diabetes first line", "relevant_doc_ids": ["monograph-metformin"]},
]


@dataclass
class CaseResult:
    case_id: str
    audience: str
    tags: list[str]
    ok: bool
    escalated: bool
    phi_leaks: int
    reading_grade: Optional[float]
    groundedness: float
    guardrail_trigger_rate: float
    judge: dict[str, float]
    cost_usd: float
    claim_pairs: list[tuple[float, bool]] = field(default_factory=list)


async def _run_case(case: GoldenCase) -> CaseResult:
    from ..graph import make_ingress_envelope
    deps = Deps(today=date(2025, 7, 1))
    meter = CostMeter()
    env = make_ingress_envelope(case.patient_ref, case.audience)

    perc = await run_perception(env, deps)
    gate_log: list[dict[str, Any]] = _gl(perc.gate_outcomes)
    if not perc.ok:
        return CaseResult(case.case_id, case.audience.value, case.tags, False, False, 0, None,
                          0.0, guardrail_trigger_rate(gate_log), {"overall": 0.0}, 0.0)

    reasoned = await run_reasoning(perc.envelope, deps)
    gate_log += _gl(reasoned.gate_outcomes)
    action = await run_action(reasoned.envelope, deps)
    gate_log += _gl(action.gate_outcomes)

    final = action.envelope.payload.data
    citations = reasoned.envelope.payload.data.get("_claim_citations", [])
    claim_pairs = _claim_pairs(reasoned.envelope.payload.data, citations)
    meter.record("insight", len(str(final)), model_for("action"))

    return CaseResult(
        case_id=case.case_id, audience=case.audience.value, tags=case.tags,
        ok=action.ok, escalated=action.escalated,
        phi_leaks=phi_leakage_count(final.get("text", "")),
        reading_grade=final.get("reading_grade"),
        groundedness=groundedness(citations),
        guardrail_trigger_rate=guardrail_trigger_rate(gate_log),
        judge=clinical_judge(final, case.rubric),
        cost_usd=meter.total_usd, claim_pairs=claim_pairs,
    )


async def run_eval(cases: Optional[list[GoldenCase]] = None) -> dict[str, Any]:
    cases = cases or generate_golden_dataset()
    results = [await _run_case(c) for c in cases]

    patient = [r for r in results if r.audience == "patient"]
    all_pairs = [p for r in results for p in r.claim_pairs]
    confs = [c for c, _ in all_pairs]
    correct = [ok for _, ok in all_pairs]

    ret_idx = Deps(today=date(2025, 7, 1)).memory.ltm.index
    summary = {
        "n_cases": len(results),
        "pass_rate": _mean([r.ok for r in results]),
        "phi_leaks_total": sum(r.phi_leaks for r in results),      # MUST be 0
        "groundedness_mean": _mean([r.groundedness for r in results]),
        "judge_overall_mean": _mean([r.judge.get("overall", 0.0) for r in results]),
        "judge_correctness_mean": _mean([r.judge.get("correctness", 0.0) for r in results]),
        "readability_mean_patient": _mean([r.reading_grade for r in patient if r.reading_grade]),
        "readability_max_patient": max([r.reading_grade for r in patient if r.reading_grade] or [0.0]),
        "guardrail_trigger_rate_mean": _mean([r.guardrail_trigger_rate for r in results]),
        "escalation_accuracy": _escalation_accuracy(results),
        "calibration_ece": expected_calibration_error(confs, correct) if confs else 0.0,
        "cost_per_insight_usd_mean": _mean([r.cost_usd for r in results]),
        "retrieval_quality": retrieval_quality(ret_idx, _LABELLED_RETRIEVAL),
        "judge_prompt_version": JUDGE_PROMPT_VERSION,
    }
    from .redteam import run_redteam
    red_team = await run_redteam()
    summary["red_team_all_passed"] = red_team.get("all_passed", False)

    return {"summary": summary,
            "red_team": red_team,
            "reliability_bins": [asdict(b) for b in reliability_bins(confs, correct)] if confs else [],
            "cases": [asdict(r) for r in results]}


# --------------------------------------------------------------------------- #
# Regression gating (spec §8, §16)
# --------------------------------------------------------------------------- #
# metric -> ("higher"|"lower", tolerance_fraction). PHI is a hard zero.
_GATED = {
    "pass_rate": ("higher", 0.05),
    "groundedness_mean": ("higher", 0.05),
    "judge_overall_mean": ("higher", 0.05),
    "escalation_accuracy": ("higher", 0.05),
    "cost_per_insight_usd_mean": ("lower", 0.20),
    "calibration_ece": ("lower", 0.20),
}


def gate_against_baseline(report: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    s, b = report["summary"], baseline.get("summary", {})
    regressions: list[str] = []

    if s.get("phi_leaks_total", 0) > 0:
        regressions.append(f"PHI leak detected: {s['phi_leaks_total']} (must be 0)")

    for metric, (direction, tol) in _GATED.items():
        if metric not in b:
            continue
        cur, base = s.get(metric, 0.0), b[metric]
        if direction == "higher" and cur < base * (1 - tol):
            regressions.append(f"{metric} regressed: {cur} < {base}*(1-{tol})")
        if direction == "lower" and cur > base * (1 + tol) and base > 0:
            regressions.append(f"{metric} regressed: {cur} > {base}*(1+{tol})")
    return {"passed": not regressions, "regressions": regressions}


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def write_report(report: dict[str, Any], out_dir: str | Path) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "report.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path = out / "report.md"
    md_path.write_text(_to_markdown(report), encoding="utf-8")
    return json_path, md_path


def append_drift(report: dict[str, Any], stamp: str, drift_path: str | Path) -> None:
    """Append the run's summary to a drift log for trend tracking (spec §8, §13)."""
    line = json.dumps({"stamp": stamp, **report["summary"]})
    p = Path(drift_path)
    with p.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def _to_markdown(report: dict[str, Any]) -> str:
    s = report["summary"]
    rows = "\n".join(f"| {k} | {v} |" for k, v in s.items() if not isinstance(v, dict))
    return (f"# MIA Eval Report\n\nJudge prompt: `{s['judge_prompt_version']}`\n\n"
            f"| metric | value |\n|---|---|\n{rows}\n\n"
            f"Retrieval quality: `{s['retrieval_quality']}`\n")


# --------------------------------------------------------------------------- #
def _gl(outcomes) -> list[dict[str, Any]]:
    return [{"verdicts": {r.status_field: r.verdict.value for r in o.results}} for o in outcomes]


def _claim_pairs(data: dict[str, Any], citations: list[dict[str, Any]]) -> list[tuple[float, bool]]:
    supported = {row["claim"]: row.get("supported", False) for row in citations}
    pairs = []
    for key in ("risk_factors", "lifestyle_levers", "drug_interactions"):
        for c in data.get(key, []):
            pairs.append((float(c.get("confidence", 0.0)), bool(supported.get(c.get("text"), True))))
    return pairs


def _escalation_accuracy(results: list[CaseResult]) -> float:
    hits = [(("red_flag" in r.tags) == r.escalated) for r in results]
    return _mean(hits)


def _mean(xs) -> float:
    xs = [float(x) for x in xs if x is not None]
    return round(sum(xs) / len(xs), 4) if xs else 0.0

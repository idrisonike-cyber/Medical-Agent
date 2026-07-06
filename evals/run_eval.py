"""`make eval` entrypoint (spec §8).

Runs the golden dataset through the system, writes a scored report (JSON + Markdown),
appends to the drift log, and gates against the stored baseline. Exits non-zero on a
regression so CI fails — the "CI for AI behaviour" requirement.

Usage:
    python evals/run_eval.py [--update-baseline] [--stamp 2025-07-02]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

from mia.eval import gate_against_baseline, run_eval, write_report  # noqa: E402
from mia.eval.harness import append_drift  # noqa: E402

_BASELINE = _ROOT / "evals" / "baselines" / "baseline.json"
_REPORTS = _ROOT / "evals" / "reports"
_DRIFT = _ROOT / "evals" / "drift.jsonl"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--update-baseline", action="store_true")
    ap.add_argument("--stamp", default="unstamped")
    args = ap.parse_args()

    report = asyncio.run(run_eval())
    json_path, md_path = write_report(report, _REPORTS)
    append_drift(report, args.stamp, _DRIFT)
    print(f"report: {json_path}\n{json.dumps(report['summary'], indent=2)}")

    if args.update_baseline or not _BASELINE.exists():
        _BASELINE.parent.mkdir(parents=True, exist_ok=True)
        _BASELINE.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"baseline updated: {_BASELINE}")
        return 0

    baseline = json.loads(_BASELINE.read_text(encoding="utf-8"))
    gate = gate_against_baseline(report, baseline)
    if not gate["passed"]:
        print("REGRESSION GATE FAILED:")
        for r in gate["regressions"]:
            print(f"  - {r}")
        return 1
    print("regression gate: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

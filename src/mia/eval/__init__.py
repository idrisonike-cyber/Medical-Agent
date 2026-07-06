"""Evaluation harness (spec §8): golden dataset, judges, metrics, gating."""
from __future__ import annotations

from .dataset import GoldenCase, generate_golden_dataset
from .harness import (
    append_drift,
    gate_against_baseline,
    run_eval,
    write_report,
)
from .judges import JUDGE_PROMPT_VERSION, clinical_judge

__all__ = [
    "generate_golden_dataset", "GoldenCase", "run_eval", "gate_against_baseline",
    "write_report", "append_drift", "clinical_judge", "JUDGE_PROMPT_VERSION",
]

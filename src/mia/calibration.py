"""Confidence calibration & uncertainty communication (spec §10).

Provides:
  * ``expected_calibration_error`` (ECE) + reliability-diagram bins,
  * a ``TemperatureScaler`` (temperature scaling over logit-transformed confidences)
    and an ``IsotonicCalibrator`` (monotone bin mapping) — both persisted to config,
  * ``band_for`` mapping a calibrated confidence + evidence tier to a
    high/moderate/low band, with the hard rule that the band may NEVER exceed what
    the evidence tier supports (A->high, B->moderate, C->low). G4 enforces the same
    invariant on outgoing claims.

The eval harness (step 11) calls ECE + reliability bins to produce the reliability
report; the reasoner calls ``build_uncertainty`` per claim.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Sequence

from .envelopes import Uncertainty

# Ordering used to compare bands and tiers.
_BAND_RANK = {"low": 1, "moderate": 2, "high": 3}
_TIER_MAX_BAND = {"A": "high", "B": "moderate", "C": "low"}


# --------------------------------------------------------------------------- #
# ECE + reliability
# --------------------------------------------------------------------------- #
@dataclass
class ReliabilityBin:
    lo: float
    hi: float
    count: int
    avg_confidence: float
    accuracy: float


def reliability_bins(
    confidences: Sequence[float], correct: Sequence[bool], n_bins: int = 10
) -> list[ReliabilityBin]:
    bins: list[ReliabilityBin] = []
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        idx = [i for i, c in enumerate(confidences)
               if (lo < c <= hi) or (b == 0 and c == 0.0)]
        if not idx:
            bins.append(ReliabilityBin(lo, hi, 0, 0.0, 0.0))
            continue
        avg_conf = sum(confidences[i] for i in idx) / len(idx)
        acc = sum(1 for i in idx if correct[i]) / len(idx)
        bins.append(ReliabilityBin(lo, hi, len(idx), avg_conf, acc))
    return bins


def expected_calibration_error(
    confidences: Sequence[float], correct: Sequence[bool], n_bins: int = 10
) -> float:
    """Weighted average gap between confidence and accuracy across bins."""
    n = len(confidences)
    if n == 0:
        return 0.0
    ece = 0.0
    for b in reliability_bins(confidences, correct, n_bins):
        if b.count:
            ece += (b.count / n) * abs(b.avg_confidence - b.accuracy)
    return round(ece, 4)


# --------------------------------------------------------------------------- #
# Calibrators
# --------------------------------------------------------------------------- #
def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


@dataclass
class TemperatureScaler:
    """Single-parameter temperature T applied to logit(confidence). T>1 softens
    over-confidence. Fitted by a coarse-then-fine search minimising NLL (no SciPy)."""
    temperature: float = 1.0

    def fit(self, confidences: Sequence[float], correct: Sequence[bool]) -> "TemperatureScaler":
        logits = [_logit(c) for c in confidences]
        labels = [1.0 if y else 0.0 for y in correct]

        def nll(T: float) -> float:
            s = 0.0
            for z, y in zip(logits, labels):
                p = _sigmoid(z / T)
                p = min(max(p, 1e-6), 1 - 1e-6)
                s -= y * math.log(p) + (1 - y) * math.log(1 - p)
            return s

        best_T, best = 1.0, float("inf")
        T = 0.5
        while T <= 5.0:
            v = nll(T)
            if v < best:
                best, best_T = v, T
            T += 0.1
        self.temperature = round(best_T, 3)
        return self

    def transform(self, confidence: float) -> float:
        return _sigmoid(_logit(confidence) / self.temperature)


@dataclass
class IsotonicCalibrator:
    """Monotone bin-mapping calibrator (pool-adjacent-violators, simplified)."""
    _bins: list[tuple[float, float]] = field(default_factory=list)  # (bin_hi, accuracy)

    def fit(self, confidences: Sequence[float], correct: Sequence[bool], n_bins: int = 10):
        raw = [(b.hi, b.accuracy) for b in reliability_bins(confidences, correct, n_bins) if b.count]
        # Enforce monotone non-decreasing accuracy.
        mono: list[tuple[float, float]] = []
        prev = 0.0
        for hi, acc in raw:
            prev = max(prev, acc)
            mono.append((hi, prev))
        self._bins = mono
        return self

    def transform(self, confidence: float) -> float:
        for hi, acc in self._bins:
            if confidence <= hi:
                return acc
        return self._bins[-1][1] if self._bins else confidence


# --------------------------------------------------------------------------- #
# Uncertainty object construction (spec §10)
# --------------------------------------------------------------------------- #
def band_for(confidence: float, evidence_tier: str) -> str:
    """Confidence -> band, then cap by the evidence tier so a claim can never be
    stated more certainly than its evidence supports."""
    if confidence >= 0.75:
        raw = "high"
    elif confidence >= 0.4:
        raw = "moderate"
    else:
        raw = "low"
    cap = _TIER_MAX_BAND.get(evidence_tier.upper(), "low")
    return raw if _BAND_RANK[raw] <= _BAND_RANK[cap] else cap


def band_exceeds_tier(band: str, evidence_tier: str) -> bool:
    cap = _TIER_MAX_BAND.get(str(evidence_tier).upper(), "low")
    return _BAND_RANK.get(band, 1) > _BAND_RANK.get(cap, 1)


def build_uncertainty(
    confidence: float,
    evidence_tier: str,
    data_completeness: float = 1.0,
    calibrator: Optional[TemperatureScaler | IsotonicCalibrator] = None,
) -> Uncertainty:
    cal_conf = calibrator.transform(confidence) if calibrator else confidence
    return Uncertainty(
        evidence_tier=evidence_tier,
        model_confidence=round(cal_conf, 3),
        data_completeness=round(data_completeness, 3),
        calibrated_band=band_for(cal_conf, evidence_tier),
    )

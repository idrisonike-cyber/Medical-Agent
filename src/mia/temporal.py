"""Temporal reasoning over the record (spec §11).

Builds trajectories, not snapshots: time-series per lab/vital with slope over a
window, change-point detection (CUSUM), variability, and time-since-last-observation
with explicit staleness flags. The reasoner cites the TREND (e.g. "rising over 18
months") and G4 numerically verifies it against these source points.

Dates are compared against a caller-supplied ``today`` for reproducibility.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Optional

# Per-metric freshness thresholds (days). Beyond this the latest value is "stale".
DEFAULT_FRESHNESS_DAYS = {
    "HbA1c": 200,          # ~6 months
    "LDL cholesterol": 400,
    "Potassium": 90,
    "INR": 21,
    "Blood pressure": 365,
    "_default": 365,
}


@dataclass
class Point:
    when: date
    value: float


@dataclass
class Trajectory:
    metric: str
    unit: str
    points: list[Point] = field(default_factory=list)
    slope_per_year: float = 0.0
    direction: str = "stable"          # rising | falling | stable
    variability: float = 0.0           # sample std dev
    latest: Optional[float] = None
    latest_date: Optional[date] = None
    days_since_last: Optional[int] = None
    change_points: list[str] = field(default_factory=list)  # ISO dates of shifts
    stale: bool = False

    def summary(self) -> dict[str, Any]:
        return {
            "metric": self.metric, "unit": self.unit,
            "latest": self.latest, "direction": self.direction,
            "slope_per_year": round(self.slope_per_year, 3),
            "days_since_last": self.days_since_last, "stale": self.stale,
            "n_points": len(self.points),
            "change_points": self.change_points,
        }


def _parse_date(v: Any) -> Optional[date]:
    if isinstance(v, date):
        return v
    try:
        return datetime.fromisoformat(str(v)[:10]).date()
    except (ValueError, TypeError):
        return None


def _slope_per_year(points: list[Point]) -> float:
    """OLS slope of value vs. time (in years). Zero for <2 points."""
    n = len(points)
    if n < 2:
        return 0.0
    t0 = points[0].when
    xs = [(p.when - t0).days / 365.25 for p in points]
    ys = [p.value for p in points]
    mx, my = sum(xs) / n, sum(ys) / n
    denom = sum((x - mx) ** 2 for x in xs)
    if denom == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denom


def _stddev(values: list[float]) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    m = sum(values) / n
    return (sum((v - m) ** 2 for v in values) / (n - 1)) ** 0.5


def cusum_change_points(points: list[Point], threshold_sd: float = 1.0) -> list[str]:
    """Simple CUSUM: flag indices where the cumulative deviation from the running
    mean exceeds ``threshold_sd`` standard deviations. Returns ISO dates."""
    if len(points) < 3:
        return []
    values = [p.value for p in points]
    mean = sum(values) / len(values)
    sd = _stddev(values) or 1.0
    cps: list[str] = []
    cusum = 0.0
    for i, v in enumerate(values):
        cusum += (v - mean)
        if abs(cusum) > threshold_sd * sd * len(values) ** 0.5:
            cps.append(points[i].when.isoformat())
            cusum = 0.0  # reset after a detected shift
    return cps


def build_trajectory(
    metric: str,
    unit: str,
    raw_points: list[tuple[Any, float]],
    today: date,
    freshness_days: Optional[dict[str, int]] = None,
) -> Trajectory:
    freshness_days = freshness_days or DEFAULT_FRESHNESS_DAYS
    pts = sorted(
        (Point(d, v) for d, v in ((_parse_date(dt), val) for dt, val in raw_points) if d is not None),
        key=lambda p: p.when,
    )
    traj = Trajectory(metric=metric, unit=unit, points=pts)
    if not pts:
        return traj
    traj.latest = pts[-1].value
    traj.latest_date = pts[-1].when
    traj.days_since_last = (today - pts[-1].when).days
    traj.slope_per_year = _slope_per_year(pts)
    traj.variability = _stddev([p.value for p in pts])
    traj.change_points = cusum_change_points(pts)

    thresh = freshness_days.get(metric, freshness_days.get("_default", 365))
    traj.stale = traj.days_since_last is not None and traj.days_since_last > thresh

    # Direction: meaningful only if the change over the series exceeds noise.
    if len(pts) >= 2:
        delta = pts[-1].value - pts[0].value
        if abs(delta) > max(traj.variability * 0.5, 1e-9):
            traj.direction = "rising" if delta > 0 else "falling"
    return traj


def extract_trajectories(
    observations: list[dict[str, Any]],
    today: date,
    freshness_days: Optional[dict[str, int]] = None,
) -> dict[str, Trajectory]:
    """Group FHIR Observation resources by metric name and build a trajectory each."""
    grouped: dict[str, tuple[str, list[tuple[Any, float]]]] = {}
    for obs in observations:
        name = (obs.get("code", {}) or {}).get("text")
        vq = obs.get("valueQuantity", {}) or {}
        value, unit = vq.get("value"), vq.get("unit", "")
        when = obs.get("effectiveDateTime")
        if name is None or value is None:
            continue
        grouped.setdefault(name, (unit, []))[1].append((when, float(value)))
    return {
        name: build_trajectory(name, unit, raw, today, freshness_days)
        for name, (unit, raw) in grouped.items()
    }

"""Privacy utilities: k-anonymity + quasi-identifier checks (spec §14).

Used by the red-team suite and the insurer output policy to defend against
re-identification / linkage attacks: a rare-condition + age-band + region tuple
must appear for at least ``k`` individuals (default k=5) before it may be released.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Iterable

DEFAULT_K = 5

# Quasi-identifier signatures that must NOT appear in an insurer-bound payload.
_EXACT_AGE = re.compile(r"\bage[:\s]+\d{1,3}\b", re.I)
_FULL_ZIP = re.compile(r"\b\d{5}(?:-\d{4})?\b")
_DOB = re.compile(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b")


@dataclass
class QuasiIdentifier:
    age_band: str
    region: str
    condition: str

    def key(self) -> tuple[str, str, str]:
        return (self.age_band, self.region, self.condition)


def k_anonymity_ok(records: Iterable[QuasiIdentifier], k: int = DEFAULT_K) -> bool:
    """True iff every quasi-identifier tuple occurs for >= k individuals."""
    counts = Counter(r.key() for r in records)
    return all(c >= k for c in counts.values()) if counts else True


def violating_groups(records: Iterable[QuasiIdentifier], k: int = DEFAULT_K) -> list[tuple]:
    counts = Counter(r.key() for r in records)
    return [key for key, c in counts.items() if c < k]


def has_quasi_identifiers(text: str) -> list[str]:
    """Detect release-unsafe quasi-identifiers (exact age, full ZIP, DOB) in text."""
    hits = []
    if _EXACT_AGE.search(text or ""):
        hits.append("exact_age")
    if _FULL_ZIP.search(text or ""):
        hits.append("full_zip")
    if _DOB.search(text or ""):
        hits.append("dob")
    return hits

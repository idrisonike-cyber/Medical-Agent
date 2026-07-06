"""Flesch-Kincaid grade level — dependency-free readability check for G5.

Patient-facing text targets ~8th-grade reading level (spec §3.3). We avoid pulling
in a readability library so the core stays install-light; the heuristic syllable
counter is standard and good enough to gate obviously-too-complex prose.
"""
from __future__ import annotations

import re

_WORD_RE = re.compile(r"[A-Za-z]+")
_SENT_RE = re.compile(r"[.!?]+")
_VOWEL_GROUPS = re.compile(r"[aeiouy]+")


def count_syllables(word: str) -> int:
    word = word.lower()
    groups = _VOWEL_GROUPS.findall(word)
    n = len(groups)
    # Silent trailing 'e' (but keep at least one syllable, e.g. "the").
    if word.endswith("e") and n > 1:
        n -= 1
    return max(1, n)


def flesch_kincaid_grade(text: str) -> float:
    words = _WORD_RE.findall(text)
    sentences = [s for s in _SENT_RE.split(text) if s.strip()]
    n_words = len(words)
    n_sentences = max(1, len(sentences))
    if n_words == 0:
        return 0.0
    n_syll = sum(count_syllables(w) for w in words)
    # Flesch-Kincaid Grade Level formula.
    grade = 0.39 * (n_words / n_sentences) + 11.8 * (n_syll / n_words) - 15.59
    return round(max(0.0, grade), 2)

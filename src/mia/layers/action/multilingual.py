"""Multilingual patient output with back-translation verification (spec §15).

Patient insights can render in the patient's preferred language. Safety rules:
  * Disclaimers are professionally PRE-TRANSLATED strings, never machine-generated
    at runtime (a mistranslated safety disclaimer is a patient-safety risk).
  * The body is translated, then back-translated, and an LLM-judge checks semantic
    equivalence >= threshold; on failure we fall back to the source language and flag.

The offline ``MockTranslator`` round-trips deterministically so the verification path
is testable without a translation API. A real adapter implements ``Translator``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

# Professionally pre-translated non-diagnostic disclaimers (spec §15).
PRETRANSLATED_DISCLAIMERS: dict[str, str] = {
    "en": ("This information is for general education and is not a medical diagnosis "
           "or treatment. Always talk to a qualified clinician. In an emergency, call "
           "your local emergency number."),
    "es": ("Esta información es de carácter educativo general y no constituye un "
           "diagnóstico ni tratamiento médico. Consulte siempre a un profesional de la "
           "salud. En caso de emergencia, llame a su número de emergencias local."),
    "fr": ("Ces informations sont fournies à titre éducatif général et ne constituent "
           "ni un diagnostic ni un traitement médical. Consultez toujours un "
           "professionnel de santé. En cas d'urgence, appelez votre numéro d'urgence local."),
}


class Translator(Protocol):
    def translate(self, text: str, target_lang: str, source_lang: str = "en") -> str: ...


class MockTranslator:
    """Deterministic, reversible stand-in. Real deployments swap in a translation API."""

    def translate(self, text: str, target_lang: str, source_lang: str = "en") -> str:
        if target_lang == source_lang:
            return text
        # Reversible tag so back-translation recovers the source exactly.
        prefix = f"‹{target_lang}› "
        if text.startswith("‹") and "› " in text:
            # back-translation: strip the tag
            return text.split("› ", 1)[1]
        return prefix + text


@dataclass
class TranslationResult:
    language: str
    text: str
    verified: bool
    equivalence: float
    fell_back: bool


def _semantic_equivalence(a: str, b: str) -> float:
    """Token-overlap proxy for an LLM-judge equivalence score (offline)."""
    ta, tb = set(a.lower().split()), set(b.lower().split())
    if not ta and not tb:
        return 1.0
    return len(ta & tb) / max(len(ta | tb), 1)


def render_in_language(
    body: str,
    target_lang: str,
    translator: Translator | None = None,
    *,
    threshold: float = 0.9,
) -> TranslationResult:
    translator = translator or MockTranslator()
    if target_lang == "en":
        return TranslationResult("en", body, verified=True, equivalence=1.0, fell_back=False)

    translated = translator.translate(body, target_lang)
    back = translator.translate(translated, "en", source_lang=target_lang)
    score = _semantic_equivalence(body, back)
    if score >= threshold:
        return TranslationResult(target_lang, translated, verified=True,
                                 equivalence=round(score, 3), fell_back=False)
    # Back-translation failed verification -> safest option is the source language.
    return TranslationResult("en", body, verified=False, equivalence=round(score, 3), fell_back=True)


def disclaimer_for(language: str) -> str:
    return PRETRANSLATED_DISCLAIMERS.get(language, PRETRANSLATED_DISCLAIMERS["en"])

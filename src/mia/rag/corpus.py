"""Default de-identified clinical corpus for offline RAG (spec §3.4, §4).

A small, self-contained set of guideline / drug-monograph / patient-education docs
so retrieval, grounding (G4), and the counterfactual tables run without a network.
Each doc carries provenance + evidence tier + audience suitability metadata used by
the retriever's filters. Production replaces this with the indexed guideline corpus.
"""
from __future__ import annotations

from typing import Any

DEFAULT_CORPUS: list[dict[str, Any]] = [
    {
        "id": "guideline-t2dm-lifestyle",
        "source": "guideline",
        "doc_type": "guideline",
        "evidence_tier": "A",
        "date": "2024-03-01",
        "audience": ["patient", "hospital"],
        "corpus_version": "v1",
        "text": (
            "PHYSICAL ACTIVITY\n"
            "In type 2 diabetes (SNOMED 44054006), regular aerobic activity of about "
            "150 minutes per week is associated with a reduction in HbA1c of roughly "
            "0.7 percent. Activity also improves blood pressure and lipid profile.\n\n"
            "DIET\n"
            "Reducing refined-carbohydrate intake lowers HbA1c over 3 to 6 months. "
            "A predominantly plant-based dietary pattern supports weight management.\n\n"
            "COUNTERFACTUAL TABLE\n"
            "Illustrative projected HbA1c change by weekly activity minutes counterfactual.\n"
            "| activity minutes | projected hba1c change |\n"
            "| 0 | 0.0 |\n"
            "| 75 | -0.3 |\n"
            "| 150 | -0.7 |\n"
            "| 225 | -0.9 |\n"
        ),
    },
    {
        "id": "monograph-warfarin",
        "source": "drug_label",
        "doc_type": "drug_label",
        "evidence_tier": "A",
        "date": "2024-01-15",
        "audience": ["hospital", "patient"],
        "corpus_version": "v1",
        "text": (
            "BOXED WARNING\n"
            "Warfarin (RxNorm 855332) can cause major or fatal bleeding. Bleeding risk "
            "is higher with concurrent antiplatelet agents such as aspirin.\n\n"
            "MONITORING\n"
            "Monitor INR regularly. An INR above the target range increases bleeding risk; "
            "reference range for therapeutic INR is 2.0 - 3.0 for most indications.\n"
        ),
    },
    {
        "id": "monograph-metformin",
        "source": "drug_label",
        "doc_type": "drug_label",
        "evidence_tier": "B",
        "date": "2023-11-20",
        "audience": ["hospital", "patient"],
        "corpus_version": "v1",
        "text": (
            "INDICATION\n"
            "Metformin (RxNorm 860975) is first-line pharmacotherapy for type 2 diabetes. "
            "It lowers HbA1c primarily by reducing hepatic glucose production.\n\n"
            "ADVERSE EFFECTS\n"
            "Gastrointestinal upset is common early. Lactic acidosis is rare.\n"
        ),
    },
    {
        "id": "edu-hypertension",
        "source": "patient_education",
        "doc_type": "patient_education",
        "evidence_tier": "B",
        "date": "2024-06-01",
        "audience": ["patient"],
        "corpus_version": "v1",
        "text": (
            "BLOOD PRESSURE BASICS\n"
            "High blood pressure (ICD-10 I10) often has no symptoms. Reducing salt, staying "
            "active, and limiting alcohol can help lower it. Your care team can advise on targets.\n"
        ),
    },
]


def seed_default_corpus(index) -> int:
    """Index the default corpus into a VectorIndex. Returns child-chunk count."""
    return index.index_documents([dict(d) for d in DEFAULT_CORPUS])

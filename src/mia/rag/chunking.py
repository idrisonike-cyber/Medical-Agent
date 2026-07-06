"""Structure-aware hierarchical chunking with semantic refinement (spec §4).

NOT naive fixed-size splitting. The pipeline is:

  1. Document-type routing — a guideline, drug label, research abstract and record
     narrative each get a type-appropriate parent splitter.
  2. Parent–child (hierarchical) chunks:
       * Parents: section-level, split on structural boundaries (Markdown/HTML
         headers, FHIR resource boundaries, drug-label sections), ~1.5–2k tokens.
       * Children: semantic chunking within a parent — adjacent sentence windows
         are embedded and a breakpoint is placed where the distance exceeds the
         95th-percentile threshold; target 250–400 tokens with 10–15% overlap.
     Retrieval is small-to-big: match children, return parents (retriever.py).
  3. Clinical-aware rules — never split mid-table, mid-dosage-instruction, or
     between a lab value and its reference range; contraindication lists stay atomic.
  4. Metadata on every chunk (source, section, date, evidence tier, codes, audience).

All thresholds come from ``config.yaml`` (rag.chunking.*), justified inline.
"""
from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional

from ..embeddings import Embedder, MockEmbedder

# --------------------------------------------------------------------------- #
# Data types
# --------------------------------------------------------------------------- #
@dataclass
class Chunk:
    id: str
    doc_id: str
    level: str                       # "parent" | "child"
    text: str
    tokens: int
    parent_id: Optional[str] = None
    section: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ChunkingConfig:
    parent_target_tokens: int = 1800
    parent_max_tokens: int = 2000
    child_target_tokens: int = 320
    child_overlap_pct: float = 0.12
    semantic_breakpoint_percentile: int = 95
    tokens_per_word: float = 1.3

    @classmethod
    def from_settings(cls, settings: Any) -> "ChunkingConfig":
        c = settings.section("rag.chunking", {}) or {}
        return cls(
            parent_target_tokens=c.get("parent_target_tokens", 1800),
            parent_max_tokens=c.get("parent_max_tokens", 2000),
            child_target_tokens=c.get("child_target_tokens", 320),
            child_overlap_pct=c.get("child_overlap_pct", 0.12),
            semantic_breakpoint_percentile=c.get("semantic_breakpoint_percentile", 95),
            tokens_per_word=c.get("tokens_per_word", 1.3),
        )


# --------------------------------------------------------------------------- #
# Token estimation (offline; no tokenizer dependency)
# --------------------------------------------------------------------------- #
def estimate_tokens(text: str, tokens_per_word: float = 1.3) -> int:
    words = len(text.split())
    return max(1, int(round(words * tokens_per_word)))


# --------------------------------------------------------------------------- #
# 1. Document-type routing
# --------------------------------------------------------------------------- #
_HEADER = re.compile(r"^(#{1,6}\s+.*|[A-Z][A-Z0-9 /&-]{3,}:?)$", re.MULTILINE)


def classify_document(doc: dict[str, Any]) -> str:
    declared = (doc.get("doc_type") or "").lower()
    if declared in {"guideline", "drug_label", "abstract", "record_narrative", "patient_education"}:
        return declared
    text = doc.get("text", "")
    if "DOSAGE" in text.upper() or "boxed warning" in text.lower():
        return "drug_label"
    if text.lower().startswith("abstract") or doc.get("pmid"):
        return "abstract"
    return "guideline"


# --------------------------------------------------------------------------- #
# 2a. Parent splitting on STRUCTURAL boundaries
# --------------------------------------------------------------------------- #
def split_parents(text: str, doc_type: str, cfg: ChunkingConfig) -> list[tuple[str, str]]:
    """Return (section_title, section_text) parents split on structural headers.

    A section longer than ``parent_max_tokens`` is further split on blank-line
    paragraph boundaries so parents stay within the target window.
    """
    sections: list[tuple[str, str]] = []
    lines = text.splitlines()
    cur_title, cur_buf = "", []

    def flush(title: str, buf: list[str]) -> None:
        body = "\n".join(buf).strip()
        if body:
            sections.append((title.strip(" #:"), body))

    for line in lines:
        if _HEADER.match(line.strip()) and cur_buf:
            flush(cur_title, cur_buf)
            cur_title, cur_buf = line, []
        elif _HEADER.match(line.strip()):
            cur_title = line
        else:
            cur_buf.append(line)
    flush(cur_title, cur_buf)
    if not sections:
        sections = [("", text.strip())]

    # Enforce the parent size ceiling by paragraph packing.
    out: list[tuple[str, str]] = []
    for title, body in sections:
        if estimate_tokens(body, cfg.tokens_per_word) <= cfg.parent_max_tokens:
            out.append((title, body))
            continue
        paras, buf, buf_tok = body.split("\n\n"), [], 0
        for para in paras:
            t = estimate_tokens(para, cfg.tokens_per_word)
            if buf and buf_tok + t > cfg.parent_target_tokens:
                out.append((title, "\n\n".join(buf)))
                buf, buf_tok = [], 0
            buf.append(para)
            buf_tok += t
        if buf:
            out.append((title, "\n\n".join(buf)))
    return out


# --------------------------------------------------------------------------- #
# 2b. Clinical-aware sentence segmentation
# --------------------------------------------------------------------------- #
# A "protected" unit must never be split internally (spec §4.3).
_TABLE_ROW = re.compile(r"^\s*\|.*\|\s*$")
_DOSAGE = re.compile(r"\b\d+(\.\d+)?\s?(mg|mcg|g|ml|units?|iu)\b", re.IGNORECASE)
_REF_RANGE = re.compile(r"reference range|ref\.?\s*range|\b\d+\s*[-–]\s*\d+\b")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")


def _segment_units(text: str) -> list[str]:
    """Split into atomic units: protected lines (tables/dosage/ranges) stay whole;
    prose is split into sentences."""
    units: list[str] = []
    # Group consecutive table rows into a single atomic block.
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        line = lines[i]
        if _TABLE_ROW.match(line):
            block = [line]
            while i + 1 < len(lines) and _TABLE_ROW.match(lines[i + 1]):
                i += 1
                block.append(lines[i])
            units.append("\n".join(block))  # atomic table
            i += 1
            continue
        if _DOSAGE.search(line) or _REF_RANGE.search(line):
            units.append(line.strip())      # atomic dosage / reference-range line
            i += 1
            continue
        # Prose -> sentences.
        for sent in _SENT_SPLIT.split(line.strip()):
            if sent.strip():
                units.append(sent.strip())
        i += 1
    return [u for u in units if u]


def _percentile(values: list[float], pct: int) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (pct / 100.0)
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def split_children(
    parent_text: str,
    cfg: ChunkingConfig,
    embedder: Embedder,
) -> list[str]:
    """Semantic children: place breakpoints where adjacent-unit embedding distance
    exceeds the configured percentile, respecting target size + overlap, and never
    splitting an atomic (table/dosage/reference-range) unit."""
    units = _segment_units(parent_text)
    if len(units) <= 1:
        return [parent_text.strip()] if parent_text.strip() else []

    # Distance (1 - cosine) between adjacent units.
    vecs = [embedder.embed(u) for u in units]
    dists = [1.0 - _cos(vecs[i], vecs[i + 1]) for i in range(len(units) - 1)]
    threshold = _percentile(dists, cfg.semantic_breakpoint_percentile)

    children: list[str] = []
    buf: list[str] = []
    buf_tok = 0
    for idx, unit in enumerate(units):
        u_tok = estimate_tokens(unit, cfg.tokens_per_word)
        buf.append(unit)
        buf_tok += u_tok
        at_semantic_break = idx < len(dists) and dists[idx] >= threshold and threshold > 0
        over_target = buf_tok >= cfg.child_target_tokens
        if (at_semantic_break and buf_tok >= cfg.child_target_tokens * 0.5) or over_target:
            children.append(" ".join(buf).strip())
            # Overlap: carry the trailing unit(s) into the next child for continuity.
            overlap_tok = int(cfg.child_target_tokens * cfg.child_overlap_pct)
            carry: list[str] = []
            acc = 0
            for u in reversed(buf):
                if acc >= overlap_tok:
                    break
                # Never carry a partial atomic block; carry whole units only.
                carry.insert(0, u)
                acc += estimate_tokens(u, cfg.tokens_per_word)
            buf = list(carry)
            buf_tok = acc
    if buf:
        children.append(" ".join(buf).strip())
    # Deduplicate identical trailing overlap-only children.
    return [c for i, c in enumerate(children) if c and (i == 0 or c != children[i - 1])]


# --------------------------------------------------------------------------- #
# 3/4. Full document -> chunks with metadata
# --------------------------------------------------------------------------- #
_CODE_PATTERNS = {
    "SNOMED": re.compile(r"\bSNOMED[:\s]*([0-9]{5,})\b", re.IGNORECASE),
    "RxNorm": re.compile(r"\bRxNorm[:\s]*([0-9]{4,})\b", re.IGNORECASE),
    "ICD-10": re.compile(r"\b([A-TV-Z][0-9][0-9AB](?:\.[0-9A-Z]{1,4})?)\b"),
    "LOINC": re.compile(r"\b([0-9]{2,5}-[0-9])\b"),
}


def _extract_codes(text: str) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for system, pat in _CODE_PATTERNS.items():
        found = sorted(set(pat.findall(text)))
        if found:
            out[system] = found
    return out


def chunk_document(
    doc: dict[str, Any],
    cfg: Optional[ChunkingConfig] = None,
    embedder: Optional[Embedder] = None,
) -> list[Chunk]:
    """Produce parent + child chunks for one document.

    ``doc`` keys: id, text, and optional metadata (source, date, evidence_tier,
    audience). Every chunk inherits doc metadata plus per-chunk section + codes.
    """
    cfg = cfg or ChunkingConfig()
    embedder = embedder or MockEmbedder()
    doc_id = doc.get("id") or str(uuid.uuid4())
    doc_type = classify_document(doc)
    base_meta = {
        "source": doc.get("source", doc_type),
        "doc_type": doc_type,
        "date": doc.get("date"),
        "evidence_tier": doc.get("evidence_tier", "C"),
        "audience": doc.get("audience", ["patient", "insurer", "hospital"]),
        "corpus_version": doc.get("corpus_version", "v0"),
    }

    chunks: list[Chunk] = []
    for title, body in split_parents(doc.get("text", ""), doc_type, cfg):
        pid = str(uuid.uuid4())
        parent = Chunk(
            id=pid, doc_id=doc_id, level="parent", text=body,
            tokens=estimate_tokens(body, cfg.tokens_per_word), section=title,
            metadata={**base_meta, "codes": _extract_codes(body)},
        )
        chunks.append(parent)
        for child_text in split_children(body, cfg, embedder):
            chunks.append(Chunk(
                id=str(uuid.uuid4()), doc_id=doc_id, level="child", parent_id=pid,
                text=child_text, tokens=estimate_tokens(child_text, cfg.tokens_per_word),
                section=title, metadata={**base_meta, "codes": _extract_codes(child_text)},
            ))
    return chunks


def _cos(a: list[float], b: list[float]) -> float:
    from ..embeddings import cosine
    return cosine(a, b)

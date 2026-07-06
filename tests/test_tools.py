"""Tool-layer tests: mock fixtures, caching, retry/backoff, circuit breaker,
graceful degradation, and the PHI belt-and-braces guard (spec §6, §12, §16)."""
from __future__ import annotations

import pytest
from pydantic import BaseModel

from mia.audit import AuditLog
from mia.embeddings import MockEmbedder, cosine
from mia.tools import build_toolbox
from mia.tools.base import (
    CircuitBreaker,
    MedicalTool,
    ToolError,
    TransientToolError,
)
from mia.tools.cache import SemanticCache


# --------------------------------------------------------------------------- #
# Embeddings + semantic cache
# --------------------------------------------------------------------------- #
def test_embedder_is_deterministic_and_normalised():
    e = MockEmbedder()
    v1, v2 = e.embed("HbA1c rising trend"), e.embed("HbA1c rising trend")
    assert v1 == v2
    assert abs(cosine(v1, v2) - 1.0) < 1e-9


def test_cache_exact_and_semantic_hits():
    clock = {"t": 0.0}
    cache = SemanticCache(threshold=0.6, now_fn=lambda: clock["t"])
    cache.put("metformin dosing", {"answer": 42})

    assert cache.get("metformin dosing") == {"answer": 42}      # exact
    assert cache.stats.exact_hits == 1
    # Overlapping tokens -> semantic hit above threshold.
    assert cache.get("metformin dosing guidance") == {"answer": 42}
    assert cache.stats.semantic_hits == 1
    # Unrelated -> miss.
    assert cache.get("aspirin cardiology") is None
    assert cache.stats.misses == 1


def test_cache_ttl_expiry():
    clock = {"t": 0.0}
    cache = SemanticCache(ttl_s=10.0, now_fn=lambda: clock["t"])
    cache.put("k", {"v": 1})
    clock["t"] = 5.0
    assert cache.get("k") == {"v": 1}
    clock["t"] = 20.0
    assert cache.get("k") is None


# --------------------------------------------------------------------------- #
# Retry / circuit breaker via a controllable flaky tool
# --------------------------------------------------------------------------- #
class _FlakyArgs(BaseModel):
    x: int = 0


class _FlakyTool(MedicalTool[_FlakyArgs]):
    name = "flaky"
    source = "test"
    args_model = _FlakyArgs

    def __init__(self, fail_times: int, **kw):
        super().__init__(**kw)
        self.fail_times = fail_times
        self.calls = 0

    async def _call_mock(self, args: _FlakyArgs):
        self.calls += 1
        if self.calls <= self.fail_times:
            raise TransientToolError("boom")
        return {"ok": True}


async def test_retry_recovers_within_budget():
    tool = _FlakyTool(fail_times=2, max_retries=2, backoff_base_s=0.0)
    res = await tool.run(x=1)
    assert res.ok is True
    assert res.attempts == 3      # 2 failures + 1 success


async def test_graceful_degradation_when_exhausted():
    tool = _FlakyTool(fail_times=99, max_retries=1, backoff_base_s=0.0)
    res = await tool.run(x=1)
    assert res.ok is False
    assert res.degraded is True
    assert res.data == {"_unavailable": True, "reason": res.error, "results": []}


async def test_circuit_opens_and_fast_fails():
    clock = {"t": 0.0}
    breaker = CircuitBreaker(fail_threshold=2, cooldown_s=30.0, now_fn=lambda: clock["t"])
    tool = _FlakyTool(fail_times=99, max_retries=0, backoff_base_s=0.0, breaker=breaker)
    await tool.run()          # failure 1
    await tool.run()          # failure 2 -> trips OPEN
    before = tool.calls
    res = await tool.run()    # circuit OPEN -> should NOT call the backend
    assert res.degraded and res.error == "circuit_open"
    assert tool.calls == before


# --------------------------------------------------------------------------- #
# Mock fixtures + PHI guard
# --------------------------------------------------------------------------- #
async def test_toolbox_central_db_and_interactions():
    box = build_toolbox()
    db = await box["central_db_query"].run(patient_ref="patient-001")
    assert db.ok and db.data["found"] is True
    assert "Observation" in db.data["resources"]

    ddi = await box["drug_interactions"].run(rxcuis=["855332", "243670"])
    assert ddi.ok
    assert ddi.data["interactions"][0]["severity"] == "major"


async def test_external_tool_refuses_phi():
    box = build_toolbox()
    with pytest.raises(ToolError):
        # pubmed is external; passing PHI-bearing input must be refused.
        await box["pubmed_search"].run(query="hba1c lifestyle", _contains_phi=True)


async def test_cache_prevents_second_backend_call():
    audit = AuditLog()
    cache = SemanticCache(threshold=0.99)
    box = build_toolbox(audit=audit, cache=cache)
    r1 = await box["umls_lookup"].run(text="Type 2 diabetes mellitus")
    r2 = await box["umls_lookup"].run(text="Type 2 diabetes mellitus")
    assert r1.cached is False and r2.cached is True

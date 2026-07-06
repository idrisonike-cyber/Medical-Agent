"""MedicalTool — the common interface for every external integration (spec §6).

Every tool is:
  * async + typed I/O (Pydantic args model per tool),
  * timeout-bounded,
  * retried with exponential backoff on transient failure,
  * protected by a circuit breaker (fast-fail + graceful degradation when a
    dependency is down — spec §16),
  * response-cached via the SemanticCache,
  * MockMode-first (canned fixtures) so the whole system runs offline/deterministically,
  * audit-logged with request/response hashes (spec §6).

G2 (PHI guard) enforces that only de-identified data reaches a tool; this layer
additionally refuses to run a tool marked ``external=True`` on PHI-bearing input.
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Generic, Optional, TypeVar

from pydantic import BaseModel

from ..audit import AuditLog
from .cache import SemanticCache

ArgsT = TypeVar("ArgsT", bound=BaseModel)


class ToolError(Exception):
    """Raised for a non-recoverable tool failure (after retries/circuit)."""


class TransientToolError(ToolError):
    """A retryable failure (timeout, 5xx, connection reset)."""


class CircuitState(str, Enum):
    CLOSED = "closed"      # healthy
    OPEN = "open"          # failing — fast-fail
    HALF_OPEN = "half_open"  # probe one request to see if recovered


@dataclass
class ToolResult:
    ok: bool
    tool: str
    data: dict[str, Any] = field(default_factory=dict)
    source: str = ""
    cached: bool = False
    attempts: int = 0
    latency_ms: float = 0.0
    degraded: bool = False        # returned a safe fallback because the dep was down
    error: Optional[str] = None


@dataclass
class CircuitBreaker:
    """Trips OPEN after ``fail_threshold`` consecutive failures; probes after cooldown."""
    fail_threshold: int = 3
    cooldown_s: float = 30.0
    now_fn: Any = time.monotonic
    _fails: int = 0
    _opened_at: float = 0.0
    state: CircuitState = CircuitState.CLOSED

    def allow(self) -> bool:
        if self.state == CircuitState.OPEN:
            if self.now_fn() - self._opened_at >= self.cooldown_s:
                self.state = CircuitState.HALF_OPEN
                return True   # allow a single probe
            return False
        return True

    def record_success(self) -> None:
        self._fails = 0
        self.state = CircuitState.CLOSED

    def record_failure(self) -> None:
        self._fails += 1
        if self._fails >= self.fail_threshold:
            self.state = CircuitState.OPEN
            self._opened_at = self.now_fn()


class MedicalTool(Generic[ArgsT]):
    """Base class. Subclasses set ``name``, ``args_model``, ``source``, ``external``
    and implement ``_call_mock`` (always) and ``_call_live`` (real integration)."""

    name: str = "tool"
    source: str = "internal"
    external: bool = True          # does data leave the trust boundary?
    args_model: type[BaseModel] = BaseModel
    cache_ttl_s: float = 3600.0

    def __init__(
        self,
        *,
        mock_mode: bool = True,
        timeout_s: float = 5.0,
        max_retries: int = 2,
        backoff_base_s: float = 0.05,
        cache: Optional[SemanticCache] = None,
        audit: Optional[AuditLog] = None,
        breaker: Optional[CircuitBreaker] = None,
    ) -> None:
        self.mock_mode = mock_mode
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.backoff_base_s = backoff_base_s
        self.cache = cache
        self.audit = audit
        self.breaker = breaker or CircuitBreaker()

    # -- to implement in subclasses --------------------------------------- #
    async def _call_mock(self, args: ArgsT) -> dict[str, Any]:
        raise NotImplementedError

    async def _call_live(self, args: ArgsT) -> dict[str, Any]:  # pragma: no cover - network
        raise NotImplementedError(f"{self.name}: live mode not configured; run in mock_mode")

    # -- caching key ------------------------------------------------------- #
    def _cache_key(self, args: ArgsT) -> str:
        return f"{self.name}:{args.model_dump_json()}"

    def _fallback(self, args: ArgsT, error: str) -> dict[str, Any]:
        """Safe, reduced-scope result when the dependency is unavailable (spec §16)."""
        return {"_unavailable": True, "reason": error, "results": []}

    # -- orchestration ----------------------------------------------------- #
    async def run(self, **kwargs: Any) -> ToolResult:
        started = time.perf_counter()
        args = self.args_model.model_validate(kwargs)  # typed I/O validation

        # PHI guard belt-and-braces: external tools must receive de-identified data.
        if self.external and kwargs.get("_contains_phi"):
            raise ToolError(f"{self.name}: refusing external call with PHI-bearing input")

        key = self._cache_key(args)
        if self.cache is not None:
            hit = self.cache.get(key)
            if hit is not None:
                return ToolResult(
                    ok=True, tool=self.name, data=hit, source=self.source,
                    cached=True, attempts=0,
                    latency_ms=(time.perf_counter() - started) * 1000,
                )

        if not self.breaker.allow():
            # Circuit open -> graceful degradation, no call attempted.
            self._audit(args, {"circuit": "open"}, ok=False, degraded=True)
            return ToolResult(
                ok=False, tool=self.name, source=self.source, degraded=True,
                error="circuit_open", data=self._fallback(args, "circuit_open"),
                latency_ms=(time.perf_counter() - started) * 1000,
            )

        attempts = 0
        last_err: Optional[Exception] = None
        while attempts <= self.max_retries:
            attempts += 1
            try:
                caller = self._call_mock if self.mock_mode else self._call_live
                data = await asyncio.wait_for(caller(args), timeout=self.timeout_s)
                self.breaker.record_success()
                if self.cache is not None:
                    self.cache.put(key, data, ttl_s=self.cache_ttl_s)
                self._audit(args, data, ok=True)
                return ToolResult(
                    ok=True, tool=self.name, data=data, source=self.source,
                    attempts=attempts,
                    latency_ms=(time.perf_counter() - started) * 1000,
                )
            except (TransientToolError, asyncio.TimeoutError) as exc:
                last_err = exc
                if attempts <= self.max_retries:
                    await asyncio.sleep(self.backoff_base_s * (2 ** (attempts - 1)))
                    continue
                break
            except ToolError as exc:
                last_err = exc
                break  # non-transient -> do not retry

        # Exhausted retries / hard error -> record failure, degrade gracefully.
        self.breaker.record_failure()
        self._audit(args, {"error": str(last_err)}, ok=False, degraded=True)
        return ToolResult(
            ok=False, tool=self.name, source=self.source, degraded=True,
            attempts=attempts, error=str(last_err),
            data=self._fallback(args, str(last_err)),
            latency_ms=(time.perf_counter() - started) * 1000,
        )

    def _audit(self, args: BaseModel, data: dict[str, Any], *, ok: bool, degraded: bool = False) -> None:
        if self.audit is None:
            return
        # Store request/response HASHES (spec §6), not raw bodies, in the audit trail.
        self.audit.write(
            trace_id=getattr(args, "trace_id", "no-trace"),
            kind="tool_call",
            actor=f"tool.{self.name}",
            verdict="ok" if ok else "error",
            detail={
                "source": self.source,
                "request_hash": self.audit.hash_of(args.model_dump(mode="json")),
                "response_hash": self.audit.hash_of(data),
                "degraded": degraded,
            },
        )

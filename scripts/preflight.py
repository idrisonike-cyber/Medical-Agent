"""Go-live preflight checklist (run/operate Phase 4, step 1).

Checks each go-live prerequisite against the ACTUAL environment and prints
PASS / FAIL / MANUAL per item. Exits non-zero if any hard technical item fails —
go-live must not proceed until every hard item is PASS and every MANUAL item is
signed off by a human. This script performs NO live calls and flips NOTHING.
"""
from __future__ import annotations

import os
import socket
import sys
from pathlib import Path
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mia.config import get_settings  # noqa: E402
from mia.tools import build_toolbox  # noqa: E402

PASS, FAIL, MANUAL = "PASS", "FAIL", "MANUAL"
rows: list[tuple[str, str, str]] = []


def check(name: str, status: str, detail: str) -> None:
    rows.append((name, status, detail))


def _reachable(url: str | None) -> bool:
    if not url:
        return False
    try:
        u = urlparse(url if "://" in url else f"//{url}", scheme="tcp")
        host, port = u.hostname, u.port or 5432
        with socket.create_connection((host, port), timeout=2):
            return True
    except OSError:
        return False


def main() -> int:
    s = get_settings()

    # 1) API keys present as environment variables only.
    key_vars = ["ANTHROPIC_API_KEY", "UMLS_API_KEY", "NCBI_API_KEY", "OPENFDA_API_KEY"]
    present = [k for k in key_vars if os.getenv(k)]
    check("API keys as env vars",
          PASS if present else FAIL,
          f"present: {present or 'NONE'}; required for live LLM + terminology/evidence APIs")

    # 2) No hard-coded secrets in source (belt-and-braces).
    import subprocess
    try:
        hits = subprocess.run(
            ["grep", "-rIlE", r"(sk-[a-zA-Z0-9]{20}|api_key\s*=\s*[\"'][^\"']+[\"'])",
             str(Path(__file__).resolve().parents[1] / "src")],
            capture_output=True, text=True).stdout.strip()
        check("No hard-coded secrets in src", PASS if not hits else FAIL,
              hits or "none found (keys read from env only)")
    except FileNotFoundError:
        check("No hard-coded secrets in src", MANUAL, "grep unavailable; verify manually")

    # 3) Live tool adapters implemented (mock-first build ships _call_live as a stub).
    box = build_toolbox(s)
    unimpl = []
    for name, tool in box.items():
        if tool.external:
            src = tool._call_live.__func__.__qualname__
            # Base class stub raises NotImplementedError; a real override changes qualname.
            if src.startswith("MedicalTool."):
                unimpl.append(name)
    check("Live tool adapters implemented", FAIL if unimpl else PASS,
          f"still stubbed (_call_live raises): {unimpl}" if unimpl else "all external tools have live adapters")

    # 4) LLM provider configured for live.
    provider = s.section("llm.provider")
    check("LLM provider (live)", FAIL if provider == "mock" else PASS,
          f"llm.provider={provider} (must be a real provider + ANTHROPIC_API_KEY)")

    # 5) Real Postgres reachable.
    db_url = os.getenv("DATABASE_URL") or os.getenv("POSTGRES_URL")
    check("Postgres reachable (TLS)", PASS if _reachable(db_url) else FAIL,
          f"DATABASE_URL={'set' if db_url else 'unset'}; reachable={_reachable(db_url)}")

    # 6) Vector store reachable.
    qurl = os.getenv("QDRANT_URL") or os.getenv("VECTOR_STORE_URL")
    check("Vector store reachable", PASS if _reachable(qurl) else FAIL,
          f"QDRANT_URL={'set' if qurl else 'unset'}; reachable={_reachable(qurl)}")

    # 7) Append-only, backed-up audit storage.
    audit_backend = s.section("memory.audit_backend")
    check("Audit storage append-only + backed up", FAIL if audit_backend == "memory" else MANUAL,
          f"audit_backend={audit_backend} (in-memory is not durable; need append-only Postgres + backup)")

    # 8) MockMode must be OFF for live.
    check("MockMode OFF", FAIL if s.mock_mode else PASS,
          f"runtime.mock_mode={s.mock_mode} (must be false for live)")

    # 9-13) Organisational / manual sign-offs (cannot be verified by code).
    check("De-id verified on real-schema sample", MANUAL, "requires real (non-mock) sample data review")
    check("DPAs / consent scopes per jurisdiction", MANUAL, "legal/compliance sign-off")
    check("Human-review queue staffed", MANUAL, "operations sign-off")
    check("Rollback plan stated", MANUAL, "see RUNBOOK; confirm on-call ownership")
    check("Clinical governance sign-off", MANUAL, "REQUIRED before any patient-facing delivery")

    # Report.
    width = max(len(n) for n, _, _ in rows)
    print("=" * (width + 60))
    print(" GO-LIVE PREFLIGHT CHECKLIST")
    print("=" * (width + 60))
    for name, status, detail in rows:
        print(f"  [{status:6s}] {name:{width}s}  {detail}")
    hard_fail = [n for n, st, _ in rows if st == FAIL]
    manual = [n for n, st, _ in rows if st == MANUAL]
    print("-" * (width + 60))
    print(f"  hard FAIL : {len(hard_fail)}  -> {hard_fail}")
    print(f"  MANUAL    : {len(manual)} (require human sign-off)")
    ready = not hard_fail
    print(f"\n  GO-LIVE READY: {ready}  "
          f"({'proceed to service flips' if ready else 'BLOCKED - do not flip any service'})")
    return 0 if ready else 1


if __name__ == "__main__":
    raise SystemExit(main())

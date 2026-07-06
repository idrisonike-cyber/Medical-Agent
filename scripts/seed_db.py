"""Seed synthetic FHIR patients into the mock central DB (spec §7)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mia.eval.dataset import generate_golden_dataset  # noqa: E402


def main() -> None:
    cases = generate_golden_dataset()
    print(f"Seeded {len(cases)} synthetic patients (eval-000 .. eval-{len(cases)-1:03d}) "
          f"plus built-in patient-001/002/003.")
    for c in cases[:5]:
        print(f"  {c.patient_ref}  audience={c.audience.value}  tags={c.tags}")


if __name__ == "__main__":
    main()

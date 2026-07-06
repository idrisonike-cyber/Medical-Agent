"""Secure re-identification map (spec §3.3, §3.4).

Maps a de-identified pseudonym <-> the real internal patient reference. This map
is the ONLY place the linkage exists and it NEVER leaves the system in an envelope.
Access is mediated by the MemoryRouter, which permits reads only from the layers
allowed by ``memory.phi_readable_layers`` in config (Perception + Delivery).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field


def make_pseudonym(patient_ref: str, salt: str = "mia-static-salt") -> str:
    """Deterministic pseudonym so the same patient maps consistently within a
    deployment, without exposing the real id. Production uses a secret salt in a KMS."""
    digest = hashlib.sha256(f"{salt}:{patient_ref}".encode("utf-8")).hexdigest()
    return f"PSN-{digest[:16]}"


@dataclass
class ReidMap:
    _forward: dict[str, str] = field(default_factory=dict)   # patient_ref -> pseudonym
    _reverse: dict[str, str] = field(default_factory=dict)   # pseudonym -> patient_ref

    def pseudonymize(self, patient_ref: str) -> str:
        psn = self._forward.get(patient_ref)
        if psn is None:
            psn = make_pseudonym(patient_ref)
            self._forward[patient_ref] = psn
            self._reverse[psn] = patient_ref
        return psn

    def reidentify(self, pseudonym: str) -> str | None:
        return self._reverse.get(pseudonym)

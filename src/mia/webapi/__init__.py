"""Web API package — a thin HTTP surface over the MIA engine for the React UI.

Exposes three capability groups (see ``server.py``):
  * insights  — run a patient/audience through the graph and return the insight
  * reviews   — the HITL clinician-review queue (submit / list / inspect / decide)
  * eval      — the latest eval + red-team report

Everything runs in mock mode by default (``config.yaml`` ``runtime.mock_mode``),
so the UI works fully offline with no external providers.
"""
from .server import app, create_web_app

__all__ = ["app", "create_web_app"]

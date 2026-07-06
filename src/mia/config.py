"""Typed configuration loader.

Loads ``config.yaml`` once and exposes it as a lightweight settings object.
Kept dependency-light (PyYAML only) so the core is testable without the full stack.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

# Repo-root config.yaml (two levels up from src/mia/).
_DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config.yaml"


class Settings:
    """Dot/dict access over the parsed YAML with a couple of typed helpers."""

    def __init__(self, data: dict[str, Any]) -> None:
        self._data = data

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, default)

    def section(self, dotted: str, default: Any = None) -> Any:
        """Fetch a nested value by dotted path, e.g. ``guardrails.g4_grounding.max_stripped_fraction``."""
        node: Any = self._data
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    @property
    def mock_mode(self) -> bool:
        # Env override wins so CI / demos can force offline mode explicitly.
        env = os.getenv("MIA_MOCK_MODE")
        if env is not None:
            return env.lower() in {"1", "true", "yes"}
        return bool(self.section("runtime.mock_mode", True))

    @property
    def raw(self) -> dict[str, Any]:
        return self._data


@lru_cache(maxsize=None)
def get_settings(path: str | os.PathLike[str] | None = None) -> Settings:
    cfg_path = Path(path) if path else _DEFAULT_CONFIG_PATH
    if not cfg_path.exists():
        # Safe defaults so imports never explode in a bare environment.
        return Settings({"runtime": {"mock_mode": True}})
    with cfg_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    return Settings(data)

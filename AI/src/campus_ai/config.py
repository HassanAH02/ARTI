"""Configuration loading.

All tunable values (paths, valid sensor ranges, model settings) live in ``config.yaml`` so the
code never hard-codes them. Paths in the file are relative to the project root (the ``AI`` folder)
and are resolved to absolute paths here, so scripts work from any working directory.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "config.yaml"


class ConfigError(RuntimeError):
    """Raised when the configuration file is missing or incomplete."""


REQUIRED_SECTIONS = ("project", "paths", "occupancy", "noshow", "models", "ghost_audit")


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Read the YAML config and return it as a dict with absolute paths.

    Falls back to ``config.example.yaml`` if ``config.yaml`` does not exist, so a fresh clone runs.
    """
    path = Path(path) if path else DEFAULT_CONFIG
    if not path.exists():
        example = ROOT / "config.example.yaml"
        if path == DEFAULT_CONFIG and example.exists():
            path = example
        else:
            raise ConfigError(f"Config file not found: {path}")
    try:
        with open(path, encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"Config file {path} is not valid YAML: {exc}") from exc

    missing = [s for s in REQUIRED_SECTIONS if s not in cfg]
    if missing:
        raise ConfigError(f"Config file {path} is missing sections: {missing}")

    cfg["paths"] = {k: str((ROOT / v).resolve()) for k, v in cfg["paths"].items()}
    return cfg

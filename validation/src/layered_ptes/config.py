"""Load and merge configurations."""

from __future__ import annotations

import copy
from pathlib import Path

import yaml

# Folder that holds config/, data/ and src/ (this file is src/layered_ptes/config.py).
REPO_ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path, overrides: dict | None = None) -> dict:
    """Load a YAML configuration, optionally deep-merging a dict of overrides.

    Parameters
    ----------
    path
        Path to a YAML configuration.
    overrides
        Nested dict whose values replace those of the configuration (deep merge).
    """
    with open(path) as f:
        cfg = yaml.safe_load(f)
    if overrides:
        cfg = deep_update(cfg, overrides)
    return cfg


def deep_update(base: dict, updates: dict) -> dict:
    """Recursively merge ``updates`` into a copy of ``base``."""
    out = copy.deepcopy(base)
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_update(out[key], value)
        else:
            out[key] = value
    return out


def resolve_path(p: str | Path) -> Path:
    """Resolve a possibly-relative data path against the repository root."""
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p

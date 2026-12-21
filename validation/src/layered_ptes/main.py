"""Run the model: configuration, time series, network, optimisation.

:func:`run` returns a :class:`Result`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pypsa

from .config import deep_update, load_config
from .network import build_network
from .preprocessing import build_cop, build_profiles, build_ptes_dataset
from .solve import solve_network


@dataclass
class Result:
    """Configuration, inputs and network of one run."""

    cfg: dict
    profiles: dict
    cops: dict
    ptes_ds: Any
    network: pypsa.Network


def run(config: str | Path | dict, overrides: dict | None = None,
        solve: bool = True) -> Result:
    """Build the network of a configuration and, optionally, solve it.

    Parameters
    ----------
    config
        Path to a YAML configuration, or an already loaded configuration dict.
    overrides
        Nested dict of values that replace those of the configuration.
    solve
        If ``False``, builds the network but skips the optimisation.
    """
    cfg = config if isinstance(config, dict) else load_config(config, overrides)
    if isinstance(config, dict) and overrides:
        cfg = deep_update(cfg, overrides)

    profiles = build_profiles(cfg)
    cops = build_cop(cfg, profiles)
    ptes_ds = build_ptes_dataset(cfg, cops)
    n = build_network(cfg, profiles, cops, ptes_ds)
    if solve:
        solve_network(n, cfg, ptes_ds)
    return Result(cfg=cfg, profiles=profiles, cops=cops, ptes_ds=ptes_ds, network=n)

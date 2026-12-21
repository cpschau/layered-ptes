"""Stored volumes and energy of a solved network."""

from __future__ import annotations

import numpy as np
import pandas as pd


def layer_soc_m3(n, cfg) -> pd.DataFrame:
    """Volume of each layer [m3]."""
    node, hs, L = cfg["node"], cfg["heat_system"], len(cfg["ptes"]["layer_temperatures"])
    snapshots = n.snapshots
    return pd.DataFrame({
        li: (n.stores_t.e[f"{node} {hs} water pits layer {li}"]
             if f"{node} {hs} water pits layer {li}" in n.stores_t.e.columns
             else pd.Series(0.0, index=snapshots))
        for li in range(L)
    }, index=snapshots)


def layer_soc_mwh(n, cfg, ptes_ds) -> pd.DataFrame:
    """Stored energy of each layer [MWh]: volume * rho * c_p * (T_layer - T_bottom)."""
    L = len(cfg["ptes"]["layer_temperatures"])
    m3_to_mwh = np.asarray(ptes_ds["m3_to_mwh"].values, dtype=float)
    soc_m3 = layer_soc_m3(n, cfg)
    return soc_m3.mul(pd.Series(m3_to_mwh, index=range(L)), axis=1)


def total_soc_energy(n, cfg, ptes_ds) -> pd.Series:
    """Stored energy of the PTES [MWh], summed over the layers."""
    return layer_soc_mwh(n, cfg, ptes_ds).sum(axis=1).rename("SOC_MWh")

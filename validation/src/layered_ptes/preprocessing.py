"""Build the time series, heat-pump COPs and PTES parameters of the model.

* ambient temperature    -- hourly file
* forward temperature    -- CentralHeatingTemperatureApproximator
* return temperature     -- constant
* heat load              -- heating-degree-day demand
* electricity price      -- constant with optional seasonal and daily swings
* solar thermal          -- collector output from an hourly in-plane irradiance file
* air heat-pump COP      -- CentralHeatingCopApproximator
* PTES parameter dataset -- PtesApproximator
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from .approximators.central_heating_cop import CentralHeatingCopApproximator
from .approximators.central_heating_temperature import (
    CentralHeatingTemperatureApproximator,
)
from .approximators.ptes import PtesApproximator
from .config import resolve_path


# ---------------------------------------------------------------------------
# Snapshots + ambient temperature
# ---------------------------------------------------------------------------
def _full_year_ambient(cfg: dict) -> pd.Series:
    """Hourly ambient temperature of the whole year of the file [degC]."""
    df = pd.read_csv(resolve_path(cfg["profiles"]["ambient"]["file"]), index_col=0,
                     parse_dates=True)
    return df.iloc[:, 0]


def build_ambient(cfg: dict) -> pd.Series:
    """Hourly ambient temperature on the snapshots of the model.

    The file sets the hourly time axis; ``snapshots: {start, end}`` restricts it to
    the optimised period.
    """
    amb = _full_year_ambient(cfg)
    amb.index.name = "snapshot"
    amb = amb.rename("ambient_T")
    win = cfg.get("snapshots")
    if win:
        amb = amb.loc[win.get("start"):win.get("end")]
    return amb


# ---------------------------------------------------------------------------
# Forward and return temperature
# ---------------------------------------------------------------------------
def build_forward_temperature(cfg: dict, ambient: pd.Series, node: str) -> pd.Series:
    """District-heating forward temperature from CentralHeatingTemperatureApproximator."""
    dh = cfg["dh"]
    name_idx = pd.Index([node], name="name")
    amb_da = xr.DataArray(
        ambient.values[:, None],
        dims=("time", "name"),
        coords={"time": ambient.index.values, "name": name_idx},
    )
    # max/min/return must be array-like (the approximator does `any(... < ...)`).
    def one(v):
        return xr.DataArray([float(v)], dims=("name",), coords={"name": name_idx})
    approx = CentralHeatingTemperatureApproximator(
        ambient_temperature=amb_da,
        max_forward_temperature=one(dh["max_forward_T"]),
        min_forward_temperature=one(dh["min_forward_T"]),
        fixed_return_temperature=one(dh["return_T"]),
        lower_threshold_ambient_temperature=dh["lower_threshold_ambient"],
        upper_threshold_ambient_temperature=dh["upper_threshold_ambient"],
        rolling_window_ambient_temperature=dh["rolling_window_hours"],
    )
    fwd = approx.forward_temperature.sel(name=node).to_pandas()
    return fwd.rename("fwd_T")


def build_return_temperature(cfg: dict, snapshots: pd.Index) -> pd.Series:
    return pd.Series(
        np.full(len(snapshots), cfg["dh"]["return_T"]), index=snapshots, name="ret_T"
    )


# ---------------------------------------------------------------------------
# Heat load
# ---------------------------------------------------------------------------
def build_heat_load(cfg: dict, snapshots: pd.Index, ambient: pd.Series) -> pd.Series:
    """Heating-degree-day demand [MW].

    A fixed annual demand is split into a space-heating part distributed by
    HDD = max(0, ref_T - T_amb) (zero in the configured summer months) and a flat
    domestic-hot-water part. Both are normalised over the whole year of the
    ambient file, so a shorter optimisation period receives its share of the
    annual demand.
    """
    h = cfg["profiles"]["load"]["hdd"]
    annual = float(h["annual_GWh"]) * 1e3                       # MWh/yr (incl. grid loss)
    sh_frac = float(h.get("space_heating_frac", 0.6))
    ref_T = float(h.get("ref_T", 17.0))
    no_sh = set(h.get("no_space_heating_months", [6, 7, 8]))
    full_amb = _full_year_ambient(cfg)
    full_hdd = (ref_T - full_amb).clip(lower=0.0)
    full_hdd = full_hdd.where(~pd.Index(full_amb.index).month.isin(no_sh), 0.0)
    amb = ambient.reindex(snapshots).ffill().bfill()
    hdd = (ref_T - amb).clip(lower=0.0)
    hdd = hdd.where(~pd.Index(snapshots).month.isin(no_sh), 0.0)
    space = sh_frac * annual * hdd / full_hdd.sum()             # MW per hour
    dhw = (1.0 - sh_frac) * annual / len(full_amb)              # flat MW (full-year basis)
    return pd.Series((space + dhw).values, index=snapshots, name="heat_load_MW")


# ---------------------------------------------------------------------------
# Electricity price
# ---------------------------------------------------------------------------
def build_elec_price(cfg: dict, snapshots: pd.Index) -> pd.Series:
    """Electricity price [EUR/MWh]: a base value with optional cosine swings."""
    p = cfg["profiles"]["elec_price"]
    days = (snapshots - snapshots[0]).total_seconds() / 86400
    hours_of_day = (days * 24) % 24
    price = (
        p["base_EUR_MWh"]
        + p["seasonal_amplitude_EUR_MWh"] * np.cos(2 * np.pi * (days - p["peak_day"]) / 365)
        + p["daily_amplitude_EUR_MWh"] * np.cos(2 * np.pi * (hours_of_day - p["peak_hour"]) / 24)
    )
    return pd.Series(np.maximum(price, 0.0), index=snapshots, name="elec_price_EUR_MWh")


# ---------------------------------------------------------------------------
# Solar-thermal collector capacity factor
# ---------------------------------------------------------------------------
def build_solar_thermal_cf(cfg: dict, ambient: pd.Series) -> pd.Series | None:
    """Solar-thermal collector capacity factor [MW per 1000 m2].

    Flat-plate model as in atlite:
        output = max(0, c0 * I - c1 * (T_sink - T_ambient))   [W/m2]
        p_max_pu = output / 1000                              [MW per 1000 m2]
    where ``I`` is the in-plane irradiance, ``c0`` the optical efficiency and
    ``c1`` the loss coefficient. The sink temperature defaults to the top layer
    temperature of the PTES.
    """
    if not cfg.get("include", {}).get("solar_thermal", True):
        return None
    st = cfg["profiles"]["solar_thermal"]
    snapshots = ambient.index
    irradiance = pd.read_csv(resolve_path(st["file"]), index_col=0, parse_dates=True).iloc[:, 0]
    irradiance = irradiance.reindex(snapshots).ffill().bfill().clip(lower=0.0)

    sink_T = st.get("sink_temperature_C")
    if sink_T is None:
        sink_T = float(max(cfg["ptes"]["layer_temperatures"]))   # top (hottest) layer
    c0, c1 = float(st["c0"]), float(st["c1"])
    output = (c0 * irradiance - c1 * (sink_T - ambient.reindex(snapshots))).clip(lower=0.0)  # W/m2
    cf = output / 1e3                                                               # MW per 1000 m2
    return pd.Series(cf.values, index=snapshots, name="solar_thermal_cf")


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def build_profiles(cfg: dict) -> dict:
    """Build all time series of the model; returns a dict keyed by name."""
    node = cfg["node"]
    ambient = build_ambient(cfg)
    snapshots = ambient.index
    fwd_T = build_forward_temperature(cfg, ambient, node)
    return {
        "snapshots": snapshots,
        "ambient": ambient,
        "fwd_T": fwd_T,
        "ret_T": build_return_temperature(cfg, snapshots),
        "heat_load": build_heat_load(cfg, snapshots, ambient),
        "elec_price": build_elec_price(cfg, snapshots),
        "solar_thermal_cf": build_solar_thermal_cf(cfg, ambient),
    }


# ---------------------------------------------------------------------------
# COP profiles
# ---------------------------------------------------------------------------
def _as_node_da(series_or_array, snapshots, node) -> xr.DataArray:
    name_idx = pd.Index([node], name="name")
    arr = np.asarray(series_or_array, dtype=float).reshape(-1, 1)
    return xr.DataArray(
        arr, dims=("time", "name"),
        coords={"time": np.asarray(snapshots), "name": name_idx},
    )


def cop_central(source_in, sink_in, sink_out, cfg_hp, source_out=None) -> xr.DataArray:
    """Central-heating heat-pump COP from the approximation of Jensen et al. (2018).

    ``source_out`` sets the evaporator outlet temperature; when ``None`` it is
    ``source_in - heat_source_cooling``.
    """
    if source_out is None:
        source_out = source_in - cfg_hp["heat_source_cooling"]
    return CentralHeatingCopApproximator(
        sink_outlet_temperature_celsius=sink_out,
        sink_inlet_temperature_celsius=sink_in,
        source_inlet_temperature_celsius=source_in,
        source_outlet_temperature_celsius=source_out,
        refrigerant=cfg_hp["refrigerant"],
        delta_t_pinch_point=cfg_hp["delta_t_pinch_point"],
        isentropic_compressor_efficiency=cfg_hp["isentropic_compressor_efficiency"],
        heat_loss=cfg_hp["heat_loss"],
        min_delta_t_lift=cfg_hp["min_delta_t_lift"],
    ).cop


def build_cop(cfg: dict, profiles: dict) -> dict:
    """Air-source heat-pump COP and the forward, return and ambient DataArrays.

    Air source: source_in = sink_in = min(T_ambient, T_ret). The COP of the PTES
    booster is computed in ``PtesApproximator.booster_cop``.
    """
    node = cfg["node"]
    snapshots = profiles["snapshots"]
    fwd_da = _as_node_da(profiles["fwd_T"], snapshots, node)
    ret_da = xr.DataArray(
        np.array([float(profiles["ret_T"].iloc[0])]),
        dims=("name",),
        coords={"name": pd.Index([node], name="name")},
    )
    amb_da = _as_node_da(profiles["ambient"], snapshots, node)

    cfg_hp = cfg["hp_cop"]
    air_source_in = xr.where(amb_da < ret_da, amb_da, ret_da)
    air_sink_in = xr.where(amb_da > ret_da, ret_da, amb_da)
    cop_air = cop_central(air_source_in, air_sink_in, fwd_da, cfg_hp).clip(min=0)

    return {
        "fwd_da": fwd_da,
        "ret_da": ret_da,
        "amb_da": amb_da,
        "cop_air": cop_air,
    }


# ---------------------------------------------------------------------------
# PTES parameter dataset
# ---------------------------------------------------------------------------
def build_ptes_dataset(cfg: dict, cops: dict) -> xr.Dataset:
    """Pre-computed PTES parameters (m3 to MWh, charging availability, ...).

    All per-link efficiencies of the layered PTES, including the booster COP at
    the deposit layer, are returned in one dataset by ``PtesApproximator``.
    """
    ptes = cfg["ptes"]
    layers = ptes["layer_temperatures"]
    # Operating store boundaries default to the layer span; design boundaries to
    # the configured design temperatures (only their ratio enters via e_max_pu).
    top_temperature = float(ptes.get("top_temperature", max(layers)))
    bottom_temperature = float(ptes.get("bottom_temperature", min(layers)))
    cfg_hp = cfg["hp_cop"]
    cop_approximation_params = {
        "refrigerant": cfg_hp["refrigerant"],
        "heat_exchanger_pinch_point_temperature_difference": cfg_hp["delta_t_pinch_point"],
        "isentropic_compressor_efficiency": cfg_hp["isentropic_compressor_efficiency"],
        "heat_loss": cfg_hp["heat_loss"],
        "min_delta_t_lift": cfg_hp["min_delta_t_lift"],
    }
    # Booster source-side cooling depth: the configured value, falling back to the
    # generic heat-source cooling used elsewhere for HP COPs.
    booster_source_dt = float(
        ptes.get("booster_source_dt", cfg_hp.get("heat_source_cooling", 6.0))
    )
    approximator = PtesApproximator(
        forward_temperature=cops["fwd_da"],
        return_temperature=cops["ret_da"],
        layer_temperatures=layers,
        top_temperature=top_temperature,
        bottom_temperature=bottom_temperature,
        design_top_temperature=ptes["design_top_temperature"],
        design_bottom_temperature=ptes["design_bottom_temperature"],
        design_standing_losses=ptes["design_standing_losses"],
        cop_approximation_params=cop_approximation_params,
        booster_source_dt=booster_source_dt,
        standing_loss_reference_temperature=ptes.get("standing_loss_reference_temperature"),
        booster_min_lift=bool(ptes.get("booster_min_lift", False)),
    )
    return approximator.to_dataset()

# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Build district heating subnode demand data for prepare_sector_network.

Extends energy/heat totals, district heat shares, industrial demand, and
time-series data to include subnodes.
"""

import logging
from pathlib import Path

import geopandas as gpd
import pandas as pd
import xarray as xr

from scripts._helpers import configure_logging, set_scenario_config

logger = logging.getLogger(__name__)

DEMAND_ALLOCATION_MODES = {
    "base_region_capped",
    "country_capped",
    "uncapped",
    "isi_scaled",
}
RAW_DEMAND_COLUMN = "raw_yearly_heat_demand_MWh"


def _compute_useful_heat_for_cluster(
    cluster: str,
    pop_weighted_energy_totals: pd.DataFrame,
    pop_weighted_heat_totals: pd.DataFrame,
    heating_efficiencies: pd.DataFrame,
    space_heat_reduction: float = 0.0,
) -> float:
    """
    Compute total useful heat demand (MWh) for a cluster using space heat from
    heat_totals and water heat from energy_totals.
    """
    ct = cluster[:2]
    cluster_heat = _get_row(pop_weighted_heat_totals, cluster)
    cluster_energy = _get_row(pop_weighted_energy_totals, cluster)

    total_useful_heat_mwh = 0.0
    for sector in ["residential", "services"]:
        for use in ["water", "space"]:
            col = f"total {sector} {use}"
            eff_col = f"total {sector} {use} efficiency"
            eff = (
                _to_scalar(heating_efficiencies.loc[ct, eff_col])
                if eff_col in heating_efficiencies.columns
                and ct in heating_efficiencies.index
                else 1.0
            )
            if use == "space":
                if col in cluster_heat.index:
                    val = _to_scalar(cluster_heat[col])
                    total_useful_heat_mwh += (
                        val * eff * (1 - space_heat_reduction) * 1e6
                    )
            else:
                if col in cluster_energy.index:
                    val = _to_scalar(cluster_energy[col])
                    total_useful_heat_mwh += val * eff * 1e6
    return total_useful_heat_mwh


def _to_scalar(val):
    """
    Convert a pandas Series, DataFrame, or array-like to a scalar float.

    Parameters
    ----------
    val : scalar, pandas.Series, pandas.DataFrame, or array-like
        Value to convert.

    Returns
    -------
    float
        Scalar float value, or 0.0 if input is None.
    """
    if isinstance(val, pd.Series):
        val = val.iloc[0]
    if isinstance(val, pd.DataFrame):
        val = val.iloc[0, 0]
    if hasattr(val, "item"):
        val = val.item()
    return float(val) if val is not None else 0.0


def _get_row(df, idx):
    """
    Get a row from DataFrame as Series, handling duplicate indices.

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame to extract row from.
    idx : hashable
        Index label of the row to extract.

    Returns
    -------
    pandas.Series
        Row data as Series. If index is duplicated, returns first occurrence.
    """
    result = df.loc[idx]
    return result.iloc[0] if isinstance(result, pd.DataFrame) else result


def resolve_demand_allocation(config: dict) -> str:
    """Resolve the subnode demand-allocation mode; use_isi_data_assumptions selects isi_scaled."""
    subnode_config = (
        config.get("sector", {}).get("district_heating", {}).get("subnodes", {})
    )
    configured = subnode_config.get("demand_allocation")
    legacy_isi = subnode_config.get("use_isi_data_assumptions", False)

    if legacy_isi:
        mode = "isi_scaled"
        if configured is not None and configured != "isi_scaled":
            logger.warning(
                "Legacy use_isi_data_assumptions=true overrides the configured "
                "demand_allocation mode '%s' with 'isi_scaled'.",
                configured,
            )
    else:
        mode = "base_region_capped" if configured is None else str(configured)

    if mode not in DEMAND_ALLOCATION_MODES:
        raise ValueError(
            f"Unknown district-heating subnode demand_allocation '{mode}'. "
            f"Expected one of {sorted(DEMAND_ALLOCATION_MODES)}."
        )
    return mode


def _useful_heat_by_cluster(
    pop_weighted_energy_totals: pd.DataFrame,
    pop_weighted_heat_totals: pd.DataFrame,
    heating_efficiencies: pd.DataFrame,
    space_heat_reduction: float,
) -> pd.Series:
    """Return residential/services useful heat before DH losses in MWh/a."""
    common = pop_weighted_energy_totals.index.intersection(
        pop_weighted_heat_totals.index
    )
    return pd.Series(
        {
            cluster: _compute_useful_heat_for_cluster(
                cluster,
                pop_weighted_energy_totals,
                pop_weighted_heat_totals,
                heating_efficiencies,
                space_heat_reduction,
            )
            for cluster in common
        },
        dtype=float,
    )


def resolve_subnode_demands(
    subnodes: gpd.GeoDataFrame,
    district_heat_share: pd.DataFrame,
    pop_weighted_energy_totals: pd.DataFrame,
    pop_weighted_heat_totals: pd.DataFrame,
    heating_efficiencies: pd.DataFrame,
    district_heating_loss: float,
    demand_allocation: str,
    space_heat_reduction: float = 0.0,
    isi_scale_by_country: pd.Series | None = None,
) -> tuple[gpd.GeoDataFrame, pd.Series]:
    """
    Resolve one effective city-demand table and residual parent DH targets.

    The returned GeoDataFrame keeps the input demand in
    ``raw_yearly_heat_demand_MWh`` and stores the effective demand in the
    established ``yearly_heat_demand_MWh`` column.  Parent targets are DH
    generation including network losses, in MWh/a.
    """
    if demand_allocation not in DEMAND_ALLOCATION_MODES:
        raise ValueError(f"Unknown demand allocation mode: {demand_allocation}")

    effective = subnodes.copy()
    if effective.empty and "yearly_heat_demand_MWh" not in effective.columns:
        effective["yearly_heat_demand_MWh"] = pd.Series(dtype=float)
    if RAW_DEMAND_COLUMN not in effective.columns:
        effective[RAW_DEMAND_COLUMN] = effective["yearly_heat_demand_MWh"]
    effective[RAW_DEMAND_COLUMN] = pd.to_numeric(
        effective[RAW_DEMAND_COLUMN], errors="raise"
    )
    if (effective[RAW_DEMAND_COLUMN] < 0).any():
        raise ValueError("District-heating subnode demands must be non-negative.")

    useful_heat = _useful_heat_by_cluster(
        pop_weighted_energy_totals,
        pop_weighted_heat_totals,
        heating_efficiencies,
        space_heat_reduction,
    )
    original_fraction = district_heat_share["district fraction of node"].astype(float)
    parent_budget = (
        original_fraction.reindex(useful_heat.index).fillna(0.0)
        * useful_heat
        * (1 + district_heating_loss)
    )
    parent_residual = parent_budget.copy()

    if effective.empty:
        effective["demand_scaling_factor"] = pd.Series(dtype=float)
        effective["demand_allocation"] = pd.Series(dtype=str)
        return effective, parent_residual

    missing_parents = set(effective["cluster"]) - set(useful_heat.index)
    if missing_parents:
        raise KeyError(
            "Subnode parent clusters are missing from the heat-demand inputs: "
            f"{sorted(missing_parents)}"
        )

    candidate = effective[RAW_DEMAND_COLUMN].copy()
    if demand_allocation == "isi_scaled":
        if isi_scale_by_country is None:
            raise ValueError("isi_scaled requires country-specific ISI scale factors.")
        country = effective["cluster"].str[:2]
        scales = country.map(isi_scale_by_country)
        missing_countries = sorted(country[scales.isna()].unique())
        if missing_countries:
            logger.warning(
                "No ISI demand scaling factor for %s; retaining raw city demands.",
                missing_countries,
            )
        candidate *= scales.fillna(1.0).to_numpy()

    effective["yearly_heat_demand_MWh"] = candidate
    candidate_by_parent = effective.groupby("cluster")["yearly_heat_demand_MWh"].sum()

    if demand_allocation in {"base_region_capped", "isi_scaled"}:
        parent_scale = (
            parent_budget.reindex(candidate_by_parent.index)
            .div(candidate_by_parent.replace(0.0, pd.NA))
            .clip(upper=1.0)
            .fillna(1.0)
        )
        effective["yearly_heat_demand_MWh"] *= effective["cluster"].map(parent_scale)
        effective_by_parent = effective.groupby("cluster")[
            "yearly_heat_demand_MWh"
        ].sum()
        parent_residual = (
            parent_budget - effective_by_parent.reindex(parent_budget.index).fillna(0.0)
        ).clip(lower=0.0)

    elif demand_allocation == "uncapped":
        parent_residual = (
            parent_budget - candidate_by_parent.reindex(parent_budget.index).fillna(0.0)
        ).clip(lower=0.0)

    else:  # country_capped
        parent_country = parent_budget.index.to_series().str[:2]
        city_country = effective["cluster"].str[:2]
        budget_by_country = parent_budget.groupby(parent_country).sum()
        candidate_by_country = effective.groupby(city_country)[
            "yearly_heat_demand_MWh"
        ].sum()
        country_scale = (
            budget_by_country.reindex(candidate_by_country.index)
            .div(candidate_by_country.replace(0.0, pd.NA))
            .clip(upper=1.0)
            .fillna(1.0)
        )
        effective["yearly_heat_demand_MWh"] *= city_country.map(country_scale)
        effective_by_parent = effective.groupby("cluster")[
            "yearly_heat_demand_MWh"
        ].sum()

        # Local positive residuals are the donor pool.  If a city's raw demand
        # exceeds its parent's budget, residual DH in all other regions of the
        # country is reduced proportionally so the national total is conserved.
        local_residual = (
            parent_budget - effective_by_parent.reindex(parent_budget.index).fillna(0.0)
        ).clip(lower=0.0)
        effective_by_country = effective.groupby(effective["cluster"].str[:2])[
            "yearly_heat_demand_MWh"
        ].sum()
        for country_code in candidate_by_country.index:
            country_mask = parent_country == country_code
            target = max(
                0.0,
                _to_scalar(budget_by_country.get(country_code, 0.0))
                - _to_scalar(effective_by_country.get(country_code, 0.0)),
            )
            donor_total = local_residual.loc[country_mask].sum()
            if target > 0.0 and donor_total <= 0.0:
                raise ValueError(
                    f"Country {country_code} has {target:.3f} MWh of residual DH "
                    "but no base-region donor demand."
                )
            factor = target / donor_total if donor_total > 0.0 else 0.0
            parent_residual.loc[country_mask] = (
                local_residual.loc[country_mask] * factor
            )

    effective_by_parent = effective.groupby("cluster")["yearly_heat_demand_MWh"].sum()
    maximum_split = useful_heat * (1 + district_heating_loss)
    invalid = effective_by_parent[
        effective_by_parent
        > maximum_split.reindex(effective_by_parent.index) * (1 + 1e-9)
    ]
    if not invalid.empty:
        details = ", ".join(
            f"{cluster}: {demand / 1e6:.3f} > "
            f"{maximum_split.loc[cluster] / 1e6:.3f} TWh/a"
            for cluster, demand in invalid.items()
        )
        raise ValueError(
            "Effective city demand exceeds its parent region's total useful "
            f"heat including DH losses ({details})."
        )

    raw = effective[RAW_DEMAND_COLUMN]
    effective["demand_scaling_factor"] = (
        effective["yearly_heat_demand_MWh"].div(raw.replace(0.0, pd.NA)).fillna(1.0)
    )
    effective["demand_allocation"] = demand_allocation

    for cluster, demand in effective_by_parent.items():
        logger.info(
            "Cluster %s: raw city DH %.3f TWh, effective %.3f TWh, "
            "original parent DH %.3f TWh, residual parent DH %.3f TWh",
            cluster,
            effective.loc[effective["cluster"] == cluster, RAW_DEMAND_COLUMN].sum()
            / 1e6,
            demand / 1e6,
            parent_budget.get(cluster, 0.0) / 1e6,
            parent_residual.get(cluster, 0.0) / 1e6,
        )

    return effective, parent_residual


def extend_district_heat_share(
    district_heat_share: pd.DataFrame,
    subnodes: gpd.GeoDataFrame,
    pop_weighted_energy_totals: pd.DataFrame,
    pop_weighted_heat_totals: pd.DataFrame,
    heating_efficiencies: pd.DataFrame,
    district_heating_loss: float,
    space_heat_reduction: float = 0.0,
    parent_dh_residual_mwh: pd.Series | None = None,
) -> pd.DataFrame:
    """
    Extend district heat share DataFrame to include subnodes.

    Effective subnode demands must be resolved before calling this function.
    Parent fractions are set from the explicit residual-DH targets and
    rebalanced to preserve the remaining rural heat demand.

    Parameters
    ----------
    district_heat_share : pandas.DataFrame
        District heat shares indexed by cluster name.
    subnodes : geopandas.GeoDataFrame
        Subnodes with cluster, name, and yearly_heat_demand_MWh columns.
    pop_weighted_energy_totals : pandas.DataFrame
        Population-weighted energy totals by cluster.
    pop_weighted_heat_totals : pandas.DataFrame
        Population-weighted heat totals by cluster.
    heating_efficiencies : pandas.DataFrame
        Heating efficiencies by country code.
    district_heating_loss : float
        District heating network loss factor (e.g. 0.15 for 15% loss).
    space_heat_reduction : float, optional
        Fraction of space heating demand reduction, by default 0.0.
    parent_dh_residual_mwh : pandas.Series, optional
        Residual parent-region DH generation including network losses. If
        omitted, it is derived locally from the effective subnode demands.

    Returns
    -------
    pandas.DataFrame
        Extended district heat share with subnodes added.
    """
    if len(subnodes) == 0:
        return district_heat_share.copy()

    extended_share = district_heat_share.copy()

    if "district fraction before subnodes" not in extended_share.columns:
        extended_share["district fraction before subnodes"] = extended_share[
            "district fraction of node"
        ].copy()
    # Keep a copy of the original urban fraction to re-balance after splitting out subnodes
    if "urban fraction before subnodes" not in extended_share.columns:
        extended_share["urban fraction before subnodes"] = extended_share[
            "urban fraction"
        ].copy()

    extended_share["parent_node"] = extended_share.index.to_series()

    useful_heat = _useful_heat_by_cluster(
        pop_weighted_energy_totals,
        pop_weighted_heat_totals,
        heating_efficiencies,
        space_heat_reduction,
    )
    original_budget = (
        district_heat_share["district fraction of node"]
        .reindex(useful_heat.index)
        .fillna(0.0)
        * useful_heat
        * (1 + district_heating_loss)
    )
    if parent_dh_residual_mwh is None:
        subnode_sum = subnodes.groupby("cluster")["yearly_heat_demand_MWh"].sum()
        parent_dh_residual_mwh = (
            original_budget - subnode_sum.reindex(original_budget.index).fillna(0.0)
        ).clip(lower=0.0)
    else:
        parent_dh_residual_mwh = parent_dh_residual_mwh.reindex(
            original_budget.index
        ).fillna(original_budget)

    subnode_sum = subnodes.groupby("cluster")["yearly_heat_demand_MWh"].sum()
    for _, subnode in subnodes.iterrows():
        cluster = subnode["cluster"]
        name = subnode["name"]
        total_useful_heat_mwh = useful_heat.get(cluster, 0.0)
        if total_useful_heat_mwh <= 0.0:
            logger.warning(
                "Zero heat demand for cluster %s; skipping %s", cluster, name
            )
            continue
        demand_mwh = subnode["yearly_heat_demand_MWh"]
        extended_share.loc[name] = {
            "original district heat share": demand_mwh
            / (total_useful_heat_mwh * (1 + district_heating_loss)),
            "district fraction of node": 1.0,
            "urban fraction": 1.0,
            "district fraction before subnodes": 0.0,
            "urban fraction before subnodes": 0.0,
            "parent_node": cluster,
        }

    # Country-level reconciliation can also change parent regions without an
    # explicit city.  Therefore apply the residual targets to every base node.
    for cluster, residual_dh_mwh in parent_dh_residual_mwh.items():
        if cluster not in extended_share.index or cluster not in useful_heat.index:
            continue
        total_useful_heat_mwh = useful_heat.loc[cluster]
        if total_useful_heat_mwh <= 0.0:
            continue

        moved_dh_mwh = subnode_sum.get(cluster, 0.0)
        moved_useful_fraction = moved_dh_mwh / (
            total_useful_heat_mwh * (1 + district_heating_loss)
        )
        remaining_useful_fraction = 1.0 - moved_useful_fraction
        if remaining_useful_fraction <= 1e-12:
            new_cluster_fraction = 0.0
            remaining_urban_fraction = 0.0
        else:
            new_cluster_fraction = residual_dh_mwh / (
                total_useful_heat_mwh
                * remaining_useful_fraction
                * (1 + district_heating_loss)
            )
            original_urban_fraction = _to_scalar(
                extended_share.loc[cluster, "urban fraction before subnodes"]
            )
            remaining_urban_fraction = 1.0 - (
                (1.0 - original_urban_fraction) / remaining_useful_fraction
            )
            remaining_urban_fraction = max(0.0, min(1.0, remaining_urban_fraction))

        if new_cluster_fraction > remaining_urban_fraction + 1e-9:
            raise ValueError(
                f"Residual district-heating share for {cluster} "
                f"({new_cluster_fraction:.4f}) exceeds its remaining urban "
                f"share ({remaining_urban_fraction:.4f})."
            )
        extended_share.loc[cluster, "district fraction of node"] = max(
            0.0, new_cluster_fraction
        )
        extended_share.loc[cluster, "urban fraction"] = remaining_urban_fraction

    return extended_share


def extend_pop_weighted_energy_totals(
    pop_weighted_energy_totals: pd.DataFrame,
    pop_weighted_heat_totals: pd.DataFrame,
    subnodes: gpd.GeoDataFrame,
    heating_efficiencies: pd.DataFrame,
    district_heating_loss: float,
    space_heat_reduction: float = 0.0,
) -> pd.DataFrame:
    """
    Extend population-weighted energy totals to include subnodes.

    Creates entries for each subnode by scaling the parent cluster's energy
    profile based on GIS demand data.

    Parameters
    ----------
    pop_weighted_energy_totals : pandas.DataFrame
        Population-weighted energy totals indexed by cluster name.
    pop_weighted_heat_totals : pandas.DataFrame
        Population-weighted heat totals indexed by cluster name.
    subnodes : geopandas.GeoDataFrame
        Subnodes with cluster, name, and yearly_heat_demand_MWh columns.
    heating_efficiencies : pandas.DataFrame
        Heating efficiencies by country code.
    district_heating_loss : float
        District heating network loss factor.
    space_heat_reduction : float, optional
        Fraction of space heating demand reduction, by default 0.0.

    Returns
    -------
    pandas.DataFrame
        Extended energy totals with subnodes added.
    """
    if len(subnodes) == 0:
        return pop_weighted_energy_totals.copy()

    extended_totals = pop_weighted_energy_totals.copy()
    subnode_totals_dict = {}
    # Heat-related columns we scale and later conserve
    heat_cols = [
        col
        for col in extended_totals.columns
        if any(x in col for x in ["water", "space", "heat"])
    ]

    for _, subnode in subnodes.iterrows():
        cluster = subnode["cluster"]
        name = subnode["name"]
        demand_mwh = subnode["yearly_heat_demand_MWh"]

        if cluster not in extended_totals.index:
            logger.warning(f"Cluster {cluster} not found, skipping subnode {name}")
            continue

        ct = cluster[:2]
        subnode_totals = _get_row(extended_totals, cluster).copy()

        # Calculate useful heat: space from heat_totals, water from energy_totals
        cluster_useful_heat = 0.0
        cluster_heat_row = _get_row(pop_weighted_heat_totals, cluster)
        cluster_energy_row = _get_row(pop_weighted_energy_totals, cluster)

        for sector in ["residential", "services"]:
            for use in ["water", "space"]:
                col = f"total {sector} {use}"
                eff_col = f"total {sector} {use} efficiency"

                # Get efficiency
                if (
                    eff_col in heating_efficiencies.columns
                    and ct in heating_efficiencies.index
                ):
                    eff = _to_scalar(heating_efficiencies.loc[ct, eff_col])
                else:
                    eff = 1.0

                # Space comes from heat_totals (after .update()), water from energy_totals
                if use == "space":
                    if col in cluster_heat_row.index:
                        val = _to_scalar(cluster_heat_row[col])
                        cluster_useful_heat += (
                            val * eff * (1 - space_heat_reduction) * 1e6
                        )
                else:  # water
                    if col in cluster_energy_row.index:
                        val = _to_scalar(cluster_energy_row[col])
                        cluster_useful_heat += val * eff * 1e6

        if cluster_useful_heat == 0.0:
            continue

        # Scale factor: subnode_useful_heat * (1 + dh_loss) = GIS_demand
        scale_factor = demand_mwh / (cluster_useful_heat * (1 + district_heating_loss))

        # Scale all heat-related columns (water, space, heat)
        for col in heat_cols:
            cluster_val = _to_scalar(extended_totals.loc[cluster, col])
            subnode_totals[col] = cluster_val * scale_factor

        # Add subnode entry
        extended_totals.loc[name] = subnode_totals

        # Store for subtraction from parent
        subnode_totals_dict.setdefault(cluster, []).append(subnode_totals)

    # Subtract subnode heat columns from parent clusters to conserve totals
    for cluster, subnode_list in subnode_totals_dict.items():
        for col in heat_cols:
            total_subnode = sum(
                _to_scalar(sub[col]) for sub in subnode_list if col in sub.index
            )
            extended_totals.loc[cluster, col] -= total_subnode

    return extended_totals


def extend_pop_weighted_heat_totals(
    pop_weighted_heat_totals: pd.DataFrame,
    pop_weighted_energy_totals: pd.DataFrame,
    subnodes: gpd.GeoDataFrame,
    heating_efficiencies: pd.DataFrame,
    district_heating_loss: float,
    space_heat_reduction: float = 0.0,
) -> pd.DataFrame:
    """
    Extend population-weighted heat totals to include subnodes.

    Uses the same scaling methodology as extend_pop_weighted_energy_totals.

    Parameters
    ----------
    pop_weighted_heat_totals : pandas.DataFrame
        Population-weighted heat totals indexed by cluster name.
    pop_weighted_energy_totals : pandas.DataFrame
        Population-weighted energy totals indexed by cluster name.
    subnodes : geopandas.GeoDataFrame
        Subnodes with cluster, name, and yearly_heat_demand_MWh columns.
    heating_efficiencies : pandas.DataFrame
        Heating efficiencies by country code.
    district_heating_loss : float
        District heating network loss factor.
    space_heat_reduction : float, optional
        Fraction of space heating demand reduction, by default 0.0.

    Returns
    -------
    pandas.DataFrame
        Extended heat totals with subnodes added.
    """
    extended_totals = pop_weighted_heat_totals.copy()

    # Store subnode totals for later subtraction
    subnode_totals_dict = {}

    for _, subnode in subnodes.iterrows():
        cluster = subnode["cluster"]
        name = subnode["name"]
        demand_mwh = subnode["yearly_heat_demand_MWh"]
        ct = cluster[:2]

        if cluster not in extended_totals.index:
            logger.warning(f"Cluster {cluster} not in heat totals, skipping {name}")
            continue

        # Copy cluster's heat profile
        subnode_totals = _get_row(extended_totals, cluster).copy()

        cluster_useful_heat = 0.0
        cluster_energy = _get_row(pop_weighted_energy_totals, cluster)
        for sector in ["residential", "services"]:
            for use in ["water", "space"]:
                col = f"total {sector} {use}"
                eff_col = f"total {sector} {use} efficiency"
                if (
                    eff_col in heating_efficiencies.columns
                    and ct in heating_efficiencies.index
                ):
                    eff = _to_scalar(heating_efficiencies.loc[ct, eff_col])
                else:
                    eff = 1.0
                if use == "space":
                    if col in subnode_totals.index:
                        val = _to_scalar(subnode_totals[col])
                        cluster_useful_heat += (
                            val * eff * (1 - space_heat_reduction) * 1e6
                        )
                else:
                    if col in cluster_energy.index:
                        val = _to_scalar(cluster_energy[col])
                        cluster_useful_heat += val * eff * 1e6

        if cluster_useful_heat == 0.0:
            continue

        scale_factor = demand_mwh / (cluster_useful_heat * (1 + district_heating_loss))

        for col in subnode_totals.index:
            cluster_val = _to_scalar(extended_totals.loc[cluster, col])
            subnode_totals[col] = cluster_val * scale_factor

        # Add subnode entry
        extended_totals.loc[name] = subnode_totals

        # Store for subtraction
        if cluster not in subnode_totals_dict:
            subnode_totals_dict[cluster] = []
        subnode_totals_dict[cluster].append(subnode_totals)

    # Now subtract subnode totals from parent clusters
    for cluster, subnode_list in subnode_totals_dict.items():
        for col in extended_totals.columns:
            total_subnode = sum(subnode[col] for subnode in subnode_list)
            extended_totals.loc[cluster, col] -= total_subnode

    return extended_totals


def extend_industrial_demand(
    industrial_demand: pd.DataFrame,
    subnodes: gpd.GeoDataFrame,
    district_heat_share: pd.DataFrame,
    pop_weighted_energy_totals: pd.DataFrame,
    pop_weighted_heat_totals: pd.DataFrame,
    heating_efficiencies: pd.DataFrame,
    district_heating_loss: float,
    space_heat_reduction: float = 0.0,
) -> pd.DataFrame:
    """
    Extend industrial demand to include subnodes.

    Allocates low-temperature heat for industry using the effective subnode-DH
    demands as weights while conserving each parent's industrial total.

    Parameters
    ----------
    industrial_demand : pandas.DataFrame
        Industrial demand by sector indexed by cluster name.
    subnodes : geopandas.GeoDataFrame
        Subnodes with cluster, name, and yearly_heat_demand_MWh columns.
    district_heat_share : pandas.DataFrame
        District heat shares indexed by cluster name.
    pop_weighted_energy_totals : pandas.DataFrame
        Population-weighted energy totals indexed by cluster name.
    pop_weighted_heat_totals : pandas.DataFrame
        Population-weighted heat totals indexed by cluster name.
    heating_efficiencies : pandas.DataFrame
        Heating efficiencies by country code.
    district_heating_loss : float
        District heating network loss factor.
    space_heat_reduction : float, optional
        Fraction of space-heating demand removed exogenously.

    Returns
    -------
    pandas.DataFrame
        Extended industrial demand with subnodes added and parent values reduced.
    """
    if len(subnodes) == 0:
        return industrial_demand.copy()

    extended_demand = industrial_demand.copy()
    useful_heat = _useful_heat_by_cluster(
        pop_weighted_energy_totals,
        pop_weighted_heat_totals,
        heating_efficiencies,
        space_heat_reduction,
    )

    # Group subnodes by cluster
    for cluster in subnodes["cluster"].unique():
        cluster_subnodes = subnodes[subnodes["cluster"] == cluster]

        if cluster not in industrial_demand.index:
            logger.warning(f"Cluster {cluster} not in industrial demand, skipping")
            continue

        if cluster not in district_heat_share.index:
            logger.warning(f"Cluster {cluster} not in district heat share, skipping")
            continue

        # Always provide a row for every explicit subnode, even when no
        # industrial low-temperature heat is transferred to it.
        for name in cluster_subnodes["name"]:
            extended_demand.loc[name] = 0.0

        # Get cluster's LT industry heat demand (TWh)
        cluster_lt_heat_twh = _to_scalar(
            industrial_demand.loc[cluster, "low-temperature heat"]
        )

        if cluster_lt_heat_twh == 0.0:
            continue

        total_heat_demand_mwh = useful_heat.get(cluster, 0.0)
        if total_heat_demand_mwh <= 0.0:
            continue

        # Get cluster's district heating demand (MWh) including losses
        cluster_dist_fraction = _to_scalar(
            district_heat_share.loc[cluster, "district fraction of node"]
        )
        cluster_dh_demand_mwh = (
            cluster_dist_fraction * total_heat_demand_mwh * (1 + district_heating_loss)
        )

        if cluster_dh_demand_mwh <= 0.0:
            continue

        # Move the same fraction of industrial LT heat as the fraction of the
        # original parent DH represented by effective explicit-city demand.
        # Above 100%, all industrial LT heat is moved but never duplicated.
        total_subnode_demand = cluster_subnodes["yearly_heat_demand_MWh"].sum()
        if total_subnode_demand <= 0.0:
            continue
        moved_fraction = min(1.0, total_subnode_demand / cluster_dh_demand_mwh)
        total_subnode_lt_twh = cluster_lt_heat_twh * moved_fraction

        for _, subnode in cluster_subnodes.iterrows():
            name = subnode["name"]
            weight = subnode["yearly_heat_demand_MWh"] / total_subnode_demand
            extended_demand.loc[name, "low-temperature heat"] = (
                total_subnode_lt_twh * weight
            )

        # Reduce parent cluster's LT industry heat
        remaining_lt_twh = max(0.0, cluster_lt_heat_twh - total_subnode_lt_twh)
        extended_demand.loc[cluster, "low-temperature heat"] = remaining_lt_twh

        logger.info(
            "Cluster %s: moved %.3f TWh LT industry heat to subnodes, "
            "remaining %.3f TWh",
            cluster,
            total_subnode_lt_twh,
            remaining_lt_twh,
        )

    return extended_demand


def extend_hourly_heat_demand(
    hourly_heat_demand: xr.Dataset,
    subnodes: gpd.GeoDataFrame,
) -> xr.Dataset:
    """
    Extend hourly heat demand Dataset to include subnodes.

    Each subnode inherits the hourly heat profile of its parent cluster.

    Parameters
    ----------
    hourly_heat_demand : xarray.Dataset
        Hourly heat demand profiles with 'node' coordinate.
    subnodes : geopandas.GeoDataFrame
        Subnodes with name and cluster columns.

    Returns
    -------
    xarray.Dataset
        Extended hourly heat demand with subnodes added.
    """
    if len(subnodes) == 0:
        return hourly_heat_demand

    # The dataset uses 'node' as the coordinate name
    base_nodes = pd.Index(hourly_heat_demand.coords["node"].values)

    # Build list of new datasets for subnodes
    new_datasets = []
    for _, subnode in subnodes.iterrows():
        name = subnode["name"]
        cluster = subnode["cluster"]
        if cluster in base_nodes:
            # Copy parent's hourly profile for all variables
            parent_data = hourly_heat_demand.sel(node=cluster)
            new_datasets.append(parent_data.assign_coords(node=name))

    if not new_datasets:
        return hourly_heat_demand

    # Concatenate
    new_data = xr.concat(new_datasets, dim="node")
    result = xr.concat([hourly_heat_demand, new_data], dim="node")

    # Ensure clean coordinate
    result_nodes = [str(n) for n in result.coords["node"].values]
    result = result.assign_coords(node=result_nodes)

    return result


def extend_heat_dsm_profile(
    dsm_profile: pd.DataFrame,
    subnodes: gpd.GeoDataFrame,
) -> pd.DataFrame:
    """
    Extend heat demand-side management profile to include subnodes.

    Each subnode inherits the DSM profile of its parent cluster.

    Parameters
    ----------
    dsm_profile : pandas.DataFrame
        Heat DSM profiles with cluster names as columns.
    subnodes : geopandas.GeoDataFrame
        Subnodes with name and cluster columns.

    Returns
    -------
    pandas.DataFrame
        Extended DSM profile with subnodes added as new columns.
    """
    if len(subnodes) == 0:
        return dsm_profile.copy()

    extended = dsm_profile.copy()
    base_nodes = dsm_profile.columns

    for _, subnode in subnodes.iterrows():
        name = subnode["name"]
        cluster = subnode["cluster"]
        if cluster in base_nodes:
            extended[name] = dsm_profile[cluster]

    return extended


if __name__ == "__main__":
    if "snakemake" not in globals():
        from scripts._helpers import mock_snakemake

        snakemake = mock_snakemake(
            "build_district_heating_subnode_demands",
            clusters=48,
            planning_horizons=2050,
        )

    configure_logging(snakemake)  # pylint: disable=E0606
    set_scenario_config(snakemake)

    # Load configuration
    district_heating_loss = snakemake.params.get("district_heating_loss", 0.15)
    energy_totals_year = int(snakemake.params.get("energy_totals_year", 2019))

    # Get space heat reduction factor
    investment_year = int(snakemake.wildcards.planning_horizons)
    reduce_space_heat = snakemake.params.get("reduce_space_heat_exogenously", False)
    if reduce_space_heat:
        reduction_factors = snakemake.params.get(
            "reduce_space_heat_exogenously_factor", {}
        )
        # Get the value for the current investment year, or closest available
        if isinstance(reduction_factors, dict):
            if investment_year in reduction_factors:
                space_heat_reduction = reduction_factors[investment_year]
            else:
                # Find the closest year
                years = sorted(reduction_factors.keys())
                closest_year = min(years, key=lambda y: abs(y - investment_year))
                space_heat_reduction = reduction_factors[closest_year]
        else:
            space_heat_reduction = float(reduction_factors)
    else:
        space_heat_reduction = 0.0

    logger.info(f"Using space heat reduction factor: {space_heat_reduction}")
    logger.info(f"Using energy totals year: {energy_totals_year}")

    # Load input data
    subnodes = gpd.read_file(snakemake.input.dh_subnodes)

    if len(subnodes) == 0:
        logger.info("No subnodes found, creating pass-through outputs")
    else:
        logger.info(f"Processing {len(subnodes)} subnodes")

    district_heat_share = pd.read_csv(snakemake.input.district_heat_share, index_col=0)
    pop_weighted_energy_totals = pd.read_csv(
        snakemake.input.pop_weighted_energy_totals, index_col=0
    )
    pop_weighted_heat_totals = pd.read_csv(
        snakemake.input.pop_weighted_heat_totals, index_col=0
    )
    # Load heating efficiencies for the energy_totals_year (same as prepare_sector_network)
    heating_efficiencies = pd.read_csv(
        snakemake.input.heating_efficiencies, index_col=[1, 0]
    ).loc[energy_totals_year]
    industrial_demand = pd.read_csv(snakemake.input.industrial_demand, index_col=0)

    demand_allocation = snakemake.params.get("demand_allocation")
    if demand_allocation is None:
        demand_allocation = resolve_demand_allocation(snakemake.config)
    elif demand_allocation not in DEMAND_ALLOCATION_MODES:
        raise ValueError(
            f"Unknown district-heating subnode demand_allocation "
            f"'{demand_allocation}'. Expected one of "
            f"{sorted(DEMAND_ALLOCATION_MODES)}."
        )
    logger.info("Using subnode demand-allocation mode: %s", demand_allocation)

    # Optional: scale subnode demands to align ISI data with model's DH demand.
    # The ISI DH area data embeds specific national DH share assumptions that
    # may differ from the model's configured DH potential.  The scaling factor
    #   model_DH_demand / data_DH_demand
    # is equivalent to the decomposition
    #   (model_DH_share / data_national_DH_share)
    #     × (model_demand_at_data_share / data_DH_demand)
    # where the first factor adjusts for different DH potentials and the second
    # corrects for different underlying heat demand methodologies.
    isi_scale_by_country = None
    if demand_allocation == "isi_scaled" and len(subnodes) > 0:
        dh_assumptions_path = snakemake.input.get("dh_area_assumptions", "")
        if not dh_assumptions_path or not Path(dh_assumptions_path).exists():
            raise FileNotFoundError(
                "demand_allocation is 'isi_scaled' but dh_area_assumptions.csv "
                "was not found. Provide data/dh_area_assumptions.csv."
            )
        dh_assumptions = pd.read_csv(dh_assumptions_path, index_col="country")

        logger.info(
            "Scaling subnode demands to align ISI DH area data with model's "
            "district heating demand per country"
        )

        # Select the year-appropriate data DH demand column.
        # The ISI data provides national DH demand for 2020 and 2050.
        # For intermediate planning years, interpolate linearly.
        if investment_year <= 2020:
            data_col = "heat_demand_covered_by_dh_2020_GWh"
            logger.info(
                f"Using ISI 2020 DH demand as denominator (year {investment_year})"
            )
        elif investment_year >= 2050:
            data_col = "heat_demand_covered_by_dh_2050_GWh"
            logger.info(
                f"Using ISI 2050 DH demand as denominator (year {investment_year})"
            )
        else:
            alpha = (investment_year - 2020) / (2050 - 2020)
            dh_assumptions["heat_demand_covered_by_dh_interp_GWh"] = (
                dh_assumptions["heat_demand_covered_by_dh_2020_GWh"] * (1 - alpha)
                + dh_assumptions["heat_demand_covered_by_dh_2050_GWh"] * alpha
            )
            data_col = "heat_demand_covered_by_dh_interp_GWh"
            logger.info(
                f"Interpolating ISI DH demand for year {investment_year} "
                f"(alpha={alpha:.2f} between 2020 and 2050)"
            )

        # Pre-compute useful heat per cluster (MWh)
        useful_heat = _useful_heat_by_cluster(
            pop_weighted_energy_totals,
            pop_weighted_heat_totals,
            heating_efficiencies,
            space_heat_reduction,
        )

        # Model's DH demand per country: sum of (dist_frac * useful_heat * (1+loss))
        # This uses the DH shares from the model's own config (potential & progress),
        # NOT the ISI data's assumed national DH shares.
        model_dh_by_ct = {}
        for cluster, total_useful in useful_heat.items():
            if cluster not in district_heat_share.index or total_useful == 0:
                continue
            ct = cluster[:2]
            dist_frac = _to_scalar(
                district_heat_share.loc[cluster, "district fraction of node"]
            )
            model_dh_by_ct.setdefault(ct, 0.0)
            model_dh_by_ct[ct] += dist_frac * total_useful * (1 + district_heating_loss)

        # Scale subnodes per country: scale = model_DH / data_DH.  The resolver
        # applies this candidate scaling before its regional consistency cap.
        isi_scale_by_country = pd.Series(dtype=float)
        for ct, model_dh in model_dh_by_ct.items():
            if ct not in subnodes["cluster"].str[:2].values:
                continue
            if ct not in dh_assumptions.index:
                logger.warning(
                    f"No DH area assumptions for {ct}, skipping demand scaling"
                )
                continue

            data_total_mwh = dh_assumptions.loc[ct, data_col] * 1e3  # GWh -> MWh
            if data_total_mwh <= 0:
                continue

            scale = model_dh / data_total_mwh
            isi_scale_by_country.loc[ct] = scale
            logger.info(
                f"Country {ct}: scale factor {scale:.4f} "
                f"(model DH {model_dh / 1e6:.1f} TWh / "
                f"ISI data DH {data_total_mwh / 1e6:.1f} TWh)"
            )

    subnodes, parent_dh_residual_mwh = resolve_subnode_demands(
        subnodes=subnodes,
        district_heat_share=district_heat_share,
        pop_weighted_energy_totals=pop_weighted_energy_totals,
        pop_weighted_heat_totals=pop_weighted_heat_totals,
        heating_efficiencies=heating_efficiencies,
        district_heating_loss=district_heating_loss,
        demand_allocation=demand_allocation,
        space_heat_reduction=space_heat_reduction,
        isi_scale_by_country=isi_scale_by_country,
    )

    # Load time-series data
    hourly_heat_demand = xr.open_dataset(snakemake.input.hourly_heat_demand)
    dsm_profile = pd.read_csv(
        snakemake.input.heat_dsm_profile, header=1, index_col=0, parse_dates=True
    )

    # Extend district heat share from the already-resolved effective demand.
    district_heat_share_extended = extend_district_heat_share(
        district_heat_share=district_heat_share,
        subnodes=subnodes,
        pop_weighted_energy_totals=pop_weighted_energy_totals,
        pop_weighted_heat_totals=pop_weighted_heat_totals,
        heating_efficiencies=heating_efficiencies,
        district_heating_loss=district_heating_loss,
        space_heat_reduction=space_heat_reduction,
        parent_dh_residual_mwh=parent_dh_residual_mwh,
    )

    # Extend population-weighted energy totals
    pop_weighted_energy_totals_extended = extend_pop_weighted_energy_totals(
        pop_weighted_energy_totals=pop_weighted_energy_totals,
        pop_weighted_heat_totals=pop_weighted_heat_totals,
        subnodes=subnodes,
        heating_efficiencies=heating_efficiencies,
        district_heating_loss=district_heating_loss,
        space_heat_reduction=space_heat_reduction,
    )

    # Extend population-weighted heat totals (same scaling as energy_totals)
    pop_weighted_heat_totals_extended = extend_pop_weighted_heat_totals(
        pop_weighted_heat_totals=pop_weighted_heat_totals,
        pop_weighted_energy_totals=pop_weighted_energy_totals,
        subnodes=subnodes,
        heating_efficiencies=heating_efficiencies,
        district_heating_loss=district_heating_loss,
        space_heat_reduction=space_heat_reduction,
    )

    # Extend industrial demand (LT heat for industry in subnodes)
    industrial_demand_extended = extend_industrial_demand(
        industrial_demand=industrial_demand,
        subnodes=subnodes,
        district_heat_share=district_heat_share,  # Use ORIGINAL
        pop_weighted_energy_totals=pop_weighted_energy_totals,
        pop_weighted_heat_totals=pop_weighted_heat_totals,
        heating_efficiencies=heating_efficiencies,
        district_heating_loss=district_heating_loss,
        space_heat_reduction=space_heat_reduction,
    )

    # Extend time-series data
    hourly_heat_demand_extended = extend_hourly_heat_demand(
        hourly_heat_demand, subnodes
    )
    dsm_profile_extended = extend_heat_dsm_profile(dsm_profile, subnodes)

    # Save outputs
    district_heat_share_extended.to_csv(snakemake.output.district_heat_share_subnodes)
    pop_weighted_energy_totals_extended.to_csv(
        snakemake.output.pop_weighted_energy_totals_subnodes
    )
    pop_weighted_heat_totals_extended.to_csv(
        snakemake.output.pop_weighted_heat_totals_subnodes
    )
    industrial_demand_extended.to_csv(snakemake.output.industrial_demand_subnodes)
    hourly_heat_demand_extended.to_netcdf(snakemake.output.hourly_heat_demand_subnodes)
    dsm_profile_extended.to_csv(snakemake.output.heat_dsm_profile_subnodes)

    if len(subnodes) > 0:
        raw_subnode_demand = subnodes[RAW_DEMAND_COLUMN].sum()
        total_subnode_demand = subnodes["yearly_heat_demand_MWh"].sum()
        logger.info(
            "Extended %s subnodes (raw %.2f TWh/a, effective %.2f TWh/a)",
            len(subnodes),
            raw_subnode_demand / 1e6,
            total_subnode_demand / 1e6,
        )

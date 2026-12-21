# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Concats pypsa networks of single investment periods to one network.
"""

import logging

import numpy as np
import pandas as pd
import pypsa
from six import iterkeys

from scripts._helpers import (
    PYPSA_V1,
    configure_logging,
    sanitize_custom_columns,
    set_scenario_config,
    update_config_from_wildcards,
)
from scripts.add_electricity import sanitize_carriers
from scripts.add_existing_baseyear import add_build_year_to_new_assets
from scripts.definitions.tes_carrier import TesCarrier

# Allow for PyPSA versions <0.35
if PYPSA_V1:
    from pypsa.common import expand_series
else:
    from pypsa.descriptors import expand_series

logger = logging.getLogger(__name__)

logger.warning(
    "Running perfect foresight is not properly tested and may not work as expected. "
    "Use at your own risk!"
)

TES_OPERATING_LINK_PATTERN = TesCarrier.shared_operating_link_pattern()
PTES_LAYER_STORE_PATTERN = TesCarrier.ptes_layer_store_pattern()
PTES_INTERLAYER_CARRIER = str(TesCarrier.PTES_INTERLAYER)
PTES_SHARED_CAPACITY_ATOL = 1e-4
PTES_SHARED_CAPACITY_RTOL = 1e-8


# helper functions ---------------------------------------------------
def periodize_shared_tes_operating_links(
    n: pypsa.Network, period_lifetime: float
) -> None:
    """
    Make free shared TES operating links unique to one foresight period.

    Single-period and myopic networks keep one unsuffixed operating set.
    Immediately before perfect-foresight concatenation, a finite lifetime makes
    ``add_build_year_to_new_assets`` suffix each horizon's copy. The suffix is
    an operating-period tag, not an investment vintage.
    """
    if not np.isfinite(period_lifetime) or period_lifetime <= 0:
        raise ValueError("TES operating-period lifetime must be finite and positive.")

    carrier = n.links.carrier.astype(str)
    links = n.links.index[
        carrier.str.match(TES_OPERATING_LINK_PATTERN) & np.isinf(n.links.lifetime)
    ]
    if links.empty:
        return

    invalid = links[
        ~n.links.loc[links, "p_nom_extendable"] | n.links.loc[links, "build_year"].ne(0)
    ]
    if not invalid.empty:
        raise RuntimeError(
            "Shared TES operating links must be extendable and have build_year=0: "
            f"{invalid.tolist()}."
        )

    capital_cost = pd.to_numeric(
        n.links.loc[links, "capital_cost"], errors="coerce"
    ).fillna(0.0)
    onight_cost = pd.to_numeric(
        n.links.get("onight_cost", pd.Series(0.0, index=n.links.index)).loc[links],
        errors="coerce",
    ).fillna(0.0)
    paid = links[~np.isclose(capital_cost, 0.0) | ~np.isclose(onight_cost, 0.0)]
    if not paid.empty:
        raise RuntimeError(
            f"Shared TES operating links must be investment-cost free: {paid.tolist()}."
        )
    n.links.loc[links, "lifetime"] = period_lifetime


def validate_shared_layered_ptes_state(
    accumulated: pypsa.Network, current: pypsa.Network
) -> None:
    """Reject horizon-dependent shape on intentionally shared PTES state."""
    components = [
        (
            "Store",
            accumulated.stores,
            current.stores,
            lambda table: table.carrier.astype(str).str.match(PTES_LAYER_STORE_PATTERN),
            ["bus", "carrier"],
        ),
        (
            "Link",
            accumulated.links,
            current.links,
            lambda table: table.carrier.astype(str).eq(PTES_INTERLAYER_CARRIER),
            ["bus0", "bus1", "carrier"],
        ),
    ]
    for component, previous, successor, selector, attrs in components:
        previous_state = previous.loc[selector(previous), attrs]
        successor_state = successor.loc[selector(successor), attrs]
        if previous_state.empty and successor_state.empty:
            continue
        if not previous_state.index.symmetric_difference(successor_state.index).empty:
            raise RuntimeError(
                f"Shared layered PTES {component} components must be identical "
                "in every perfect-foresight horizon."
            )
        successor_state = successor_state.reindex(previous_state.index)
        if not previous_state.equals(successor_state):
            changed = previous_state.index[
                previous_state.ne(successor_state).any(axis=1)
            ].tolist()
            raise RuntimeError(
                f"Shared layered PTES {component} topology changes between "
                f"perfect-foresight horizons at {changed}."
            )

    previous_stores = accumulated.stores.loc[
        accumulated.stores.carrier.astype(str).str.match(PTES_LAYER_STORE_PATTERN)
    ]
    successor_stores = current.stores.loc[
        current.stores.carrier.astype(str).str.match(PTES_LAYER_STORE_PATTERN)
    ].reindex(previous_stores.index)
    if previous_stores.empty:
        return

    previous_extendable = previous_stores.e_nom_extendable.fillna(False).astype(bool)
    successor_extendable = successor_stores.e_nom_extendable.fillna(False).astype(bool)
    changed = previous_stores.index[
        previous_extendable.ne(successor_extendable)
    ].tolist()
    if changed:
        raise RuntimeError(
            "Shared layered PTES Store e_nom_extendable must be identical in "
            f"every perfect-foresight horizon; changed at {changed}."
        )

    fixed = previous_stores.index[~previous_extendable]
    if fixed.empty:
        return
    previous_capacity = pd.to_numeric(
        previous_stores.loc[fixed, "e_nom"], errors="coerce"
    )
    successor_capacity = pd.to_numeric(
        successor_stores.loc[fixed, "e_nom"], errors="coerce"
    )
    invalid = ~np.isfinite(previous_capacity) | ~np.isfinite(successor_capacity)
    if invalid.any():
        raise RuntimeError(
            "Fixed shared layered PTES Store e_nom must be finite and identical "
            "in every perfect-foresight horizon; non-finite values at "
            f"{fixed[invalid].tolist()}."
        )
    unequal = ~np.isclose(
        previous_capacity,
        successor_capacity,
        rtol=PTES_SHARED_CAPACITY_RTOL,
        atol=PTES_SHARED_CAPACITY_ATOL,
    )
    if unequal.any():
        stores = fixed[unequal]
        differences = {
            store: (previous_capacity.at[store], successor_capacity.at[store])
            for store in stores
        }
        raise RuntimeError(
            "Fixed shared layered PTES Store e_nom must be finite and identical "
            "in every perfect-foresight horizon within "
            f"rtol={PTES_SHARED_CAPACITY_RTOL} and "
            f"atol={PTES_SHARED_CAPACITY_ATOL}; changed values are {differences}."
        )


def get_missing(df: pd.DataFrame, n: pypsa.Network, c: str) -> pd.DataFrame:
    """
    Get missing assets in network n compared to df for component c.

    Parameters
    ----------
    df : pd.DataFrame
        Static values of pypsa components
    n : pypsa.Network
        Network to which new assets should be added
    c : str
        pypsa component.list_name (e.g. "generators")

    Returns
    -------
    pd.DataFrame
        Static values of missing assets
    """
    df_final = getattr(n, c)
    missing_i = df.index.difference(df_final.index)
    return df.loc[missing_i]


def get_social_discount(t: int, r: float = 0.01) -> float:
    """
    Calculate social discount for given time and rate.

    Parameters
    ----------
    t : int
        Time period in years
    r : float, default 0.01
        Social discount rate per unit

    Returns
    -------
    float
        Social discount factor
    """
    return 1 / (1 + r) ** t


def get_investment_weighting(time_weighting: pd.Series, r: float = 0.01) -> pd.Series:
    """
    Define cost weighting for investment periods.

    Parameters
    ----------
    time_weighting : pd.Series
        Time weightings for each period
    r : float, default 0.01
        Social discount rate per unit

    Returns
    -------
    pd.Series
        Cost weightings for each investment period
    """
    end = time_weighting.cumsum()
    start = time_weighting.cumsum().shift().fillna(0)
    return pd.concat([start, end], axis=1).apply(
        lambda x: sum(
            get_social_discount(t, r) for t in range(int(x.iloc[0]), int(x.iloc[1]))
        ),
        axis=1,
    )


def add_year_to_constraints(n: pypsa.Network, baseyear: int) -> None:
    """
    Add investment period to global constraints and rename index.

    Parameters
    ----------
    n : pypsa.Network
    baseyear : int
        year in which optimized assets are built
    """

    for c in n.components[["GlobalConstraint"]]:
        if c.static.empty:
            continue
        c.static["investment_period"] = baseyear
        c.static.rename(index=lambda x: x + "-" + str(baseyear), inplace=True)


def hvdc_transport_model(n: pypsa.Network) -> None:
    """
    Convert AC lines to DC links for multi-decade optimisation with line
    expansion.

    Losses of DC links are assumed to be 3% per 1000km
    """

    logger.info("Convert AC lines to DC links to perform multi-decade optimisation.")

    n.add(
        "Link",
        n.lines.index,
        bus0=n.lines.bus0,
        bus1=n.lines.bus1,
        p_nom_extendable=True,
        p_nom=n.lines.s_nom,
        p_nom_min=n.lines.s_nom,
        p_min_pu=-1,
        efficiency=1 - 0.03 * n.lines.length / 1000,
        marginal_cost=0,
        carrier="DC",
        length=n.lines.length,
        capital_cost=n.lines.capital_cost,
    )

    # Remove AC lines
    logger.info("Removing AC lines")
    lines_rm = n.lines.index
    n.remove("Line", lines_rm)

    # Set efficiency of all DC links to include losses depending on length
    n.links.loc[n.links.carrier == "DC", "efficiency"] = (
        1 - 0.03 * n.links.loc[n.links.carrier == "DC", "length"] / 1000
    )


def adjust_electricity_grid(n: pypsa.Network, year: int, years: list[int]) -> None:
    """
    Adjust electricity grid for multi-decade optimization.

    Parameters
    ----------
    n : pypsa.Network
        Network to adjust
    year : int
        Year in which optimized assets are built
    years : list[int]
        List of investment periods

    Returns
    -------
    None
        Modifies network in place
    """
    n.lines["carrier"] = "AC"
    links_i = n.links[n.links.carrier == "DC"].index
    if n.lines.s_nom_extendable.any() or n.links.loc[links_i, "p_nom_extendable"].any():
        hvdc_transport_model(n)
        links_i = n.links[n.links.carrier == "DC"].index
        n.links.loc[links_i, "lifetime"] = 100
        if year != years[0]:
            n.links.loc[links_i, "p_nom_min"] = 0
            n.links.loc[links_i, "p_nom"] = 0


# --------------------------------------------------------------------
def concat_networks(
    years: list[int], network_paths: list[str], social_discountrate: float
) -> pypsa.Network:
    """
    Concat given pypsa networks and add build years.

    Parameters
    ----------
    years : list[int]
        List of years representing investment periods
    network_paths : list[str]
        List of paths to network files for each investment period

    Returns
    -------
    pypsa.Network
        Network for the whole planning horizon
    """
    if PYPSA_V1:
        raise UserWarning(
            "PyPSA versions >=1.0 are not supported for perfect foresight."
        )

    n = pypsa.Network()

    # Loop over each input network file and its corresponding investment year
    for i, network_path in enumerate(network_paths):
        year = years[i]
        network = pypsa.Network(network_path)
        adjust_electricity_grid(network, year, years)
        period_lifetime = (
            years[i + 1] - year
            if i + 1 < len(years)
            else (year - years[i - 1] if i else 1)
        )
        periodize_shared_tes_operating_links(network, period_lifetime)
        add_build_year_to_new_assets(network, year)
        if i:
            validate_shared_layered_ptes_state(n, network)

        # static ----------------------------------
        for component in network.components[
            [
                "Bus",
                "Carrier",
                "Generator",
                "Link",
                "Store",
                "Load",
                "Line",
                "StorageUnit",
            ]
        ]:
            if component.static.empty:
                continue
            df_year = component.static.copy()
            missing = get_missing(df_year, n, component.list_name)

            n.add(component.name, missing.index, **missing)

        # time variant --------------------------------------------------
        network_sns = pd.MultiIndex.from_product([[year], network.snapshots])
        snapshots = n.snapshots.drop("now", errors="ignore").union(network_sns)
        n.set_snapshots(snapshots)

        # Iterate all component types in the loaded network
        for component in network.components:
            pnl = getattr(n, component.list_name + "_t")
            for k in iterkeys(component.dynamic):
                pnl_year = component.dynamic[k].copy().reindex(snapshots, level=1)
                if pnl_year.empty and (not (component.name == "Load" and k == "p_set")):
                    continue
                if k not in pnl:
                    # TODO: for some reason efficiency2 isn't available, used this workaround:
                    #  initialize an empty time-series DataFrame for any missing key in pnl (e.g., 'efficiency2')
                    pnl[k] = pd.DataFrame(index=snapshots)
                if component.name == "Load":
                    static_load = network.loads.loc[network.loads.p_set != 0]
                    static_load_t = expand_series(static_load.p_set, network_sns).T
                    pnl_year = pd.concat(
                        [pnl_year.reindex(network_sns), static_load_t], axis=1
                    )
                    columns = (pnl[k].columns.union(pnl_year.columns)).unique()
                    pnl[k] = pnl[k].reindex(columns=columns)
                    pnl[k].loc[pnl_year.index, pnl_year.columns] = pnl_year

                else:
                    # For components that aren't new, we just extend
                    # time-varying data from the previous investment
                    # period.
                    if i > 0:
                        pnl[k].loc[(year,)] = pnl[k].loc[(years[i - 1],)].values

                    # Now, add time-varying data for new components.
                    cols = pnl_year.columns.difference(pnl[k].columns)
                    pnl[k] = pd.concat([pnl[k], pnl_year[cols]], axis=1)

        n.snapshot_weightings.loc[year, :] = network.snapshot_weightings.values

        # (3) global constraints
        for component in network.components[["GlobalConstraint"]]:
            if component.static.empty:
                continue
            add_year_to_constraints(network, year)
            n.add(component.name, component.static.index, **component.static)

    # set investment periods
    n.investment_periods = n.snapshots.levels[0]
    # weighting of the investment period -> assuming last period same weighting as the period before
    time_w = n.investment_periods.to_series().diff().shift(-1).ffill()
    n.investment_period_weightings["years"] = time_w
    # set objective weightings
    objective_w = get_investment_weighting(
        n.investment_period_weightings["years"], social_discountrate
    )
    n.investment_period_weightings["objective"] = objective_w
    # all former static loads are now time-dependent -> set static = 0
    n.loads["p_set"] = 0
    n.loads_t.p_set.fillna(0, inplace=True)

    return n


def adjust_stores(n: pypsa.Network) -> None:
    """
    Adjust store behavior for multi-year optimization.

    Ensures stores behave cyclically over one year and not whole modeling horizon.
    Sets appropriate flags for different types of stores.

    Parameters
    ----------
    n : pypsa.Network
        Network to adjust

    Returns
    -------
    pypsa.Network
        Network with adjusted store settings
    """
    # cyclic constraint
    cyclic_i = n.stores[n.stores.e_cyclic].index
    n.stores.loc[cyclic_i, "e_cyclic_per_period"] = True
    n.stores.loc[cyclic_i, "e_cyclic"] = False
    # non cyclic store assumptions
    non_cyclic_store = ["co2", "co2 stored", "solid biomass", "biogas", "EV battery"]
    co2_i = n.stores[n.stores.carrier.isin(non_cyclic_store)].index
    n.stores.loc[co2_i, "e_cyclic_per_period"] = False
    n.stores.loc[co2_i, "e_cyclic"] = False
    # e_initial at beginning of each investment period
    e_initial_store = ["solid biomass", "biogas"]
    co2_i = n.stores[n.stores.carrier.isin(e_initial_store)].index
    n.stores.loc[co2_i, "e_initial_per_period"] = True
    # n.stores.loc[co2_i, "e_initial"] *= 10
    # n.stores.loc[co2_i, "e_nom"] *= 10
    e_initial_store = ["co2 stored"]
    co2_i = n.stores[n.stores.carrier.isin(e_initial_store)].index
    n.stores.loc[co2_i, "e_initial_per_period"] = True


def set_phase_out(
    n: pypsa.Network, carrier: list[str], ct: str, phase_out_year: int
) -> None:
    """
    Set planned phase outs for given assets.

    Parameters
    ----------
    n : pypsa.Network
        Network to adjust
    carrier : list[str]
        List of carrier names to phase out
    ct : str
        Two-letter country code
    phase_out_year : int
        Year when phase out should be complete

    Returns
    -------
    None
        Modifies network in place
    """
    df = n.links[(n.links.carrier.isin(carrier)) & (n.links.bus1.str[:2] == ct)]
    # assets which are going to be phased out before end of their lifetime
    assets_i = df[df[["build_year", "lifetime"]].sum(axis=1) > phase_out_year].index
    build_year = n.links.loc[assets_i, "build_year"]
    # adjust lifetime
    n.links.loc[assets_i, "lifetime"] = (phase_out_year - build_year).astype(float)


def set_all_phase_outs(n: pypsa.Network, years: list[int]) -> None:
    # TODO move this to a csv or to the config
    planned = [
        (["nuclear"], "DE", 2022),
        (["nuclear"], "BE", 2025),
        (["nuclear"], "ES", 2027),
        (["coal", "lignite"], "DE", 2030),
        (["coal", "lignite"], "ES", 2027),
        (["coal", "lignite"], "FR", 2022),
        (["coal", "lignite"], "GB", 2024),
        (["coal", "lignite"], "IT", 2025),
        (["coal", "lignite"], "DK", 2030),
        (["coal", "lignite"], "FI", 2030),
        (["coal", "lignite"], "HU", 2030),
        (["coal", "lignite"], "SK", 2030),
        (["coal", "lignite"], "GR", 2030),
        (["coal", "lignite"], "IE", 2030),
        (["coal", "lignite"], "NL", 2030),
        (["coal", "lignite"], "RS", 2030),
    ]
    for carrier, ct, phase_out_year in planned:
        set_phase_out(n, carrier, ct, phase_out_year)
    # remove assets which are already phased out
    remove_i = n.links[n.links[["build_year", "lifetime"]].sum(axis=1) < years[0]].index
    n.remove("Link", remove_i)


def set_carbon_constraints(
    n: pypsa.Network, co2_budget: float | None, sector_opts: str
) -> None:
    """
    Add global constraints for carbon emissions.

    Parameters
    ----------
    n : pypsa.Network
        Network to add constraints to
    co2_budget : float or None
        CO2 budget in Gt CO2; if float, converted to t CO2
    sector_opts : str
        String of sector options separated by "-"

    Returns
    -------
    pypsa.Network
        Network with carbon constraints added
    """
    if co2_budget is not None and isinstance(co2_budget, float):
        budget = co2_budget * 1e9  # convert to t CO2

        logger.info(f"add carbon budget of {budget}")
        n.add(
            "GlobalConstraint",
            "Budget",
            type="Co2Budget",
            carrier_attribute="co2_emissions",
            sense="<=",
            constant=budget,
            investment_period=n.investment_periods[-1],
        )

        # drop other CO2 limits
        drop_i = n.global_constraints[n.global_constraints.type == "co2_limit"].index
        n.remove("GlobalConstraint", drop_i)

        n.add(
            "GlobalConstraint",
            "carbon_neutral",
            type="co2_limit",
            carrier_attribute="co2_emissions",
            sense="<=",
            constant=0,
            investment_period=n.investment_periods[-1],
        )

    # set minimum CO2 emission constraint to avoid too fast reduction
    if "co2min" in sector_opts.split("-"):
        emissions_1990 = 4.53693
        emissions_2019 = 3.344096
        target_2030 = 0.45 * emissions_1990
        annual_reduction = (emissions_2019 - target_2030) / 11
        first_year = n.snapshots.levels[0][0]
        time_weightings = n.investment_period_weightings.loc[first_year, "years"]
        co2min = emissions_2019 - ((first_year - 2019) * annual_reduction)
        logger.info(f"add minimum emissions for {first_year} of {co2min} t CO2/a")
        n.add(
            "GlobalConstraint",
            f"Co2Min-{first_year}",
            type="Co2min",
            carrier_attribute="co2_emissions",
            sense=">=",
            investment_period=first_year,
            constant=co2min * 1e9 * time_weightings,
        )


def adjust_lvlimit(n: pypsa.Network) -> None:
    """
    Convert global constraints for single investment period to one uniform if
    all attributes stay the same.
    """
    c = "GlobalConstraint"
    cols = ["carrier_attribute", "sense", "constant", "type"]
    glc_type = "transmission_volume_expansion_limit"
    if (
        n.components[c].static[n.components[c].static.type == glc_type][cols].nunique()
        == 1
    ).all():
        glc = (
            n.components[c]
            .static[n.components[c].static.type == glc_type][cols]
            .iloc[[0]]
        )
        glc.index = pd.Index(["lv_limit"])
        remove_i = n.components[c].static[n.components[c].static.type == glc_type].index
        n.remove(c, remove_i)
        n.add(c, glc.index, **glc)


def adjust_CO2_glc(n: pypsa.Network) -> None:
    c = "GlobalConstraint"
    glc_name = "CO2Limit"
    glc_type = "primary_energy"
    mask = (n.components[c].static.index.str.contains(glc_name)) & (
        n.components[c].static.type == glc_type
    )
    n.components[c].static.loc[mask, "type"] = "co2_limit"


def add_H2_boilers(n: pypsa.Network) -> None:
    """
    Gas boilers can be retrofitted to run with H2.

    Add H2 boilers for heating for all existing gas boilers.
    """
    c = "Link"
    logger.info("Add H2 boilers.")
    # existing gas boilers
    mask = n.links.carrier.str.contains("gas boiler") & ~n.links.p_nom_extendable
    gas_i = n.links[mask].index
    df = n.links.loc[gas_i]
    # adjust bus 0
    df["bus0"] = df.bus1.map(n.buses.location) + " H2"
    # rename carrier and index
    df["carrier"] = df.carrier.apply(
        lambda x: x.replace("gas boiler", "retrofitted H2 boiler")
    )
    df.rename(
        index=lambda x: x.replace("gas boiler", "retrofitted H2 boiler"), inplace=True
    )
    # todo, costs for retrofitting
    df["capital_costs"] = 100
    # set existing capacity to zero
    df["p_nom"] = 0
    df["p_nom_extendable"] = True
    # add H2 boilers to network
    n.add(c, df.index, **df)


def apply_time_segmentation_perfect(
    n: pypsa.Network, segments: int, solver_name: str = "cbc"
) -> None:
    """
    Aggregate time series to segments with different lengths.

    Parameters
    ----------
    n : pypsa.Network
        Network to segment
    segments : int
        Number of segments for typical period subdivision
    solver_name : str, default "cbc"
        Name of solver to use for segmentation

    Returns
    -------
    pypsa.Network
        Network with segmented time series
    """
    try:
        import tsam.timeseriesaggregation as tsam
    except ImportError:
        raise ModuleNotFoundError(
            "Optional dependency 'tsam' not found.Install via 'pip install tsam'"
        )

    # get all time-dependent data
    columns = pd.MultiIndex.from_tuples([], names=["component", "key", "asset"])
    raw = pd.DataFrame(index=n.snapshots, columns=columns)
    for c in n.components:
        for attr, pnl in c.dynamic.items():
            # exclude e_min_pu which is used for SOC of EVs in the morning
            if not pnl.empty and attr != "e_min_pu":
                df = pnl.copy()
                df.columns = pd.MultiIndex.from_product([[c.name], [attr], df.columns])
                raw = pd.concat([raw, df], axis=1)
    raw = raw.dropna(axis=1)
    sn_weightings = {}

    for year in raw.index.levels[0]:
        logger.info(f"Find representative snapshots for {year}.")
        raw_t = raw.loc[year]
        # normalise all time-dependent data
        annual_max = raw_t.max().replace(0, 1)
        raw_t = raw_t.div(annual_max, level=0)
        # get representative segments
        agg = tsam.TimeSeriesAggregation(
            raw_t,
            hoursPerPeriod=len(raw_t),
            noTypicalPeriods=1,
            noSegments=int(segments),
            segmentation=True,
            solver=solver_name,
        )
        segmented = agg.createTypicalPeriods()

        weightings = segmented.index.get_level_values("Segment Duration")
        offsets = np.insert(np.cumsum(weightings[:-1]), 0, 0)
        timesteps = [raw_t.index[0] + pd.Timedelta(f"{offset}h") for offset in offsets]
        snapshots = pd.DatetimeIndex(timesteps)
        sn_weightings[year] = pd.Series(
            weightings, index=snapshots, name="weightings", dtype="float64"
        )

    sn_weightings = pd.concat(sn_weightings)
    n.set_snapshots(sn_weightings.index)
    n.snapshot_weightings = n.snapshot_weightings.mul(sn_weightings, axis=0)


def _refresh_vintaged_profiles(dynamic, targets, years, attrs) -> None:
    """Apply each period's current-build profile to all vintaged targets."""
    for attr in attrs:
        if attr not in dynamic:
            continue
        columns = dynamic[attr].columns
        attr_targets = targets.intersection(columns)
        for year in years:
            templates = attr_targets.str.replace(r"-\d{4}$", f"-{year}", regex=True)
            available = templates.isin(columns)
            selected, templates = attr_targets[available], templates[available]
            if selected.empty:
                continue
            dynamic[attr].loc[(year, slice(None)), selected] = (
                dynamic[attr].loc[(year, slice(None)), templates].values
            )


def update_ptes_capacity_profiles(n: pypsa.Network, years: list[int]) -> None:
    """Use current-period temperature scaling for all simple PTES vintages."""
    stores = n.stores.index[
        n.stores.carrier.eq(str(TesCarrier.PTES_STORE))
        & n.stores.index.str.contains(r"-\d{4}$", regex=True)
    ]
    _refresh_vintaged_profiles(n.stores_t, stores, years, ["e_max_pu"])


def update_heat_pump_efficiency(n: pypsa.Network, years: list[int]):
    """
    Update the efficiency of heat pumps from previous years to current year
    (e.g. 2030 heat pumps receive 2040 heat pump COPs in 2030).

    Note: this also updates the efficiency of heat pumps in preceding years for previous years, which should have no effect (e.g. 2040 heat pumps receive 2030 COPs in 2030).

    Parameters
    ----------
    n : pypsa.Network
        The concatenated network.
    years : List[int]
        List of planning horizon years.

    Returns
    -------
    None
        This function updates the efficiency in place and does not return a value.
    """

    carrier = n.links.carrier.astype(str)
    # Layer-HP operating copies already carry complete period-local profiles
    # from concatenation. Paid PTES dummy HPs have no COP profile. Keep both
    # outside this refresh of genuinely vintaged heat pumps.
    heat_pump_idx = n.links.index[
        n.links.index.str.contains("heat pump")
        & n.links.index.str.contains(r"-\d{4}$", regex=True)
        & ~carrier.str.match(TesCarrier.ptes_layer_heat_pump_pattern())
    ]
    _refresh_vintaged_profiles(n.links_t, heat_pump_idx, years, ["efficiency"])

    # Simple PTES boosters also vary their store-input coefficient and
    # availability with the current district-heating temperatures. Layered
    # dummy boosters have the same carrier but no profiles and are skipped.
    ptes_boosters = heat_pump_idx[
        carrier.loc[heat_pump_idx].eq(str(TesCarrier.PTES_DUMMY_HEAT_PUMP))
    ]
    _refresh_vintaged_profiles(
        n.links_t,
        ptes_boosters,
        years,
        ["efficiency2", "p_min_pu", "p_max_pu"],
    )


if __name__ == "__main__":
    if "snakemake" not in globals():
        from scripts._helpers import mock_snakemake

        snakemake = mock_snakemake(
            "prepare_perfect_foresight",
            opts="",
            clusters="37",
            sector_opts="1p7-4380H-T-H-B-I-A-dist1",
        )
    configure_logging(snakemake)  # pylint: disable=E0606
    set_scenario_config(snakemake)

    update_config_from_wildcards(snakemake.config, snakemake.wildcards)
    # parameters -----------------------------------------------------------
    years = snakemake.config["scenario"]["planning_horizons"]
    social_discountrate = snakemake.params.costs["social_discountrate"]

    logger.info(
        f"Concat networks of investment period {years} with social discount rate of {social_discountrate * 100}%"
    )

    # concat prepared networks of planning horizon to single network ------------
    network_paths = [snakemake.input.brownfield_network] + [
        snakemake.input[f"network_{year}"] for year in years[1:]
    ]
    n = concat_networks(years, network_paths, social_discountrate)
    update_ptes_capacity_profiles(n=n, years=years)
    update_heat_pump_efficiency(n=n, years=years)

    # temporal aggregate
    solver_name = snakemake.config["solving"]["solver"]["name"]
    segments = snakemake.params.time_resolution
    if isinstance(segments, (int, float)):
        apply_time_segmentation_perfect(n, segments, solver_name=solver_name)

    # adjust global constraints lv limit if the same for all years
    adjust_lvlimit(n)
    # adjust global constraints CO2 limit
    adjust_CO2_glc(n)
    # adjust stores to multi period investment
    adjust_stores(n)

    # set phase outs
    set_all_phase_outs(n, years)

    # add H2 boiler
    add_H2_boilers(n)

    # set carbon constraints
    set_carbon_constraints(
        n,
        co2_budget=snakemake.config["co2_budget"],
        sector_opts=snakemake.wildcards.sector_opts,
    )

    # update meta
    n.meta = dict(snakemake.config, **dict(wildcards=dict(snakemake.wildcards)))

    # export network
    sanitize_custom_columns(n)
    sanitize_carriers(n, snakemake.config)
    n.export_to_netcdf(snakemake.output[0])

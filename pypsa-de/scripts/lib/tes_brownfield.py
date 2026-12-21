# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""Brownfield transfer helpers for thermal energy storage components."""

import logging

import numpy as np
import pandas as pd
import pypsa

from scripts.definitions.tes_carrier import TesCarrier

logger = logging.getLogger(__name__)

TTES_STORE_CARRIER = str(TesCarrier.TTES_STORE)
TTES_CHARGER_CARRIER = str(TesCarrier.TTES_CHARGER)
TTES_DISCHARGER_CARRIER = str(TesCarrier.TTES_DISCHARGER)
PTES_STORE_CARRIER = str(TesCarrier.PTES_STORE)
PTES_LAYER_STORE_PATTERN = TesCarrier.ptes_layer_store_pattern()
PTES_LAYER_CHARGER_PATTERN = TesCarrier.ptes_layer_charger_pattern()
PTES_LAYER_DISCHARGER_PATTERN = TesCarrier.ptes_layer_discharger_pattern()
PTES_DUMMY_HP_CARRIER = str(TesCarrier.PTES_DUMMY_HEAT_PUMP)
PTES_LAYER_HP_PATTERN = TesCarrier.ptes_layer_heat_pump_pattern()


def _store_energy_to_power_ratios(
    n,
    stores: pd.DataFrame,
    store_keys: pd.Series,
    legacy_chargers: pd.DataFrame,
    legacy_keys: pd.Series,
) -> pd.Series:
    """Read Store-vintage E/P, migrating its former charger attribute."""
    ratios = pd.to_numeric(
        stores.get("energy to power ratio", pd.Series(np.nan, index=stores.index)),
        errors="coerce",
    )
    missing = ratios.isna()
    if not missing.any() or legacy_chargers.empty:
        return ratios

    legacy_ratios = (
        pd.to_numeric(
            legacy_chargers.get(
                "energy to power ratio", pd.Series(np.nan, index=legacy_chargers.index)
            ),
            errors="coerce",
        )
        .groupby(legacy_keys)
        .first()
    )
    ratios = ratios.fillna(store_keys.map(legacy_ratios).set_axis(stores.index))
    recovered = missing & ratios.notna()
    if recovered.any():
        n.stores.loc[stores.index[recovered], "energy to power ratio"] = ratios.loc[
            recovered
        ]
    return ratios


def _simple_tes_threshold_overrides(
    n,
    capacity_threshold,
    technology,
    other_capacity_threshold=None,
):
    """Threshold paid simple-TES vintages and discard old operating routes."""
    empty = {"Link": pd.Index([]), "Store": pd.Index([])}
    link_carrier = n.links.carrier.astype(str)
    store_carrier = n.stores.carrier.astype(str)
    if technology == "ttes":
        all_stores = n.stores.loc[store_carrier.str.endswith(" water tanks")]
        route_links = n.links.loc[
            link_carrier.str.endswith(
                (" water tanks charger", " water tanks discharger")
            )
        ]
        booster_carrier = None
    elif technology == "ptes":
        layered_buses = (
            n.stores.loc[store_carrier.str.match(PTES_LAYER_STORE_PATTERN), "bus"]
            .astype(str)
            .str.replace(r" layer \d+$", "", regex=True)
        )
        all_stores = n.stores.loc[
            store_carrier.eq(PTES_STORE_CARRIER) & ~n.stores.bus.isin(layered_buses)
        ]
        route_links = n.links.loc[
            link_carrier.isin(
                [f"{PTES_STORE_CARRIER} charger", f"{PTES_STORE_CARRIER} discharger"]
            )
        ]
        route_bus = route_links.bus1.where(
            route_links.carrier.eq(f"{PTES_STORE_CARRIER} charger"),
            route_links.bus0,
        )
        route_links = route_links.loc[~route_bus.isin(layered_buses)]
        booster_carrier = PTES_DUMMY_HP_CARRIER
    else:
        raise ValueError(f"Unknown simple TES technology: {technology}")

    if route_links.empty and all_stores.empty:
        return empty, empty

    all_store_keys = pd.Series(
        list(zip(all_stores.bus, all_stores.build_year)), index=all_stores.index
    )
    chargers = route_links.loc[
        route_links.carrier.astype(str).str.endswith(" charger")
        & route_links.build_year.gt(0)
    ]
    charger_keys = pd.Series(
        list(zip(chargers.bus1, chargers.build_year)), index=chargers.index
    )
    ratios = _store_energy_to_power_ratios(
        n, all_stores, all_store_keys, chargers, charger_keys
    )

    route_drop = route_links.index
    if capacity_threshold is None:
        return empty, {"Link": route_drop, "Store": pd.Index([])}

    stores = all_stores.loc[all_stores.e_nom_extendable]
    store_keys = all_store_keys.loc[stores.index]
    if stores.empty:
        return empty, {"Link": route_drop, "Store": pd.Index([])}

    store_ratios = ratios.loc[stores.index].where(lambda value: value.gt(0))
    missing_ratio = store_ratios.isna() & stores.e_nom_opt.gt(0)
    if missing_ratio.any():
        logger.warning(
            "Keeping %s simple %s Stores because their energy-to-power ratio "
            "is missing; cannot apply the MW threshold safely.",
            int(missing_ratio.sum()),
            technology.upper(),
        )
    store_power = stores.e_nom_opt.div(store_ratios)
    store_power.loc[missing_ratio] = np.inf
    thresholds = pd.Series(capacity_threshold, index=stores.index, dtype=float)
    if technology == "ttes" and other_capacity_threshold is not None:
        individual = ~stores.carrier.astype(str).str.startswith("urban central")
        thresholds.loc[individual] = other_capacity_threshold
    material_bundles = set(store_keys[store_power.ge(thresholds)])

    paid_links = n.links.iloc[0:0]
    paid_keys = pd.Series(dtype=object)
    if booster_carrier is not None:
        paid_links = n.links.loc[
            link_carrier.eq(booster_carrier) & n.links.p_nom_extendable
        ]
        paid_bus = paid_links.bus0.str.replace(r" heat$", " water pits", regex=True)
        paid_keys = pd.Series(
            list(zip(paid_bus, paid_links.build_year)), index=paid_links.index
        )
        investment_bundles = set(store_keys)
        paid_links = paid_links.loc[paid_keys.isin(investment_bundles)]
        paid_keys = paid_keys.loc[paid_links.index]
        material_bundles |= set(paid_keys[paid_links.p_nom_opt.ge(capacity_threshold)])

    keep = {
        "Link": paid_keys.index[paid_keys.isin(material_bundles)],
        "Store": store_keys.index[store_keys.isin(material_bundles)],
    }
    drop = {
        "Link": paid_keys.index[~paid_keys.isin(material_bundles)].union(route_drop),
        "Store": store_keys.index[~store_keys.isin(material_bundles)],
    }
    return keep, drop


def _ttes_threshold_overrides(n, capacity_threshold, other_capacity_threshold=None):
    """Threshold paid TTES Stores while replacing free operating routes."""
    return _simple_tes_threshold_overrides(
        n,
        capacity_threshold,
        "ttes",
        other_capacity_threshold=other_capacity_threshold,
    )


def _simple_ptes_threshold_overrides(n, capacity_threshold):
    """Threshold paid simple-PTES Stores/boosters and replace free routes."""
    return _simple_tes_threshold_overrides(n, capacity_threshold, "ptes")


def _layered_ptes_threshold_overrides(n, capacity_threshold):
    """Keep or drop each node/build-year PTES investment bundle together."""
    empty = {"Link": pd.Index([]), "Store": pd.Index([])}

    link_carrier = n.links.carrier.astype(str)
    route_links = n.links.loc[
        link_carrier.str.match(PTES_LAYER_CHARGER_PATTERN)
        | link_carrier.str.match(PTES_LAYER_DISCHARGER_PATTERN)
    ]
    layer_stores = n.stores.loc[
        n.stores.carrier.astype(str).str.match(PTES_LAYER_STORE_PATTERN)
    ]
    route_storage_bus = route_links.bus1.where(
        route_links.carrier.astype(str).str.match(PTES_LAYER_CHARGER_PATTERN),
        route_links.bus0,
    ).str.replace(r" layer \d+$", "", regex=True)
    layered_buses = pd.Index(
        layer_stores.bus.astype(str).str.replace(r" layer \d+$", "", regex=True)
    ).union(pd.Index(route_storage_bus))
    if layered_buses.empty:
        return empty, empty
    all_stores = n.stores.loc[
        (n.stores.carrier == PTES_STORE_CARRIER) & n.stores.bus.isin(layered_buses)
    ]
    all_store_keys = pd.Series(
        list(zip(all_stores.bus, all_stores.build_year)), index=all_stores.index
    )
    if all_stores.empty:
        return empty, {"Link": route_links.index, "Store": pd.Index([])}

    legacy_chargers = route_links.loc[
        route_links.carrier.astype(str).str.match(PTES_LAYER_CHARGER_PATTERN)
        & route_links.build_year.gt(0)
    ]
    legacy_bus = legacy_chargers.bus1.str.replace(r" layer \d+$", "", regex=True)
    legacy_keys = pd.Series(
        list(zip(legacy_bus, legacy_chargers.build_year)),
        index=legacy_chargers.index,
    )
    all_energy_to_power = _store_energy_to_power_ratios(
        n, all_stores, all_store_keys, legacy_chargers, legacy_keys
    )
    if capacity_threshold is None:
        return empty, {"Link": route_links.index, "Store": pd.Index([])}

    stores = all_stores.loc[all_stores.e_nom_extendable]
    store_keys = all_store_keys.loc[stores.index]
    if stores.empty:
        return empty, {"Link": route_links.index, "Store": pd.Index([])}
    investment_bundles = set(store_keys)
    dummy_hps = n.links.loc[
        link_carrier.eq(PTES_DUMMY_HP_CARRIER) & n.links.p_nom_extendable
    ]
    dummy_bus = dummy_hps.bus0.str.replace(r" heat$", " water pits", regex=True)
    dummy_keys = pd.Series(
        list(zip(dummy_bus, dummy_hps.build_year)), index=dummy_hps.index
    )
    dummy_hps = dummy_hps.loc[dummy_keys.isin(investment_bundles)]
    dummy_keys = dummy_keys.loc[dummy_hps.index]
    store_energy_to_power = all_energy_to_power.loc[stores.index]
    store_energy_to_power = store_energy_to_power.where(store_energy_to_power.gt(0.0))
    missing_ratio = store_energy_to_power.isna() & stores.e_nom_opt.gt(0.0)
    if missing_ratio.any():
        logger.warning(
            "Keeping %s layered PTES bundles because their energy-to-power "
            "ratio is missing; cannot apply the MW threshold safely.",
            int(missing_ratio.sum()),
        )
    throughput_power = stores.e_nom_opt.div(store_energy_to_power.to_numpy())
    throughput_power.loc[missing_ratio] = np.inf

    material_bundles = set(store_keys[throughput_power.ge(capacity_threshold)]) | set(
        dummy_keys[dummy_hps.p_nom_opt.ge(capacity_threshold)]
    )

    keep = {
        "Link": dummy_keys.index[dummy_keys.isin(material_bundles)],
        "Store": store_keys.index[store_keys.isin(material_bundles)],
    }
    drop = {
        # Shared routes are regenerated from the current horizon. Always drop
        # legacy vintaged routes instead of carrying them alongside that set.
        "Link": dummy_keys.index[~dummy_keys.isin(material_bundles)].union(
            route_links.index
        ),
        "Store": store_keys.index[~store_keys.isin(material_bundles)],
    }
    return keep, drop


def get_tes_threshold_overrides(n, capacity_threshold, other_capacity_threshold=None):
    """Combine technology-specific keep/drop overrides for TES bundles."""
    ttes_keep, ttes_drop = _ttes_threshold_overrides(
        n, capacity_threshold, other_capacity_threshold
    )
    simple_ptes_keep, simple_ptes_drop = _simple_ptes_threshold_overrides(
        n, capacity_threshold
    )
    ptes_keep, ptes_drop = _layered_ptes_threshold_overrides(n, capacity_threshold)
    keep = {
        component: ttes_keep[component]
        .union(simple_ptes_keep[component])
        .union(ptes_keep[component])
        for component in ttes_keep
    }
    drop = {
        component: ttes_drop[component]
        .union(simple_ptes_drop[component])
        .union(ptes_drop[component])
        for component in ttes_drop
    }

    if any(len(indices) for indices in ptes_drop.values()):
        logger.info(
            "Dropping %s layered PTES links and %s aggregate stores as "
            "sub-threshold bundles",
            len(ptes_drop["Link"]),
            len(ptes_drop["Store"]),
        )
    if any(len(indices) for indices in ttes_drop.values()):
        logger.info(
            "Dropping %s TTES links and %s stores as sub-threshold bundles",
            len(ttes_drop["Link"]),
            len(ttes_drop["Store"]),
        )
    if any(len(indices) for indices in simple_ptes_drop.values()):
        logger.info(
            "Dropping %s simple PTES links and %s stores as legacy routes or "
            "sub-threshold bundles",
            len(simple_ptes_drop["Link"]),
            len(simple_ptes_drop["Store"]),
        )

    return keep, drop


def _copy_current_link_routing_attributes(
    n: pypsa.Network,
    n_p: pypsa.Network,
    previous_links: pd.Index,
    year: int,
) -> None:
    """Copy current-horizon operating attributes to matching older links."""
    current_links = previous_links.str.replace(r"-\d{4}$", f"-{year}", regex=True)
    has_current = current_links.isin(n.links.index)
    previous_links = previous_links[has_current]
    current_links = current_links[has_current]
    if previous_links.empty:
        return

    routing_attrs = [
        "bus0",
        "bus1",
        "bus2",
        "bus3",
        "bus4",
        "efficiency",
        "efficiency2",
        "efficiency3",
        "efficiency4",
        "p_min_pu",
        "p_max_pu",
    ]
    current_to_previous = dict(zip(current_links, previous_links))

    for attr in routing_attrs:
        if attr in n.links.columns and attr in n_p.links.columns:
            n_p.links.loc[previous_links, attr] = n.links.loc[
                current_links, attr
            ].to_numpy()

        if attr not in n.links_t or attr not in n_p.links_t:
            continue
        n_p.links_t[attr].drop(
            columns=previous_links.intersection(n_p.links_t[attr].columns),
            inplace=True,
        )
        dynamic_current = current_links.intersection(n.links_t[attr].columns)
        if dynamic_current.empty:
            continue
        profiles = (
            n.links_t[attr].loc[:, dynamic_current].rename(columns=current_to_previous)
        )
        n_p.links_t[attr] = pd.concat(
            [n_p.links_t[attr], profiles.reindex(n_p.snapshots)], axis=1
        )


def _copy_current_resistive_heater_output_bus(
    n: pypsa.Network,
    n_p: pypsa.Network,
    previous_links: pd.Index,
    year: int,
) -> None:
    """Move carried paid heaters to the current routing bus only."""
    current_links = previous_links.str.replace(r"-\d{4}$", f"-{year}", regex=True)
    has_current = current_links.isin(n.links.index)
    previous_links = previous_links[has_current]
    current_links = current_links[has_current]
    if previous_links.empty:
        return
    n_p.links.loc[previous_links, "bus1"] = n.links.loc[
        current_links, "bus1"
    ].to_numpy()


def update_heat_pump_efficiency(n: pypsa.Network, n_p: pypsa.Network, year: int):
    """
    Update heat-source routing links from previous years to the current year.

    Besides heat-pump COPs, PTES charger/discharger split profiles and heat-pump
    operating bounds depend on the current district-heating temperatures. Older
    capacity keeps its build year and size, but must use the current-horizon
    routing parameters. Paid central resistive heaters are different: only their
    output bus follows the current shared-route topology; efficiency and all
    other paid vintage parameters remain unchanged.
    """
    carrier = n_p.links.carrier.astype(str)
    routing_links = n_p.links.index[
        n_p.links.index.str.contains(r"urban central.*heat pump", regex=True)
        | carrier.str.contains(r"water pits (?:charger|discharger)", regex=True)
    ]
    _copy_current_link_routing_attributes(n, n_p, routing_links, year)
    _copy_current_resistive_heater_output_bus(
        n,
        n_p,
        n_p.links.index[carrier.eq(str(TesCarrier.CENTRAL_RESISTIVE_HEATER))],
        year,
    )


def update_dynamic_ptes_capacity(
    n: pypsa.Network, n_p: pypsa.Network, year: int
) -> None:
    """Refresh only vintaged aggregate-pit capacity profiles."""
    previous = n_p.stores.index[
        n_p.stores.carrier.eq(PTES_STORE_CARRIER)
        & n_p.stores.index.str.contains(r"-\d{4}$", regex=True)
    ]
    current = previous.str.replace(r"-\d{4}$", f"-{year}", regex=True)
    available = current.isin(n.stores.index) & current.isin(n.stores_t.e_max_pu.columns)
    previous = previous[available]
    current = current[available]
    if previous.empty:
        return

    profiles = n.stores_t.e_max_pu.loc[:, current].rename(
        columns=dict(zip(current, previous))
    )
    n_p.stores_t.e_max_pu.loc[:, previous] = profiles.reindex(n_p.snapshots).to_numpy()

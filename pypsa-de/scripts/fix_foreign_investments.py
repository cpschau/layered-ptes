# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT

"""Fix foreign investment capacities to a reference network."""

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _get_component_pair(n, n_ref, component_type):
    """
    Get matching component tables from the current and reference networks.

    Parameters
    ----------
    n : pypsa.Network
        Network to be modified.
    n_ref : pypsa.Network
        Reference network whose optimized capacities should be reused.
    component_type : str
        PyPSA component type name.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        Matching component tables from ``n`` and ``n_ref``.
    """
    if component_type == "StorageUnit":
        component = n.storage_units
        baseline_component = n_ref.storage_units
    else:
        component = getattr(n, component_type.lower() + "s")
        baseline_component = getattr(n_ref, component_type.lower() + "s")
    return component, baseline_component


def _get_component_mask(lines_or_links, country, countries):
    """
    Identify cross-border line or link components connected to ``country``.

    Parameters
    ----------
    lines_or_links : pd.DataFrame
        Table of line or link components with one or more ``busN`` columns.
    country : str
        Country code to match on one side of the connection.
    countries : list[str]
        Other country codes to match on the opposite side.

    Returns
    -------
    pd.Series
        Boolean mask for cross-border components connected to ``country``.
    """
    other_countries = frozenset(countries)
    if not other_countries:
        return pd.Series(False, index=lines_or_links.index)

    bus_countries = lines_or_links.filter(regex=r"^bus\d+$").apply(
        lambda buses: buses.str[:2]
    )
    has_country = bus_countries.eq(country).any(axis=1)
    has_other_country = bus_countries.isin(other_countries).any(axis=1)
    return has_country & has_other_country


def _identify_non_german(component, component_type, countries):
    """Identify components outside Germany or on German interconnectors."""
    if component.empty:
        return pd.Series(False, index=component.index, dtype=bool)

    if component_type in ["Line", "Link"]:
        bus_countries = component.filter(regex=r"^bus\d+$").apply(
            lambda buses: buses.str[:2]
        )
        has_german_bus = bus_countries.eq("DE").any(axis=1)
        is_eu_aggregate = component.index.str.startswith("EU")
        non_german = ~has_german_bus & ~is_eu_aggregate
        non_german = non_german | _get_component_mask(component, "DE", countries)
    else:
        non_german = ~component.bus.str.startswith(("DE", "EU"))

    return non_german


def _identify_non_german_extendable(component, component_type, countries):
    """
    Identify extendable components outside Germany or on German interconnectors.

    Parameters
    ----------
    component : pd.DataFrame
        Component table to filter.
    component_type : str
        PyPSA component type name.
    countries : list[str]
        Modelled country codes except Germany.

    Returns
    -------
    pd.Series
        Boolean mask selecting extendable components that should be fixed to
        the reference scenario.
    """
    extendable = (
        component.e_nom_extendable
        if component_type == "Store"
        else (
            component.s_nom_extendable
            if component_type == "Line"
            else component.p_nom_extendable
        )
    )
    return extendable & _identify_non_german(component, component_type, countries)


def _physical_tes_indices(component_df, component_type, indices):
    """Return TES investment components, excluding utilisation/vent routing."""
    carrier = component_df.carrier.astype(str)
    if component_type == "Store":
        physical = carrier.str.contains(
            r"water tanks|water pits",
            case=False,
            regex=True,
        )
    elif component_type == "Link":
        physical = carrier.str.contains(
            r"(?:water tanks|water pits) (?:charger|discharger)"
            r"|water pits (?:interlayer|resistive booster)"
            r"|ptes(?: layer \d+)? heat pump",
            case=False,
            regex=True,
        )
    else:
        return pd.Index([])

    return component_df.index[physical].intersection(indices)


def _pin_unmatched_foreign_tes_to_zero(
    component_df, baseline_component, component_type, countries
):
    """Disable foreign physical TES assets absent from a NoTES reference."""
    unmatched = component_df.index[
        _identify_non_german(component_df, component_type, countries)
    ].difference(baseline_component.index)
    unmatched = _physical_tes_indices(component_df, component_type, unmatched)
    if unmatched.empty:
        return

    if component_type == "Store":
        nom_attr, extendable_attr = "e_nom", "e_nom_extendable"
    else:
        nom_attr, extendable_attr = "p_nom", "p_nom_extendable"
    component_df.loc[unmatched, nom_attr] = 0.0
    component_df.loc[unmatched, extendable_attr] = False
    logger.info(
        "Pinned %s unmatched foreign %s TES assets to zero",
        len(unmatched),
        component_type,
    )


_VIRTUAL_LINK_CARRIERS = frozenset(
    {
        "land transport oil",
        "land transport fuel cell",
        "solid biomass for industry",
        "gas for industry",
        "industry methanol",
        "naphtha for industry",
        "process emissions",
        "coal for industry",
        "H2 for industry",
        "shipping methanol",
        "shipping oil",
        "kerosene for aviation",
        "agriculture machinery oil",
        "co2 sequestered",
    }
)
_BOTTLENECK_LINK_CARRIERS = frozenset(
    {
        "electricity distribution grid",
        "waste CHP",
        "SMR",
        "rural gas boiler",
        "urban decentral gas boiler",
        "rural biomass boiler",
        "urban decentral biomass boiler",
    }
)
_VIRTUAL_GENERATOR_CARRIERS = frozenset(
    {
        "lignite",
        "coal",
        "oil primary",
        "uranium",
        "gas primary",
        "urban central heat vent",
        "rural heat vent",
        "urban decentral heat vent",
    }
)
_VIRTUAL_STORE_CARRIERS = frozenset({"co2", "co2 sequestered"})


def _unfix_bottlenecks(component_df, baseline_component, component_type, indices):
    """
    Re-enable selected foreign bottleneck components after fixing capacities.

    Parameters
    ----------
    component_df : pd.DataFrame
        Component table in the current network.
    baseline_component : pd.DataFrame
        Matching component table from the reference network.
    component_type : str
        PyPSA component type name.
    indices : pd.Index
        Candidate component indices being fixed to the reference scenario.
    """
    virtual_idx = _virtual_component_indices(component_df, component_type, indices)

    if component_type == "Link":
        component_df.loc[virtual_idx, "p_nom_extendable"] = True

        bottleneck_idx = component_df.index[
            component_df.carrier.isin(_BOTTLENECK_LINK_CARRIERS)
        ].intersection(indices)
        component_df.loc[bottleneck_idx, "p_nom_extendable"] = baseline_component.loc[
            bottleneck_idx, "p_nom_extendable"
        ]
        component_df.loc[bottleneck_idx, "p_nom_min"] = baseline_component.loc[
            bottleneck_idx, "p_nom_opt"
        ]

        waste_idx = component_df.index[
            component_df.carrier.eq("HVC to air")
            & ~component_df.index.str.startswith("DE")
        ].intersection(indices)
        component_df.loc[waste_idx, "p_nom_extendable"] = True
        component_df.loc[waste_idx, "p_nom_min"] = baseline_component.loc[
            waste_idx, "p_nom_opt"
        ]

    if component_type == "Generator":
        component_df.loc[virtual_idx, "p_nom_extendable"] = True

    if component_type == "Store":
        component_df.loc[virtual_idx, "e_nom_extendable"] = True


def _virtual_component_indices(component_df, component_type, indices):
    """Return artificial flow/bottleneck components that must remain expandable."""
    carrier = component_df.carrier.fillna("")
    if component_type == "Link":
        is_virtual = carrier.isin(
            _VIRTUAL_LINK_CARRIERS | _BOTTLENECK_LINK_CARRIERS | {"HVC to air"}
        ) | carrier.str.endswith(" heat utilisation")
    elif component_type == "Generator":
        is_virtual = carrier.isin(_VIRTUAL_GENERATOR_CARRIERS) | carrier.str.endswith(
            " heat vent"
        )
    elif component_type == "Store":
        is_virtual = carrier.isin(_VIRTUAL_STORE_CARRIERS)
    else:
        return pd.Index([])

    return component_df.index[is_virtual].intersection(indices)


def _apply_capacity_limits(
    n,
    component_type,
    indices,
    baseline_component,
    slack,
    nom_min,
    nom_max,
    unfix_virtual_components,
):
    """
    Apply reference-based capacity limits to selected components.

    Parameters
    ----------
    n : pypsa.Network
        Network to be modified.
    component_type : str
        PyPSA component type name.
    indices : pd.Index
        Component indices to update.
    baseline_component : pd.DataFrame
        Matching component table from the reference network.
    slack : float
        Relative slack for min/max bounds around the reference optimum.
    nom_min : bool
        Whether to constrain the lower bound to the reference solution.
    nom_max : bool
        Whether to constrain the upper bound to the reference solution.
    unfix_virtual_components : bool
        Whether to re-enable selected bottleneck components after fixing.
    """
    if component_type == "Store":
        nom_attr, nom_opt_attr, nom_min_attr, nom_max_attr, extendable_attr = (
            "e_nom",
            "e_nom_opt",
            "e_nom_min",
            "e_nom_max",
            "e_nom_extendable",
        )
        component_df = n.stores
    elif component_type == "Line":
        nom_attr, nom_opt_attr, nom_min_attr, nom_max_attr, extendable_attr = (
            "s_nom",
            "s_nom_opt",
            "s_nom_min",
            "s_nom_max",
            "s_nom_extendable",
        )
        component_df = n.lines
    else:
        nom_attr, nom_opt_attr, nom_min_attr, nom_max_attr, extendable_attr = (
            "p_nom",
            "p_nom_opt",
            "p_nom_min",
            "p_nom_max",
            "p_nom_extendable",
        )
        component_df = n.components[component_type].static

    if nom_min and nom_max and slack == 0:
        component_df.loc[indices, nom_attr] = baseline_component.loc[
            indices, nom_opt_attr
        ]
        component_df.loc[indices, extendable_attr] = False
    else:
        if nom_min:
            component_df.loc[indices, nom_min_attr] = baseline_component.loc[
                indices
            ].apply(
                lambda row: max(
                    row[nom_opt_attr] * (1 - slack),
                    row[nom_min_attr],
                ),
                axis=1,
            )
        if nom_max:
            component_df.loc[indices, nom_max_attr] = baseline_component.loc[
                indices
            ].apply(
                lambda row: min(
                    np.ceil(row[nom_opt_attr]) * (1 + slack),
                    row[nom_max_attr],
                ),
                axis=1,
            )

    if unfix_virtual_components:
        _unfix_bottlenecks(component_df, baseline_component, component_type, indices)


def fix_foreign_investments(
    n,
    n_ref,
    slack=0,
    nom_min=True,
    nom_max=False,
    unfix_virtual_components=False,
    lines_only=False,
):
    """
    Fix extendable foreign investments to the optimized values of a reference run.

    Parameters
    ----------
    n : pypsa.Network
        Network to be modified.
    n_ref : pypsa.Network
        Reference network whose optimized capacities are used as bounds or
        fixed values.
    slack : float, optional
        Relative slack applied when fixing via lower and upper bounds.
    nom_min : bool, optional
        Whether to apply lower bounds from the reference network.
    nom_max : bool, optional
        Whether to apply upper bounds from the reference network.
    unfix_virtual_components : bool, optional
        Whether to re-enable selected virtual or bottleneck components after
        fixing foreign capacities.
    lines_only : bool, optional
        If true, only foreign line investments are fixed.
    """
    if lines_only:
        logger.info("Fixing foreign line investments based on the reference scenario.")
        investment_components = ["Line"]
    else:
        logger.info("Fixing foreign investments based on the reference scenario.")
        investment_components = ["Generator", "StorageUnit", "Store", "Link", "Line"]

    countries = n.buses.country.unique()
    countries = countries[(countries != "") & (countries != "DE") & ~pd.isna(countries)]
    exact_full_fix = not lines_only and nom_min and nom_max and slack == 0

    for component_type in investment_components:
        component, baseline_component = _get_component_pair(n, n_ref, component_type)
        if exact_full_fix:
            _pin_unmatched_foreign_tes_to_zero(
                component, baseline_component, component_type, countries
            )
        to_fix = _identify_non_german_extendable(component, component_type, countries)
        if not to_fix.any():
            continue

        indices = component.index[to_fix].intersection(baseline_component.index)
        if indices.empty:
            continue

        _apply_capacity_limits(
            n,
            component_type,
            indices,
            baseline_component,
            slack,
            nom_min,
            nom_max,
            unfix_virtual_components,
        )

        logger.info(
            "Fixed %s %s components outside Germany", len(indices), component_type
        )


def assert_foreign_investments_fixed(n, n_ref, fix_cfg):
    """
    Verify that foreign capacity fixing actually took effect.

    With ``nom_min``, ``nom_max`` and ``slack == 0`` every fixable non-German
    component must be non-extendable and have its nominal capacity set to the
    reference optimum. Anything else invalidates cross-scenario comparisons.
    Bounded variants intentionally remain extendable and are not asserted here.
    """
    pinning = fix_cfg["nom_min"] and fix_cfg["nom_max"] and fix_cfg["slack"] == 0
    component_types = (
        ["Line"]
        if fix_cfg["lines_only"]
        else ["Generator", "StorageUnit", "Store", "Link", "Line"]
    )

    if not pinning:
        logger.info(
            "Postcondition: bounded foreign-capacity mode leaves components "
            "extendable (slack=%s, nom_min=%s, nom_max=%s).",
            fix_cfg["slack"],
            fix_cfg["nom_min"],
            fix_cfg["nom_max"],
        )
        return

    countries = n.buses.country.unique()
    countries = countries[(countries != "") & (countries != "DE") & ~pd.isna(countries)]

    failures = {}
    for component_type in component_types:
        component, baseline_component = _get_component_pair(n, n_ref, component_type)
        if not fix_cfg["lines_only"]:
            unmatched = component.index[
                _identify_non_german(component, component_type, countries)
            ].difference(baseline_component.index)
            unmatched = _physical_tes_indices(component, component_type, unmatched)
            if not unmatched.empty:
                if component_type == "Store":
                    nom_attr, extendable_attr = "e_nom", "e_nom_extendable"
                else:
                    nom_attr, extendable_attr = "p_nom", "p_nom_extendable"
                wrong = component.loc[unmatched, extendable_attr].astype(
                    bool
                ) | ~np.isclose(component.loc[unmatched, nom_attr], 0.0)
                if wrong.any():
                    failures[f"{component_type} unmatched TES"] = list(unmatched[wrong])

        to_fix = _identify_non_german_extendable(
            baseline_component, component_type, countries
        )
        if not to_fix.any():
            continue
        indices = baseline_component.index[to_fix].intersection(component.index)
        if indices.empty:
            continue

        if fix_cfg.get("unfix_virtual_components", False):
            intentionally_unfixed = _virtual_component_indices(
                component, component_type, indices
            )
            indices = indices.difference(intentionally_unfixed)
            if not intentionally_unfixed.empty:
                if component_type == "Store":
                    unfixed_attr = "e_nom_extendable"
                elif component_type == "Line":
                    unfixed_attr = "s_nom_extendable"
                else:
                    unfixed_attr = "p_nom_extendable"
                wrongly_fixed = ~component.loc[
                    intentionally_unfixed, unfixed_attr
                ].astype(bool)
                if wrongly_fixed.any():
                    failures[f"{component_type} virtual"] = list(
                        intentionally_unfixed[wrongly_fixed]
                    )
            if indices.empty:
                continue

        if component_type == "Store":
            nom_attr, nom_opt_attr, extendable_attr = (
                "e_nom",
                "e_nom_opt",
                "e_nom_extendable",
            )
        elif component_type == "Line":
            nom_attr, nom_opt_attr, extendable_attr = (
                "s_nom",
                "s_nom_opt",
                "s_nom_extendable",
            )
        else:
            nom_attr, nom_opt_attr, extendable_attr = (
                "p_nom",
                "p_nom_opt",
                "p_nom_extendable",
            )

        if pinning:
            wrong = component.loc[indices, extendable_attr].astype(bool) | ~np.isclose(
                component.loc[indices, nom_attr],
                baseline_component.loc[indices, nom_opt_attr],
            )
            if wrong.any():
                failures[component_type] = list(indices[wrong])

    if not failures:
        logger.info("Postcondition: foreign capacities match their reference bounds.")
        return

    counts = {k: len(v) for k, v in failures.items()}
    if pinning:
        examples = {k: v[:5] for k, v in failures.items()}
        raise RuntimeError(
            "fix_foreign_investments ran with nom_min/nom_max and slack=0, but "
            "foreign nominal capacities do not match the reference optimum: "
            f"{counts}. Examples: {examples}."
        )


def fix_and_assert_foreign_investments(n, n_ref, fix_cfg):
    """Apply configured foreign-capacity fixing and verify its postcondition."""
    fix_foreign_investments(
        n,
        n_ref,
        fix_cfg["slack"],
        fix_cfg["nom_min"],
        fix_cfg["nom_max"],
        fix_cfg["unfix_virtual_components"],
        fix_cfg["lines_only"],
    )
    assert_foreign_investments_fixed(n, n_ref, fix_cfg)

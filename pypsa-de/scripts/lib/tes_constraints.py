# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""Constraints for thermal energy storage investments and operation."""

import logging
import re

import linopy
import numpy as np
import pandas as pd
import pypsa
import xarray as xr
from pypsa.descriptors import get_activity_mask

from scripts._helpers import PYPSA_V1
from scripts.build_tes_operations.ptes_approximator import standing_loss_weights
from scripts.definitions.tes_carrier import TesCarrier

logger = logging.getLogger(__name__)

# Match the loosest configured solver feasibility tolerance. Fixed capacities
# commonly originate from serialized previous-horizon optima.
TES_FIXED_CAPACITY_ATOL = 1e-4
TES_FIXED_CAPACITY_RTOL = 1e-8
TES_STANDING_LOSS_ATOL = 1e-12
TES_STANDING_LOSS_RTOL = 1e-8

# Label of the shared-potential row ``tes_potential_<label>`` per Store carrier.
TES_POTENTIAL_CARRIERS = {
    "ptes": str(TesCarrier.PTES_STORE),
}
E_NOM_MAX_SHADOW_PRICE = "e_nom_max_shadow_price"


def add_tes_potential_constraints(n: pypsa.Network) -> None:
    """
    Share each nodal PTES physical potential across active vintages.

    Capacities are normalised by their vintage-specific ``e_nom_max``. This
    preserves one physical bound when an energy potential changes with its
    assumed temperature spread.
    """
    rename = {} if PYPSA_V1 else {"Store-ext": "Store"}
    if "Store-e_nom" not in n.model.variables:
        return
    capacity = n.model["Store-e_nom"].rename(rename)

    periods = n.investment_periods if n._multi_invest else pd.Index([None])
    for label, carrier in TES_POTENTIAL_CARRIERS.items():
        stores = n.stores.index[n.stores.carrier.eq(carrier)]
        potential_stores = stores[
            np.isfinite(n.stores.loc[stores, "e_nom_max"])
            & n.stores.loc[stores, "e_nom_max"].gt(0)
        ]
        extendable = potential_stores[
            n.stores.loc[potential_stores, "e_nom_extendable"]
        ]
        if extendable.empty:
            continue

        activity = (
            n.components["Store"].get_activity_mask(index=stores)
            if PYPSA_V1
            else get_activity_mask(n, "Store", index=stores)
        )
        if n._multi_invest:
            activity = activity.groupby(level="period").first()

        for period in periods:
            active = (
                activity.loc[period]
                if n._multi_invest
                else pd.Series(True, index=stores)
            )
            active_extendable = extendable.intersection(active.index[active])
            if active_extendable.empty:
                continue

            bus = n.stores.loc[active_extendable, "bus"].rename("bus")
            scale = 1 / n.stores.loc[active_extendable, "e_nom_max"]
            lhs = (capacity.loc[active_extendable] * scale).groupby(bus).sum()
            fixed = potential_stores[
                ~n.stores.loc[potential_stores, "e_nom_extendable"]
            ].intersection(active.index[active])
            fixed_fraction = (
                (n.stores.loc[fixed, "e_nom"] / n.stores.loc[fixed, "e_nom_max"])
                .groupby(n.stores.loc[fixed, "bus"])
                .sum()
            )
            rhs = pd.Series(1.0, index=lhs.indexes["bus"])
            rhs = rhs.sub(fixed_fraction, fill_value=0).clip(lower=0)

            suffix = f"-{period}" if period is not None else ""
            logger.info("Adding shared %s potential constraint%s.", label, suffix)
            n.model.add_constraints(
                lhs <= rhs,
                name=f"tes_potential_{label}{suffix}",
            )


def assign_e_nom_max_shadow_price(n: pypsa.Network) -> None:
    """
    Store the shadow price of each Store's energy-capacity ceiling.

    Writes the static column ``e_nom_max_shadow_price`` on ``n.stores``: the
    system cost saved per year by one more MWh of allowed capacity, in EUR per
    MWh of Store capacity per year, non-negative up to the solver tolerance, 0
    below the ceiling and NaN for Stores without a finite extendable ceiling.
    Multiply by ``nominal_m3_to_mwh`` for EUR per m3 of pit volume per year.

    PyPSA keeps scalar duals of global constraints only, so the price of a
    ceiling is lost at export. The ceiling of a PTES Store is imposed
    twice, by PyPSA's ``Store-ext-e_nom-upper`` and by the shared-potential row
    ``tes_potential_<label>`` (``sum_v e_nom_v / e_nom_max_v <= rhs`` per bus),
    and a solver may load the multiplier on either row. Both duals are therefore
    summed per MWh: ``-(mu_upper + mu_potential / e_nom_max)``. With several
    extendable vintages on one bus this is the price of the vintage's own
    capacity, not of the site. Multi-period (perfect-foresight) models and
    models without duals get an all-NaN column, which also clears the prices
    that fixed vintages carry over from the previous planning horizon.
    """
    constraints = n.model.constraints
    upper = "Store-ext-e_nom-upper"
    n.stores[E_NOM_MAX_SHADOW_PRICE] = np.nan
    if n._multi_invest or upper not in constraints or "dual" not in constraints[upper]:
        return
    dual = constraints[upper].dual.to_series().dropna()
    stores = n.stores.loc[dual.index]
    for label, carrier in TES_POTENTIAL_CARRIERS.items():
        name = f"tes_potential_{label}"
        if name not in constraints:
            continue
        shared = stores[stores.carrier.eq(carrier) & stores.e_nom_max.gt(0)]
        potential = constraints[name].dual.to_series().reindex(shared.bus).fillna(0.0)
        dual[shared.index] += potential.to_numpy() / shared.e_nom_max
    n.stores[E_NOM_MAX_SHADOW_PRICE] = -dual


def add_TES_energy_to_power_ratio_constraints(
    n: pypsa.Network, include_water_pits: bool = True
) -> None:
    """
    Tie each simple TTES/PTES operating charger to active paid Stores.

    For each storage bus and operating period, ``p_nom,charger`` equals
    ``sum_v(E_nom,v / R_v)``. Paid Store vintages retain their individual
    energy-to-power ratios.
    """
    expressions = []
    for bundle in _simple_tes_bundles(n, include_water_pits):
        if bundle["chargers"].empty:
            if not _stores_need_operating_routes(n, bundle["stores"]):
                continue
            raise RuntimeError(
                f"TES stores at {bundle['storage_bus']} have no matching charger."
            )
        coefficients = _tes_power_coefficients(n, bundle["stores"])
        active_power = _active_nominal_capacity_term(
            n, "Store", bundle["stores"], coefficients=coefficients
        )
        for charger in bundle["chargers"]:
            expressions.append(
                _tes_capacity_difference(
                    _nominal_capacity_term(n, "Link", pd.Index([charger])),
                    _active_capacity_for_operating_link(n, charger, active_power),
                )
            )

    if not expressions:
        logger.warning("No simple TTES/PTES charger capacity constraints added.")
        return
    dim = "Store-ext, Link-ext" if PYPSA_V1 else "name"
    _add_merged_tes_constraints(
        n,
        expressions,
        sense="==",
        name="TES_energy_to_power_ratio",
        dim=dim,
    )


def add_TES_charger_ratio_constraints(
    n: pypsa.Network, include_water_pits: bool = True
) -> None:
    """
    Tie simple-TES dischargers to Store power.

    TTES/PTES use ``eta_dis * p_nom,dis = sum_v(E_nom,v / R_v)`` in each
    operating period.
    """
    expressions = []
    for bundle in _simple_tes_bundles(n, include_water_pits):
        if bundle["dischargers"].empty:
            if not _stores_need_operating_routes(n, bundle["stores"]):
                continue
            raise RuntimeError(
                f"TES stores at {bundle['storage_bus']} have no matching discharger."
            )
        coefficients = _tes_power_coefficients(n, bundle["stores"])
        active_power = _active_nominal_capacity_term(
            n, "Store", bundle["stores"], coefficients=coefficients
        )
        for discharger in bundle["dischargers"]:
            efficiency = float(n.links.at[discharger, "efficiency"])
            if not np.isfinite(efficiency) or efficiency <= 0:
                raise RuntimeError(
                    f"TES discharger {discharger} requires positive efficiency."
                )
            expressions.append(
                _tes_capacity_difference(
                    efficiency
                    * _nominal_capacity_term(n, "Link", pd.Index([discharger])),
                    _active_capacity_for_operating_link(n, discharger, active_power),
                )
            )

    if not expressions:
        logger.warning("No TES charger/discharger capacity constraints added.")
        return
    dim = "Store-ext, Link-ext" if PYPSA_V1 else "name"
    _add_merged_tes_constraints(
        n,
        expressions,
        sense="==",
        name="TES_charger_ratio",
        dim=dim,
    )


def _has_layered_ptes(n: pypsa.Network) -> bool:
    """Return True if the network contains layered PTES stores."""
    return n.stores.carrier.astype(str).str.match(PTES_LAYER_STORE_PATTERN).any()


PTES_STORE_CARRIER = str(TesCarrier.PTES_STORE)
PTES_LAYER_STORE_PATTERN = TesCarrier.ptes_layer_store_pattern()
PTES_LAYER_CHARGER_PATTERN = TesCarrier.ptes_layer_charger_pattern()
PTES_LAYER_DISCHARGER_PATTERN = TesCarrier.ptes_layer_discharger_pattern()
PTES_INTERLAYER_CARRIER = str(TesCarrier.PTES_INTERLAYER)
PTES_DUMMY_HP_CARRIER = str(TesCarrier.PTES_DUMMY_HEAT_PUMP)
PTES_LAYER_HP_PATTERN = TesCarrier.ptes_layer_heat_pump_pattern()
PTES_NETWORK_BASE_CARRIER = str(TesCarrier.PTES_NETWORK_BASE)
PTES_TOP_CHARGING_HEAT_SUFFIX = f" {TesCarrier.PTES_TOP_CHARGING_HEAT}"
PTES_LAYER_SOURCE_PATTERN = re.compile(
    rf"^(?P<node>.+) {re.escape(str(TesCarrier.PTES_STORE))} layer (?P<layer>\d+)$"
)


def _simple_tes_bundles(n: pypsa.Network, include_water_pits: bool):
    """Yield paid Store vintages and shared routes per simple-TES bus."""
    store_carrier = n.stores.carrier.astype(str)
    simple_store = store_carrier.str.endswith(" water tanks")
    if include_water_pits:
        simple_store |= store_carrier.eq(PTES_STORE_CARRIER)

    layered_buses = (
        n.stores.loc[store_carrier.str.match(PTES_LAYER_STORE_PATTERN), "bus"]
        .astype(str)
        .str.replace(r" layer \d+$", "", regex=True)
    )
    links_carrier = n.links.carrier.astype(str)
    for (carrier, storage_bus), stores in n.stores.loc[simple_store].groupby(
        ["carrier", "bus"], sort=False
    ):
        if carrier == PTES_STORE_CARRIER and storage_bus in layered_buses.values:
            continue
        yield {
            "storage_bus": storage_bus,
            "stores": stores.index,
            "chargers": n.links.index[
                links_carrier.eq(f"{carrier} charger") & n.links.bus1.eq(storage_bus)
            ],
            "dischargers": n.links.index[
                links_carrier.eq(f"{carrier} discharger") & n.links.bus0.eq(storage_bus)
            ],
        }


def _stores_need_operating_routes(n: pypsa.Network, stores: pd.Index) -> bool:
    """Return whether a simple-TES Store bundle can carry nonzero capacity."""
    extendable = n.stores.loc[stores, "e_nom_extendable"].astype(bool)
    fixed = stores[~extendable.to_numpy()]
    fixed_capacity = pd.to_numeric(n.stores.loc[fixed, "e_nom"], errors="coerce")
    if not np.isfinite(fixed_capacity).all():
        raise RuntimeError(
            "Fixed TES Store capacities must be finite, invalid at "
            f"{fixed[~np.isfinite(fixed_capacity)].tolist()}."
        )
    return bool(extendable.any() or fixed_capacity.abs().gt(1e-9).any())


def _tes_capacity_difference(lhs, rhs):
    """Subtract capacities while retaining the scale of fixed-only terms."""
    if np.isscalar(lhs) and np.isscalar(rhs):
        lhs = float(lhs)
        rhs = float(rhs)
        return lhs - rhs, max(abs(lhs), abs(rhs))
    return lhs - rhs


def _add_merged_tes_constraints(
    n: pypsa.Network,
    expressions: list,
    *,
    sense: str,
    name: str,
    dim: str,
) -> None:
    """Add merged terms, skipping satisfied fixed-only constraints."""
    if sense not in {"==", "<="}:
        raise ValueError(f"Unsupported TES constraint sense: {sense}.")

    symbolic = []
    for expression in expressions:
        scale = 0.0
        if (
            isinstance(expression, tuple)
            and len(expression) == 2
            and all(np.isscalar(value) for value in expression)
        ):
            expression, scale = map(float, expression)
        if not np.isscalar(expression):
            symbolic.append(expression)
            continue

        value = float(expression)
        tolerance = TES_FIXED_CAPACITY_ATOL + TES_FIXED_CAPACITY_RTOL * scale
        satisfied = abs(value) <= tolerance if sense == "==" else value <= tolerance
        if (
            not np.isfinite(value)
            or not np.isfinite(scale)
            or scale < 0.0
            or not satisfied
        ):
            raise RuntimeError(
                f"TES fixed capacities violate {name}: residual={value:g}, "
                f"scale={scale:g}, tolerance={tolerance:g}, sense={sense}."
            )

    if not symbolic:
        return
    merged = linopy.expressions.merge(
        symbolic,
        dim=dim,
        cls=type(symbolic[0]),
    )
    constraint = merged == 0 if sense == "==" else merged <= 0
    n.model.add_constraints(constraint, name=name)


def _layered_ptes_bundles(n: pypsa.Network):
    """
    Yield the shared operating components and all investments per PTES node.

    Layer stores and interlayer links are deliberately shared virtual state.
    Routing links and layer heat pumps are unsuffixed in myopic networks and
    copied per operating period in perfect foresight. Aggregate stores and
    dummy heat pumps are the paid investments and can contain both fixed
    carried capacity and an extendable current build.
    """
    aggregate = n.stores.index[n.stores.carrier.eq(PTES_STORE_CARRIER)]
    layer_store_mask = n.stores.carrier.astype(str).str.match(PTES_LAYER_STORE_PATTERN)
    link_carrier = n.links.carrier.astype(str)

    for aggregate_bus, aggregate_stores in n.stores.loc[aggregate].groupby(
        "bus", sort=False
    ):
        layer_bus_prefix = f"{aggregate_bus} layer "
        layer_stores = n.stores.index[
            layer_store_mask & n.stores.bus.astype(str).str.startswith(layer_bus_prefix)
        ]
        if layer_stores.empty:
            continue

        system = aggregate_bus.removesuffix(" water pits")
        heat_bus = f"{system} heat"
        # Booster routes deliver either to the DH heat bus (forward-temperature
        # boosting) or to the top-temperature charging bus (re-stratification).
        booster_output_buses = [heat_bus, f"{system} ptes top charging heat"]
        yield {
            "aggregate_bus": aggregate_bus,
            "aggregate_stores": aggregate_stores.index,
            "layer_stores": layer_stores,
            "chargers": n.links.index[
                link_carrier.str.match(PTES_LAYER_CHARGER_PATTERN)
                & n.links.bus1.astype(str).str.startswith(layer_bus_prefix)
            ],
            "dischargers": n.links.index[
                link_carrier.str.match(PTES_LAYER_DISCHARGER_PATTERN)
                & n.links.bus0.astype(str).str.startswith(layer_bus_prefix)
            ],
            "interlayer_links": n.links.index[
                link_carrier.eq(PTES_INTERLAYER_CARRIER)
                & n.links.bus0.astype(str).str.startswith(layer_bus_prefix)
            ],
            "dummy_hps": n.links.index[
                link_carrier.eq(PTES_DUMMY_HP_CARRIER) & n.links.bus0.eq(heat_bus)
            ],
            "layer_hps": n.links.index[
                link_carrier.str.match(PTES_LAYER_HP_PATTERN)
                & n.links.bus0.isin(booster_output_buses)
            ],
        }


def _nominal_capacity_term(
    n: pypsa.Network,
    component: str,
    indices: pd.Index,
    coefficients: pd.Series | None = None,
):
    """Return weighted fixed plus extendable nominal capacity for ``indices``."""
    table = n.components[component].static
    attr = "e" if component == "Store" else "p"
    weights = (
        pd.Series(1.0, index=indices)
        if coefficients is None
        else pd.to_numeric(coefficients.reindex(indices), errors="coerce")
    )
    if weights.isna().any() or not np.isfinite(weights).all():
        raise ValueError(
            f"Invalid nominal-capacity coefficients for {component}: "
            f"{weights.to_dict()}"
        )

    extendable = indices[table.loc[indices, f"{attr}_nom_extendable"]]
    fixed = indices.difference(extendable)
    fixed_capacity = float(
        table.loc[fixed, f"{attr}_nom"].mul(weights.loc[fixed]).sum()
    )
    if not extendable.empty:
        # Keep the linopy expression on the left: older linopy versions do not
        # implement ``float + LinearExpression`` but consistently support a
        # scalar constant added to an expression.
        capacity = n.model[f"{component}-{attr}_nom"].loc[extendable]
        capacity_dim = capacity.dims[0]
        coefficient = xr.DataArray(
            weights.loc[extendable].to_numpy(),
            dims=[capacity_dim],
            coords={capacity_dim: extendable},
        )
        return (capacity * coefficient).sum() + fixed_capacity
    return fixed_capacity


def _component_activity_mask(
    n: pypsa.Network, component: str, indices: pd.Index
) -> pd.DataFrame:
    """Return component activity by snapshot, preserving myopic behaviour."""
    if not n._multi_invest:
        return pd.DataFrame(True, index=n.snapshots, columns=indices)

    if PYPSA_V1:
        return n.components[component].get_activity_mask(index=indices)
    return get_activity_mask(n, component, index=indices)


def _active_nominal_capacity_term(
    n: pypsa.Network,
    component: str,
    indices: pd.Index,
    coefficients: pd.Series | None = None,
):
    """Return weighted fixed plus extendable capacity active at each snapshot."""
    table = n.components[component].static
    attr = "e" if component == "Store" else "p"
    weights = (
        pd.Series(1.0, index=indices)
        if coefficients is None
        else pd.to_numeric(coefficients.reindex(indices), errors="coerce")
    )
    if weights.isna().any() or not np.isfinite(weights).all():
        raise ValueError(
            f"Invalid nominal-capacity coefficients for {component}: "
            f"{weights.to_dict()}"
        )

    activity = _component_activity_mask(n, component, indices).astype(float)
    extendable = indices[table.loc[indices, f"{attr}_nom_extendable"]]
    fixed = indices.difference(extendable)

    fixed_capacity = (
        activity.loc[:, fixed]
        .mul(table.loc[fixed, f"{attr}_nom"].mul(weights.loc[fixed]), axis=1)
        .sum(axis=1)
    )
    fixed_capacity = xr.DataArray(
        fixed_capacity.to_numpy(),
        dims=["snapshot"],
        coords={"snapshot": n.snapshots},
    )
    if extendable.empty:
        return fixed_capacity

    capacity = n.model[f"{component}-{attr}_nom"].loc[extendable]
    capacity_dim = capacity.dims[0]
    coefficients = xr.DataArray(
        activity.loc[:, extendable].mul(weights.loc[extendable], axis=1).to_numpy(),
        dims=["snapshot", capacity_dim],
        coords={"snapshot": n.snapshots, capacity_dim: extendable},
    )
    return (capacity * coefficients).sum(capacity_dim) + fixed_capacity


def _operating_period(n: pypsa.Network, link: str):
    """Return the sole investment period in which a shared Link is active."""
    if not n._multi_invest:
        return None

    activity = _component_activity_mask(n, "Link", pd.Index([link]))
    period_activity = activity.groupby(level=0).first()[link]
    active_periods = period_activity.index[period_activity]
    if len(active_periods) != 1:
        raise RuntimeError(
            "Shared TES operating links in perfect foresight must be copied "
            f"once per operating period; {link} is active in "
            f"{active_periods.tolist()}."
        )
    return active_periods[0]


def _active_capacity_for_operating_link(n: pypsa.Network, link: str, active_capacity):
    """Select a paid-capacity envelope in one operating Link's period."""
    period = _operating_period(n, link)
    if period is None:
        selected = active_capacity.isel(snapshot=0)
    else:
        snapshot = n.snapshots[n.snapshots.get_level_values(0) == period][0]
        selected = active_capacity.sel(snapshot=snapshot)
    if isinstance(selected, xr.DataArray) and selected.ndim == 0:
        return float(selected.item())
    return selected


def _tes_power_coefficients(n: pypsa.Network, stores: pd.Index) -> pd.Series:
    """Return ``1 / R_v`` for each paid TES Store vintage."""
    if "energy to power ratio" not in n.stores.columns:
        raise RuntimeError("Paid TES Stores require an energy-to-power ratio.")
    ratios = pd.to_numeric(
        n.stores.loc[stores, "energy to power ratio"], errors="coerce"
    )
    invalid = ratios.isna() | ~np.isfinite(ratios) | ratios.le(0)
    if invalid.any():
        raise RuntimeError(
            "Paid TES Stores require a finite positive energy-to-power ratio, "
            f"invalid at {stores[invalid].tolist()}."
        )
    return 1.0 / ratios


def _ptes_volume_coefficients(n: pypsa.Network, stores: pd.Index) -> pd.Series:
    """Return ``1 / nominal_m3_to_mwh_v`` for each paid PTES Store vintage."""
    attribute = "nominal_m3_to_mwh"
    if attribute not in n.stores.columns:
        raise RuntimeError(
            f"Paid layered PTES Stores require a finite positive {attribute}."
        )
    density = pd.to_numeric(n.stores.loc[stores, attribute], errors="coerce")
    invalid = density.isna() | ~np.isfinite(density) | density.le(0)
    if invalid.any():
        raise RuntimeError(
            f"Paid layered PTES Stores require a finite positive {attribute}, "
            f"invalid at {stores[invalid].tolist()}."
        )
    return 1.0 / density


def _active_link_dispatch_term(n: pypsa.Network, coefficients: pd.Series):
    """Return a weighted link-dispatch sum using only active vintages."""
    indices = pd.Index(coefficients.index)
    dispatch = n.model["Link-p"].loc[:, indices]
    link_dim = dispatch.dims[-1]
    activity = _component_activity_mask(n, "Link", indices).astype(float)
    weights = activity.mul(coefficients.reindex(indices), axis=1)
    weights = xr.DataArray(
        weights.to_numpy(),
        dims=["snapshot", link_dim],
        coords={"snapshot": n.snapshots, link_dim: indices},
    )
    return (dispatch * weights).sum(link_dim)


def _potentially_positive_layered_ptes_stores(
    n: pypsa.Network, aggregate_stores: pd.Index
) -> pd.Index:
    """Return paid Stores whose fixed or investable capacity can be positive."""
    table = n.stores.loc[aggregate_stores]
    extendable = table["e_nom_extendable"].fillna(False).astype(bool)
    fixed_capacity = pd.to_numeric(table["e_nom"], errors="coerce").fillna(0.0)
    maximum_capacity = pd.to_numeric(table["e_nom_max"], errors="coerce").fillna(np.inf)
    set_capacity = pd.to_numeric(
        table.get("e_nom_set", pd.Series(np.nan, index=table.index)),
        errors="coerce",
    )
    extendable_possible = maximum_capacity.gt(0.0)
    explicitly_set = set_capacity.notna()
    extendable_possible.loc[explicitly_set] = set_capacity.loc[explicitly_set].gt(0.0)
    possible = (~extendable & fixed_capacity.gt(0.0)) | (
        extendable & extendable_possible
    )
    return aggregate_stores[possible.to_numpy()]


def _common_layered_ptes_standing_loss(
    n: pypsa.Network,
    candidates: pd.Index,
    *,
    period: object | None = None,
) -> float:
    """Return the common loss rate of concurrently usable paid Stores."""
    if candidates.empty:
        return 0.0

    losses = pd.to_numeric(n.stores.loc[candidates, "standing_loss"], errors="coerce")
    if losses.isna().any() or not np.isfinite(losses).all():
        raise RuntimeError(
            "Potentially-positive layered PTES Stores require finite "
            f"standing_loss values, found {losses.to_dict()}."
        )

    reference = float(losses.iloc[0])
    if not np.isclose(
        losses.to_numpy(),
        reference,
        rtol=TES_STANDING_LOSS_RTOL,
        atol=TES_STANDING_LOSS_ATOL,
    ).all():
        bus = n.stores.loc[candidates, "bus"].iloc[0]
        period_text = f" in investment period {period}" if period is not None else ""
        raise RuntimeError(
            "Layered PTES uses one shared layer state, so concurrently active "
            "potentially-positive paid Store vintages at "
            f"{bus}{period_text} must have one standing-loss rate; found "
            f"{losses.to_dict()}."
        )
    return reference


def _layered_ptes_standing_loss_by_snapshot(
    n: pypsa.Network, aggregate_stores: pd.Index
) -> xr.DataArray:
    """Return the common active-vintage loss rate for the shared layer state."""
    candidates = _potentially_positive_layered_ptes_stores(n, aggregate_stores)
    if not n._multi_invest:
        loss = _common_layered_ptes_standing_loss(n, candidates)
        values = np.full(len(n.snapshots), loss)
    else:
        activity = _component_activity_mask(n, "Store", candidates)
        period_by_snapshot = n.snapshots.get_level_values(0)
        values = pd.Series(index=n.snapshots, dtype=float)
        for period in pd.Index(period_by_snapshot).unique():
            active = activity.loc[period].iloc[0]
            active_candidates = candidates[active.to_numpy()]
            values.loc[period] = _common_layered_ptes_standing_loss(
                n, active_candidates, period=period
            )
        values = values.to_numpy()

    return xr.DataArray(
        values,
        dims=["snapshot"],
        coords={"snapshot": n.snapshots},
    )


def _thermal_storage_constraints_enabled(config: dict) -> bool:
    """Whether any thermal-storage technology needs shared TES constraints."""
    sector = config["sector"]
    district_heating = sector["district_heating"]
    return bool(sector["ttes"] or district_heating["ptes"]["enable"])


def add_layered_ptes_volume_capacity_constraint(
    n: pypsa.Network, ptes_ds: xr.Dataset
) -> None:
    """
    Tie the shared layer volume to all active aggregate PTES investments.

    For each node with layered PTES:
        Σ_l V_{l,t} = Σ_v E_nom,v / C_v   ∀ t

    The sum over ``v`` includes only vintages active in the snapshot's
    investment period. The layer stores themselves are one shared, unsuffixed
    virtual state per node.

    A finite physical site potential is represented by a fixed nominal capacity
    on every layer Store. For an unlimited site, each layer's nominal capacity is
    instead tied to the total paid aggregate volume envelope across all vintages:

        V_nom,l = Σ_v E_nom,v / C_v   ∀ l

    Thus every layer may hold the entire pit volume ``V``, while the operational
    equality above still limits the sum of simultaneous layer states to ``V``.
    The all-vintage envelope is deliberately static so the one shared layer Store
    remains valid across myopic and perfect-foresight investment periods. In
    perfect foresight this can conservatively exceed the maximum volume active in
    any one period when vintages do not overlap. That nominal overcapacity is an
    unavoidable consequence of using one static, cost-free virtual Store while
    pinning its capacity to remove the otherwise unbounded zero-cost ray; the
    period-active operational equality remains exact.
    """
    constraints = []
    nominal_constraints = []
    for bundle in _layered_ptes_bundles(n):
        volume_coefficients = _ptes_volume_coefficients(n, bundle["aggregate_stores"])
        layer_volume = sum(
            n.model["Store-e"].loc[:, store] for store in bundle["layer_stores"]
        )
        active_paid_volume = _active_nominal_capacity_term(
            n,
            "Store",
            bundle["aggregate_stores"],
            coefficients=volume_coefficients,
        )
        constraints.append(layer_volume - active_paid_volume)

        paid_volume_envelope = _nominal_capacity_term(
            n,
            "Store",
            bundle["aggregate_stores"],
            coefficients=volume_coefficients,
        )
        for layer_store in bundle["layer_stores"]:
            if not n.stores.at[layer_store, "e_nom_extendable"]:
                continue
            layer_capacity = _nominal_capacity_term(n, "Store", pd.Index([layer_store]))
            nominal_constraints.append(
                _tes_capacity_difference(layer_capacity, paid_volume_envelope)
            )

    if not constraints:
        raise RuntimeError(
            "No complete layered PTES bundle found for volume constraints."
        )

    _add_merged_tes_constraints(
        n,
        constraints,
        sense="==",
        name="layered_ptes_volume_capacity",
        dim="Store-ext" if PYPSA_V1 else "name",
    )

    if nominal_constraints:
        _add_merged_tes_constraints(
            n,
            nominal_constraints,
            sense="==",
            name="layered_ptes_nominal_volume",
            dim="Store-ext" if PYPSA_V1 else "name",
        )


def add_layered_ptes_heat_pump_capacity_constraint(
    n: pypsa.Network, shared_capacity: bool = False
) -> None:
    """
    Tie the per-layer booster heat pumps of each node to its paid capacity.

    Layer HPs have capital_cost=0; all investment cost is carried by the
    per-node dummy HP vintages. A myopic network has one shared unsuffixed set.
    Perfect foresight instead has one operating-period copy so that current
    topology, profiles and paid capacity are preserved independently in every
    horizon. Those suffixes identify routing copies, not investments.

    By default the paid capacity is split between the layers once for all
    snapshots::

        sum_l p_nom_l <= sum_v p_nom_dummy,v

    With ``shared_capacity`` the layers share it in every snapshot. A layer HP
    delivers -p_l,t to its condenser bus (bus0, p <= 0), in MW_th like the paid
    p_nom::

        sum_l -p_l,t <= sum_v p_nom_dummy,v   for all t
        p_nom_l = sum_v p_nom_dummy,v         for all l

    Both sums run over the vintages active at t, or in the layer HP's
    operating period. The equality pins the cost-free p_nom_l, so the layer
    HP's own bound p_min_pu * p_nom_l only carries its availability profile.

    Parameters
    ----------
    n : pypsa.Network
        Network with a linopy model.
    shared_capacity : bool, default False
        Share the paid capacity between the layers in every snapshot
        (``sector.district_heating.ptes.booster_shared_capacity``).
    """
    exprs = []
    dispatch_exprs = []
    for bundle in _layered_ptes_bundles(n):
        layer_hps = bundle["layer_hps"]
        dummy_hps = bundle["dummy_hps"]
        if layer_hps.empty and dummy_hps.empty:
            continue
        if layer_hps.empty or dummy_hps.empty:
            raise RuntimeError(
                "Layered PTES booster capacity is incomplete at "
                f"{bundle['aggregate_bus']}: {len(layer_hps)} layer heat pumps "
                f"and {len(dummy_hps)} dummy heat pumps."
            )
        active_paid_capacity = _active_nominal_capacity_term(n, "Link", dummy_hps)
        if shared_capacity:
            booster_heat = _active_link_dispatch_term(
                n, pd.Series(-1.0, index=layer_hps)
            )
            dispatch_exprs.append(booster_heat - active_paid_capacity)
            exprs.extend(
                _tes_capacity_difference(
                    _nominal_capacity_term(n, "Link", pd.Index([layer_hp])),
                    _active_capacity_for_operating_link(
                        n, layer_hp, active_paid_capacity
                    ),
                )
                for layer_hp in layer_hps
            )
            continue
        by_period: dict[object, list[str]] = {}
        for layer_hp in layer_hps:
            by_period.setdefault(_operating_period(n, layer_hp), []).append(layer_hp)
        for operating_hps in by_period.values():
            operating_hps = pd.Index(operating_hps)
            layer_capacity = _nominal_capacity_term(n, "Link", operating_hps)
            paid_capacity = _active_capacity_for_operating_link(
                n, operating_hps[0], active_paid_capacity
            )
            exprs.append(_tes_capacity_difference(layer_capacity, paid_capacity))

    if not exprs:
        # No PTES booster heat pumps in the network (e.g. resistive discharge
        # boosting); nothing to tie.
        logger.info(
            "No PTES dummy heat pumps found; skipping layered PTES heat pump "
            "capacity constraint."
        )
        return

    dim = "Link-ext" if PYPSA_V1 else "name"
    if shared_capacity:
        _add_merged_tes_constraints(
            n,
            dispatch_exprs,
            sense="<=",
            name="layered_ptes_heat_pump_dispatch",
            dim="layered_ptes_booster_node",
        )
        _add_merged_tes_constraints(
            n,
            exprs,
            sense="==",
            name="layered_ptes_heat_pump_route_capacity",
            dim=dim,
        )
        return
    _add_merged_tes_constraints(
        n,
        exprs,
        sense="<=",
        name="layered_ptes_heat_pump_capacity",
        dim=dim,
    )


def add_layered_ptes_interlayer_flow_constraint(
    n: pypsa.Network, ptes_ds: xr.Dataset, reference_temperature: float | None = None
) -> None:
    """
    Enforce standing loss as a per-layer downward interlayer diffusion.

    Each layer loses energy in proportion to its own content above the
    reference temperature, realised as a deterministic downward interlayer flux:

        (C_l - C_{l+1}) · p_{l→l+1, t}  =  γ · w_l · C_l · e_{l, t}   ∀ upper layer l, t

    where C_l = m3_to_mwh[l] converts layer volume [m3] to energy [MWh],
    e_{l,t} is the layer SOC [m3], w_l = max(T_l - T_ref, 0) / (T_l - T_L) is
    the standing-loss weight (all ones without ``reference_temperature``) and
    γ is the common ``standing_loss`` of every concurrently active,
    potentially-positive paid Store vintage. One pooled stratified state cannot
    apply different vintage losses exactly without separate per-vintage layer
    states, so heterogeneous overlapping rates are rejected. A rate may change
    after the older capacity retires. Moving 1 m3 from layer l down to l+1
    destroys (C_l - C_{l+1}) of stored energy.

    Colder layers therefore lose less (the coldest layer has no downward link
    and loses nothing) and the loss cools the hot top one step down rather than
    being routed to the floor. The total destroyed energy sums to
    γ · Σ_l w_l · C_l · e_l, i.e. γ applied to the energy above T_ref (above
    the coldest layer without a reference).
    """
    m3_to_mwh = ptes_ds["m3_to_mwh"].values  # (layer,)
    weights = standing_loss_weights(
        ptes_ds["layer_temperatures"].values, reference_temperature
    )

    constraints = []
    for bundle in _layered_ptes_bundles(n):
        gamma = _layered_ptes_standing_loss_by_snapshot(n, bundle["aggregate_stores"])
        layer_store = {}
        for store in bundle["layer_stores"]:
            match = re.search(r"water pits layer (\d+)$", n.stores.at[store, "bus"])
            if match is None:
                continue
            layer = int(match.group(1))
            if layer in layer_store:
                raise RuntimeError(
                    f"Multiple shared PTES layer {layer} stores at "
                    f"{bundle['aggregate_bus']}."
                )
            layer_store[layer] = store

        # Per layer l with a downward link: (C_l - C_{l+1}) p_{l→l+1} = γ w_l C_l e_l.
        for link in bundle["interlayer_links"]:
            upper = int(n.links.at[link, "bus0"].split("layer")[-1].strip())
            delta_c = m3_to_mwh[upper] - m3_to_mwh[upper + 1]
            # Convert numpy scalars to Python floats before multiplying linopy
            # variables; older linopy releases cannot broadcast a 0-D numpy
            # coefficient over the snapshot dimension.
            lost = float(delta_c) * n.model["Link-p"].loc[:, link]
            stored = (
                float(weights[upper] * m3_to_mwh[upper])
                * n.model["Store-e"].loc[:, layer_store[upper]]
            )
            constraints.append(lost - gamma * stored)

    if not constraints:
        raise RuntimeError(
            "No aggregate PTES store found for layered interlayer flow constraints."
        )

    _add_merged_tes_constraints(
        n,
        constraints,
        sense="==",
        name="layered_ptes_interlayer_flow",
        dim="Store-ext" if PYPSA_V1 else "name",
    )


def add_layered_ptes_aggregate_throughput_constraint(n: pypsa.Network) -> None:
    """
    Limit the volumetric charging plus discharging flow by the paid volume envelope.

    For each node with layered PTES:
        Σ_ch η_ch · p_ch,t + Σ_l p_dis_{l,t} ≤ Σ_v E_nom,v / (R_v · ρc_v)   ∀ t

    where ``η_ch`` is a charger's static efficiency [m3 raised per MWh drawn,
    top chargers included], ``p_dis`` a discharger's flow [m3/h], ``R_v`` each
    paid vintage's energy-to-power ratio [h] and ``ρc_v`` its nominal energy
    density [MWh/m3]. The right-hand side is the diffuser flow that delivers
    E/R at the design spread, so the limit is the stylised diffuser (hydraulic)
    rating of the pit: a full-spread lift counts exactly as before, a partial
    lift or a cold-layer discharge counts by the volume it actually moves.
    Charging and discharging add because both pass the diffusers. Each route's
    nominal capacity is tied to the same envelope in its operating period; in
    perfect foresight, route suffixes identify period-specific routing copies,
    not investments.
    """
    # Layered chargers are named '<node> ... water pits charger layer {dest}
    # from layer {src}' (one per valid destination/source pair); dischargers
    # '<node> ... water pits discharger layer {l}' (one per non-bottom layer).
    dispatch_constraints = []
    capacity_constraints = []
    for bundle in _layered_ptes_bundles(n):
        chargers = bundle["chargers"]
        dischargers = bundle["dischargers"]
        if chargers.empty:
            continue

        # Charger p is on the heat side [MW] (bus0 = DH or top-charging heat)
        # and raises `efficiency` m3/h per MW; discharger p is already in m3/h.
        charger_volume = pd.to_numeric(
            n.links.loc[chargers, "efficiency"], errors="coerce"
        )
        if (
            charger_volume.isna().any()
            or not np.isfinite(charger_volume).all()
            or charger_volume.le(0).any()
        ):
            raise RuntimeError(
                "Layered PTES chargers need a finite positive static efficiency "
                f"[m3/MWh], invalid at {chargers[~(charger_volume > 0)].tolist()}."
            )
        dispatch_coefficients = pd.concat(
            [charger_volume, pd.Series(1.0, index=dischargers)]
        )
        weighted_sum = _active_link_dispatch_term(n, dispatch_coefficients)

        # Each paid aggregate-store vintage retains its own design duration and
        # energy density. Their volumetric envelopes add: V_2030/R_2030 +
        # V_2045/R_2045. This avoids both stranding old capacity and silently
        # applying the newest duration to an inherited vintage.
        stores = bundle["aggregate_stores"]
        flow_coefficients = _tes_power_coefficients(
            n, stores
        ) * _ptes_volume_coefficients(n, stores)
        aggregate_flow = _active_nominal_capacity_term(
            n, "Store", stores, coefficients=flow_coefficients
        )
        dispatch_constraints.append(weighted_sum - aggregate_flow)

        # Shared routes are virtual and cost-free. Their myopic p_nom represents
        # all surviving/current paid capacity. Perfect-foresight concatenation
        # creates one route copy per operating period, avoiding a global p_nom
        # that would add non-overlapping vintages.
        for route, coefficient in dispatch_coefficients.items():
            route_flow = coefficient * _nominal_capacity_term(
                n, "Link", pd.Index([route])
            )
            paid_flow = _active_capacity_for_operating_link(n, route, aggregate_flow)
            capacity_constraints.append(_tes_capacity_difference(route_flow, paid_flow))

    if not dispatch_constraints:
        logger.warning(
            "No valid layered PTES charger/discharger pairs found for aggregate throughput constraints. Skipping layered_ptes_aggregate_throughput."
        )
        return

    _add_merged_tes_constraints(
        n,
        dispatch_constraints,
        sense="<=",
        name="layered_ptes_aggregate_throughput",
        dim="Store-ext" if PYPSA_V1 else "name",
    )

    _add_merged_tes_constraints(
        n,
        capacity_constraints,
        sense="==",
        name="layered_ptes_route_capacity",
        dim="Link-ext" if PYPSA_V1 else "name",
    )


def add_ptes_top_charging_asset_constraints(n: pypsa.Network) -> None:
    """Share paid central ASHP/RH capacity with their PTES charging routes."""
    link_carrier = n.links.carrier.astype(str)
    top_ashp_carrier = str(TesCarrier.PTES_TOP_CHARGING_ASHP)
    top_heat_suffix = f" {TesCarrier.PTES_TOP_CHARGING_HEAT}"

    capacity_constraints = []
    dispatch_constraints = []
    top_ashp_routes = n.links.loc[link_carrier.eq(top_ashp_carrier)]
    for top_heat_bus, routes in top_ashp_routes.groupby("bus0", sort=False):
        if not str(top_heat_bus).endswith(top_heat_suffix):
            raise RuntimeError(
                f"PTES top-charging ASHP route has unexpected bus0: {top_heat_bus}."
            )
        node = str(top_heat_bus).removesuffix(top_heat_suffix)
        paid = n.links.index[
            link_carrier.eq("urban central air heat pump")
            & n.links.bus0.eq(f"{node} urban central heat")
        ]
        if paid.empty:
            raise RuntimeError(
                f"PTES top charging at {node} requires a paid central air heat pump."
            )

        paid_capacity = _active_nominal_capacity_term(n, "Link", paid)
        route_indices = routes.index
        paid_dispatch = _active_link_dispatch_term(n, pd.Series(-1.0, index=paid))
        route_dispatch = _active_link_dispatch_term(
            n, pd.Series(-1.0, index=route_indices)
        )
        dispatch_constraints.append(paid_dispatch + route_dispatch - paid_capacity)

        for route in route_indices:
            route_capacity = _nominal_capacity_term(n, "Link", pd.Index([route]))
            active_paid_capacity = _active_capacity_for_operating_link(
                n, route, paid_capacity
            )
            capacity_constraints.append(
                _tes_capacity_difference(route_capacity, active_paid_capacity)
            )

    # The paid resistive heater injects onto its dedicated output bus. Its
    # normal-DH, discharge-booster and top-charging routes all withdraw from
    # that bus, so PyPSA's bus balance enforces exact joint dispatch without an
    # additional bespoke equation. Tie every virtual route's thermal p_nom to
    # the active paid heater output capacity so it remains a pure alternate mode.
    top_resistive_carrier = str(TesCarrier.PTES_TOP_CHARGING_RESISTIVE)
    resistive_route_carriers = {
        str(TesCarrier.CENTRAL_RESISTIVE_HEATER_STANDALONE),
        str(TesCarrier.PTES_RESISTIVE_BOOSTER),
        top_resistive_carrier,
    }
    top_resistive_routes = n.links.loc[link_carrier.eq(top_resistive_carrier)]
    for output_bus in top_resistive_routes.bus0.unique():
        paid = n.links.index[
            link_carrier.eq(str(TesCarrier.CENTRAL_RESISTIVE_HEATER))
            & n.links.bus1.eq(output_bus)
        ]
        if paid.empty:
            raise RuntimeError(
                f"PTES top charging at {output_bus} requires a paid central "
                "resistive heater."
            )
        efficiency = pd.to_numeric(n.links.loc[paid, "efficiency"], errors="coerce")
        if (
            efficiency.isna().any()
            or ~np.isfinite(efficiency).all()
            or (efficiency <= 0).any()
        ):
            raise RuntimeError(
                "Paid central resistive-heater efficiency must be positive."
            )
        paid_output_capacity = _active_nominal_capacity_term(
            n, "Link", paid, coefficients=efficiency
        )
        routes = n.links.index[
            link_carrier.isin(resistive_route_carriers) & n.links.bus0.eq(output_bus)
        ]
        for route in routes:
            route_capacity = _nominal_capacity_term(n, "Link", pd.Index([route]))
            active_paid_capacity = _active_capacity_for_operating_link(
                n, route, paid_output_capacity
            )
            capacity_constraints.append(
                _tes_capacity_difference(route_capacity, active_paid_capacity)
            )

    if dispatch_constraints:
        _add_merged_tes_constraints(
            n,
            dispatch_constraints,
            sense="<=",
            name="ptes_top_charging_ashp_dispatch",
            dim="ptes_top_charging_node",
        )
    if capacity_constraints:
        _add_merged_tes_constraints(
            n,
            capacity_constraints,
            sense="==",
            name="ptes_top_charging_route_capacity",
            dim="Link-ext" if PYPSA_V1 else "name",
        )


def _top_charging_network_share(
    n: pypsa.Network, share: xr.DataArray, node: str, consumer: str
) -> pd.Series:
    """Return one consumer's network share per snapshot, by its source layer."""
    if "layer_source" not in share.dims:
        profile = share.sel(name=node)
    else:
        source_bus = str(n.links.at[consumer, "bus2"])
        match = PTES_LAYER_SOURCE_PATTERN.match(source_bus)
        if match is None:
            raise RuntimeError(
                f"The layered PTES top charger {consumer} must draw its volume "
                f"from a layer bus, got bus2={source_bus}."
            )
        layer = int(match.group("layer"))
        if layer not in share["layer_source"].values:
            raise RuntimeError(
                f"The PTES operations data hold no top-charging network share "
                f"for source layer {layer} at {node}."
            )
        profile = share.sel(name=node, layer_source=layer)
    return profile.to_pandas().reindex(n.snapshots)


def add_ptes_top_charging_network_base_constraint(
    n: pypsa.Network, ptes_ds: xr.Dataset
) -> None:
    """
    Fix the free network route at the share of the charge it can physically carry.

    Per node ``i`` and snapshot ``t``

        p_free[i,t] - sum_c g_c[i,t] * p_c[i,t] = 0

    where the consumers ``c`` are the links charging the pit from the node's
    top-temperature bus and ``g_c`` is the share of their lift that district-
    heating water at the forward temperature can supply. The layered store reads
    the share of each consumer's own source layer, so the pooled share is the sum
    of the per-layer physical shares; the simple store has a single consumer
    referenced to the network return. The paid boost routes cover exactly the
    remainder through the bus balance: district-heating water covers the lift up
    to the forward temperature, the boost the rest. An inequality would leave the
    split degenerate (resistive heat reaches the bus at equal cost via the
    district-heating bus and the free route) and would let the boost heat pump
    lift colder water at its forward-to-top COP. Nothing is divided: ``g = 1``
    makes the free route carry the whole charge, ``g = 0`` closes it.
    """
    link_carrier = n.links.carrier.astype(str)
    free_links = n.links.index[link_carrier.eq(PTES_NETWORK_BASE_CARRIER)]
    if free_links.empty:
        return
    if n._multi_invest:
        raise NotImplementedError(
            "The PTES top-charging network-base cap is myopic-only: perfect "
            "foresight copies the operating routes per period, which would need "
            "per-period coefficients."
        )
    if "top_charging_network_share" not in ptes_ds:
        raise RuntimeError(
            "PTES top charging needs 'top_charging_network_share' in the "
            "build_ptes_operations dataset; rebuild it with "
            "district_heating.ptes.top_temperature_charging enabled."
        )
    share = ptes_ds["top_charging_network_share"]
    consumer_carriers = {
        str(TesCarrier.PTES_CHARGER),
        TesCarrier.ptes_layer_charger(0),
    }

    constraints = []
    for free_link in free_links:
        top_bus = str(n.links.at[free_link, "bus1"])
        node = top_bus.removesuffix(PTES_TOP_CHARGING_HEAT_SUFFIX)
        if node == top_bus:
            raise RuntimeError(
                f"The PTES network-base route {free_link} must deliver onto a "
                f"top-charging bus, got bus1={top_bus}."
            )
        consumers = n.links.index[
            link_carrier.isin(consumer_carriers) & n.links.bus0.eq(top_bus)
        ]
        if consumers.empty:
            raise RuntimeError(
                f"The PTES network-base route at {node} has no charging link on "
                "its top-temperature bus."
            )
        shares = pd.DataFrame(
            {
                consumer: _top_charging_network_share(n, share, node, consumer)
                for consumer in consumers
            }
        )
        if not np.isfinite(shares.to_numpy()).all():
            raise RuntimeError(
                "PTES top-charging network shares must be finite at every "
                f"snapshot, invalid at {node}."
            )
        coefficients = pd.concat(
            [pd.DataFrame({free_link: 1.0}, index=n.snapshots), -shares[consumers]],
            axis=1,
        )
        dispatch = n.model["Link-p"].loc[:, coefficients.columns]
        link_dim = dispatch.dims[-1]
        weights = xr.DataArray(
            coefficients.to_numpy(),
            dims=["snapshot", link_dim],
            coords={"snapshot": n.snapshots, link_dim: coefficients.columns},
        )
        constraints.append((dispatch * weights).sum(link_dim))

    _add_merged_tes_constraints(
        n,
        constraints,
        sense="==",
        name="ptes_top_charging_network_base",
        dim="ptes_top_charging_node",
    )


def add_tes_constraints(
    n: pypsa.Network,
    config: dict,
    ptes_operations: str | None,
) -> None:
    """Add TES constraints in their established solve-network order."""
    add_tes_potential_constraints(n)

    layered_ptes = _has_layered_ptes(n)

    if _thermal_storage_constraints_enabled(config):
        if n.buses.index.str.contains(
            r"urban central heat|urban decentral heat|rural heat",
            case=False,
            na=False,
        ).any():
            add_TES_energy_to_power_ratio_constraints(
                n, include_water_pits=not layered_ptes
            )
            add_TES_charger_ratio_constraints(n, include_water_pits=not layered_ptes)

    top_charging = n.links.carrier.astype(str).eq(PTES_NETWORK_BASE_CARRIER).any()

    if layered_ptes or top_charging:
        if ptes_operations is None:
            raise ValueError(
                "Layered PTES and PTES top-charging constraints require the "
                "build_ptes_operations dataset."
            )
        with xr.open_dataset(ptes_operations) as ptes_ds:
            if layered_ptes:
                add_layered_ptes_volume_capacity_constraint(n, ptes_ds)
                add_layered_ptes_interlayer_flow_constraint(
                    n,
                    ptes_ds,
                    config["sector"]["district_heating"]["ptes"].get(
                        "standing_loss_reference_temperature"
                    ),
                )
                add_layered_ptes_heat_pump_capacity_constraint(
                    n,
                    config["sector"]["district_heating"]["ptes"][
                        "booster_shared_capacity"
                    ],
                )
                add_layered_ptes_aggregate_throughput_constraint(n)
            add_ptes_top_charging_network_base_constraint(n, ptes_ds)
        add_ptes_top_charging_asset_constraints(n)

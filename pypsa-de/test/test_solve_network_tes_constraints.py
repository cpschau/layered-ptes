# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Regression tests for the shared TES ratio constraints.

With several thermal storage technologies enabled at once (TTES, PTES) the
filtered charger, discharger and store indices are not equally ordered.
Pairing them positionally silently mixes technologies up or aborts the solve,
so both constraints must pair components by name.
"""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

pypsa = pytest.importorskip("pypsa")

from scripts.definitions.tes_carrier import TesCarrier  # noqa: E402
from scripts.lib.tes_constraints import (  # noqa: E402
    TES_FIXED_CAPACITY_ATOL,
    add_layered_ptes_aggregate_throughput_constraint,
    add_layered_ptes_heat_pump_capacity_constraint,
    add_layered_ptes_interlayer_flow_constraint,
    add_layered_ptes_volume_capacity_constraint,
    add_ptes_top_charging_asset_constraints,
    add_ptes_top_charging_network_base_constraint,
    add_TES_charger_ratio_constraints,
    add_TES_energy_to_power_ratio_constraints,
    add_tes_potential_constraints,
    assign_e_nom_max_shadow_price,
)

# (carrier, energy-to-power ratio [h], discharger efficiency)
TECHS = [
    ("urban central water tanks", 3.0, 0.9),
    ("urban central water pits", 22.5, 0.8),
]
NODES = ["DE0 0", "DE1 0"]


@pytest.fixture
def multi_tes_network():
    """Network whose store/charger/discharger index orders deliberately differ."""
    n = pypsa.Network()
    n.set_snapshots([0])
    for node in NODES:
        n.add("Bus", f"{node} heat")
        for tech, _, _ in TECHS:
            n.add("Bus", f"{node} {tech}")

    # Stores in technology-major order.
    for tech, etpr, _ in TECHS:
        for node in NODES:
            n.add(
                "Store",
                f"{node} {tech}",
                bus=f"{node} {tech}",
                e_nom_extendable=True,
                carrier=tech,
            )
            n.stores.loc[f"{node} {tech}", "energy to power ratio"] = etpr

    # Chargers in node-major order.
    for node in NODES:
        for tech, _, _ in TECHS:
            n.add(
                "Link",
                f"{node} {tech} charger",
                bus0=f"{node} heat",
                bus1=f"{node} {tech}",
                p_nom_extendable=True,
                carrier=f"{tech} charger",
            )

    # Dischargers in reversed technology order.
    for node in NODES:
        for tech, _, eff in reversed(TECHS):
            n.add(
                "Link",
                f"{node} {tech} discharger",
                bus0=f"{node} {tech}",
                bus1=f"{node} heat",
                p_nom_extendable=True,
                efficiency=eff,
                carrier=f"{tech} discharger",
            )

    n.stores["capital_cost"] = 1.0
    n.links["capital_cost"] = 1.0
    n.optimize.create_model()
    return n


def test_energy_to_power_pairs_store_with_its_own_charger(multi_tes_network):
    n = multi_tes_network
    add_TES_energy_to_power_ratio_constraints(n)

    con = n.model.constraints["TES_energy_to_power_ratio"]
    # TTES + PTES at two nodes.
    assert con.size == 4

    printed = str(con)
    for node in NODES:
        assert (
            f"+1 Link-p_nom[{node} urban central water tanks charger] "
            f"- 0.3333 Store-e_nom[{node} urban central water tanks]" in printed
        )
        assert (
            f"+1 Link-p_nom[{node} urban central water pits charger] "
            f"- 0.04444 Store-e_nom[{node} urban central water pits]" in printed
        )


def test_charger_ratio_pairs_charger_with_its_own_discharger(multi_tes_network):
    n = multi_tes_network
    add_TES_charger_ratio_constraints(n)

    con = n.model.constraints["TES_charger_ratio"]
    assert con.size == len(NODES) * len(TECHS)

    printed = str(con)
    for node in NODES:
        for tech, etpr, eff in TECHS:
            assert (
                f"+{eff} Link-p_nom[{node} {tech} discharger] "
                f"- {1 / etpr:.4g} Store-e_nom[{node} {tech}]" in printed
            )


def test_charger_without_matching_discharger_raises(multi_tes_network):
    n = multi_tes_network
    n.remove("Link", "DE0 0 urban central water pits discharger")

    with pytest.raises(RuntimeError, match="no matching discharger"):
        add_TES_charger_ratio_constraints(n)


def test_charger_without_matching_store_raises(multi_tes_network):
    n = multi_tes_network
    n.remove("Link", "DE0 0 urban central water pits charger")

    with pytest.raises(RuntimeError, match="no matching charger"):
        add_TES_energy_to_power_ratio_constraints(n)


def _fix_simple_tes_bundle(
    n,
    *,
    node="DE0 0",
    tech="urban central water tanks",
    store_capacity=0.0,
    charger_capacity=0.0,
    discharger_capacity=0.0,
):
    """Pin one otherwise extendable simple-TES bundle to fixed capacities."""
    store = f"{node} {tech}"
    charger = f"{store} charger"
    discharger = f"{store} discharger"
    n.stores.loc[store, ["e_nom_extendable", "e_nom"]] = [False, store_capacity]
    n.links.loc[charger, ["p_nom_extendable", "p_nom"]] = [
        False,
        charger_capacity,
    ]
    n.links.loc[discharger, ["p_nom_extendable", "p_nom"]] = [
        False,
        discharger_capacity,
    ]
    return store, charger, discharger


def test_simple_tes_constraints_skip_complete_fixed_zero_bundle(multi_tes_network):
    n = multi_tes_network
    store, charger, discharger = _fix_simple_tes_bundle(n)

    add_TES_energy_to_power_ratio_constraints(n)
    add_TES_charger_ratio_constraints(n)

    energy_constraint = str(n.model.constraints["TES_energy_to_power_ratio"])
    ratio_constraint = str(n.model.constraints["TES_charger_ratio"])
    assert store not in energy_constraint
    assert charger not in energy_constraint
    assert store not in ratio_constraint
    assert discharger not in ratio_constraint


def test_simple_tes_constraints_reject_violated_fixed_bundle(multi_tes_network):
    n = multi_tes_network
    _fix_simple_tes_bundle(n, charger_capacity=1.0)

    with pytest.raises(RuntimeError, match="fixed capacities violate"):
        add_TES_energy_to_power_ratio_constraints(n)


def test_simple_tes_constraints_accept_consistent_fixed_positive_bundle(
    multi_tes_network,
):
    n = multi_tes_network
    store, charger, discharger = _fix_simple_tes_bundle(
        n,
        store_capacity=30.0,
        charger_capacity=10.0,
        discharger_capacity=10.0 / 0.9,
    )

    add_TES_energy_to_power_ratio_constraints(n)
    add_TES_charger_ratio_constraints(n)

    assert store not in str(n.model.constraints["TES_energy_to_power_ratio"])
    assert charger not in str(n.model.constraints["TES_energy_to_power_ratio"])
    assert discharger not in str(n.model.constraints["TES_charger_ratio"])


def test_simple_tes_fixed_residual_uses_solver_scale_tolerance(multi_tes_network):
    n = multi_tes_network
    _fix_simple_tes_bundle(
        n,
        store_capacity=30.0,
        charger_capacity=10.0 + 0.5 * TES_FIXED_CAPACITY_ATOL,
        discharger_capacity=10.0 / 0.9,
    )

    add_TES_energy_to_power_ratio_constraints(n)


def test_simple_tes_fixed_residual_rejects_nonfinite_capacity(multi_tes_network):
    n = multi_tes_network
    _fix_simple_tes_bundle(n, store_capacity=30.0, charger_capacity=float("inf"))

    with pytest.raises(RuntimeError, match="Fixed TES Store capacities|scale=inf"):
        add_TES_energy_to_power_ratio_constraints(n)


def _simple_tes_vintage_network(perfect_foresight=False):
    n = pypsa.Network()
    n.set_snapshots([0])
    if perfect_foresight:
        n.set_investment_periods([2030, 2045])
    n.add("Bus", "heat")
    n.add("Bus", "tank")
    for year, extendable, energy, ratio, lifetime in [
        (2030, False, 100.0, 20.0, 10 if perfect_foresight else 30),
        (2045, True, 0.0, 10.0, 30),
    ]:
        store = f"tank-{year}"
        n.add(
            "Store",
            store,
            bus="tank",
            carrier="urban central water tanks",
            e_nom=energy,
            e_nom_extendable=extendable,
            capital_cost=1.0,
            build_year=year,
            lifetime=lifetime,
        )
        n.stores.at[store, "energy to power ratio"] = ratio

    periods = [2030, 2045] if perfect_foresight else [None]
    for period in periods:
        suffix = f"-{period}" if period is not None else ""
        period_attrs = (
            {"build_year": period, "lifetime": 15} if period is not None else {}
        )
        n.add(
            "Link",
            f"tank charger{suffix}",
            bus0="heat",
            bus1="tank",
            carrier="urban central water tanks charger",
            p_nom_extendable=True,
            **period_attrs,
        )
        n.add(
            "Link",
            f"tank discharger{suffix}",
            bus0="tank",
            bus1="heat",
            carrier="urban central water tanks discharger",
            efficiency=0.8,
            p_nom_extendable=True,
            **period_attrs,
        )
    n.optimize.create_model(
        multi_investment_periods=perfect_foresight,
        include_objective_constant=False,
    )
    return n


def test_simple_tes_shared_routes_use_all_myopic_store_vintage_power():
    n = _simple_tes_vintage_network()

    add_TES_energy_to_power_ratio_constraints(n)
    add_TES_charger_ratio_constraints(n)

    charger = n.model.constraints["TES_energy_to_power_ratio"]
    discharger = n.model.constraints["TES_charger_ratio"]
    future_store = "tank-2045"
    assert _static_constraint_variable_coefficient(
        charger, n.model["Store-e_nom"], future_store, 0
    ) == pytest.approx(-0.1)
    assert _static_constraint_variable_coefficient(
        charger, n.model["Link-p_nom"], "tank charger", 0
    ) == pytest.approx(1.0)
    assert charger.rhs.item() == pytest.approx(5.0)
    assert _static_constraint_variable_coefficient(
        discharger, n.model["Link-p_nom"], "tank discharger", 0
    ) == pytest.approx(0.8)
    assert discharger.rhs.item() == pytest.approx(5.0)
    assert charger.sign.item() == "="
    assert discharger.sign.item() == "="


def test_simple_tes_pf_routes_use_only_their_period_store_power():
    n = _simple_tes_vintage_network(perfect_foresight=True)

    add_TES_energy_to_power_ratio_constraints(n)
    add_TES_charger_ratio_constraints(n)

    charger = n.model.constraints["TES_energy_to_power_ratio"]
    discharger = n.model.constraints["TES_charger_ratio"]
    future_store = "tank-2045"
    assert _static_constraint_variable_coefficient(
        charger, n.model["Store-e_nom"], future_store, 0
    ) == pytest.approx(0.0)
    assert _static_constraint_variable_coefficient(
        charger, n.model["Store-e_nom"], future_store, 1
    ) == pytest.approx(-0.1)
    assert _static_constraint_variable_coefficient(
        charger, n.model["Link-p_nom"], "tank charger-2030", 0
    ) == pytest.approx(1.0)
    assert _static_constraint_variable_coefficient(
        charger, n.model["Link-p_nom"], "tank charger-2045", 1
    ) == pytest.approx(1.0)
    assert charger.rhs.values.ravel()[0] == pytest.approx(5.0)
    assert charger.rhs.values.ravel()[1] == pytest.approx(0.0)
    assert _static_constraint_variable_coefficient(
        discharger, n.model["Link-p_nom"], "tank discharger-2030", 0
    ) == pytest.approx(0.8)
    assert _static_constraint_variable_coefficient(
        discharger, n.model["Link-p_nom"], "tank discharger-2045", 1
    ) == pytest.approx(0.8)


def test_tes_potential_is_shared_as_fraction_across_temperature_vintages():
    n = pypsa.Network()
    n.set_snapshots([0])
    n.add("Bus", "pit")
    carrier = "urban central water pits"
    n.add(
        "Store",
        "pit-2030",
        bus="pit",
        carrier=carrier,
        e_nom=40,
        e_nom_max=80,
    )
    n.add(
        "Store",
        "pit-2045",
        bus="pit",
        carrier=carrier,
        e_nom_extendable=True,
        e_nom_max=120,
        capital_cost=1,
    )
    n.optimize.create_model()

    add_tes_potential_constraints(n)

    con = n.model.constraints["tes_potential_ptes"]
    assert con.rhs.item() == pytest.approx(0.5)
    assert con.lhs.coeffs.item() == pytest.approx(1 / 120)


def _layered_ptes_network(
    *,
    perfect_foresight=False,
    first_lifetime=None,
    first_loss=0.001,
    second_loss=0.002,
    second_e_nom_max=float("inf"),
    second_e_nom_set=float("nan"),
    first_e2p_ratio=10.0,
    second_e2p_ratio=10.0,
    first_energy_density=0.05,
    second_energy_density=0.05,
    periodize_routes=True,
    top_charger=False,
    charger_efficiency=1.0,
    top_charging_booster=False,
):
    """A shared layer state with fixed 2030 and extendable 2045 investments."""
    n = pypsa.Network()
    n.set_snapshots([0, 1])
    if perfect_foresight:
        n.set_investment_periods([2030, 2045])
    node = "node urban central"
    heat_bus = f"{node} heat"
    aggregate_bus = f"{node} water pits"
    n.add("Bus", heat_bus)
    n.add("Bus", aggregate_bus)
    n.add("Bus", "electricity")
    if top_charger or top_charging_booster:
        n.add("Bus", f"{node} ptes top charging heat")
    for layer in range(3):
        n.add("Bus", f"{aggregate_bus} layer {layer}")
        n.add(
            "Store",
            f"{aggregate_bus} layer {layer}",
            bus=f"{aggregate_bus} layer {layer}",
            carrier=f"urban central water pits layer {layer}",
            e_nom_extendable=True,
        )

    if first_lifetime is None:
        first_lifetime = 10 if perfect_foresight else 20
    for year, extendable, capacity, loss, lifetime in [
        (2030, False, 100.0, first_loss, first_lifetime),
        (2045, True, 0.0, second_loss, 20),
    ]:
        n.add(
            "Store",
            f"{aggregate_bus}-{year}",
            bus=aggregate_bus,
            carrier="urban central water pits",
            e_nom=capacity,
            e_nom_max=second_e_nom_max if year == 2045 else float("inf"),
            e_nom_set=second_e_nom_set if year == 2045 else float("nan"),
            e_nom_extendable=extendable,
            capital_cost=1.0,
            standing_loss=loss,
            build_year=year,
            lifetime=lifetime,
        )
        n.stores.at[f"{aggregate_bus}-{year}", "energy to power ratio"] = {
            2030: first_e2p_ratio,
            2045: second_e2p_ratio,
        }[year]
        n.stores.at[f"{aggregate_bus}-{year}", "nominal_m3_to_mwh"] = {
            2030: first_energy_density,
            2045: second_energy_density,
        }[year]

        n.add(
            "Link",
            f"{node} ptes heat pump-{year}",
            bus0=heat_bus,
            bus1="electricity",
            carrier="urban central ptes heat pump",
            p_nom=3.0 if not extendable else 0.0,
            p_nom_extendable=extendable,
            capital_cost=1.0,
            build_year=year,
            lifetime=lifetime,
        )

    route_periods = [2030, 2045] if perfect_foresight and periodize_routes else [None]
    for route_period in route_periods:
        suffix = f"-{route_period}" if route_period is not None else ""
        period_attrs = (
            {"build_year": route_period, "lifetime": 15}
            if route_period is not None
            else {}
        )
        for kind, bus0, bus1 in [
            ("charger", heat_bus, f"{aggregate_bus} layer 0"),
            ("discharger", f"{aggregate_bus} layer 0", heat_bus),
        ]:
            n.add(
                "Link",
                f"{aggregate_bus} {kind} layer 0{suffix}",
                bus0=bus0,
                bus1=bus1,
                carrier=f"urban central water pits {kind} layer 0",
                efficiency=charger_efficiency if kind == "charger" else 1.0,
                p_nom_extendable=True,
                **period_attrs,
            )

    for upper in range(2):
        n.add(
            "Link",
            f"{aggregate_bus} inter layer {upper}-{upper + 1}",
            bus0=f"{aggregate_bus} layer {upper}",
            bus1=f"{aggregate_bus} layer {upper + 1}",
            carrier="urban central water pits interlayer",
            p_nom_extendable=True,
        )
    if top_charger:
        n.add(
            "Link",
            f"{aggregate_bus} top charger from layer 1",
            bus0=f"{node} ptes top charging heat",
            bus1=f"{aggregate_bus} layer 0",
            bus2=f"{aggregate_bus} layer 1",
            carrier="urban central water pits charger layer 0",
            p_nom_extendable=True,
        )
    for route_period in route_periods:
        suffix = f"-{route_period}" if route_period is not None else ""
        period_attrs = (
            {"build_year": route_period, "lifetime": 15}
            if route_period is not None
            else {}
        )
        n.add(
            "Link",
            f"{node} ptes layer 0 heat pump{suffix}",
            bus0=heat_bus,
            bus1="electricity",
            carrier="urban central ptes layer 0 heat pump",
            p_nom_extendable=True,
            p_min_pu=-1,
            p_max_pu=0,
            **period_attrs,
        )
    if top_charging_booster:
        n.add(
            "Link",
            f"{node} ptes layer 1 top charging heat pump",
            bus0=f"{node} ptes top charging heat",
            bus1="electricity",
            carrier="urban central ptes layer 1 top charging heat pump",
            p_nom_extendable=True,
            p_min_pu=-1,
            p_max_pu=0,
        )

    n.optimize.create_model(
        multi_investment_periods=perfect_foresight,
        include_objective_constant=False,
    )
    ptes_ds = xr.Dataset(
        {
            "layer_temperatures": ("layer", [90.0, 50.0, 10.0]),
            "m3_to_mwh": (
                "layer",
                [second_energy_density, second_energy_density / 2, 0.0],
            ),
        },
        coords={"layer": [0, 1, 2]},
    )
    return n, ptes_ds


def _layered_ptes_myopic_network():
    return _layered_ptes_network()


def _add_fixed_foreign_layered_ptes_booster(
    n, *, layer_capacity=0.0, paid_capacity=0.0
):
    """Add a foreign layered-PTES booster bundle pinned to fixed capacities."""
    node = "FR0 0 urban central"
    heat_bus = f"{node} heat"
    aggregate_bus = f"{node} water pits"
    layer_bus = f"{aggregate_bus} layer 0"
    n.add("Bus", [heat_bus, aggregate_bus, layer_bus])
    n.add(
        "Store",
        [aggregate_bus, layer_bus],
        bus=[aggregate_bus, layer_bus],
        carrier=["urban central water pits", "urban central water pits layer 0"],
    )
    n.add(
        "Link",
        [f"{node} ptes heat pump", f"{node} ptes layer 0 heat pump"],
        bus0=heat_bus,
        bus1="electricity",
        carrier=[
            "urban central ptes heat pump",
            "urban central ptes layer 0 heat pump",
        ],
        p_nom=[paid_capacity, layer_capacity],
    )
    n.optimize.create_model(include_objective_constant=False)


def _fixed_layered_route_network(*, charger_capacity=200.0):
    """Layered PTES with a fully fixed paid Store and operating routes."""
    n = pypsa.Network()
    n.set_snapshots([0])
    aggregate_bus = "FR0 0 urban central water pits"
    layer_bus = f"{aggregate_bus} layer 0"
    heat_bus = "FR0 0 urban central heat"
    n.add("Bus", [aggregate_bus, layer_bus, heat_bus])
    n.add(
        "Store",
        [aggregate_bus, layer_bus],
        bus=[aggregate_bus, layer_bus],
        carrier=["urban central water pits", "urban central water pits layer 0"],
        e_nom=[100.0, 100.0],
    )
    n.stores.at[aggregate_bus, "energy to power ratio"] = 10.0
    n.stores.at[aggregate_bus, "nominal_m3_to_mwh"] = 0.05
    n.add(
        "Link",
        [f"{aggregate_bus} charger layer 0", f"{aggregate_bus} discharger layer 0"],
        bus0=[heat_bus, layer_bus],
        bus1=[layer_bus, heat_bus],
        carrier=[
            "urban central water pits charger layer 0",
            "urban central water pits discharger layer 0",
        ],
        p_nom=[charger_capacity, 200.0],
        marginal_cost=1.0,
    )
    n.optimize.create_model(include_objective_constant=False)
    ptes_ds = xr.Dataset({"m3_to_mwh": ("layer", [0.05])}, coords={"layer": [0]})
    return n, ptes_ds


def _constraint_variable_coefficient(constraint, variable, name, snapshot):
    """Read one model-variable coefficient from one snapshot constraint."""
    labels = variable.labels
    if "name" in labels.dims:
        labels = labels.sel(name=name)
    else:
        labels = labels.loc[name]
    if "snapshot" in labels.dims:
        labels = labels.sel(snapshot=snapshot)
    variable_label = labels.item()
    lhs = constraint.sel(snapshot=snapshot).lhs
    return float(lhs.coeffs.values[lhs.vars.values == variable_label].sum())


def _top_charging_ashp_network(*, perfect_foresight=False, fixed_route=False):
    """Central ASHP plus its direct PTES-top operating route."""
    n = pypsa.Network()
    n.set_snapshots([0])
    if perfect_foresight:
        n.set_investment_periods([2030, 2040])
    n.add(
        "Bus",
        [
            "electricity",
            "node urban central heat",
            f"node {TesCarrier.PTES_TOP_CHARGING_HEAT}",
        ],
    )
    n.add(
        "Link",
        "node urban central air heat pump-2030",
        bus0="node urban central heat",
        bus1="electricity",
        carrier="urban central air heat pump",
        p_nom=4.0,
        p_min_pu=-1,
        p_max_pu=0,
        marginal_cost=1.0,
        build_year=2030,
        lifetime=30,
    )
    if perfect_foresight:
        n.add(
            "Link",
            "node urban central air heat pump-2040",
            bus0="node urban central heat",
            bus1="electricity",
            carrier="urban central air heat pump",
            p_nom_extendable=True,
            capital_cost=1.0,
            p_min_pu=-1,
            p_max_pu=0,
            build_year=2040,
            lifetime=20,
        )

    route_periods = [2030, 2040] if perfect_foresight else [None]
    for period in route_periods:
        suffix = f"-{period}" if period is not None else ""
        attrs = (
            {"build_year": period, "lifetime": 10}
            if period is not None
            else {"lifetime": float("inf")}
        )
        n.add(
            "Link",
            f"node {TesCarrier.PTES_TOP_CHARGING_ASHP}{suffix}",
            bus0=f"node {TesCarrier.PTES_TOP_CHARGING_HEAT}",
            bus1="electricity",
            carrier=str(TesCarrier.PTES_TOP_CHARGING_ASHP),
            p_nom=4.0 if fixed_route else 0.0,
            p_nom_extendable=not fixed_route,
            p_min_pu=-1,
            p_max_pu=0,
            **attrs,
        )
    n.optimize.create_model(
        multi_investment_periods=perfect_foresight,
        include_objective_constant=False,
    )
    return n


def test_top_charging_ashp_shares_fixed_and_extendable_vintages_by_period():
    n = _top_charging_ashp_network(perfect_foresight=True)

    add_ptes_top_charging_asset_constraints(n)

    nominal = n.model.constraints["ptes_top_charging_route_capacity"]
    future_paid = "node urban central air heat pump-2040"
    first_route = f"node {TesCarrier.PTES_TOP_CHARGING_ASHP}-2030"
    second_route = f"node {TesCarrier.PTES_TOP_CHARGING_ASHP}-2040"
    assert nominal.size == 2
    assert set(nominal.rhs.values.ravel()) == {4.0}
    assert _static_constraint_variable_coefficient(
        nominal, n.model["Link-p_nom"], first_route, 0
    ) == pytest.approx(1.0)
    assert _static_constraint_variable_coefficient(
        nominal, n.model["Link-p_nom"], future_paid, 0
    ) == pytest.approx(0.0)
    assert _static_constraint_variable_coefficient(
        nominal, n.model["Link-p_nom"], second_route, 1
    ) == pytest.approx(1.0)
    assert _static_constraint_variable_coefficient(
        nominal, n.model["Link-p_nom"], future_paid, 1
    ) == pytest.approx(-1.0)

    dispatch = n.model.constraints["ptes_top_charging_ashp_dispatch"]
    first_snapshot, second_snapshot = n.snapshots
    assert _constraint_variable_coefficient(
        dispatch, n.model["Link-p"], first_route, first_snapshot
    ) == pytest.approx(-1.0)
    assert _constraint_variable_coefficient(
        dispatch, n.model["Link-p"], second_route, first_snapshot
    ) == pytest.approx(0.0)
    assert _constraint_variable_coefficient(
        dispatch, n.model["Link-p"], first_route, second_snapshot
    ) == pytest.approx(0.0)
    assert _constraint_variable_coefficient(
        dispatch, n.model["Link-p"], second_route, second_snapshot
    ) == pytest.approx(-1.0)


def test_top_charging_ashp_accepts_matching_fixed_only_capacity():
    n = _top_charging_ashp_network(fixed_route=True)

    add_ptes_top_charging_asset_constraints(n)

    assert "ptes_top_charging_ashp_dispatch" in n.model.constraints
    assert "ptes_top_charging_route_capacity" not in n.model.constraints


def test_top_charging_ashp_rejects_mismatched_fixed_only_capacity():
    n = _top_charging_ashp_network(fixed_route=True)
    route = f"node {TesCarrier.PTES_TOP_CHARGING_ASHP}"
    n.links.at[route, "p_nom"] = 3.0
    n.optimize.create_model(include_objective_constant=False)

    with pytest.raises(RuntimeError, match="fixed capacities violate"):
        add_ptes_top_charging_asset_constraints(n)


def test_top_charging_resistive_routes_share_paid_thermal_capacity():
    n = pypsa.Network()
    n.set_snapshots([0])
    output_bus = "node urban central resistive heat"
    n.add(
        "Bus",
        [
            "electricity",
            "node urban central heat",
            output_bus,
            f"node {TesCarrier.PTES_TOP_CHARGING_HEAT}",
        ],
    )
    n.add(
        "Link",
        "paid heater",
        bus0="electricity",
        bus1=output_bus,
        carrier="urban central resistive heater",
        efficiency=0.9,
        p_nom=10.0,
        marginal_cost=1.0,
    )
    for name, bus1, carrier in [
        (
            "stand-alone",
            "node urban central heat",
            TesCarrier.CENTRAL_RESISTIVE_HEATER_STANDALONE,
        ),
        (
            "top route",
            f"node {TesCarrier.PTES_TOP_CHARGING_HEAT}",
            TesCarrier.PTES_TOP_CHARGING_RESISTIVE,
        ),
    ]:
        n.add(
            "Link",
            name,
            bus0=output_bus,
            bus1=bus1,
            carrier=str(carrier),
            p_nom_extendable=True,
        )
    n.optimize.create_model(include_objective_constant=False)

    add_ptes_top_charging_asset_constraints(n)

    nominal = n.model.constraints["ptes_top_charging_route_capacity"]
    assert nominal.size == 2
    assert set(nominal.rhs.values.ravel()) == {9.0}


def test_top_charging_mini_solve_balances_heat_electricity_and_volume():
    n = pypsa.Network()
    n.set_snapshots([0])
    top_heat_bus = f"node {TesCarrier.PTES_TOP_CHARGING_HEAT}"
    n.add(
        "Bus",
        [
            "electricity",
            "node urban central heat",
            top_heat_bus,
            "layer 0 volume",
            "layer 1 volume",
        ],
    )
    n.add(
        "Generator",
        ["electricity supply", "source volume"],
        bus=["electricity", "layer 1 volume"],
        p_nom=[100.0, 100.0],
        marginal_cost=[1.0, 0.0],
    )
    n.add(
        "Load",
        ["district heat", "top volume"],
        bus=["node urban central heat", "layer 0 volume"],
        p_set=[8.0, 4.0],
    )
    normal_hp = "node urban central air heat pump"
    top_hp = f"node {TesCarrier.PTES_TOP_CHARGING_ASHP}"
    n.add(
        "Link",
        normal_hp,
        bus0="node urban central heat",
        bus1="electricity",
        carrier="urban central air heat pump",
        p_nom=10.0,
        efficiency=1 / 3,
        p_min_pu=-1,
        p_max_pu=0,
    )
    n.add(
        "Link",
        top_hp,
        bus0=top_heat_bus,
        bus1="electricity",
        carrier=str(TesCarrier.PTES_TOP_CHARGING_ASHP),
        p_nom_extendable=True,
        efficiency=1 / 4,
        p_min_pu=-1,
        p_max_pu=0,
    )
    charger = "top charger from layer 1"
    n.add(
        "Link",
        charger,
        bus0=top_heat_bus,
        bus1="layer 0 volume",
        bus2="layer 1 volume",
        carrier=TesCarrier.ptes_layer_charger(0),
        p_nom=10.0,
        efficiency=2.0,
        efficiency2=-2.0,
    )

    def extra_functionality(network, _snapshots):
        add_ptes_top_charging_asset_constraints(network)

    status, condition = n.optimize(
        solver_name="highs",
        extra_functionality=extra_functionality,
    )

    assert (status, condition) == ("ok", "optimal")
    assert -n.links_t.p0.at[0, normal_hp] == pytest.approx(8.0)
    assert -n.links_t.p0.at[0, top_hp] == pytest.approx(2.0)
    assert n.links.at[top_hp, "p_nom_opt"] == pytest.approx(10.0)
    assert n.links_t.p0.at[0, charger] == pytest.approx(2.0)
    assert n.links_t.p1.at[0, charger] == pytest.approx(-4.0)
    assert n.links_t.p2.at[0, charger] == pytest.approx(4.0)
    assert n.generators_t.p.at[0, "electricity supply"] == pytest.approx(8 / 3 + 2 / 4)


def _static_constraint_variable_coefficient(constraint, variable, name, row):
    """Read one model-variable coefficient from a non-snapshot constraint."""
    variable_label = variable.labels.loc[name].item()
    lhs = constraint.lhs
    row_dims = [dim for dim in lhs.dims if dim != "_term"]
    if row_dims:
        lhs = lhs.isel({row_dims[0]: row})
    return float(lhs.coeffs.values[lhs.vars.values == variable_label].sum())


def test_layered_ptes_volume_uses_carried_and_current_aggregate_capacity():
    n, ptes_ds = _layered_ptes_myopic_network()

    add_layered_ptes_volume_capacity_constraint(n, ptes_ds)

    con = n.model.constraints["layered_ptes_volume_capacity"]
    printed = str(con)
    assert "Store-e_nom[node urban central water pits-2045]" in printed
    assert "Store-e_nom[node urban central water pits-2030]" not in printed
    assert set(con.rhs.values.ravel()) == {2000.0}


def test_layered_ptes_volume_preserves_mixed_vintage_energy_densities():
    n, ptes_ds = _layered_ptes_network(
        first_energy_density=0.05,
        second_energy_density=0.10,
    )

    add_layered_ptes_volume_capacity_constraint(n, ptes_ds)

    operational = n.model.constraints["layered_ptes_volume_capacity"]
    nominal = n.model.constraints["layered_ptes_nominal_volume"]
    future_store = "node urban central water pits-2045"
    assert set(operational.rhs.values.ravel()) == {2000.0}
    assert _constraint_variable_coefficient(
        operational, n.model["Store-e_nom"], future_store, 0
    ) == pytest.approx(-10.0)
    assert set(nominal.rhs.values.ravel()) == {2000.0}
    for row in range(3):
        assert _static_constraint_variable_coefficient(
            nominal, n.model["Store-e_nom"], future_store, row
        ) == pytest.approx(-10.0)


def test_unlimited_layer_nominal_capacity_equals_full_paid_volume_envelope():
    n, ptes_ds = _layered_ptes_myopic_network()

    add_layered_ptes_volume_capacity_constraint(n, ptes_ds)

    con = n.model.constraints["layered_ptes_nominal_volume"]
    future_store = "node urban central water pits-2045"
    assert con.size == 3
    assert set(con.rhs.values.ravel()) == {2000.0}
    for row, layer in enumerate(range(3)):
        layer_store = f"node urban central water pits layer {layer}"
        assert _static_constraint_variable_coefficient(
            con, n.model["Store-e_nom"], layer_store, row
        ) == pytest.approx(1.0)
        assert _static_constraint_variable_coefficient(
            con, n.model["Store-e_nom"], future_store, row
        ) == pytest.approx(-20.0)


def test_unlimited_layer_nominal_envelope_preserves_pf_paid_vintages():
    n, ptes_ds = _layered_ptes_network(
        perfect_foresight=True,
        first_energy_density=0.05,
        second_energy_density=0.10,
    )

    add_layered_ptes_volume_capacity_constraint(n, ptes_ds)

    con = n.model.constraints["layered_ptes_nominal_volume"]
    future_store = "node urban central water pits-2045"
    assert con.size == 3
    assert set(con.rhs.values.ravel()) == {2000.0}
    for row in range(3):
        assert _static_constraint_variable_coefficient(
            con, n.model["Store-e_nom"], future_store, row
        ) == pytest.approx(-10.0)


@pytest.mark.parametrize("density", [float("nan"), 0.0, -0.1, float("inf")])
def test_layered_ptes_volume_rejects_invalid_paid_vintage_density(density):
    n, ptes_ds = _layered_ptes_myopic_network()
    n.stores.at["node urban central water pits-2030", "nominal_m3_to_mwh"] = density

    with pytest.raises(RuntimeError, match="finite positive nominal_m3_to_mwh"):
        add_layered_ptes_volume_capacity_constraint(n, ptes_ds)


def test_layered_ptes_throughput_uses_shared_routes_and_all_vintage_capacity():
    n, ptes_ds = _layered_ptes_myopic_network()

    add_layered_ptes_aggregate_throughput_constraint(n)

    con = n.model.constraints["layered_ptes_aggregate_throughput"]
    printed = str(con)
    assert "water pits charger layer 0]" in printed
    assert "water pits discharger layer 0]" in printed
    assert "water pits charger layer 0-2030]" not in printed
    assert "water pits discharger layer 0-2045]" not in printed
    assert "Store-e_nom[node urban central water pits-2045]" in printed
    # 100 MWh at 10 h and 0.05 MWh/m3 -> 200 m3/h volumetric envelope
    assert set(con.rhs.values.ravel()) == {200.0}


def test_layered_ptes_throughput_automatically_includes_top_charger_route():
    n, ptes_ds = _layered_ptes_network(top_charger=True)
    top_charger = "node urban central water pits top charger from layer 1"

    add_layered_ptes_aggregate_throughput_constraint(n)

    dispatch = n.model.constraints["layered_ptes_aggregate_throughput"]
    for snapshot in n.snapshots:
        assert _constraint_variable_coefficient(
            dispatch,
            n.model["Link-p"],
            top_charger,
            snapshot,
        ) == pytest.approx(1.0)
    nominal = n.model.constraints["layered_ptes_route_capacity"]
    assert top_charger in str(nominal)


def test_layered_ptes_throughput_counts_charger_volume_through_its_efficiency():
    n, _ = _layered_ptes_network(charger_efficiency=20.0)
    charger = "node urban central water pits charger layer 0"
    discharger = "node urban central water pits discharger layer 0"

    add_layered_ptes_aggregate_throughput_constraint(n)

    dispatch = n.model.constraints["layered_ptes_aggregate_throughput"]
    nominal = n.model.constraints["layered_ptes_route_capacity"]
    for snapshot in n.snapshots:
        assert _constraint_variable_coefficient(
            dispatch, n.model["Link-p"].sel(snapshot=snapshot), charger, snapshot
        ) == pytest.approx(20.0)
        assert _constraint_variable_coefficient(
            dispatch, n.model["Link-p"].sel(snapshot=snapshot), discharger, snapshot
        ) == pytest.approx(1.0)
    assert _static_constraint_variable_coefficient(
        nominal, n.model["Link-p_nom"], charger, 0
    ) == pytest.approx(20.0)


def test_layered_ptes_throughput_rejects_charger_without_volume_efficiency():
    n, _ = _layered_ptes_network(charger_efficiency=0.0)

    with pytest.raises(RuntimeError, match="finite positive static efficiency"):
        add_layered_ptes_aggregate_throughput_constraint(n)


def test_layered_ptes_throughput_preserves_each_vintage_design_duration():
    n, ptes_ds = _layered_ptes_network(first_e2p_ratio=30.0, second_e2p_ratio=22.5)

    add_layered_ptes_aggregate_throughput_constraint(n)

    con = n.model.constraints["layered_ptes_aggregate_throughput"]
    future_store = "node urban central water pits-2045"
    charger = "node urban central water pits charger layer 0"
    discharger = "node urban central water pits discharger layer 0"
    for snapshot in n.snapshots:
        assert _constraint_variable_coefficient(
            con, n.model["Store-e_nom"], future_store, snapshot
        ) == pytest.approx(-1 / (22.5 * 0.05))
        assert _constraint_variable_coefficient(
            con, n.model["Link-p"].sel(snapshot=snapshot), charger, snapshot
        ) == pytest.approx(1.0)
        assert _constraint_variable_coefficient(
            con, n.model["Link-p"].sel(snapshot=snapshot), discharger, snapshot
        ) == pytest.approx(1.0)
    assert all(
        value == pytest.approx(100 / (30 * 0.05)) for value in con.rhs.values.ravel()
    )


def test_layered_ptes_throughput_rejects_invalid_store_vintage_ratio():
    n, ptes_ds = _layered_ptes_network(first_e2p_ratio=30.0, second_e2p_ratio=22.5)
    future_store = "node urban central water pits-2045"
    n.stores.at[future_store, "energy to power ratio"] = 0.0
    with pytest.raises(RuntimeError, match="finite positive"):
        add_layered_ptes_aggregate_throughput_constraint(n)


def test_layered_ptes_shared_route_nominal_capacity_is_tied_to_paid_envelope():
    n, ptes_ds = _layered_ptes_network(first_e2p_ratio=30.0, second_e2p_ratio=20.0)

    add_layered_ptes_aggregate_throughput_constraint(n)

    con = n.model.constraints["layered_ptes_route_capacity"]
    future_store = "node urban central water pits-2045"
    charger = "node urban central water pits charger layer 0"
    discharger = "node urban central water pits discharger layer 0"
    assert _static_constraint_variable_coefficient(
        con, n.model["Store-e_nom"], future_store, 0
    ) == pytest.approx(-1 / (20.0 * 0.05))
    assert _static_constraint_variable_coefficient(
        con, n.model["Link-p_nom"], charger, 0
    ) == pytest.approx(1.0)
    assert _static_constraint_variable_coefficient(
        con, n.model["Link-p_nom"], discharger, 1
    ) == pytest.approx(1.0)
    assert all(
        value == pytest.approx(100 / (30.0 * 0.05)) for value in con.rhs.values.ravel()
    )
    assert set(con.sign.values.ravel()) == {"="}


def test_layered_ptes_hp_capacity_uses_carried_and_current_paid_capacity():
    n, _ = _layered_ptes_myopic_network()

    add_layered_ptes_heat_pump_capacity_constraint(n)

    con = n.model.constraints["layered_ptes_heat_pump_capacity"]
    printed = str(con)
    assert "Link-p_nom[node urban central ptes layer 0 heat pump]" in printed
    assert "Link-p_nom[node urban central ptes heat pump-2045]" in printed
    assert "Link-p_nom[node urban central ptes heat pump-2030]" not in printed
    assert con.rhs.item() == pytest.approx(3.0)
    assert "layered_ptes_heat_pump_dispatch" not in n.model.constraints


def test_layered_ptes_hp_capacity_shares_paid_capacity_with_top_charging_routes():
    n, _ = _layered_ptes_network(top_charging_booster=True)

    add_layered_ptes_heat_pump_capacity_constraint(n)

    printed = str(n.model.constraints["layered_ptes_heat_pump_capacity"])
    assert "Link-p_nom[node urban central ptes layer 0 heat pump]" in printed
    assert (
        "Link-p_nom[node urban central ptes layer 1 top charging heat pump]" in printed
    )
    assert n.model.constraints["layered_ptes_heat_pump_capacity"].rhs.item() == (
        pytest.approx(3.0)
    )


def test_layered_ptes_hp_capacity_skips_fixed_zero_foreign_bundle():
    n, _ = _layered_ptes_myopic_network()
    _add_fixed_foreign_layered_ptes_booster(n)

    add_layered_ptes_heat_pump_capacity_constraint(n)

    con = n.model.constraints["layered_ptes_heat_pump_capacity"]
    assert "FR0 0 urban central" not in str(con)
    assert con.rhs.item() == pytest.approx(3.0)


def test_layered_ptes_hp_capacity_accepts_consistent_fixed_positive_bundle():
    n, _ = _layered_ptes_myopic_network()
    _add_fixed_foreign_layered_ptes_booster(n, layer_capacity=2.0, paid_capacity=2.0)

    add_layered_ptes_heat_pump_capacity_constraint(n)

    assert "FR0 0 urban central" not in str(
        n.model.constraints["layered_ptes_heat_pump_capacity"]
    )


@pytest.mark.parametrize("shared", [False, True])
def test_layered_ptes_hp_capacity_rejects_violated_fixed_bundle(shared):
    n, _ = _layered_ptes_myopic_network()
    _add_fixed_foreign_layered_ptes_booster(n, layer_capacity=1.0)

    with pytest.raises(RuntimeError, match="fixed capacities violate"):
        add_layered_ptes_heat_pump_capacity_constraint(n, shared_capacity=shared)


def _two_layer_booster_network(
    *, paid_capacity=None, load=(5.0, 5.0), available=((-1, 0), (0, -1))
):
    """Two layer boosters with per-snapshot availability and an expensive backup."""
    n = pypsa.Network()
    n.set_snapshots(range(len(load)))
    node = "node urban central"
    heat_bus = f"{node} heat"
    aggregate_bus = f"{node} water pits"
    n.add("Bus", [heat_bus, aggregate_bus, "electricity"])
    n.add("Store", aggregate_bus, bus=aggregate_bus, carrier=str(TesCarrier.PTES_STORE))
    for layer, p_min_pu in enumerate(available):
        layer_bus = f"{aggregate_bus} layer {layer}"
        n.add("Bus", layer_bus)
        n.add(
            "Store",
            layer_bus,
            bus=layer_bus,
            carrier=TesCarrier.ptes_layer_store(layer),
        )
        n.add(
            "Link",
            f"{node} ptes layer {layer} heat pump",
            bus0=heat_bus,
            bus1="electricity",
            carrier=TesCarrier.ptes_layer_heat_pump(layer),
            efficiency=0.25,
            p_nom_extendable=True,
            p_min_pu=pd.Series(p_min_pu, index=n.snapshots, dtype=float),
            p_max_pu=0,
        )
    n.add(
        "Link",
        f"{node} ptes heat pump",
        bus0=heat_bus,
        bus1="electricity",
        carrier=str(TesCarrier.PTES_DUMMY_HEAT_PUMP),
        p_nom=0.0 if paid_capacity is None else paid_capacity,
        p_nom_extendable=paid_capacity is None,
        capital_cost=10.0,
        p_min_pu=0,
        p_max_pu=0,
    )
    n.add("Generator", "grid", bus="electricity", p_nom=100.0, marginal_cost=1.0)
    n.add("Generator", "backup heat", bus=heat_bus, p_nom=100.0, marginal_cost=100.0)
    n.add(
        "Load", "district heat", bus=heat_bus, p_set=pd.Series(load, index=n.snapshots)
    )
    return n


def _solve_booster_network(n, shared):
    def extra_functionality(network, _snapshots):
        add_layered_ptes_heat_pump_capacity_constraint(network, shared_capacity=shared)

    status, condition = n.optimize(
        solver_name="highs", extra_functionality=extra_functionality
    )
    assert (status, condition) == ("ok", "optimal")
    layer_hps = n.links.index[
        n.links.carrier.str.match(TesCarrier.ptes_layer_heat_pump_pattern())
    ]
    return -n.links_t.p0[layer_hps]


@pytest.mark.parametrize(("shared", "paid"), [(False, 10.0), (True, 5.0)])
def test_layered_ptes_booster_runs_each_layer_at_full_paid_capacity_if_shared(
    shared, paid
):
    n = _two_layer_booster_network()

    heat = _solve_booster_network(n, shared)

    # Layer 0 may boost only in the first step, layer 1 only in the second.
    assert n.links.at["node urban central ptes heat pump", "p_nom_opt"] == (
        pytest.approx(paid)
    )
    assert heat.to_numpy() == pytest.approx(np.array([[5.0, 0.0], [0.0, 5.0]]))
    assert n.generators_t.p["backup heat"].abs().max() == pytest.approx(0.0)


def test_shared_layered_ptes_booster_heat_never_exceeds_the_paid_capacity():
    n = _two_layer_booster_network(
        paid_capacity=4.0, load=(6.0,), available=((-1,), (-1,))
    )

    heat = _solve_booster_network(n, shared=True)

    assert heat.sum(axis=1).item() == pytest.approx(4.0)
    assert n.generators_t.p["backup heat"].item() == pytest.approx(2.0)
    assert n.links.loc[heat.columns, "p_nom_opt"].to_numpy() == pytest.approx(4.0)


def test_shared_layered_ptes_booster_uses_carried_and_current_paid_capacity():
    n, _ = _layered_ptes_network(top_charging_booster=True)
    future_hp = "node urban central ptes heat pump-2045"
    layer_hps = [
        "node urban central ptes layer 0 heat pump",
        "node urban central ptes layer 1 top charging heat pump",
    ]

    add_layered_ptes_heat_pump_capacity_constraint(n, shared_capacity=True)

    assert "layered_ptes_heat_pump_capacity" not in n.model.constraints
    dispatch = n.model.constraints["layered_ptes_heat_pump_dispatch"]
    for snapshot in n.snapshots:
        for layer_hp in layer_hps:
            assert _constraint_variable_coefficient(
                dispatch, n.model["Link-p"], layer_hp, snapshot
            ) == pytest.approx(-1.0)
        assert _constraint_variable_coefficient(
            dispatch, n.model["Link-p_nom"], future_hp, snapshot
        ) == pytest.approx(-1.0)
        assert dispatch.sel(snapshot=snapshot).rhs.item() == pytest.approx(3.0)
    nominal = n.model.constraints["layered_ptes_heat_pump_route_capacity"]
    assert nominal.size == 2
    assert set(nominal.sign.values.ravel()) == {"="}
    assert set(nominal.rhs.values.ravel()) == {3.0}
    for row, layer_hp in enumerate(layer_hps):
        assert _static_constraint_variable_coefficient(
            nominal, n.model["Link-p_nom"], layer_hp, row
        ) == pytest.approx(1.0)
        assert _static_constraint_variable_coefficient(
            nominal, n.model["Link-p_nom"], future_hp, row
        ) == pytest.approx(-1.0)


def test_layered_ptes_route_capacity_accepts_consistent_fixed_positive_bundle():
    n, ptes_ds = _fixed_layered_route_network()

    add_layered_ptes_aggregate_throughput_constraint(n)

    assert "layered_ptes_route_capacity" not in n.model.constraints


def test_layered_ptes_route_capacity_rejects_fixed_mismatch():
    n, ptes_ds = _fixed_layered_route_network(charger_capacity=200.01)

    with pytest.raises(RuntimeError, match="fixed capacities violate"):
        add_layered_ptes_aggregate_throughput_constraint(n)


def test_layered_ptes_loss_accepts_concurrent_equal_vintage_rates():
    n, ptes_ds = _layered_ptes_network(second_loss=0.001)

    add_layered_ptes_interlayer_flow_constraint(n, ptes_ds)

    con = n.model.constraints["layered_ptes_interlayer_flow"]
    assert con.size == len(n.snapshots) * 2
    top_store = "node urban central water pits layer 0"
    assert _constraint_variable_coefficient(
        con, n.model["Store-e"].sel(snapshot=0), top_store, 0
    ) == pytest.approx(-0.001 * 0.05)


def test_layered_ptes_loss_weights_the_stored_energy_above_the_reference():
    n, ptes_ds = _layered_ptes_network(second_loss=0.001)

    add_layered_ptes_interlayer_flow_constraint(n, ptes_ds, reference_temperature=34.0)

    con = n.model.constraints["layered_ptes_interlayer_flow"]
    store_e = n.model["Store-e"].sel(snapshot=0)
    # w_l = (T_l - 34) / (T_l - 10): 56/80 for the top and 16/40 for the middle layer.
    assert _constraint_variable_coefficient(
        con, store_e, "node urban central water pits layer 0", 0
    ) == pytest.approx(-0.001 * 0.05 * 0.7)
    assert _constraint_variable_coefficient(
        con, store_e, "node urban central water pits layer 1", 0
    ) == pytest.approx(-0.001 * 0.025 * 0.4)


@pytest.mark.parametrize("reference_temperature", [None, 10.0])
def test_layered_ptes_loss_without_an_effective_reference_is_uniform(
    reference_temperature,
):
    n, ptes_ds = _layered_ptes_network(second_loss=0.001)

    add_layered_ptes_interlayer_flow_constraint(
        n, ptes_ds, reference_temperature=reference_temperature
    )

    con = n.model.constraints["layered_ptes_interlayer_flow"]
    store_e = n.model["Store-e"].sel(snapshot=0)
    assert _constraint_variable_coefficient(
        con, store_e, "node urban central water pits layer 0", 0
    ) == pytest.approx(-0.001 * 0.05)
    assert _constraint_variable_coefficient(
        con, store_e, "node urban central water pits layer 1", 0
    ) == pytest.approx(-0.001 * 0.025)


def test_layered_ptes_loss_accepts_numerically_equal_vintage_rates():
    n, ptes_ds = _layered_ptes_network(second_loss=0.001 + 1e-13)

    add_layered_ptes_interlayer_flow_constraint(n, ptes_ds)

    assert "layered_ptes_interlayer_flow" in n.model.constraints


def test_layered_ptes_loss_ignores_unbuildable_zero_capacity_vintage():
    n, ptes_ds = _layered_ptes_network(second_e_nom_max=0.0)

    add_layered_ptes_interlayer_flow_constraint(n, ptes_ds)

    assert "layered_ptes_interlayer_flow" in n.model.constraints


def test_layered_ptes_loss_ignores_extendable_vintage_set_to_zero():
    n, ptes_ds = _layered_ptes_network(second_e_nom_set=0.0)

    add_layered_ptes_interlayer_flow_constraint(n, ptes_ds)

    assert "layered_ptes_interlayer_flow" in n.model.constraints


def test_layered_ptes_loss_rejects_concurrent_different_vintage_rates():
    n, ptes_ds = _layered_ptes_myopic_network()

    with pytest.raises(RuntimeError, match="shared layer state"):
        add_layered_ptes_interlayer_flow_constraint(n, ptes_ds)


def test_layered_ptes_perfect_foresight_volume_uses_only_active_capacity():
    n, ptes_ds = _layered_ptes_network(
        perfect_foresight=True,
        first_energy_density=0.05,
        second_energy_density=0.10,
    )

    add_layered_ptes_volume_capacity_constraint(n, ptes_ds)

    con = n.model.constraints["layered_ptes_volume_capacity"]
    future_store = "node urban central water pits-2045"
    assert _constraint_variable_coefficient(
        con, n.model["Store-e_nom"], future_store, (2030, 0)
    ) == pytest.approx(0.0)
    assert _constraint_variable_coefficient(
        con, n.model["Store-e_nom"], future_store, (2045, 0)
    ) == pytest.approx(-10.0)
    assert con.sel(snapshot=(2030, 0)).rhs.item() == pytest.approx(2000.0)
    assert con.sel(snapshot=(2045, 0)).rhs.item() == pytest.approx(0.0)


def test_layered_ptes_perfect_foresight_throughput_uses_active_vintages():
    n, ptes_ds = _layered_ptes_network(perfect_foresight=True)

    add_layered_ptes_aggregate_throughput_constraint(n)

    con = n.model.constraints["layered_ptes_aggregate_throughput"]
    future_store = "node urban central water pits-2045"
    old_charger = "node urban central water pits charger layer 0-2030"
    future_charger = "node urban central water pits charger layer 0-2045"
    assert _constraint_variable_coefficient(
        con, n.model["Store-e_nom"], future_store, (2030, 0)
    ) == pytest.approx(0.0)
    assert _constraint_variable_coefficient(
        con, n.model["Store-e_nom"], future_store, (2045, 0)
    ) == pytest.approx(-0.1 / 0.05)
    assert _constraint_variable_coefficient(
        con, n.model["Link-p"].sel(snapshot=(2030, 0)), old_charger, (2030, 0)
    ) == pytest.approx(1.0)
    assert _constraint_variable_coefficient(
        con, n.model["Link-p"].sel(snapshot=(2030, 0)), future_charger, (2030, 0)
    ) == pytest.approx(0.0)
    assert _constraint_variable_coefficient(
        con, n.model["Link-p"].sel(snapshot=(2045, 0)), old_charger, (2045, 0)
    ) == pytest.approx(0.0)
    assert _constraint_variable_coefficient(
        con, n.model["Link-p"].sel(snapshot=(2045, 0)), future_charger, (2045, 0)
    ) == pytest.approx(1.0)
    assert con.sel(snapshot=(2030, 0)).rhs.item() == pytest.approx(200.0)
    assert con.sel(snapshot=(2045, 0)).rhs.item() == pytest.approx(0.0)


def test_layered_ptes_perfect_foresight_route_capacity_uses_its_period():
    n, ptes_ds = _layered_ptes_network(
        perfect_foresight=True,
        first_e2p_ratio=20.0,
        second_e2p_ratio=10.0,
    )

    add_layered_ptes_aggregate_throughput_constraint(n)

    con = n.model.constraints["layered_ptes_route_capacity"]
    future_store = "node urban central water pits-2045"
    old_charger = "node urban central water pits charger layer 0-2030"
    future_charger = "node urban central water pits charger layer 0-2045"
    assert _static_constraint_variable_coefficient(
        con, n.model["Store-e_nom"], future_store, 0
    ) == pytest.approx(0.0)
    assert _static_constraint_variable_coefficient(
        con, n.model["Store-e_nom"], future_store, 1
    ) == pytest.approx(-0.1 / 0.05)
    assert _static_constraint_variable_coefficient(
        con, n.model["Link-p_nom"], old_charger, 0
    ) == pytest.approx(1.0)
    assert _static_constraint_variable_coefficient(
        con, n.model["Link-p_nom"], future_charger, 1
    ) == pytest.approx(1.0)
    assert con.rhs.values.ravel()[0] == pytest.approx(100.0)
    assert con.rhs.values.ravel()[1] == pytest.approx(0.0)


def test_layered_ptes_perfect_foresight_rejects_unperiodized_routes():
    n, ptes_ds = _layered_ptes_network(perfect_foresight=True, periodize_routes=False)

    with pytest.raises(RuntimeError, match="copied once per operating period"):
        add_layered_ptes_aggregate_throughput_constraint(n)


def test_layered_ptes_perfect_foresight_booster_uses_active_paid_capacity():
    n, _ = _layered_ptes_network(perfect_foresight=True)

    add_layered_ptes_heat_pump_capacity_constraint(n)

    con = n.model.constraints["layered_ptes_heat_pump_capacity"]
    future_hp = "node urban central ptes heat pump-2045"
    old_layer_hp = "node urban central ptes layer 0 heat pump-2030"
    future_layer_hp = "node urban central ptes layer 0 heat pump-2045"
    assert _static_constraint_variable_coefficient(
        con, n.model["Link-p_nom"], future_hp, 0
    ) == pytest.approx(0.0)
    assert _static_constraint_variable_coefficient(
        con, n.model["Link-p_nom"], future_hp, 1
    ) == pytest.approx(-1.0)
    assert _static_constraint_variable_coefficient(
        con, n.model["Link-p_nom"], old_layer_hp, 0
    ) == pytest.approx(1.0)
    assert _static_constraint_variable_coefficient(
        con, n.model["Link-p_nom"], future_layer_hp, 1
    ) == pytest.approx(1.0)
    assert con.rhs.values.ravel()[0] == pytest.approx(3.0)
    assert con.rhs.values.ravel()[1] == pytest.approx(0.0)


def test_shared_layered_ptes_booster_uses_its_period_paid_capacity():
    n, _ = _layered_ptes_network(perfect_foresight=True)
    future_hp = "node urban central ptes heat pump-2045"
    old_layer_hp = "node urban central ptes layer 0 heat pump-2030"
    future_layer_hp = "node urban central ptes layer 0 heat pump-2045"

    add_layered_ptes_heat_pump_capacity_constraint(n, shared_capacity=True)

    dispatch = n.model.constraints["layered_ptes_heat_pump_dispatch"]
    for snapshot, old, future, paid, rhs in [
        ((2030, 0), -1.0, 0.0, 0.0, 3.0),
        ((2045, 0), 0.0, -1.0, -1.0, 0.0),
    ]:
        assert _constraint_variable_coefficient(
            dispatch, n.model["Link-p"], old_layer_hp, snapshot
        ) == pytest.approx(old)
        assert _constraint_variable_coefficient(
            dispatch, n.model["Link-p"], future_layer_hp, snapshot
        ) == pytest.approx(future)
        assert _constraint_variable_coefficient(
            dispatch, n.model["Link-p_nom"], future_hp, snapshot
        ) == pytest.approx(paid)
        assert dispatch.sel(snapshot=snapshot).rhs.item() == pytest.approx(rhs)
    nominal = n.model.constraints["layered_ptes_heat_pump_route_capacity"]
    assert _static_constraint_variable_coefficient(
        nominal, n.model["Link-p_nom"], future_hp, 0
    ) == pytest.approx(0.0)
    assert _static_constraint_variable_coefficient(
        nominal, n.model["Link-p_nom"], future_hp, 1
    ) == pytest.approx(-1.0)
    assert nominal.rhs.values.ravel() == pytest.approx([3.0, 0.0])


@pytest.mark.parametrize("shared", [False, True])
def test_layered_ptes_perfect_foresight_rejects_unperiodized_layer_hp(shared):
    n, _ = _layered_ptes_network(perfect_foresight=True, periodize_routes=False)

    with pytest.raises(RuntimeError, match="copied once per operating period"):
        add_layered_ptes_heat_pump_capacity_constraint(n, shared_capacity=shared)


def test_layered_ptes_perfect_foresight_loss_allows_change_after_retirement():
    n, ptes_ds = _layered_ptes_network(perfect_foresight=True)

    add_layered_ptes_interlayer_flow_constraint(n, ptes_ds)

    con = n.model.constraints["layered_ptes_interlayer_flow"]
    top_store = "node urban central water pits layer 0"
    assert _constraint_variable_coefficient(
        con, n.model["Store-e"].sel(snapshot=(2030, 0)), top_store, (2030, 0)
    ) == pytest.approx(-0.001 * 0.05)
    assert _constraint_variable_coefficient(
        con, n.model["Store-e"].sel(snapshot=(2045, 0)), top_store, (2045, 0)
    ) == pytest.approx(-0.002 * 0.05)


def test_layered_ptes_perfect_foresight_loss_rejects_overlapping_rates():
    n, ptes_ds = _layered_ptes_network(
        perfect_foresight=True,
        first_lifetime=30,
    )

    with pytest.raises(RuntimeError, match="investment period 2045"):
        add_layered_ptes_interlayer_flow_constraint(n, ptes_ds)


PIT_BUS = "node urban central water pits"
PIT_DENSITY = 0.05  # MWh/m3


def _solved_pit_ceiling_network(*, layered, fixed_vintage, ceiling=4.0):
    """
    Two-snapshot heat system whose pit is worth more than its ceiling allows.

    Free heat in snapshot 0 displaces 100 EUR/MWh heat in snapshot 1, so one
    more MWh of pit capacity (1 EUR/MWh/a) is worth 99 EUR/a. A fixed vintage
    holding a quarter of the site leaves only the shared potential row binding.
    """
    n = pypsa.Network()
    n.set_snapshots([0, 1])
    heat = "node urban central heat"
    n.add("Bus", [heat, PIT_BUS, "slack", "tank"])
    n.add("Load", "heat demand", bus=heat, p_set=[0.0, 10.0])
    n.add("Generator", "free", bus=heat, p_nom=100.0, p_max_pu=[1.0, 0.0])
    n.add("Generator", "costly", bus=heat, p_nom=100.0, marginal_cost=100.0)

    vintages = [(2045, True, 0.0)]
    if fixed_vintage:
        vintages.insert(0, (2030, False, ceiling / 4))
    for year, extendable, capacity in vintages:
        n.add(
            "Store",
            f"{PIT_BUS}-{year}",
            bus=PIT_BUS,
            carrier=str(TesCarrier.PTES_STORE),
            e_nom=capacity,
            e_nom_max=ceiling,
            e_nom_extendable=extendable,
            capital_cost=1.0,
        )
    pits = n.stores.index[n.stores.carrier.eq(str(TesCarrier.PTES_STORE))]
    n.stores.loc[pits, "energy to power ratio"] = 1.0
    n.stores.loc[pits, "nominal_m3_to_mwh"] = PIT_DENSITY
    # Controls: a slack ceiling and a Store without any ceiling.
    n.add(
        "Store",
        "slack-2045",
        bus="slack",
        e_nom_extendable=True,
        e_nom_max=50.0,
        capital_cost=1.0,
    )
    n.add("Store", "tank-2045", bus="tank", e_nom_extendable=True, capital_cost=1.0)

    if layered:
        for layer in range(2):
            n.add("Bus", f"{PIT_BUS} layer {layer}")
            n.add(
                "Store",
                f"{PIT_BUS} layer {layer}",
                bus=f"{PIT_BUS} layer {layer}",
                carrier=TesCarrier.ptes_layer_store(layer),
                e_nom=1e3,
                e_cyclic=True,
            )
        n.add(
            "Link",
            f"{PIT_BUS} charger layer 0",
            bus0=heat,
            bus1=f"{PIT_BUS} layer 0",
            bus2=f"{PIT_BUS} layer 1",
            carrier=TesCarrier.ptes_layer_charger(0),
            p_nom=100.0,
            efficiency=1 / PIT_DENSITY,
            efficiency2=-1 / PIT_DENSITY,
        )
        n.add(
            "Link",
            f"{PIT_BUS} discharger layer 0",
            bus0=f"{PIT_BUS} layer 0",
            bus1=heat,
            bus2=f"{PIT_BUS} layer 1",
            carrier=TesCarrier.ptes_layer_discharger(0),
            p_nom=1e4,
            efficiency=PIT_DENSITY,
            efficiency2=1.0,
        )
    else:
        for kind, bus0, bus1 in [
            ("charger", heat, PIT_BUS),
            ("discharger", PIT_BUS, heat),
        ]:
            n.add(
                "Link",
                f"{PIT_BUS} {kind}",
                bus0=bus0,
                bus1=bus1,
                carrier=f"{TesCarrier.PTES_STORE} {kind}",
                p_nom_extendable=True,
            )

    def extra_functionality(network, _snapshots):
        add_tes_potential_constraints(network)
        if layered:
            add_layered_ptes_volume_capacity_constraint(network, xr.Dataset())
        else:
            add_TES_energy_to_power_ratio_constraints(network)
            add_TES_charger_ratio_constraints(network)

    status = n.optimize(
        solver_name="highs",
        extra_functionality=extra_functionality,
        include_objective_constant=False,
    )
    assert status == ("ok", "optimal")
    return n


@pytest.mark.parametrize("fixed_vintage", [False, True])
@pytest.mark.parametrize("layered", [False, True])
def test_e_nom_max_shadow_price_of_a_binding_pit_ceiling(
    layered, fixed_vintage, tmp_path
):
    n = _solved_pit_ceiling_network(layered=layered, fixed_vintage=fixed_vintage)
    before = n.stores.copy()

    assign_e_nom_max_shadow_price(n)

    price = n.stores["e_nom_max_shadow_price"]
    assert n.stores.e_nom_opt.groupby(n.stores.bus).sum()[PIT_BUS] == pytest.approx(4.0)
    assert price[f"{PIT_BUS}-2045"] == pytest.approx(99.0)
    assert price["slack-2045"] == pytest.approx(0.0, abs=1e-9)
    assert np.isnan(price["tank-2045"])
    if fixed_vintage:
        assert np.isnan(price[f"{PIT_BUS}-2030"])
    pd.testing.assert_frame_equal(n.stores[before.columns], before)

    n.export_to_netcdf(tmp_path / "solved.nc")
    reloaded = pypsa.Network(tmp_path / "solved.nc").stores["e_nom_max_shadow_price"]
    pd.testing.assert_series_equal(reloaded, price, check_names=False)


@pytest.mark.parametrize("layered", [False, True])
def test_e_nom_max_shadow_price_is_the_objective_gain_per_mwh_of_ceiling(layered):
    objective = {}
    for ceiling in (4.0, 5.0):
        n = _solved_pit_ceiling_network(
            layered=layered, fixed_vintage=False, ceiling=ceiling
        )
        objective[ceiling] = n.objective
    assign_e_nom_max_shadow_price(n)

    gain = objective[4.0] - objective[5.0]
    assert n.stores.at[f"{PIT_BUS}-2045", "e_nom_max_shadow_price"] == pytest.approx(
        gain
    )


def test_e_nom_max_shadow_price_is_nan_without_a_finite_ceiling():
    n = pypsa.Network()
    n.set_snapshots([0])
    n.add("Bus", "bus")
    n.add("Load", "load", bus="bus", p_set=1.0)
    n.add("Generator", "gen", bus="bus", p_nom=1.0)
    n.add("Store", "store", bus="bus", e_nom_extendable=True, capital_cost=1.0)
    n.stores["e_nom_max_shadow_price"] = 5.0  # carried over from an earlier horizon
    n.optimize(solver_name="highs", include_objective_constant=False)

    assign_e_nom_max_shadow_price(n)

    assert n.stores["e_nom_max_shadow_price"].isna().all()


NETWORK_BASE_NODE = "node"
NETWORK_BASE_TOP_BUS = f"{NETWORK_BASE_NODE} {TesCarrier.PTES_TOP_CHARGING_HEAT}"
NETWORK_BASE_LINK = f"{NETWORK_BASE_NODE} {TesCarrier.PTES_NETWORK_BASE}"


def _network_share_dataset(share, snapshots, layer_sources=None):
    """Operations dataset carrying only the top-charging network share."""
    if layer_sources is None:
        data = xr.DataArray(
            np.full((len(snapshots), 1), share),
            dims=("time", "name"),
            coords={"time": list(snapshots), "name": [NETWORK_BASE_NODE]},
        )
    else:
        data = xr.DataArray(
            np.tile(share, (len(snapshots), 1, 1)),
            dims=("time", "name", "layer_source"),
            coords={
                "time": list(snapshots),
                "name": [NETWORK_BASE_NODE],
                "layer_source": list(layer_sources),
            },
        )
    return xr.Dataset({"top_charging_network_share": data})


def _add_network_base_frame(n, charge):
    """Cheap network heat, expensive paid boost and the free route between them."""
    heat_bus = f"{NETWORK_BASE_NODE} urban central heat"
    n.add("Bus", [heat_bus, NETWORK_BASE_TOP_BUS])
    n.add(
        "Generator",
        ["network heat", "paid boost"],
        bus=[heat_bus, NETWORK_BASE_TOP_BUS],
        p_nom=[100.0, 100.0],
        marginal_cost=[1.0, 10.0],
    )
    n.add(
        "Link",
        NETWORK_BASE_LINK,
        bus0=heat_bus,
        bus1=NETWORK_BASE_TOP_BUS,
        carrier=str(TesCarrier.PTES_NETWORK_BASE),
        efficiency=1.0,
        p_nom_extendable=True,
    )
    return charge


def _simple_network_base_network():
    """Simple pit charged from the top bus by one charger."""
    n = pypsa.Network()
    n.set_snapshots([0])
    store_bus = f"{NETWORK_BASE_NODE} urban central water pits"
    _add_network_base_frame(n, 10.0)
    n.add("Bus", store_bus)
    n.add("Load", "charge", bus=store_bus, p_set=10.0)
    n.add(
        "Link",
        f"{NETWORK_BASE_NODE} urban central water pits charger",
        bus0=NETWORK_BASE_TOP_BUS,
        bus1=store_bus,
        carrier=str(TesCarrier.PTES_CHARGER),
        efficiency=1.0,
        p_nom=100.0,
    )
    return n


def _layered_network_base_network(forced_charge):
    """Layered pit whose top chargers draw forced volume from their source layers."""
    n = pypsa.Network()
    n.set_snapshots([0])
    top_layer_bus = f"{NETWORK_BASE_NODE} urban central water pits layer 0"
    _add_network_base_frame(n, sum(forced_charge.values()))
    n.add("Bus", top_layer_bus)
    n.add("Load", "volume sink", bus=top_layer_bus, p_set=sum(forced_charge.values()))
    for layer, charge in forced_charge.items():
        source_bus = f"{NETWORK_BASE_NODE} urban central water pits layer {layer}"
        n.add("Bus", source_bus)
        n.add("Generator", f"layer {layer} volume", bus=source_bus, p_nom=100.0)
        n.add(
            "Link",
            f"{NETWORK_BASE_NODE} urban central water pits top charger "
            f"from layer {layer}",
            bus0=NETWORK_BASE_TOP_BUS,
            bus1=top_layer_bus,
            bus2=source_bus,
            carrier=TesCarrier.ptes_layer_charger(0),
            efficiency=1.0,
            efficiency2=-1.0,
            p_nom=charge,
            p_min_pu=1.0,
            p_max_pu=1.0,
        )
    return n


def _solve_with_network_base_cap(n, dataset):
    status, condition = n.optimize(
        solver_name="highs",
        extra_functionality=lambda network, _: (
            add_ptes_top_charging_network_base_constraint(network, dataset)
        ),
    )
    assert (status, condition) == ("ok", "optimal")
    return (
        n.links_t.p0.at[0, NETWORK_BASE_LINK],
        n.generators_t.p.at[0, "paid boost"],
    )


@pytest.mark.parametrize("boost_cost", [10.0, 0.5])
@pytest.mark.parametrize(
    ("share", "expected_free"), [(0.5, 5.0), (1.0, 10.0), (0.0, 0.0)]
)
def test_network_base_carries_exactly_its_share_of_the_simple_charge(
    share, expected_free, boost_cost
):
    n = _simple_network_base_network()
    # A paid boost cheaper than network heat must not displace the network share.
    n.generators.loc["paid boost", "marginal_cost"] = boost_cost

    free, paid_boost = _solve_with_network_base_cap(
        n, _network_share_dataset(share, n.snapshots)
    )

    assert free == pytest.approx(expected_free)
    assert paid_boost == pytest.approx(10.0 - expected_free)
    # Bus balance: free route plus paid boost equal the charge drawn.
    charger = f"{NETWORK_BASE_NODE} urban central water pits charger"
    assert free + paid_boost == pytest.approx(n.links_t.p0.at[0, charger])


def test_network_base_pools_the_caps_of_layers_with_different_cold_ends():
    n = _layered_network_base_network({1: 4.0, 2: 6.0})

    free, paid_boost = _solve_with_network_base_cap(
        n, _network_share_dataset([[1.0, 0.0]], n.snapshots, layer_sources=[1, 2])
    )

    # Each consumer is capped by its own source layer, not by one node-wide
    # share: 1.0 x 4 + 0.0 x 6, not 0.5 x 10.
    assert free == pytest.approx(4.0)
    assert paid_boost == pytest.approx(6.0)


def test_network_base_needs_a_charger_on_its_top_bus():
    n = _simple_network_base_network()
    charger = f"{NETWORK_BASE_NODE} urban central water pits charger"
    n.links.at[charger, "carrier"] = str(TesCarrier.PTES_DISCHARGER)
    n.optimize.create_model(include_objective_constant=False)

    with pytest.raises(RuntimeError, match="no charging link"):
        add_ptes_top_charging_network_base_constraint(
            n, _network_share_dataset(0.5, n.snapshots)
        )


def test_network_base_requires_the_share_in_the_operations_dataset():
    n = _simple_network_base_network()
    n.optimize.create_model(include_objective_constant=False)

    with pytest.raises(RuntimeError, match="top_charging_network_share"):
        add_ptes_top_charging_network_base_constraint(n, xr.Dataset())


def test_network_base_rejects_multi_investment_periods():
    n = _simple_network_base_network()
    n.set_snapshots(pd.MultiIndex.from_product([[2030], [0]]))
    n.set_investment_periods([2030])
    n.optimize.create_model(
        multi_investment_periods=True, include_objective_constant=False
    )

    with pytest.raises(NotImplementedError, match="myopic-only"):
        add_ptes_top_charging_network_base_constraint(n, xr.Dataset())

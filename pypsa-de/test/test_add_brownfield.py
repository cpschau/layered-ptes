# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT

import pandas as pd
import pypsa
import pytest

from scripts.add_brownfield import (
    add_brownfield,
    update_dynamic_ptes_capacity,
    update_heat_pump_efficiency,
)
from scripts.definitions.tes_carrier import TesCarrier
from scripts.lib.tes_brownfield import (
    TTES_CHARGER_CARRIER,
    TTES_DISCHARGER_CARRIER,
    TTES_STORE_CARRIER,
    _layered_ptes_threshold_overrides,
    _ttes_threshold_overrides,
)
from scripts.lib.tes_constraints import add_ptes_top_charging_asset_constraints


def test_brownfield_resistive_heater_preserves_efficiency_on_shared_output_bus():
    previous = pypsa.Network()
    current = pypsa.Network()
    buses = [
        "electricity",
        "node urban central heat",
        "shared resistive heat",
        f"node {TesCarrier.PTES_TOP_CHARGING_HEAT}",
    ]
    for network in [previous, current]:
        network.set_snapshots([0])
        network.add("Bus", buses)
    old_heater = "node urban central resistive heater-2030"
    new_heater = "node urban central resistive heater-2045"
    previous.add(
        "Link",
        old_heater,
        bus0="electricity",
        bus1="node urban central heat",
        carrier="urban central resistive heater",
        efficiency=0.8,
        marginal_cost=7.0,
        p_nom_extendable=True,
        p_nom_opt=5.0,
        build_year=2030,
        lifetime=30,
    )
    current.add(
        "Link",
        new_heater,
        bus0="electricity",
        bus1="shared resistive heat",
        carrier="urban central resistive heater",
        efficiency=0.9,
        marginal_cost=9.0,
        capital_cost=1.0,
        p_nom_extendable=True,
        build_year=2045,
        lifetime=30,
    )
    for name, bus1, carrier in [
        (
            "stand-alone route",
            "node urban central heat",
            TesCarrier.CENTRAL_RESISTIVE_HEATER_STANDALONE,
        ),
        (
            "top-charging route",
            f"node {TesCarrier.PTES_TOP_CHARGING_HEAT}",
            TesCarrier.PTES_TOP_CHARGING_RESISTIVE,
        ),
    ]:
        current.add(
            "Link",
            name,
            bus0="shared resistive heat",
            bus1=bus1,
            carrier=str(carrier),
            p_nom_extendable=True,
            lifetime=float("inf"),
        )

    update_heat_pump_efficiency(current, previous, year=2045)

    assert previous.links.at[old_heater, "bus1"] == "shared resistive heat"
    assert previous.links.at[old_heater, "efficiency"] == pytest.approx(0.8)
    assert previous.links.at[old_heater, "marginal_cost"] == pytest.approx(7.0)

    add_brownfield(current, previous, year=2045, capacity_threshold=None)
    assert current.links.at[old_heater, "efficiency"] == pytest.approx(0.8)
    current.optimize.create_model(include_objective_constant=False)
    add_ptes_top_charging_asset_constraints(current)

    nominal = current.model.constraints["ptes_top_charging_route_capacity"]
    assert nominal.size == 2
    assert set(nominal.rhs.values.ravel()) == {4.0}
    new_capacity_label = current.model["Link-p_nom"].labels.loc[new_heater].item()
    row_dim = next(dim for dim in nominal.lhs.dims if dim != "_term")
    for row in range(nominal.sizes[row_dim]):
        lhs = nominal.lhs.isel({row_dim: row})
        coefficient = lhs.coeffs.values[lhs.vars.values == new_capacity_label].sum()
        assert coefficient == pytest.approx(-0.9)


def test_district_heating_threshold_is_lower_than_generic_threshold():
    previous = pypsa.Network()
    successor = pypsa.Network()
    for network in [previous, successor]:
        network.add("Bus", "fuel")
        network.add("Bus", "heat")
        network.add("Bus", "electricity")

    previous.add(
        "Link",
        "small district-heating boiler-2030",
        bus0="fuel",
        bus1="heat",
        carrier="urban central gas boiler",
        p_nom_extendable=True,
        p_nom_opt=5.0,
        build_year=2030,
        lifetime=30,
    )
    previous.add(
        "Link",
        "small power asset-2030",
        bus0="fuel",
        bus1="electricity",
        carrier="OCGT",
        p_nom_extendable=True,
        p_nom_opt=5.0,
        build_year=2030,
        lifetime=30,
    )

    add_brownfield(
        successor,
        previous,
        year=2045,
        capacity_threshold=10.0,
        district_heating_capacity_threshold=1.0,
    )

    assert "small district-heating boiler-2030" in successor.links.index
    assert "small power asset-2030" not in successor.links.index


def _add_ttes_bundle(n, node, power, energy):
    heat_bus = f"{node} urban central heat"
    store_bus = f"{node} urban central water tanks"
    for bus in [heat_bus, store_bus]:
        if bus not in n.buses.index:
            n.add("Bus", bus)
    n.add(
        "Link",
        f"{node} ttes charger-2030",
        bus0=heat_bus,
        bus1=store_bus,
        carrier=TTES_CHARGER_CARRIER,
        p_nom_extendable=True,
        p_nom_opt=power,
        build_year=2030,
        lifetime=40,
    )
    n.links.at[f"{node} ttes charger-2030", "energy to power ratio"] = energy / power
    n.add(
        "Link",
        f"{node} ttes discharger-2030",
        bus0=store_bus,
        bus1=heat_bus,
        carrier=TTES_DISCHARGER_CARRIER,
        p_nom_extendable=True,
        p_nom_opt=power,
        build_year=2030,
        lifetime=40,
    )
    n.add(
        "Store",
        f"{node} ttes store-2030",
        bus=store_bus,
        carrier=TTES_STORE_CARRIER,
        e_nom_extendable=True,
        e_nom_opt=energy,
        build_year=2030,
        lifetime=40,
    )


def test_ttes_threshold_keeps_or_drops_complete_power_based_bundles():
    previous = pypsa.Network()
    _add_ttes_bundle(previous, "material", power=5.0, energy=300.0)
    _add_ttes_bundle(previous, "tiny", power=0.5, energy=30.0)
    successor = pypsa.Network()
    for bus in previous.buses.index:
        successor.add("Bus", bus)

    add_brownfield(
        successor,
        previous,
        year=2045,
        capacity_threshold=10.0,
        district_heating_capacity_threshold=1.0,
    )

    assert "material ttes store-2030" in successor.stores.index
    assert successor.stores.at[
        "material ttes store-2030", "energy to power ratio"
    ] == pytest.approx(60.0)
    assert "material ttes charger-2030" not in successor.links.index
    assert "material ttes discharger-2030" not in successor.links.index
    assert "tiny ttes charger-2030" not in successor.links.index
    assert "tiny ttes discharger-2030" not in successor.links.index
    assert "tiny ttes store-2030" not in successor.stores.index


def test_ttes_threshold_distinguishes_district_and_individual_heat():
    previous = pypsa.Network()
    _add_ttes_bundle(previous, "district", power=5.0, energy=300.0)
    _add_ttes_bundle(previous, "individual", power=5.0, energy=300.0)
    previous.stores.at["individual ttes store-2030", "carrier"] = "rural water tanks"
    previous.links.loc[
        ["individual ttes charger-2030", "individual ttes discharger-2030"],
        "carrier",
    ] = ["rural water tanks charger", "rural water tanks discharger"]

    keep, drop = _ttes_threshold_overrides(
        previous,
        capacity_threshold=1.0,
        other_capacity_threshold=10.0,
    )

    assert "district ttes store-2030" in keep["Store"]
    assert "individual ttes store-2030" in drop["Store"]


def test_ttes_legacy_routes_are_replaced_even_without_threshold():
    previous = pypsa.Network()
    _add_ttes_bundle(previous, "node", power=5.0, energy=300.0)
    successor = pypsa.Network()
    for bus in previous.buses.index:
        successor.add("Bus", bus)
    for kind, bus0, bus1 in [
        (
            "charger",
            "node urban central heat",
            "node urban central water tanks",
        ),
        (
            "discharger",
            "node urban central water tanks",
            "node urban central heat",
        ),
    ]:
        successor.add(
            "Link",
            f"node urban central water tanks {kind}",
            bus0=bus0,
            bus1=bus1,
            carrier=f"urban central water tanks {kind}",
            p_nom_extendable=True,
        )

    add_brownfield(successor, previous, year=2045, capacity_threshold=None)

    assert "node ttes store-2030" in successor.stores.index
    assert "node ttes charger-2030" not in successor.links.index
    assert "node ttes discharger-2030" not in successor.links.index
    assert successor.links.index.str.endswith("water tanks charger").sum() == 1
    assert successor.links.index.str.endswith("water tanks discharger").sum() == 1


@pytest.mark.parametrize("capacity_threshold", [None, 1.0])
def test_simple_ptes_paid_vintages_survive_but_legacy_routes_do_not(
    capacity_threshold,
):
    previous = pypsa.Network()
    successor = pypsa.Network()
    heat_bus = "node urban central heat"
    store_bus = "node urban central water pits"
    for n in [previous, successor]:
        for bus in [heat_bus, store_bus, "electricity", "hp input"]:
            n.add("Bus", bus)
    previous.add(
        "Store",
        "node urban central water pits-2030",
        bus=store_bus,
        carrier="urban central water pits",
        e_nom_extendable=True,
        e_nom_opt=300.0,
        standing_loss=0.001,
        capital_cost=5.0,
        onight_cost=100.0,
        build_year=2030,
        lifetime=40,
    )
    for kind, bus0, bus1 in [
        ("charger", heat_bus, store_bus),
        ("discharger", store_bus, heat_bus),
    ]:
        previous.add(
            "Link",
            f"node urban central water pits {kind}-2030",
            bus0=bus0,
            bus1=bus1,
            carrier=f"urban central water pits {kind}",
            p_nom_extendable=True,
            p_nom_opt=10.0,
            build_year=2030,
            lifetime=40,
        )
        successor.add(
            "Link",
            f"node urban central water pits {kind}",
            bus0=bus0,
            bus1=bus1,
            carrier=f"urban central water pits {kind}",
            p_nom_extendable=True,
        )
    previous.links.at[
        "node urban central water pits charger-2030", "energy to power ratio"
    ] = 30.0
    previous.add(
        "Link",
        "node urban central ptes heat pump-2030",
        bus0=heat_bus,
        bus1="electricity",
        bus2="hp input",
        carrier="urban central ptes heat pump",
        p_nom_extendable=True,
        p_nom_opt=2.0,
        capital_cost=7.0,
        onight_cost=140.0,
        build_year=2030,
        lifetime=25,
    )

    add_brownfield(
        successor,
        previous,
        year=2045,
        capacity_threshold=capacity_threshold,
    )

    store = "node urban central water pits-2030"
    booster = "node urban central ptes heat pump-2030"
    assert store in successor.stores.index
    assert booster in successor.links.index
    assert successor.stores.at[store, "energy to power ratio"] == pytest.approx(30.0)
    assert successor.stores.at[store, "standing_loss"] == pytest.approx(0.001)
    assert successor.stores.at[store, "capital_cost"] == pytest.approx(5.0)
    assert successor.links.at[booster, "capital_cost"] == pytest.approx(7.0)
    assert not successor.stores.at[store, "e_nom_extendable"]
    assert not successor.links.at[booster, "p_nom_extendable"]
    assert not successor.links.index.str.contains(
        r"water pits (?:charger|discharger)-2030$", regex=True
    ).any()
    assert successor.links.index.str.endswith("water pits charger").sum() == 1
    assert successor.links.index.str.endswith("water pits discharger").sum() == 1


def test_carried_ptes_profiles_are_replaced_by_current_horizon_profiles():
    snapshots = pd.date_range("2013-01-01", periods=2, freq="h")
    previous = pypsa.Network()
    current = pypsa.Network()
    previous.set_snapshots(snapshots)
    current.set_snapshots(snapshots)
    for network in [previous, current]:
        network.add("Bus", "store")
        network.add("Bus", "heat")
        network.add("Bus", "hp input")
        network.add("Bus", "electricity")

    previous.add(
        "Link",
        "node urban central water pits discharger",
        bus0="store",
        bus1="heat",
        bus2="hp input",
        carrier="urban central water pits discharger",
        efficiency=1.0,
        efficiency2=1.0,
        p_nom_extendable=True,
    )
    current.add(
        "Link",
        "node urban central water pits discharger",
        bus0="store",
        bus1="heat",
        bus2="hp input",
        carrier="urban central water pits discharger",
        efficiency=1.0,
        efficiency2=1.0,
        p_nom_extendable=True,
    )
    previous.add(
        "Link",
        "node urban central ptes heat pump-2030",
        bus0="heat",
        bus1="electricity",
        bus2="hp input",
        carrier="urban central ptes heat pump",
        efficiency=1.0,
        efficiency2=1.0,
        p_min_pu=0.0,
        p_max_pu=0,
        p_nom_extendable=True,
        build_year=2030,
        lifetime=20,
    )
    old_discharger = "node urban central water pits discharger"
    previous.links_t.efficiency = pd.DataFrame(
        {old_discharger: [0.8, 0.7]}, index=snapshots
    )
    previous.links_t.efficiency2 = pd.DataFrame(
        {old_discharger: [0.2, 0.3]}, index=snapshots
    )
    old_booster = "node urban central ptes heat pump-2030"
    previous.links_t.p_min_pu = pd.DataFrame(
        {old_booster: [-1.0, -1.0]}, index=snapshots
    )
    previous.links_t.efficiency[old_booster] = [0.25, 0.25]
    previous.links_t.efficiency2[old_booster] = [0.75, 0.75]
    current.add(
        "Link",
        "node urban central ptes heat pump-2045",
        bus0="heat",
        bus1="electricity",
        bus2="hp input",
        carrier="urban central ptes heat pump",
        efficiency=1.0,
        efficiency2=1.0,
        p_min_pu=0.0,
        p_max_pu=0.0,
        p_nom_extendable=True,
        build_year=2045,
        lifetime=20,
    )
    new_discharger = "node urban central water pits discharger"
    current.links_t.efficiency = pd.DataFrame(
        {new_discharger: [1.0, 1.0]}, index=snapshots
    )
    current.links_t.efficiency2 = pd.DataFrame(
        {new_discharger: [0.0, 0.0]}, index=snapshots
    )

    update_heat_pump_efficiency(current, previous, year=2045)

    assert previous.links_t.efficiency[old_discharger].tolist() == [1.0, 1.0]
    assert previous.links_t.efficiency2[old_discharger].tolist() == [0.0, 0.0]

    assert old_booster not in previous.links_t.p_min_pu
    assert previous.links.at[old_booster, "p_min_pu"] == pytest.approx(0.0)
    assert old_booster not in previous.links_t.efficiency
    assert old_booster not in previous.links_t.efficiency2
    assert previous.links.at[old_booster, "efficiency"] == pytest.approx(1.0)
    assert previous.links.at[old_booster, "efficiency2"] == pytest.approx(1.0)


def test_dynamic_ptes_capacity_refresh_excludes_shared_layer_stores():
    previous = pypsa.Network()
    current = pypsa.Network()
    snapshots = pd.Index([0, 1])
    for n in [previous, current]:
        n.set_snapshots(snapshots)
        n.add("Bus", "pit")
        n.add("Bus", "pit layer 0")
        n.add(
            "Store",
            "pit layer 0",
            bus="pit layer 0",
            carrier="urban central water pits layer 0",
        )
    previous.add(
        "Store",
        "pit-2030",
        bus="pit",
        carrier="urban central water pits",
        build_year=2030,
        lifetime=30,
    )
    current.add(
        "Store",
        "pit-2045",
        bus="pit",
        carrier="urban central water pits",
        build_year=2045,
        lifetime=30,
    )
    previous.stores_t.e_max_pu["pit-2030"] = [0.7, 0.8]
    previous.stores_t.e_max_pu["pit layer 0"] = [0.4, 0.5]
    current.stores_t.e_max_pu["pit-2045"] = [0.9, 1.0]

    update_dynamic_ptes_capacity(current, previous, year=2045)

    assert previous.stores_t.e_max_pu["pit-2030"].tolist() == [0.9, 1.0]
    assert previous.stores_t.e_max_pu["pit layer 0"].tolist() == [0.4, 0.5]


def _add_layered_ptes_investment_bundle(
    n, node, year, energy, power, energy_to_power_ratio=30.0
):
    heat_bus = f"{node} urban central heat"
    store_bus = f"{node} urban central water pits"
    layer_bus = f"{store_bus} layer 0"
    for bus in [heat_bus, store_bus, layer_bus, "electricity"]:
        if bus not in n.buses.index:
            n.add("Bus", bus)

    n.add(
        "Store",
        f"{store_bus}-{year}",
        bus=store_bus,
        carrier="urban central water pits",
        e_nom_extendable=True,
        e_nom_opt=energy,
        build_year=year,
        lifetime=30,
    )
    n.stores.at[f"{store_bus}-{year}", "energy to power ratio"] = energy_to_power_ratio
    for kind, bus0, bus1 in [
        ("charger", heat_bus, layer_bus),
        ("discharger", layer_bus, heat_bus),
    ]:
        route = f"{store_bus} {kind} layer 0"
        if route not in n.links.index:
            n.add(
                "Link",
                route,
                bus0=bus0,
                bus1=bus1,
                carrier=f"urban central water pits {kind} layer 0",
                p_nom_extendable=True,
                p_nom_opt=power,
            )
    n.add(
        "Link",
        f"{node} urban central ptes heat pump-{year}",
        bus0=heat_bus,
        bus1="electricity",
        carrier="urban central ptes heat pump",
        p_nom_extendable=True,
        p_nom_opt=power,
        build_year=year,
        lifetime=20,
    )


def _add_shared_layered_ptes_components(n, node, layer_volume, layer_hp_power):
    heat_bus = f"{node} urban central heat"
    layer_bus = f"{node} urban central water pits layer 0"
    n.add(
        "Store",
        layer_bus,
        bus=layer_bus,
        carrier="urban central water pits layer 0",
        e_nom_extendable=True,
        e_nom_opt=layer_volume,
    )
    n.add(
        "Link",
        f"{node} urban central ptes layer 0 heat pump",
        bus0=heat_bus,
        bus1="electricity",
        carrier="urban central ptes layer 0 heat pump",
        p_nom_extendable=True,
        p_nom_opt=layer_hp_power,
    )


def test_layered_ptes_threshold_keeps_complete_material_bundle():
    previous = pypsa.Network()
    _add_layered_ptes_investment_bundle(
        previous, "node", year=2030, energy=500.0, power=0.1
    )
    successor = pypsa.Network()
    for bus in previous.buses.index:
        successor.add("Bus", bus)

    add_brownfield(successor, previous, year=2045, capacity_threshold=10.0)

    assert "node urban central water pits-2030" in successor.stores.index
    assert "node urban central ptes heat pump-2030" in successor.links.index
    # Operating routes are regenerated by prepare_sector_network in a real
    # successor. They are deliberately not copied from this previous network.
    assert not successor.links.index.str.contains(
        r"water pits (?:charger|discharger) layer 0", regex=True
    ).any()


@pytest.mark.parametrize("capacity_threshold", [None, 1.0])
def test_layered_ptes_legacy_routes_migrate_ratio_to_store_and_are_not_copied(
    capacity_threshold,
):
    previous = pypsa.Network()
    _add_layered_ptes_investment_bundle(
        previous, "node", year=2030, energy=500.0, power=10.0
    )
    store = "node urban central water pits-2030"
    previous.stores.at[store, "energy to power ratio"] = pd.NA
    shared_routes = previous.links.index[
        previous.links.carrier.astype(str).str.match(
            r"urban central water pits (?:charger|discharger) layer 0$"
        )
    ]
    legacy_routes = shared_routes + "-2030"
    previous.links.rename(index=dict(zip(shared_routes, legacy_routes)), inplace=True)
    previous.links.loc[legacy_routes, "build_year"] = 2030
    previous.links.loc[legacy_routes, "lifetime"] = 30
    previous.links.at[
        "node urban central water pits charger layer 0-2030",
        "energy to power ratio",
    ] = 30.0

    successor = pypsa.Network()
    _add_layered_ptes_investment_bundle(
        successor, "node", year=2045, energy=0.0, power=0.0
    )

    add_brownfield(
        successor,
        previous,
        year=2045,
        capacity_threshold=capacity_threshold,
    )

    assert successor.stores.at[store, "energy to power ratio"] == pytest.approx(30.0)
    assert not successor.links.index.isin(legacy_routes).any()
    assert successor.links.index.isin(shared_routes).sum() == 2


def test_layered_ptes_threshold_groups_by_exact_node_and_build_year():
    previous = pypsa.Network()
    _add_layered_ptes_investment_bundle(
        previous, "node", year=2030, energy=500.0, power=0.1
    )
    _add_layered_ptes_investment_bundle(
        previous, "node", year=2045, energy=0.1, power=0.1
    )
    _add_layered_ptes_investment_bundle(
        previous, "node extension", year=2045, energy=500.0, power=0.1
    )

    keep, drop = _layered_ptes_threshold_overrides(previous, 10.0)

    assert "node urban central water pits-2030" in keep["Store"]
    assert "node urban central water pits-2045" in drop["Store"]
    assert "node extension urban central water pits-2045" in keep["Store"]
    assert "node urban central ptes heat pump-2045" in drop["Link"]
    assert "node extension urban central ptes heat pump-2045" in keep["Link"]


def test_layered_ptes_threshold_uses_mw_throughput_not_raw_energy():
    previous = pypsa.Network()
    _add_layered_ptes_investment_bundle(
        previous,
        "sub-mw",
        year=2030,
        energy=15.0,
        power=0.1,
        energy_to_power_ratio=30.0,
    )
    _add_layered_ptes_investment_bundle(
        previous,
        "multi-mw",
        year=2030,
        energy=60.0,
        power=0.1,
        energy_to_power_ratio=30.0,
    )

    keep, drop = _layered_ptes_threshold_overrides(previous, 1.0)

    assert "sub-mw urban central water pits-2030" in drop["Store"]
    assert "multi-mw urban central water pits-2030" in keep["Store"]


def test_layered_ptes_shared_components_are_reoptimized_without_inherited_floors():
    previous = pypsa.Network()
    _add_layered_ptes_investment_bundle(
        previous, "node", year=2030, energy=500.0, power=10.0
    )
    _add_shared_layered_ptes_components(
        previous, "node", layer_volume=120.0, layer_hp_power=6.0
    )

    successor = pypsa.Network()
    _add_layered_ptes_investment_bundle(
        successor, "node", year=2045, energy=0.0, power=0.0
    )
    _add_shared_layered_ptes_components(
        successor, "node", layer_volume=0.0, layer_hp_power=0.0
    )

    add_brownfield(successor, previous, year=2045, capacity_threshold=1.0)

    layer_store = "node urban central water pits layer 0"
    layer_hp = "node urban central ptes layer 0 heat pump"
    assert successor.stores.index.tolist().count(layer_store) == 1
    assert successor.links.index.tolist().count(layer_hp) == 1
    # Layer stores and per-layer heat pumps are cost-free virtual allocations.
    # They are regenerated and re-optimized under the carried paid-capacity
    # constraints instead of inheriting an obsolete allocation as a floor.
    assert successor.stores.at[layer_store, "e_nom"] == pytest.approx(0.0)
    assert successor.stores.at[layer_store, "e_nom_min"] == pytest.approx(0.0)
    assert successor.links.at[layer_hp, "p_nom"] == pytest.approx(0.0)
    assert successor.links.at[layer_hp, "p_nom_min"] == pytest.approx(0.0)
    for route in [
        "node urban central water pits charger layer 0",
        "node urban central water pits discharger layer 0",
    ]:
        assert successor.links.index.tolist().count(route) == 1
        assert successor.links.at[route, "build_year"] == 0
        assert successor.links.at[route, "lifetime"] == float("inf")

    # Costed investments retain their vintage instead of being merged into and
    # re-priced on the current extendable component.
    aggregate_2030 = "node urban central water pits-2030"
    dummy_2030 = "node urban central ptes heat pump-2030"
    assert successor.stores.at[aggregate_2030, "e_nom"] == pytest.approx(500.0)
    assert not successor.stores.at[aggregate_2030, "e_nom_extendable"]
    assert successor.links.at[dummy_2030, "p_nom"] == pytest.approx(10.0)
    assert not successor.links.at[dummy_2030, "p_nom_extendable"]
    assert successor.stores.at[
        aggregate_2030, "energy to power ratio"
    ] == pytest.approx(30.0)


def test_top_charging_operating_route_is_regenerated_not_inherited():
    previous = pypsa.Network()
    successor = pypsa.Network()
    buses = [
        "electricity",
        "node urban central heat",
        f"node {TesCarrier.PTES_TOP_CHARGING_HEAT}",
    ]
    for network in [previous, successor]:
        network.add("Bus", buses)

    previous.add(
        "Link",
        "node urban central air heat pump-2030",
        bus0="node urban central heat",
        bus1="electricity",
        carrier="urban central air heat pump",
        p_nom_extendable=True,
        p_nom_opt=5.0,
        build_year=2030,
        lifetime=25,
    )
    route = f"node {TesCarrier.PTES_TOP_CHARGING_ASHP}"
    free_link = f"node {TesCarrier.PTES_NETWORK_BASE}"
    routes = {
        route: ("electricity", str(TesCarrier.PTES_TOP_CHARGING_ASHP)),
        free_link: (
            f"node {TesCarrier.PTES_TOP_CHARGING_HEAT}",
            str(TesCarrier.PTES_NETWORK_BASE),
        ),
    }
    for name, (bus1, carrier) in routes.items():
        bus0 = (
            "node urban central heat"
            if name == free_link
            else f"node {TesCarrier.PTES_TOP_CHARGING_HEAT}"
        )
        previous.add(
            "Link",
            name,
            bus0=bus0,
            bus1=bus1,
            carrier=carrier,
            p_nom_extendable=True,
            p_nom_opt=5.0,
            lifetime=float("inf"),
        )
        successor.add(
            "Link",
            name,
            bus0=bus0,
            bus1=bus1,
            carrier=carrier,
            p_nom_extendable=True,
            lifetime=float("inf"),
        )

    add_brownfield(successor, previous, year=2045, capacity_threshold=None)

    for name in routes:
        assert successor.links.index.tolist().count(name) == 1
        assert successor.links.at[name, "build_year"] == 0
        assert successor.links.at[name, "lifetime"] == float("inf")
        assert successor.links.at[name, "p_nom_opt"] == 0.0
    assert "node urban central air heat pump-2030" in successor.links.index

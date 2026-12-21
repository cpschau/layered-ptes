# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT

import pypsa
import pytest

from scripts.add_existing_baseyear import add_build_year_to_new_assets
from scripts.prepare_perfect_foresight import (
    periodize_shared_tes_operating_links,
    update_heat_pump_efficiency,
    update_ptes_capacity_profiles,
    validate_shared_layered_ptes_state,
)


def _route_network(capital_cost=0.0, hp_source="source", hp_efficiency=(2.0, 3.0)):
    n = pypsa.Network()
    n.set_snapshots([0, 1])
    source_bus = f"{hp_source} source"
    return_bus = f"{hp_source} return"
    for bus in ["heat", "layer", "electricity", source_bus, return_bus]:
        n.add("Bus", bus)
    n.add(
        "Link",
        "layered route",
        bus0="heat",
        bus1="layer",
        carrier="urban central water pits charger layer 0",
        p_nom_extendable=True,
        capital_cost=capital_cost,
    )
    n.add(
        "Link",
        "paid simple route",
        bus0="heat",
        bus1="layer",
        carrier="urban central water pits charger",
        p_nom_extendable=True,
        capital_cost=1.0,
        lifetime=30,
    )
    n.add(
        "Link",
        "shared tank route",
        bus0="heat",
        bus1="layer",
        carrier="urban central water tanks charger",
        p_nom_extendable=True,
    )
    n.add(
        "Link",
        "shared pit discharger",
        bus0="layer",
        bus1="heat",
        bus2=source_bus,
        carrier="urban central water pits discharger",
        p_nom_extendable=True,
    )
    n.add(
        "Link",
        "layer heat pump",
        bus0="heat",
        bus1="electricity",
        bus2=source_bus,
        bus3=return_bus,
        carrier="urban central ptes layer 0 heat pump",
        p_nom_extendable=True,
        p_min_pu=-1.0,
        p_max_pu=0.0,
    )
    n.links_t.efficiency["layer heat pump"] = hp_efficiency
    n.links_t.efficiency2["layer heat pump"] = [0.5, 0.25]
    n.links_t.efficiency3["layer heat pump"] = [-0.5, -0.25]
    n.links_t.p_min_pu["layer heat pump"] = [-1.0, -0.5]
    n.links_t.p_max_pu["layered route"] = [0.4, 0.6]
    n.links_t.p_max_pu["shared tank route"] = [0.7, 0.8]
    n.links_t.efficiency["shared pit discharger"] = [0.8, 0.7]
    n.links_t.efficiency2["shared pit discharger"] = [0.2, 0.3]
    return n


def test_periodize_shared_tes_operating_links_only_tags_free_infinite_links():
    n = _route_network()

    periodize_shared_tes_operating_links(n, 15)

    assert n.links.at["layered route", "lifetime"] == pytest.approx(15)
    assert n.links.at["layer heat pump", "lifetime"] == pytest.approx(15)
    assert n.links.at["shared tank route", "lifetime"] == pytest.approx(15)
    assert n.links.at["shared pit discharger", "lifetime"] == pytest.approx(15)
    assert n.links.at["paid simple route", "lifetime"] == pytest.approx(30)


def test_periodize_shared_tes_operating_links_rejects_paid_shared_link():
    n = _route_network(capital_cost=1.0)

    with pytest.raises(RuntimeError, match="investment-cost free"):
        periodize_shared_tes_operating_links(n, 15)


@pytest.mark.parametrize(
    ("attribute", "value"),
    [("p_nom_extendable", False), ("build_year", 2030)],
)
def test_periodize_shared_tes_operating_links_rejects_nonshared_shape(attribute, value):
    n = _route_network()
    n.links.at["layered route", attribute] = value

    with pytest.raises(RuntimeError, match="extendable and have build_year=0"):
        periodize_shared_tes_operating_links(n, 15)


def test_periodized_layer_heat_pumps_keep_each_horizon_topology_and_profile():
    networks = {
        2030: _route_network(hp_source="source 2030", hp_efficiency=(2.0, 3.0)),
        2045: _route_network(hp_source="source 2045", hp_efficiency=(4.0, 5.0)),
    }

    for year, n in networks.items():
        periodize_shared_tes_operating_links(n, 15)
        add_build_year_to_new_assets(n, year)

    for year, source_prefix, expected_efficiency in [
        (2030, "source 2030", [2.0, 3.0]),
        (2045, "source 2045", [4.0, 5.0]),
    ]:
        n = networks[year]
        hp = f"layer heat pump-{year}"
        route = f"layered route-{year}"
        tank_route = f"shared tank route-{year}"
        pit_route = f"shared pit discharger-{year}"
        assert n.links.at[hp, "bus2"] == f"{source_prefix} source"
        assert n.links.at[hp, "bus3"] == f"{source_prefix} return"
        assert n.links_t.efficiency[hp].tolist() == expected_efficiency
        assert n.links_t.efficiency2[hp].tolist() == [0.5, 0.25]
        assert n.links_t.efficiency3[hp].tolist() == [-0.5, -0.25]
        assert n.links_t.p_min_pu[hp].tolist() == [-1.0, -0.5]
        assert n.links_t.p_max_pu[route].tolist() == [0.4, 0.6]
        assert n.links_t.p_max_pu[tank_route].tolist() == [0.7, 0.8]
        assert n.links.at[pit_route, "bus2"] == f"{source_prefix} source"
        assert n.links_t.efficiency[pit_route].tolist() == [0.8, 0.7]
        assert n.links_t.efficiency2[pit_route].tolist() == [0.2, 0.3]
        assert "layer heat pump" not in n.links.index
        assert "layer heat pump" not in n.links_t.efficiency.columns


def test_shared_layered_ptes_state_rejects_horizon_topology_change():
    previous = pypsa.Network()
    current = pypsa.Network()
    for n, lower_bus in [(previous, "lower 2030"), (current, "lower 2045")]:
        for bus in ["upper", lower_bus]:
            n.add("Bus", bus)
        n.add(
            "Store",
            "layer store",
            bus="upper",
            carrier="urban central water pits layer 0",
        )
        n.add(
            "Link",
            "interlayer route",
            bus0="upper",
            bus1=lower_bus,
            carrier="urban central water pits interlayer",
        )

    with pytest.raises(RuntimeError, match="topology changes"):
        validate_shared_layered_ptes_state(previous, current)


def _layer_store_network(*, e_nom=80.0, e_nom_extendable=False):
    n = pypsa.Network()
    n.add("Bus", "layer")
    n.add(
        "Store",
        "layer store",
        bus="layer",
        carrier="urban central water pits layer 0",
        e_nom=e_nom,
        e_nom_extendable=e_nom_extendable,
    )
    # Assign after construction so non-finite test values are not replaced by
    # PyPSA's component default during ``add``.
    n.stores.at["layer store", "e_nom"] = e_nom
    return n


def test_shared_layered_ptes_state_accepts_numerically_equal_finite_capacity():
    previous = _layer_store_network(e_nom=80.0)
    current = _layer_store_network(e_nom=80.00005)

    validate_shared_layered_ptes_state(previous, current)


def test_shared_layered_ptes_state_rejects_finite_layer_capacity_change():
    previous = _layer_store_network(e_nom=80.0)
    current = _layer_store_network(e_nom=120.0)

    with pytest.raises(RuntimeError, match="finite and identical"):
        validate_shared_layered_ptes_state(previous, current)


def test_shared_layered_ptes_state_rejects_finite_vs_extendable_layer():
    previous = _layer_store_network(e_nom=80.0)
    current = _layer_store_network(e_nom=0.0, e_nom_extendable=True)

    with pytest.raises(RuntimeError, match="e_nom_extendable must be identical"):
        validate_shared_layered_ptes_state(previous, current)


@pytest.mark.parametrize("capacity", [float("nan"), float("inf"), float("-inf")])
def test_shared_layered_ptes_state_rejects_nonfinite_fixed_capacity(capacity):
    previous = _layer_store_network(e_nom=80.0)
    current = _layer_store_network(e_nom=capacity)

    with pytest.raises(RuntimeError, match="finite and identical"):
        validate_shared_layered_ptes_state(previous, current)


def test_pf_heat_pump_refresh_leaves_period_local_layer_profiles_unchanged():
    n = pypsa.Network()
    n.set_snapshots([0, 1])
    n.set_investment_periods([2030, 2045])
    for bus in ["heat", "electricity", "source", "return"]:
        n.add("Bus", bus)
    for year, efficiency in [
        (2030, [2.0, 3.0, 8.0, 8.0]),
        (2045, [9.0, 9.0, 4.0, 5.0]),
    ]:
        n.add(
            "Link",
            f"layer heat pump-{year}",
            bus0="heat",
            bus1="electricity",
            bus2="source",
            bus3="return",
            carrier="urban central ptes layer 0 heat pump",
            build_year=year,
            lifetime=15,
        )
        n.links_t.efficiency[f"layer heat pump-{year}"] = efficiency
    # A paid dummy HP has no dynamic efficiency and must not enter the lookup.
    n.add(
        "Link",
        "dummy heat pump-2030",
        bus0="heat",
        bus1="electricity",
        carrier="urban central ptes heat pump",
        build_year=2030,
        lifetime=20,
    )
    layer_before = n.links_t.efficiency.copy()
    for year, efficiency, efficiency2, p_min_pu in [
        (2030, [2.0, 3.0, 8.0, 8.0], [0.5, 0.4, 0.1, 0.1], [-1, -1, 0, 0]),
        (2045, [9.0, 9.0, 4.0, 5.0], [0.2, 0.2, 0.7, 0.6], [0, 0, -1, -1]),
    ]:
        booster = f"simple ptes heat pump-{year}"
        n.add(
            "Link",
            booster,
            bus0="heat",
            bus1="electricity",
            bus2="source",
            carrier="urban central ptes heat pump",
            build_year=year,
            lifetime=20,
        )
        n.links_t.efficiency[booster] = efficiency
        n.links_t.efficiency2[booster] = efficiency2
        n.links_t.p_min_pu[booster] = p_min_pu

    update_heat_pump_efficiency(n, [2030, 2045])

    assert n.links_t.efficiency[layer_before.columns].equals(layer_before)
    for booster in ["simple ptes heat pump-2030", "simple ptes heat pump-2045"]:
        assert n.links_t.efficiency[booster].tolist() == [2.0, 3.0, 4.0, 5.0]
        assert n.links_t.efficiency2[booster].tolist() == [0.5, 0.4, 0.7, 0.6]
        assert n.links_t.p_min_pu[booster].tolist() == [-1, -1, -1, -1]


def test_pf_simple_ptes_store_uses_current_period_capacity_profile():
    n = pypsa.Network()
    n.set_snapshots([0, 1])
    n.set_investment_periods([2030, 2045])
    n.add("Bus", "pit")
    for year, profile in [
        (2030, [0.7, 0.8, 0.1, 0.1]),
        (2045, [0.2, 0.2, 0.9, 1.0]),
    ]:
        store = f"pit-{year}"
        n.add(
            "Store",
            store,
            bus="pit",
            carrier="urban central water pits",
            build_year=year,
            lifetime=30,
        )
        n.stores_t.e_max_pu[store] = profile

    update_ptes_capacity_profiles(n, [2030, 2045])

    for store in ["pit-2030", "pit-2045"]:
        assert n.stores_t.e_max_pu[store].tolist() == [0.7, 0.8, 0.9, 1.0]

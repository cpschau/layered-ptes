# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT

from types import SimpleNamespace

import pandas as pd
import pypsa
import pytest

import scripts.add_existing_baseyear as existing
from scripts.add_existing_baseyear import (
    add_power_capacities_installed_before_baseyear,
    align_existing_heating_capacities,
    existing_chp_capacity_thresholds,
    existing_chp_heat_bus,
    infer_powerplant_date_out,
    load_nuclear_p_max_pu,
    nuclear_p_max_pu_for_buses,
)
from scripts.definitions.heat_system import HeatSystem


def test_missing_explicit_district_heating_subnodes_are_zero_filled():
    columns = pd.MultiIndex.from_tuples(
        [(HeatSystem.URBAN_CENTRAL.value, "air heat pump")]
    )
    existing_capacities = pd.DataFrame([[3.0]], index=["DE2"], columns=columns)
    nodes = pd.Index(["DE2", "DE2 3 Berlin"])

    aligned = align_existing_heating_capacities(
        existing_capacities, nodes, HeatSystem.URBAN_CENTRAL
    )

    assert aligned.index.equals(nodes)
    assert aligned.loc["DE2", columns[0]] == pytest.approx(3.0)
    assert aligned.loc["DE2 3 Berlin", columns[0]] == pytest.approx(0.0)


def test_missing_decentral_heating_nodes_remain_an_error():
    columns = pd.MultiIndex.from_tuples(
        [(HeatSystem.RESIDENTIAL_RURAL.value, "air heat pump")]
    )
    existing_capacities = pd.DataFrame([[3.0]], index=["DE2"], columns=columns)

    with pytest.raises(KeyError, match="DE3"):
        align_existing_heating_capacities(
            existing_capacities,
            pd.Index(["DE2", "DE3"]),
            HeatSystem.RESIDENTIAL_RURAL,
        )


def test_existing_chp_without_residual_parent_heat_bus_becomes_power_only():
    n = pypsa.Network()
    n.add("Bus", "DE2 3")
    n.add("Bus", "DE2 3 Berlin urban central heat")

    assert existing_chp_heat_bus(n, "DE2 3 Berlin") == (
        "DE2 3 Berlin urban central heat"
    )
    assert existing_chp_heat_bus(n, "DE2 3") == ""


def test_existing_chp_uses_lower_threshold_only_with_district_heat_bus():
    n = pypsa.Network()
    n.add("Bus", "DE2 3 Berlin urban central heat")
    buses = pd.Index(["DE2 3 Berlin", "DE2 3"])

    thresholds = existing_chp_capacity_thresholds(n, buses, 10.0, 1.0)

    assert thresholds.loc["DE2 3 Berlin"] == pytest.approx(1.0)
    assert thresholds.loc["DE2 3"] == pytest.approx(10.0)


def test_nuclear_date_out_uses_ppm_lifetime_and_retrofit_year():
    powerplants = pd.DataFrame(
        {
            "Fueltype": ["nuclear", "nuclear", "nuclear", "coal"],
            "DateIn": [1980.0, 1980.0, 1980.0, 2000.0],
            "DateRetrofit": [pd.NA, 2000.0, 2000.0, pd.NA],
            "DateOut": [pd.NA, pd.NA, 2025.0, pd.NA],
        }
    )
    costs = pd.DataFrame({"lifetime": [40.0, 45.0]}, index=["nuclear", "coal"])

    date_out = infer_powerplant_date_out(powerplants, costs)

    assert date_out.tolist() == [2030.0, 2050.0, 2025.0, 2045.0]


def test_nuclear_availability_is_country_specific_and_matches_source():
    values = load_nuclear_p_max_pu("data/nuclear_p_max_pu.csv", 2013)
    assert values.loc["FR"] == pytest.approx(0.76)

    n = pypsa.Network()
    n.add("Bus", ["FR0", "ES0"], country=["FR", "ES"])

    availability = nuclear_p_max_pu_for_buses(n, pd.Index(["FR0", "ES0"]), values)

    assert availability.loc["FR0"] == pytest.approx(0.76)
    assert availability.loc["ES0"] == pytest.approx(0.845)


def test_retained_nuclear_link_preserves_source_availability(tmp_path, monkeypatch):
    powerplants = pd.DataFrame(
        {
            "Fueltype": ["Nuclear"],
            "Technology": ["Steam Turbine"],
            "Set": ["PP"],
            "DateIn": [1980.0],
            "DateRetrofit": [pd.NA],
            "DateOut": [pd.NA],
            "Capacity": [100.0],
            "bus": ["FR0"],
            "resource_class": [0],
        },
        index=["plant"],
    )
    powerplants_file = tmp_path / "powerplants.csv"
    powerplants.to_csv(powerplants_file)

    columns = [
        "lifetime",
        "efficiency",
        "VOM",
        "capital_cost",
        "investment",
        "CO2 intensity",
    ]
    costs = pd.DataFrame(0.0, index=["nuclear", "uranium"], columns=columns)
    costs.loc["nuclear", ["lifetime", "efficiency"]] = [40.0, 0.4]
    costs.loc["uranium", "CO2 intensity"] = 0.0

    n = pypsa.Network()
    n.add("Bus", "FR0", country="FR")
    n.add("Bus", "co2 atmosphere")
    monkeypatch.setattr(
        existing,
        "spatial",
        SimpleNamespace(
            uranium=SimpleNamespace(
                nodes=pd.Index(["EU uranium"]), locations=pd.Index(["EU"])
            )
        ),
    )
    monkeypatch.setattr(existing, "add_existing_renewables", lambda **kwargs: None)
    monkeypatch.setattr(existing, "add_chp_plants", lambda *args, **kwargs: None)

    add_power_capacities_installed_before_baseyear(
        n=n,
        costs=costs,
        grouping_years=[1900, 1980, 2030],
        baseyear=2030,
        powerplants_file=str(powerplants_file),
        custom_powerplants_file="",
        countries=["FR"],
        capacity_threshold=0.0,
        lifetime_values={},
        lifetime_gas_chp=30,
        renewable_carriers=[],
        options={"heating": False, "industry": True},
        nuclear_p_max_pu=pd.Series({"FR": 0.76}),
        solar_rooftop_ratio=0.0,
    )

    link = n.links.loc["FR0 nuclear-1980"]
    assert link.p_nom * link.efficiency == pytest.approx(100.0)
    assert link.p_max_pu == pytest.approx(0.76)

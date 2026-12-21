# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT

from pathlib import Path

import pandas as pd
import pypsa
import pytest
import xarray as xr
import yaml

import scripts.add_ptes as add_ptes_module
from scripts.add_ptes import (
    add_ptes,
    add_ptes_resistive_booster_routes,
    add_ptes_top_charging_heat_pump_route,
)
from scripts.build_tes_operations.ptes_approximator import PtesApproximator
from scripts.definitions.heat_system import HeatSystem
from scripts.definitions.tes_carrier import TesCarrier
from scripts.lib.tes_constraints import (
    add_ptes_top_charging_network_base_constraint,
)

COP_APPROXIMATION_PARAMS = {
    "refrigerant": "ammonia",
    "heat_exchanger_pinch_point_temperature_difference": 5.0,
    "isentropic_compressor_efficiency": 0.8,
    "heat_loss": 0.0,
    "min_delta_t_lift": 10.0,
}


def _options(**overrides):
    options = {
        "temperature_dependent_capacity": False,
        "discharge_boosting": True,
        "top_temperature": 90.0,
        "bottom_temperature": 35.0,
        "design_top_temperature": 90.0,
        "design_bottom_temperature": 35.0,
        "layered": {"layer_temperatures": [90.0]},
    }
    options.update(overrides)
    return options


def _component_options(layer_temperatures, booster_capital_cost=None, **ptes_overrides):
    ptes = _options(
        layered={"layer_temperatures": layer_temperatures},
        booster_capital_cost=booster_capital_cost,
        **{"discharge_resistive_boosting": False, **ptes_overrides},
    )
    return {
        "district_heating": {"ptes": {"enable": True, **ptes}},
        "resistive_heaters": True,
    }


def _costs():
    return pd.DataFrame.from_dict(
        {
            "central water pit storage": {
                "energy to power ratio": 22.5,
                "Top storage temperature": 90.0,
                "Bottom storage temperature": 40.0,
                "capital_cost": 2.0,
                "investment": 60.0,
                "standing_losses": 0.078,
                "lifetime": 40.0,
            },
            "central water pit charger": {
                "efficiency": 0.98,
                "marginal_cost": 0.01,
            },
            "central water pit discharger": {
                "efficiency": 0.97,
                "marginal_cost": 0.02,
            },
            "central excess-heat-sourced heat pump": {
                "capital_cost": 5.0,
                "investment": 100.0,
                "lifetime": 25.0,
            },
        },
        orient="index",
    )


def _network_and_dataset(layer_temperatures, **ptes_overrides):
    snapshots = pd.date_range("2030-01-01", periods=2, freq="h")
    node = "DE0"
    n = pypsa.Network()
    n.set_snapshots(snapshots)
    n.add("Bus", node)
    n.add("Bus", f"{node} urban central heat")
    temperature = xr.DataArray(
        [[85.0], [95.0]],
        dims=("time", "name"),
        coords={"time": snapshots, "name": [node]},
    )
    return_temperature = (
        xr.DataArray([50.0], dims="name", coords={"name": [node]})
        if len(layer_temperatures) >= 3
        else xr.full_like(temperature, 50.0)
    )
    ptes_options = _options(
        layered={"layer_temperatures": layer_temperatures}, **ptes_overrides
    )
    ptes = PtesApproximator(
        forward_temperature=temperature,
        return_temperature=return_temperature,
        layer_temperatures=layer_temperatures,
        top_temperature=ptes_options["top_temperature"],
        bottom_temperature=ptes_options["bottom_temperature"],
        design_top_temperature=ptes_options["design_top_temperature"],
        design_bottom_temperature=ptes_options["design_bottom_temperature"],
        design_standing_losses=0.0,
        cop_approximation_params=COP_APPROXIMATION_PARAMS,
        booster_source_dt=6.0,
        temperature_dependent_capacity=ptes_options["temperature_dependent_capacity"],
        discharge_boosting=ptes_options["discharge_boosting"],
        top_temperature_charging=ptes_options.get("top_temperature_charging", False),
        booster_min_lift=ptes_options.get("booster_min_lift", False),
    )
    return n, ptes.to_dataset()


def _add_test_ptes(
    monkeypatch,
    layer_temperatures,
    booster_capital_cost=None,
    potential=1_000.0,
    **ptes_overrides,
):
    n, dataset = _network_and_dataset(layer_temperatures, **ptes_overrides)
    monkeypatch.setattr(add_ptes_module.xr, "open_dataset", lambda _: dataset)
    add_ptes(
        n=n,
        costs=_costs(),
        operations_file="unused.nc",
        volume_potentials=pd.Series({"DE0": potential}),
        heat_system=HeatSystem.URBAN_CENTRAL,
        heat_nodes=pd.Index(["DE0"]),
        parent_of_subnode=pd.Series({"DE0": "DE0"}),
        options=_component_options(
            layer_temperatures, booster_capital_cost, **ptes_overrides
        ),
        overdim_factor=1.2,
    )
    return n


def test_enabled_ptes_requires_operations_dataset():
    n, _ = _network_and_dataset([90.0])

    with pytest.raises(ValueError, match="build_ptes_operations"):
        add_ptes(
            n=n,
            costs=_costs(),
            operations_file=None,
            volume_potentials=pd.Series({"DE0": 1_000.0}),
            heat_system=HeatSystem.URBAN_CENTRAL,
            heat_nodes=pd.Index(["DE0"]),
            parent_of_subnode=pd.Series({"DE0": "DE0"}),
            options=_component_options([90.0]),
            overdim_factor=1.2,
        )


def test_add_ptes_builds_simple_bundle_with_configured_booster_cost(monkeypatch):
    n = _add_test_ptes(monkeypatch, [90.0], booster_capital_cost=7.0)

    store = n.stores.loc["DE0 urban central water pits"]
    booster = n.links.loc["DE0 urban central ptes heat pump"]
    # Energy ceiling = physical volume potential (m3) x volume->energy factor.
    assert store.e_nom_max == pytest.approx(1_000.0 * store.nominal_m3_to_mwh)
    assert store.capital_cost == pytest.approx(2.0 * 50.0 / 55.0)
    assert store.nominal_m3_to_mwh == pytest.approx(1000 * 4184 / 3.6e9 * 55.0)
    assert booster.bus1 == "DE0"
    assert booster.capital_cost == pytest.approx(7.0 * 1.2)
    assert booster.onight_cost == pytest.approx(100.0 * 1.2)
    assert booster.lifetime == 25.0
    assert store["energy to power ratio"] == pytest.approx(22.5)
    discharger = "DE0 urban central water pits discharger"
    _, dataset = _network_and_dataset([90.0])
    direct_fraction = dataset["simple_discharger_direct_efficiency"].to_pandas()["DE0"]
    hp_fraction = dataset["simple_discharger_hp_efficiency"].to_pandas()["DE0"]
    assert n.links.at[discharger, "efficiency"] == pytest.approx(0.97)
    assert n.links_t.efficiency[discharger].to_numpy() == pytest.approx(
        0.97 * direct_fraction.to_numpy()
    )
    assert n.links_t.efficiency2[discharger].to_numpy() == pytest.approx(
        hp_fraction.to_numpy()
    )
    routes = n.links.index[
        n.links.carrier.str.contains("water pits (?:charger|discharger)", regex=True)
    ]
    assert n.links.loc[routes, "lifetime"].eq(float("inf")).all()
    assert n.links.loc[routes, "capital_cost"].eq(0.0).all()
    assert set(n.links.index) == {
        "DE0 urban central water pits charger",
        "DE0 urban central water pits discharger",
        "DE0 urban central ptes heat pump",
    }


def test_disabled_discharge_boosting_omits_the_simple_booster(monkeypatch):
    n = _add_test_ptes(monkeypatch, [90.0], discharge_boosting=False)

    assert set(n.links.index) == {
        "DE0 urban central water pits charger",
        "DE0 urban central water pits discharger",
    }
    assert not n.buses.index.str.endswith("ptes hp input").any()
    discharger = "DE0 urban central water pits discharger"
    assert n.links.at[discharger, "bus2"] == ""
    assert n.links.at[discharger, "efficiency"] == pytest.approx(0.97)
    assert discharger not in n.links_t.efficiency


@pytest.mark.parametrize("layer_temperatures", [[90.0], [90.0, 60.0, 35.0]])
def test_paid_ptes_standing_loss_defaults_to_the_cost_database(
    monkeypatch, layer_temperatures
):
    n = _add_test_ptes(monkeypatch, layer_temperatures)

    store = n.stores.loc["DE0 urban central water pits"]
    assert store.standing_loss == pytest.approx(0.078 / 100)


@pytest.mark.parametrize("layer_temperatures", [[90.0], [90.0, 60.0, 35.0]])
def test_paid_ptes_standing_loss_takes_the_configured_rate(
    monkeypatch, layer_temperatures
):
    n = _add_test_ptes(
        monkeypatch,
        layer_temperatures,
        standing_loss_per_hour=7.58e-5,
        standing_loss_reference_temperature=34.0,
    )

    # Both stores carry the unweighted rate: the layered weights live in the
    # interlayer constraint, and the simple store loses the rate on its whole
    # booked energy.
    store = n.stores.loc["DE0 urban central water pits"]
    assert store.standing_loss == pytest.approx(7.58e-5)


@pytest.mark.parametrize("standing_loss_reference_temperature", [None, 34.0, 45.0])
def test_simple_ptes_standing_loss_uses_the_full_rate(
    monkeypatch, standing_loss_reference_temperature
):
    n = _add_test_ptes(
        monkeypatch,
        [90.0],
        standing_loss_per_hour=7.58e-5,
        standing_loss_reference_temperature=standing_loss_reference_temperature,
    )

    # The reference temperature affects the layered model only; the simple
    # store loses the rate on its entire booked energy content.
    store = n.stores.loc["DE0 urban central water pits"]
    assert store.standing_loss == pytest.approx(7.58e-5)


def test_temperature_dependent_ptes_costs_its_design_spread(monkeypatch):
    n = _add_test_ptes(
        monkeypatch,
        [90.0],
        temperature_dependent_capacity=True,
        design_top_temperature=95.0,
        design_bottom_temperature=35.0,
    )

    store = n.stores.loc["DE0 urban central water pits"]
    assert store.e_nom_max == pytest.approx(1_000.0 * store.nominal_m3_to_mwh)
    assert store.e_max_pu == pytest.approx(55.0 / 60.0)
    assert store.capital_cost == pytest.approx(2.0 * 50.0 / 60.0)
    # Total CAPEX to fill the volume potential is invariant to the model
    # spread: volume x rho*c_p x dT_database x cost_per_MWh (dT_eff cancels).
    assert store.e_nom_max * store.capital_cost == pytest.approx(
        1_000.0 * (1000 * 4184 / 3.6e9) * 50.0 * 2.0
    )


def test_add_ptes_builds_layered_bundle_and_costs_only_dummy_booster(monkeypatch):
    n = _add_test_ptes(monkeypatch, [90.0, 60.0, 35.0])
    _, dataset = _network_and_dataset([90.0, 60.0, 35.0])

    aggregate = n.stores.loc["DE0 urban central water pits"]
    dummy_booster = n.links.loc["DE0 urban central ptes heat pump"]
    layer_boosters = n.links.index[
        n.links.index.str.match(r"DE0 urban central ptes layer \d heat pump")
    ]
    layer_stores = n.stores.index[
        n.stores.index.str.match(r"DE0 urban central water pits layer \d$")
    ]
    route_links = n.links.index[
        n.links.carrier.astype(str).str.match(
            r"urban central water pits (?:charger|discharger) layer \d+$"
        )
    ]
    assert len(layer_stores) == 3
    assert len(layer_boosters) == 2
    assert aggregate.e_nom_max == pytest.approx(1_000.0 * aggregate.nominal_m3_to_mwh)
    assert aggregate.nominal_m3_to_mwh == pytest.approx(
        float(dataset["nominal_m3_to_mwh"].item())
    )
    full_volume = aggregate.e_nom_max / float(dataset["nominal_m3_to_mwh"].item())
    assert not n.stores.loc[layer_stores, "e_nom_extendable"].any()
    assert n.stores.loc[layer_stores, "e_nom"].to_numpy() == pytest.approx(
        [full_volume] * len(layer_stores)
    )
    assert n.stores.loc[layer_stores, "e_nom"].sum() == pytest.approx(
        len(layer_stores) * full_volume
    )
    n.optimize.create_model(include_objective_constant=False)
    nominal_store_dim = n.model["Store-e_nom"].dims[0]
    assert set(layer_stores).isdisjoint(
        n.model["Store-e_nom"].indexes[nominal_store_dim]
    )
    assert aggregate["energy to power ratio"] == pytest.approx(22.5)
    assert (n.links.loc[route_links, "build_year"] == 0).all()
    assert n.links.loc[route_links, "lifetime"].eq(float("inf")).all()
    assert dummy_booster.capital_cost == pytest.approx(5.0 * 1.2)
    assert dummy_booster.onight_cost == pytest.approx(100.0 * 1.2)
    assert (n.links.loc[layer_boosters, "capital_cost"] == 0.0).all()


T110_LAYERS = [90.0, 83.0, 59.0, 34.0, 10.0]


def test_layered_discharger_boosts_all_volume_by_default(monkeypatch):
    n = _add_test_ptes(monkeypatch, T110_LAYERS)

    discharger = "DE0 urban central water pits discharger layer 0"
    assert n.links_t.efficiency3[discharger].tolist() == [0.0, 1.0]
    assert n.links_t.efficiency2[discharger].tolist() == [1.0, 0.0]


@pytest.mark.parametrize("layer", [0, 1])
def test_min_lift_discharger_books_the_lift_with_the_discharger_efficiency(
    monkeypatch, layer
):
    """Forward 85/95 degC, return on the 59 degC layer, discharger efficiency 0.97."""
    n = _add_test_ptes(monkeypatch, T110_LAYERS, booster_min_lift=True)
    _, dataset = _network_and_dataset(T110_LAYERS, booster_min_lift=True)
    discharger = f"DE0 urban central water pits discharger layer {layer}"
    booster = f"DE0 urban central ptes layer {layer} heat pump"
    t = n.links_t

    direct = n.links.at[discharger, "efficiency"]
    returned = t.efficiency2[discharger].to_numpy()
    boosted = t.efficiency3[discharger].to_numpy()
    booster_heat = boosted / t.efficiency2[booster].to_numpy()
    electricity = booster_heat * t.efficiency[booster].to_numpy()
    forward = pd.Series([85.0, 95.0])
    lift = (forward - T110_LAYERS[layer]).clip(lower=0.0)

    assert returned + boosted == pytest.approx(1.0)
    assert booster_heat / (direct + booster_heat) == pytest.approx(
        (lift / (forward - 59.0)).to_numpy()
    )
    e = dataset["m3_to_mwh"].to_numpy()
    ret = int(dataset["preheater_return_layer"].sel(layer=layer, name="DE0"))
    dep = int(dataset["hp_return_layer"].sel(layer=layer, name="DE0"))
    debit = e[layer] - returned * e[ret] - boosted * e[dep]
    assert debit == pytest.approx(direct / 0.97 + booster_heat - electricity)


def test_min_lift_unstratified_booster_lifts_the_direct_heat(monkeypatch):
    """Forward 85/95 degC against the 90 degC top and a 50 degC return."""
    n = _add_test_ptes(monkeypatch, [90.0], booster_min_lift=True)
    discharger = "DE0 urban central water pits discharger"
    t = n.links_t

    direct = t.efficiency[discharger].to_numpy() / 0.97
    evaporator = t.efficiency2[discharger].to_numpy()
    booster_input = t.efficiency2["DE0 urban central ptes heat pump"].to_numpy()

    assert direct + evaporator == pytest.approx(1.0)
    assert evaporator / booster_input / direct == pytest.approx([0.0, 5.0 / 40.0])


@pytest.mark.parametrize("layer_temperatures", [[90.0], T110_LAYERS])
def test_min_lift_booster_rejects_resistive_boosting(monkeypatch, layer_temperatures):
    with pytest.raises(ValueError, match="booster_min_lift requires booster heat"):
        _add_test_ptes(
            monkeypatch,
            layer_temperatures,
            booster_min_lift=True,
            discharge_resistive_boosting=True,
        )


def _configured_unit_volume_m3() -> float:
    """Volume of one reference PTES unit as the shipped configuration sets it."""
    config = yaml.safe_load(
        (Path(__file__).parents[1] / "config" / "config.default.yaml").read_text()
    )
    limit = config["sector"]["district_heating"]["ptes"]["potential_limit"]
    return float(limit["unit_volume_m3"])


def test_dea_reference_unit_reproduces_the_legacy_energy_anchor(monkeypatch):
    """
    One reference plot at the DEA spread holds the DEA reference energy.

    At the DEA 55 K spread one reference unit holds 4500 MWh. The volume-based
    limit must reproduce that, so the configured unit volume stays tied to the
    same reference unit.
    """
    n = _add_test_ptes(
        monkeypatch, [90.0, 60.0, 35.0], potential=_configured_unit_volume_m3()
    )
    store = n.stores.loc["DE0 urban central water pits"]

    # 70,000 m3 is the rounded DEA unit; 70,398 m3 would give exactly 4500 MWh.
    assert store.e_nom_max == pytest.approx(4_500.0, rel=0.006)


def test_every_ptes_variant_realises_one_eur_per_m3(monkeypatch):
    """
    The same volume costs the same EUR/m3 in every PTES representation.

    Single-volume PTES (the temperature-blind battery control uses the same
    energy path) is designed at 55 K here, the layered variant at 80 K. The
    EUR/MWh is rescaled by dT_database/dT_eff, so the realised EUR/m3 is one
    number, while the MWh ceiling follows each representation's design spread.
    """
    single = _add_test_ptes(monkeypatch, [90.0], potential=1_000.0)
    layered = _add_test_ptes(monkeypatch, [90.0, 50.0, 10.0], potential=1_000.0)
    single_store = single.stores.loc["DE0 urban central water pits"]
    layered_store = layered.stores.loc["DE0 urban central water pits"]

    rho_cp = 1000 * 4184 / 3.6e9  # MWh per m3 and kelvin
    eur_per_m3_a = 2.0 * rho_cp * 50.0  # capital_cost x rho c_p x dT_database
    for store in (single_store, layered_store):
        assert store.capital_cost * store.nominal_m3_to_mwh == pytest.approx(
            eur_per_m3_a
        )

    assert layered_store.e_nom_max / single_store.e_nom_max == pytest.approx(
        80.0 / 55.0
    )


def test_volume_potential_energy_ceiling_scales_with_spread(monkeypatch):
    # The site limit is a physical volume: a colder bottom widens the spread,
    # so the same volume holds proportionally MORE energy and the ceiling must
    # rise (guards the regression where a 10 degC bottom shrank the ceiling).
    warm = _add_test_ptes(monkeypatch, [90.0, 60.0, 35.0], potential=1_000.0)
    cold = _add_test_ptes(monkeypatch, [90.0, 50.0, 10.0], potential=1_000.0)
    warm_store = warm.stores.loc["DE0 urban central water pits"]
    cold_store = cold.stores.loc["DE0 urban central water pits"]

    assert warm_store.e_nom_max == pytest.approx(1_000.0 * warm_store.nominal_m3_to_mwh)
    assert cold_store.e_nom_max == pytest.approx(1_000.0 * cold_store.nominal_m3_to_mwh)
    # Spread widens 55 K -> 80 K, so the energy ceiling scales 80 / 55.
    assert cold_store.e_nom_max / warm_store.e_nom_max == pytest.approx(80.0 / 55.0)


def test_top_temperature_charging_is_top_only_and_always_available(monkeypatch):
    n = _add_test_ptes(
        monkeypatch,
        [90.0, 60.0, 35.0],
        top_temperature_charging=True,
    )
    top_heat_bus = f"DE0 {TesCarrier.PTES_TOP_CHARGING_HEAT}"
    sc = n.links.index[n.links.bus0.eq(top_heat_bus)]

    assert set(sc) == {
        "DE0 urban central water pits top charger from layer 1",
        "DE0 urban central water pits top charger from layer 2",
    }
    assert n.links.loc[sc, "carrier"].eq(TesCarrier.ptes_layer_charger(0)).all()
    assert n.links.loc[sc, "bus1"].eq("DE0 urban central water pits layer 0").all()
    assert n.links.loc[sc, "p_max_pu"].eq(1.0).all()
    assert (n.links.loc[sc, "efficiency2"] == -n.links.loc[sc, "efficiency"]).all()
    assert n.generators.empty

    free_link = f"DE0 {TesCarrier.PTES_NETWORK_BASE}"
    assert n.links.at[free_link, "bus0"] == "DE0 urban central heat"
    assert n.links.at[free_link, "bus1"] == top_heat_bus

    ordinary_top = n.links.index[
        n.links.bus0.eq("DE0 urban central heat")
        & n.links.carrier.eq(TesCarrier.ptes_layer_charger(0))
    ]
    ordinary_middle = n.links.index[
        n.links.bus0.eq("DE0 urban central heat")
        & n.links.carrier.eq(TesCarrier.ptes_layer_charger(1))
    ]
    assert not ordinary_top.empty and not ordinary_middle.empty
    assert n.links_t.p_max_pu.loc[:, ordinary_top].to_numpy().tolist() == [
        [0.0] * len(ordinary_top),
        [1.0] * len(ordinary_top),
    ]
    assert n.links_t.p_max_pu.loc[:, ordinary_middle].to_numpy().tolist() == [
        [1.0] * len(ordinary_middle),
        [0.0] * len(ordinary_middle),
    ]


def test_top_charging_ashp_route_is_available_for_all_valid_cop_hours():
    n = pypsa.Network()
    snapshots = pd.date_range("2030-01-01", periods=2, freq="h")
    n.set_snapshots(snapshots)
    n.add("Bus", ["DE0", f"DE0 {TesCarrier.PTES_TOP_CHARGING_HEAT}"])
    cop = pd.DataFrame({"DE0": [3.0, 4.0]}, index=snapshots)

    add_ptes_top_charging_heat_pump_route(
        n,
        pd.Index(["DE0"]),
        pd.Series({"DE0": "DE0"}),
        cop,
    )

    route = f"DE0 {TesCarrier.PTES_TOP_CHARGING_ASHP}"
    assert n.links.at[route, "bus0"] == f"DE0 {TesCarrier.PTES_TOP_CHARGING_HEAT}"
    assert n.links_t.p_min_pu[route].tolist() == [-1.0, -1.0]
    assert n.links_t.efficiency[route].tolist() == pytest.approx([1 / 3, 1 / 4])


def test_top_charging_ashp_route_rejects_missing_cop_cells():
    n = pypsa.Network()
    n.set_snapshots([0, 1])
    n.add("Bus", ["DE0", f"DE0 {TesCarrier.PTES_TOP_CHARGING_HEAT}"])

    with pytest.raises(ValueError, match="cover every heat node and snapshot"):
        add_ptes_top_charging_heat_pump_route(
            n,
            pd.Index(["DE0"]),
            pd.Series({"DE0": "DE0"}),
            pd.DataFrame({"DE0": [3.0]}, index=[0]),
        )


def test_unlimited_layered_ptes_defers_virtual_capacity_to_paid_envelope(monkeypatch):
    n = _add_test_ptes(
        monkeypatch,
        [90.0, 60.0, 35.0],
        potential=float("inf"),
    )
    layer_stores = n.stores.index[
        n.stores.carrier.astype(str).str.match(r"urban central water pits layer \d+$")
    ]

    assert n.stores.at["DE0 urban central water pits", "e_nom_max"] == float("inf")
    assert n.stores.loc[layer_stores, "e_nom_extendable"].all()
    assert n.stores.loc[layer_stores, "e_nom"].eq(0.0).all()


def test_paid_ptes_energy_density_survives_netcdf(tmp_path):
    n = pypsa.Network()
    n.add("Bus", "DE0 urban central water pits")
    n.add(
        "Store",
        "DE0 urban central water pits",
        bus="DE0 urban central water pits",
        carrier="urban central water pits",
    )
    n.stores.loc["DE0 urban central water pits", "nominal_m3_to_mwh"] = 0.0639
    path = tmp_path / "ptes.nc"

    n.export_to_netcdf(path)
    restored = pypsa.Network(path)

    assert restored.stores.at[
        "DE0 urban central water pits", "nominal_m3_to_mwh"
    ] == pytest.approx(0.0639)


def test_add_ptes_resistive_booster_routes_preserve_one_paid_heater_bus():
    n = pypsa.Network()
    nodes = pd.Index(["DE0"])
    n.add("Bus", "DE0 urban central heat")
    n.add("Bus", "DE0 urban central ptes boost demand")

    output_bus = add_ptes_resistive_booster_routes(
        n,
        HeatSystem.URBAN_CENTRAL,
        nodes,
        {"enable": True, "discharge_resistive_boosting": True},
    )

    assert output_bus.tolist() == ["DE0 urban central resistive heat"]
    assert set(n.links.index) == {
        "DE0 urban central resistive heater stand-alone",
        "DE0 urban central water pits resistive booster",
    }
    assert (
        n.links.at["DE0 urban central water pits resistive booster", "efficiency2"]
        == -1.0
    )


def test_top_temperature_charging_reuses_resistive_heater_output_bus():
    n = pypsa.Network()
    nodes = pd.Index(["DE0"])
    n.add("Bus", "DE0 urban central heat")
    n.add("Bus", f"DE0 {TesCarrier.PTES_TOP_CHARGING_HEAT}")

    output_bus = add_ptes_resistive_booster_routes(
        n,
        HeatSystem.URBAN_CENTRAL,
        nodes,
        {
            "enable": True,
            "discharge_resistive_boosting": False,
            "top_temperature_charging": True,
        },
    )

    assert output_bus.tolist() == ["DE0 urban central resistive heat"]
    assert set(n.links.index) == {
        "DE0 urban central resistive heater stand-alone",
        f"DE0 {TesCarrier.PTES_TOP_CHARGING_RESISTIVE}",
    }
    assert (
        n.links.at[f"DE0 {TesCarrier.PTES_TOP_CHARGING_RESISTIVE}", "bus0"]
        == output_bus[0]
    )
    assert not n.links.index.str.contains("booster|vent", case=False).any()


def _nominal_temperature_spread(dataset):
    rho_cp = float(dataset.attrs["rho"]) * float(dataset.attrs["c_p"])
    return float(dataset["nominal_m3_to_mwh"].item()) / rho_cp


@pytest.mark.parametrize(
    ("top", "bottom"),
    [("forward", 35.0), (90.0, "return"), ("forward", "return")],
)
def test_dynamic_energy_only_ptes_uses_design_spread(top, bottom):
    _, dataset = _network_and_dataset(
        [90.0], top_temperature=top, bottom_temperature=bottom
    )

    assert _nominal_temperature_spread(dataset) == pytest.approx(55.0)


def test_static_energy_only_ptes_uses_operating_spread():
    _, dataset = _network_and_dataset(
        [90.0], top_temperature=85.0, bottom_temperature=40.0
    )

    assert _nominal_temperature_spread(dataset) == pytest.approx(45.0)


def test_temperature_dependent_ptes_uses_design_spread():
    _, dataset = _network_and_dataset(
        [90.0],
        temperature_dependent_capacity=True,
        design_top_temperature=95.0,
        design_bottom_temperature=35.0,
    )

    assert _nominal_temperature_spread(dataset) == pytest.approx(60.0)


def test_layered_ptes_uses_layer_range():
    _, dataset = _network_and_dataset([90.0, 60.0, 35.0])

    assert _nominal_temperature_spread(dataset) == pytest.approx(55.0)


def test_nonpositive_design_spread_is_rejected():
    with pytest.raises(ValueError, match="finite and positive"):
        _network_and_dataset(
            [90.0],
            top_temperature="forward",
            design_top_temperature=35.0,
            design_bottom_temperature=35.0,
        )


def test_top_charging_booster_routes_lift_middle_layers_onto_the_top_bus(monkeypatch):
    n = _add_test_ptes(
        monkeypatch,
        [90.0, 70.0, 50.0, 30.0, 10.0],
        top_temperature_charging=True,
        top_charging_booster=True,
    )
    _, dataset = _network_and_dataset([90.0, 70.0, 50.0, 30.0, 10.0])
    top_heat_bus = f"DE0 {TesCarrier.PTES_TOP_CHARGING_HEAT}"
    routes = n.links.index[
        n.links.carrier.astype(str).str.endswith(" top charging heat pump")
    ]

    # One route per middle layer: the top layer has no lift, the bottom layer
    # is never discharged.
    assert set(routes) == {
        f"DE0 urban central ptes layer {layer} top charging heat pump"
        for layer in (1, 2, 3)
    }
    assert n.links.loc[routes, "bus0"].eq(top_heat_bus).all()
    assert n.links.loc[routes, "bus1"].eq("DE0").all()
    assert n.links.loc[routes, "capital_cost"].eq(0.0).all()
    assert n.links.loc[routes, "p_max_pu"].eq(0.0).all()
    assert (
        n.links.loc[routes, "carrier"]
        .str.match(TesCarrier.ptes_layer_heat_pump_pattern())
        .all()
    )
    for layer in (1, 2, 3):
        route = f"DE0 urban central ptes layer {layer} top charging heat pump"
        booster = f"DE0 urban central ptes layer {layer} heat pump"
        assert n.links.at[route, "bus2"] == n.links.at[booster, "bus2"]
        assert n.links.at[route, "bus3"] == n.links.at[booster, "bus3"]
        volume = dataset["top_charging_booster_volume_efficiency"].sel(
            layer=layer, name="DE0"
        )
        assert n.links_t.efficiency2[route].to_numpy() == pytest.approx(volume.values)
        assert n.links_t.efficiency3[route].to_numpy() == pytest.approx(-volume.values)
        assert n.links_t.p_min_pu[route].to_numpy() == pytest.approx([-1.0, -1.0])

    without = _add_test_ptes(
        monkeypatch, [90.0, 70.0, 50.0, 30.0, 10.0], top_temperature_charging=True
    )
    assert (
        not without.links.carrier.astype(str)
        .str.endswith(" top charging heat pump")
        .any()
    )


def test_top_charging_booster_requires_the_top_charging_bus(monkeypatch):
    with pytest.raises(ValueError, match="top_charging_booster"):
        _add_test_ptes(monkeypatch, [90.0, 60.0, 35.0], top_charging_booster=True)


def test_simple_top_temperature_charging_routes_the_charge_through_the_top_bus(
    monkeypatch,
):
    n = _add_test_ptes(monkeypatch, [90.0], top_temperature_charging=True)
    top_heat_bus = f"DE0 {TesCarrier.PTES_TOP_CHARGING_HEAT}"
    charger = "DE0 urban central water pits charger"
    free_link = f"DE0 {TesCarrier.PTES_NETWORK_BASE}"
    store_bus = "DE0 urban central water pits"

    assert top_heat_bus in n.buses.index
    assert n.links.at[charger, "bus0"] == top_heat_bus
    assert n.links.at[charger, "bus1"] == store_bus
    assert n.links.at[free_link, "bus0"] == "DE0 urban central heat"
    assert n.links.at[free_link, "bus1"] == top_heat_bus
    assert n.links.at[free_link, "efficiency"] == 1.0
    assert n.links.at[free_link, "capital_cost"] == 0.0
    assert n.links.at[free_link, "marginal_cost"] == 0.0
    assert n.links.at[free_link, "lifetime"] == float("inf")
    assert bool(n.links.at[free_link, "p_nom_extendable"])
    # Network heat reaches the store only through the capped free link.
    assert n.links.index[
        n.links.bus0.eq("DE0 urban central heat") & n.links.bus1.eq(store_bus)
    ].empty


def test_simple_top_charging_pools_both_paid_routes_on_the_shared_bus(monkeypatch):
    n = _add_test_ptes(monkeypatch, [90.0], top_temperature_charging=True)
    top_heat_bus = f"DE0 {TesCarrier.PTES_TOP_CHARGING_HEAT}"
    add_ptes_resistive_booster_routes(
        n,
        HeatSystem.URBAN_CENTRAL,
        pd.Index(["DE0"]),
        {
            "enable": True,
            "discharge_resistive_boosting": False,
            "top_temperature_charging": True,
        },
    )
    add_ptes_top_charging_heat_pump_route(
        n,
        pd.Index(["DE0"]),
        pd.Series({"DE0": "DE0"}),
        pd.DataFrame({"DE0": [3.0, 4.0]}, index=n.snapshots),
    )

    # The air heat pump is a reversed link (p <= 0), so it injects into the
    # charging bus although the bus is its bus0.
    assert set(n.links.index[n.links.bus1.eq(top_heat_bus)]) == {
        f"DE0 {TesCarrier.PTES_NETWORK_BASE}",
        f"DE0 {TesCarrier.PTES_TOP_CHARGING_RESISTIVE}",
    }
    assert set(n.links.index[n.links.bus0.eq(top_heat_bus)]) == {
        "DE0 urban central water pits charger",
        f"DE0 {TesCarrier.PTES_TOP_CHARGING_ASHP}",
    }


def test_simple_ptes_without_top_charging_keeps_the_network_charger(monkeypatch):
    n = _add_test_ptes(monkeypatch, [90.0])
    new_carriers = {
        str(TesCarrier.PTES_NETWORK_BASE),
        str(TesCarrier.PTES_TOP_CHARGING_HEAT),
    }

    assert (
        n.links.at["DE0 urban central water pits charger", "bus0"]
        == "DE0 urban central heat"
    )
    assert not n.links.carrier.astype(str).isin(new_carriers).any()
    assert not n.buses.carrier.astype(str).isin(new_carriers).any()


def test_network_base_cap_pairs_each_top_charger_with_its_own_source_layer(
    monkeypatch,
):
    """The wiring and the constraint agree on node, bus and layer names."""
    layers = [90.0, 68.0, 48.0, 29.0, 10.0]
    n = _add_test_ptes(monkeypatch, layers, top_temperature_charging=True)
    _, dataset = _network_and_dataset(layers, top_temperature_charging=True)
    n.optimize.create_model()

    add_ptes_top_charging_network_base_constraint(n, dataset)

    constraint = n.model.constraints["ptes_top_charging_network_base"]
    dispatch = n.model["Link-p"]
    share = dataset["top_charging_network_share"]
    for snapshot in n.snapshots:
        for source in range(1, len(layers)):
            charger = f"DE0 urban central water pits top charger from layer {source}"
            expected = -float(share.sel(name="DE0", layer_source=source, time=snapshot))
            assert _constraint_coefficient(
                constraint, dispatch, charger, snapshot
            ) == pytest.approx(expected)
        assert _constraint_coefficient(
            constraint, dispatch, f"DE0 {TesCarrier.PTES_NETWORK_BASE}", snapshot
        ) == pytest.approx(1.0)


def _constraint_coefficient(constraint, variable, name, snapshot):
    """Read one model-variable coefficient from one snapshot constraint."""
    labels = variable.labels
    labels = labels.sel(name=name) if "name" in labels.dims else labels.loc[name]
    if "snapshot" in labels.dims:
        labels = labels.sel(snapshot=snapshot)
    lhs = constraint.sel(snapshot=snapshot).lhs
    return float(lhs.coeffs.values[lhs.vars.values == labels.item()].sum())

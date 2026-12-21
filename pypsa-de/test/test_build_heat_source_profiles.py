from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from scripts.build_heat_source_profiles import run
from scripts.build_heat_source_profiles.run import (
    expand_heat_sources_for_ptes_layers,
    get_boosting_profile,
    get_central_heating_cop,
    get_ptes_top_charging_cop,
    resolve_heat_source_cooling,
)
from scripts.definitions.heat_source import HeatSource
from scripts.definitions.tes_carrier import TesCarrier

COP_PARAMS = {
    "refrigerant": "ammonia",
    "heat_exchanger_pinch_point_temperature_difference": 5.0,
    "isentropic_compressor_efficiency": 0.8,
    "heat_loss": 0.0,
    "min_delta_t_lift": 10.0,
}


def test_ptes_top_charging_cop_boosts_from_the_forward_temperature():
    air = xr.DataArray([5.0] * 4, dims="time")
    return_temperature = xr.DataArray([55.0] * 4, dims="time")
    forward = xr.DataArray([75.0, 55.0, 95.0, 85.0], dims="time")
    cooling = xr.DataArray([6.0] * 4, dims="time")

    full_lift_cop = get_central_heating_cop(
        source_inlet_temperature_celsius=air,
        source_outlet_temperature_celsius=air - cooling,
        sink_inlet_temperature_celsius=return_temperature,
        sink_outlet_temperature_celsius=xr.full_like(return_temperature, 90.0),
        cop_params=COP_PARAMS,
    )
    boost_cop = get_ptes_top_charging_cop(
        air_temperature=air,
        return_temperature=return_temperature,
        forward_temperature=forward,
        heat_pump_cooling=cooling,
        top_temperature=90.0,
        cop_params=COP_PARAMS,
    )

    # Electricity per unit of store energy charged from the return level: the
    # route only lifts the share the network cannot supply.
    def electricity_per_charge(forward_temperature, cop):
        return (90.0 - forward_temperature) / (90.0 - 55.0) / cop

    # Boosting starts at the forward temperature, so the route delivers a
    # shorter lift but at a HIGHER mean condenser temperature: its own COP is
    # below the full return-to-top lift, while the electricity it needs per
    # unit of charged store energy falls the hotter the network runs.
    assert 1.0 < boost_cop.isel(time=0).item() < full_lift_cop.isel(time=0).item()
    assert boost_cop.isel(time=3).item() < boost_cop.isel(time=0).item()
    assert electricity_per_charge(75.0, boost_cop.isel(time=0).item()) < 1 / (
        full_lift_cop.isel(time=0).item()
    )
    assert electricity_per_charge(
        85.0, boost_cop.isel(time=3).item()
    ) < electricity_per_charge(75.0, boost_cop.isel(time=0).item())
    assert boost_cop.isel(time=1).item() == pytest.approx(
        full_lift_cop.isel(time=1).item()
    )
    assert boost_cop.isel(time=2).item() == 0.0
    assert np.isfinite(boost_cop).all()
    assert str(TesCarrier.PTES_TOP_CHARGING_ASHP) not in {
        source.value for source in HeatSource
    }


def test_expand_heat_sources_for_multilayer_ptes_replaces_plain_ptes():
    heat_sources_by_system = {
        "urban central": ["air", "ptes", "geothermal"],
        "urban decentral": ["air"],
    }

    expanded_heat_sources = expand_heat_sources_for_ptes_layers(
        heat_sources_by_system=heat_sources_by_system,
        ptes_layer_temperatures=[90, 62.5, 35],
    )

    assert expanded_heat_sources["urban central"] == [
        "air",
        "ptes layer 0",
        "ptes layer 1",
        "ptes layer 2",
        "geothermal",
    ]
    assert "ptes" not in expanded_heat_sources["urban central"]
    assert heat_sources_by_system["urban central"] == ["air", "ptes", "geothermal"]


def test_expand_heat_sources_for_single_layer_keeps_plain_ptes():
    heat_sources_by_system = {
        "urban central": ["air", "ptes", "geothermal"],
    }

    expanded_heat_sources = expand_heat_sources_for_ptes_layers(
        heat_sources_by_system=heat_sources_by_system,
        ptes_layer_temperatures=[90],
    )

    assert expanded_heat_sources == heat_sources_by_system


def test_resolve_heat_source_cooling_scalar_applies_to_all_sources():
    assert resolve_heat_source_cooling(6, "geothermal") == 6.0
    assert resolve_heat_source_cooling(6.5, "air") == 6.5


def test_resolve_heat_source_cooling_mapping_with_default():
    cooling = {"default": 6, "geothermal": 15}
    assert resolve_heat_source_cooling(cooling, "geothermal") == 15.0
    assert resolve_heat_source_cooling(cooling, "electrolysis_waste") == 6.0
    assert resolve_heat_source_cooling(cooling, "air") == 6.0


def test_resolve_heat_source_cooling_ptes_layers_fall_back_to_ptes_entry():
    cooling = {"default": 6, "ptes": 4}
    assert resolve_heat_source_cooling(cooling, "ptes layer 2") == 4.0
    assert resolve_heat_source_cooling({"default": 6}, "ptes layer 2") == 6.0
    assert (
        resolve_heat_source_cooling({"default": 6, "ptes layer 1": 3}, "ptes layer 1")
        == 3.0
    )


def test_boosting_is_required_only_below_forward_temperature():
    forward = xr.DataArray([70.0, 80.0], dims="time")
    return_temperature = xr.DataArray([50.0, 50.0], dims="time")

    result = get_boosting_profile(
        source_temperature=75.0,
        forward_temperature=forward,
        return_temperature=return_temperature,
        heat_pump_cooling=6.0,
    )

    assert result.values.tolist() == pytest.approx([0.0, 6.0 / 31.0])


def test_regional_source_temperatures_align_with_regional_boosting():
    names = ["warm-region", "cool-region"]
    source = xr.DataArray([85.0, 65.0], dims="name", coords={"name": names})
    forward = xr.DataArray([80.0, 80.0], dims="name", coords={"name": names})
    return_temperature = xr.DataArray([50.0, 50.0], dims="name", coords={"name": names})

    result = get_boosting_profile(source, forward, return_temperature, 6.0)

    assert result.sel(name="warm-region").item() == 0.0
    assert result.sel(name="cool-region").item() == pytest.approx(6.0 / 21.0)


def test_booster_heat_and_electricity_balance():
    boosting_share = get_boosting_profile(
        source_temperature=xr.DataArray(65.0),
        forward_temperature=xr.DataArray(80.0),
        return_temperature=xr.DataArray(50.0),
        heat_pump_cooling=6.0,
    ).item()
    cop = 5.0
    source_heat = 1.0
    direct_heat = source_heat * (1 - boosting_share)
    evaporator_heat = source_heat * boosting_share
    heat_pump_output = evaporator_heat / HeatSource.GEOTHERMAL.hp_eff2(cop)
    electricity = heat_pump_output / cop

    assert heat_pump_output == pytest.approx(evaporator_heat + electricity)
    assert direct_heat + heat_pump_output == pytest.approx(source_heat + electricity)


def lift_sized_share(source, forward, return_temperature, cop):
    """Boosting share with the evaporator share sized by the lift."""
    return get_boosting_profile(
        source_temperature=source,
        forward_temperature=xr.DataArray(forward),
        return_temperature=xr.DataArray(return_temperature),
        heat_pump_cooling=6.0,
        cop=xr.DataArray(cop),
    ).item()


def heat_balance(boosting_share, cop):
    """Direct heat, heat-pump heat and electricity per unit of source heat."""
    heat_pump_heat = boosting_share / HeatSource.GEOTHERMAL.hp_eff2(cop)
    return 1 - boosting_share, heat_pump_heat, heat_pump_heat / cop


OPERATING_POINTS = [
    # source, forward, return, COP: high lift, medium lift, low lift, cool source
    (65.0, 110.0, 59.0, 3.0),
    (65.0, 90.0, 48.0, 4.0),
    (70.0, 72.0, 37.0, 6.0),
    (55.0, 100.0, 53.0, 3.5),
]


def test_lift_sized_share_follows_the_evaporator_heat_of_the_lift():
    # alpha = 45 / 6 = 7.5 and 1 - 1/COP = 2/3: b = 5 / (1 + 5)
    assert lift_sized_share(65.0, 110.0, 59.0, 3.0) == pytest.approx(5 / 6)


@pytest.mark.parametrize(
    "source, forward, expected",
    [
        (65.0, 65.0, 0.0),
        (65.0, 65.0 + 1e-6, 0.0),
        (59.0 + 1e-6, 110.0, 1.0),
        (59.0, 110.0, 1.0),
    ],
)
def test_lift_sized_share_is_continuous_at_forward_and_return(
    source, forward, expected
):
    share = lift_sized_share(source, forward, 59.0, 3.0)
    assert share == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize("source, forward, return_temperature, cop", OPERATING_POINTS)
def test_lift_sized_heat_pump_delivers_the_lift_share(
    source, forward, return_temperature, cop
):
    direct, heat_pump_heat, _ = heat_balance(
        lift_sized_share(source, forward, return_temperature, cop), cop
    )

    assert heat_pump_heat / (direct + heat_pump_heat) == pytest.approx(
        (forward - source) / (forward - return_temperature)
    )


@pytest.mark.parametrize("source, forward, return_temperature, cop", OPERATING_POINTS)
def test_lift_sized_split_conserves_energy(source, forward, return_temperature, cop):
    direct, heat_pump_heat, electricity = heat_balance(
        lift_sized_share(source, forward, return_temperature, cop), cop
    )

    assert direct + heat_pump_heat == pytest.approx(1 + electricity)


def test_lift_sized_share_requires_a_feasible_heat_pump_where_it_preheats():
    forward = xr.DataArray([60.0, 80.0], dims="time")
    return_temperature = xr.DataArray([50.0, 50.0], dims="time")

    unboosted = get_boosting_profile(
        65.0, forward[:1], return_temperature[:1], 6.0, cop=xr.DataArray([0.0])
    )
    assert unboosted.item() == 0.0
    with pytest.raises(ValueError, match="COP"):
        get_boosting_profile(
            65.0, forward, return_temperature, 6.0, cop=xr.DataArray([0.0, 0.0])
        )


def test_lift_sized_share_equals_the_iterative_cooling_share(monkeypatch):
    monkeypatch.setattr(
        run,
        "snakemake",
        SimpleNamespace(
            params=SimpleNamespace(
                heat_pump_cop_approximation_central_heating=COP_PARAMS
            )
        ),
        raising=False,
    )
    forward = xr.DataArray([75.0, 90.0, 110.0], dims="time")
    return_temperature = xr.full_like(forward, 48.0)
    temperatures = dict(
        heat_system_type="urban central",
        heat_source="geothermal",
        source_inlet_temperature_celsius=return_temperature,
        sink_outlet_temperature_celsius=forward,
        sink_inlet_temperature_celsius=xr.full_like(forward, 65.0),
    )
    cooling = run.compute_heat_pump_cooling(
        heat_system_type="urban central",
        heat_source="geothermal",
        forward_temperature=forward,
        source_temperature=65.0,
        source_inlet_temperature=return_temperature,
        sink_inlet_temperature=xr.full_like(forward, 65.0),
        initial_cooling=6.0,
        tolerance=1e-9,
    )
    cop = run.get_cop(heat_pump_cooling=cooling, **temperatures)

    np.testing.assert_allclose(
        get_boosting_profile(65.0, forward, return_temperature, 6.0, cop=cop),
        get_boosting_profile(65.0, forward, return_temperature, cooling),
    )

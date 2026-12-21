# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT

import numpy as np
import pytest
import xarray as xr

from scripts.build_tes_operations.ptes_approximator import (
    PtesApproximator,
    standing_loss_weights,
)

COP_APPROXIMATION_PARAMS = {
    "refrigerant": "ammonia",
    "heat_exchanger_pinch_point_temperature_difference": 5.0,
    "isentropic_compressor_efficiency": 0.8,
    "heat_loss": 0.0,
    "min_delta_t_lift": 10.0,
}


def test_layered_charging_selects_hottest_temperature_feasible_layer():
    forward = xr.DataArray(
        [[95.0], [90.0], [89.0], [60.0], [34.0]],
        dims=("time", "name"),
        coords={"time": range(5), "name": ["DE0"]},
    )
    return_temperature = xr.full_like(forward, 30.0)
    ptes = PtesApproximator(
        forward_temperature=forward,
        return_temperature=return_temperature,
        layer_temperatures=[90.0, 60.0, 35.0],
        top_temperature=90.0,
        bottom_temperature=35.0,
        design_top_temperature=90.0,
        design_bottom_temperature=35.0,
        design_standing_losses=0.0,
        cop_approximation_params=COP_APPROXIMATION_PARAMS,
        booster_source_dt=6.0,
    )

    availability = ptes.charging_availability.transpose("time", "name", "layer")
    np.testing.assert_array_equal(
        availability.sel(name="DE0"),
        [
            [True, False, False],
            [True, False, False],
            [False, True, False],
            [False, True, False],
            [False, False, False],
        ],
    )


def test_simple_ptes_boosting_is_independent_of_capacity_scaling():
    forward = xr.DataArray(
        [[85.0], [95.0]],
        dims=("time", "name"),
        coords={"time": [0, 1], "name": ["DE0"]},
    )
    return_temperature = xr.full_like(forward, 55.0)
    ptes = PtesApproximator(
        forward_temperature=forward,
        return_temperature=return_temperature,
        layer_temperatures=[90.0],
        top_temperature=90.0,
        bottom_temperature=35.0,
        design_top_temperature=90.0,
        design_bottom_temperature=35.0,
        design_standing_losses=0.0,
        cop_approximation_params={},
        booster_source_dt=6.0,
        temperature_dependent_capacity=False,
    )

    assert ptes.e_max_pu == 1.0
    np.testing.assert_array_equal(ptes.simple_needs_boosting, [[0], [1]])
    assert ptes.simple_discharger_hp_efficiency.sel(time=0).item() == 0.0
    assert ptes.simple_discharger_hp_efficiency.sel(time=1).item() > 0.0
    assert ptes.simple_resistive_boost_per_discharge.sel(time=1).item() == (
        pytest.approx(5.0 / 35.0)
    )
    np.testing.assert_allclose(
        ptes.simple_discharger_direct_efficiency + ptes.simple_discharger_hp_efficiency,
        1.0,
    )


def _simple_ptes(**overrides):
    forward = xr.DataArray(
        [[85.0], [95.0]],
        dims=("time", "name"),
        coords={"time": [0, 1], "name": ["DE0"]},
    )
    kwargs = {
        "forward_temperature": forward,
        "return_temperature": xr.full_like(forward, 55.0),
        "layer_temperatures": [90.0],
        "top_temperature": 90.0,
        "bottom_temperature": 35.0,
        "design_top_temperature": 90.0,
        "design_bottom_temperature": 35.0,
        "design_standing_losses": 0.0,
        "cop_approximation_params": COP_APPROXIMATION_PARAMS,
        "booster_source_dt": 6.0,
    }
    return PtesApproximator(**{**kwargs, **overrides})


def test_disabled_discharge_boosting_removes_the_simple_boost_path():
    ptes = _simple_ptes(temperature_dependent_capacity=True, discharge_boosting=False)

    np.testing.assert_array_equal(ptes.simple_needs_boosting, [[0], [0]])
    np.testing.assert_allclose(ptes.simple_discharger_direct_efficiency, 1.0)
    np.testing.assert_allclose(ptes.simple_discharger_hp_efficiency, 0.0)
    np.testing.assert_allclose(ptes.simple_resistive_boost_per_discharge, 0.0)


def test_temperature_blind_and_aware_simple_ptes_differ_above_top_temperature():
    """
    A temperature-blind store and a temperature-aware one at the same 90/35
    spread must differ once the network runs hotter than the store top, and the
    boost path alone must carry that difference.
    """
    blind = _simple_ptes(temperature_dependent_capacity=False, discharge_boosting=False)
    aware = _simple_ptes(temperature_dependent_capacity=True, discharge_boosting=True)

    assert blind.e_max_pu == aware.e_max_pu == 1.0
    assert blind.nominal_m3_to_mwh == pytest.approx(aware.nominal_m3_to_mwh)
    assert int(blind.simple_needs_boosting.sum()) == 0
    assert int(aware.simple_needs_boosting.sum()) == 1
    assert not blind.to_dataset().identical(aware.to_dataset())


def test_dynamic_direct_integration_still_boosts_above_design_top():
    forward = xr.DataArray(
        [[80.0], [95.0]],
        dims=("time", "name"),
        coords={"time": [0, 1], "name": ["DE0"]},
    )
    return_temperature = xr.DataArray(
        [[45.0], [50.0]],
        dims=("time", "name"),
        coords={"time": [0, 1], "name": ["DE0"]},
    )
    ptes = PtesApproximator(
        forward_temperature=forward,
        return_temperature=return_temperature,
        layer_temperatures=[90.0],
        top_temperature="forward",
        bottom_temperature="return",
        design_top_temperature=90.0,
        design_bottom_temperature=40.0,
        design_standing_losses=0.0,
        cop_approximation_params=COP_APPROXIMATION_PARAMS,
        booster_source_dt=6.0,
        temperature_dependent_capacity=True,
    )

    np.testing.assert_allclose(ptes.e_max_pu, [[0.7], [0.8]])
    np.testing.assert_array_equal(ptes.simple_needs_boosting, [[0], [1]])
    np.testing.assert_allclose(
        ptes.simple_discharger_hp_efficiency.sel(name="DE0"),
        [0.0, 6.0 / 46.0],
    )
    np.testing.assert_allclose(
        ptes.simple_resistive_boost_per_discharge.sel(name="DE0"),
        [0.0, 5.0 / 40.0],
    )


def test_constant_volume_capacity_retains_operating_spread_above_design():
    forward = xr.DataArray(
        [[90.0]],
        dims=("time", "name"),
        coords={"time": [0], "name": ["DE0"]},
    )
    return_temperature = xr.DataArray(
        [[30.0]],
        dims=("time", "name"),
        coords={"time": [0], "name": ["DE0"]},
    )
    ptes = PtesApproximator(
        forward_temperature=forward,
        return_temperature=return_temperature,
        layer_temperatures=[90.0],
        top_temperature="forward",
        bottom_temperature="return",
        design_top_temperature=90.0,
        design_bottom_temperature=40.0,
        design_standing_losses=0.0,
        cop_approximation_params=COP_APPROXIMATION_PARAMS,
        booster_source_dt=6.0,
        temperature_dependent_capacity=True,
    )

    assert ptes.e_max_pu.item() == pytest.approx(60.0 / 50.0)
    assert ptes.nominal_m3_to_mwh == pytest.approx(ptes.rho * ptes.c_p * 50.0)
    assert ptes.to_dataset()["e_max_pu"].item() > 1.0


def test_dynamic_return_bottom_is_direct_when_forward_stays_below_design_top():
    forward = xr.DataArray(
        [[75.0], [85.0]],
        dims=("time", "name"),
        coords={"time": [0, 1], "name": ["DE0"]},
    )
    return_temperature = xr.DataArray(
        [[45.0], [50.0]],
        dims=("time", "name"),
        coords={"time": [0, 1], "name": ["DE0"]},
    )
    ptes = PtesApproximator(
        forward_temperature=forward,
        return_temperature=return_temperature,
        layer_temperatures=[90.0],
        top_temperature="forward",
        bottom_temperature="return",
        design_top_temperature=90.0,
        design_bottom_temperature=40.0,
        design_standing_losses=0.0,
        cop_approximation_params=COP_APPROXIMATION_PARAMS,
        booster_source_dt=6.0,
        temperature_dependent_capacity=True,
    )

    np.testing.assert_array_equal(ptes.simple_needs_boosting, 0)
    np.testing.assert_array_equal(ptes.simple_discharger_hp_efficiency, 0.0)
    np.testing.assert_array_equal(ptes.simple_resistive_boost_per_discharge, 0.0)


def test_layered_ptes_low_lift_uses_heat_pump_instead_of_cop_one():
    forward = xr.DataArray(
        [[59.0], [68.0], [75.0]],
        dims=("time", "name"),
        coords={"time": [0, 1, 2], "name": ["DE0"]},
    )
    return_temperature = xr.DataArray([48.0], dims="name", coords={"name": ["DE0"]})
    ptes = PtesApproximator(
        forward_temperature=forward,
        return_temperature=return_temperature,
        layer_temperatures=[90.0, 60.0, 35.0],
        top_temperature=90.0,
        bottom_temperature=35.0,
        design_top_temperature=90.0,
        design_bottom_temperature=35.0,
        design_standing_losses=0.0,
        cop_approximation_params=COP_APPROXIMATION_PARAMS,
        booster_source_dt=6.0,
        temperature_dependent_capacity=False,
    )

    # The 60 C layer is direct below its temperature and must be boosted above
    # it, including at the 8 K lift that the generic COP guard would reject.
    np.testing.assert_array_equal(
        ptes.layer_needs_boosting.sel(layer=1, name="DE0"), [0, 1, 1]
    )
    low_lift_cop = ptes.booster_cop.sel(layer=1, name="DE0", time=1).item()
    higher_lift_cop = ptes.booster_cop.sel(layer=1, name="DE0", time=2).item()
    assert low_lift_cop > higher_lift_cop > 1.0
    assert low_lift_cop != pytest.approx(1.001)

    low_lift_electricity = ptes.booster_elec_efficiency.sel(
        layer=1, name="DE0", time=1
    ).item()
    assert low_lift_electricity == pytest.approx(1.0 / low_lift_cop)
    assert 0.0 < low_lift_electricity < 1.0
    assert ptes.booster_volume_efficiency.sel(layer=1, name="DE0", time=1).item() > 0.0


def test_top_charging_booster_lifts_to_the_top_layer_with_the_booster_evaporator():
    forward = xr.DataArray(
        [[68.0], [90.0]],
        dims=("time", "name"),
        coords={"time": [0, 1], "name": ["DE0"]},
    )
    return_temperature = xr.DataArray([48.0], dims="name", coords={"name": ["DE0"]})
    ptes = PtesApproximator(
        forward_temperature=forward,
        return_temperature=return_temperature,
        layer_temperatures=[90.0, 69.0, 48.0, 29.0, 10.0],
        top_temperature=90.0,
        bottom_temperature=10.0,
        design_top_temperature=90.0,
        design_bottom_temperature=35.0,
        design_standing_losses=0.0,
        cop_approximation_params=COP_APPROXIMATION_PARAMS,
        booster_source_dt=6.0,
    )

    cop = ptes.top_charging_booster_cop.transpose("layer", "name", "time")
    volume = ptes.top_charging_booster_volume_efficiency.transpose(
        "layer", "name", "time"
    )
    electricity = ptes.top_charging_booster_elec_efficiency

    # The condenser target is the fixed top layer, so the COP does not follow
    # the forward temperature; the forward-temperature booster does.
    assert cop.sel(layer=2, time=0).item() == pytest.approx(
        cop.sel(layer=2, time=1).item()
    )
    assert ptes.booster_cop.sel(layer=2, name="DE0", time=0).item() != pytest.approx(
        ptes.booster_cop.sel(layer=2, name="DE0", time=1).item()
    )
    # Layers at/above the return level share the return-level evaporator; the
    # colder layer below it evaporates lower and has the poorer COP.
    assert cop.sel(layer=1, time=0).item() == pytest.approx(
        cop.sel(layer=2, time=0).item()
    )
    assert 1.0 < cop.sel(layer=3, time=0).item() < cop.sel(layer=2, time=0).item()
    # Same evaporator geometry: the volume drawn per MWh scales with the
    # forward-temperature booster's deposit drop, and the top layer has no route.
    np.testing.assert_array_equal(volume.sel(layer=0), 0.0)
    assert (volume.sel(layer=[1, 2, 3]) > 0.0).all()
    assert (electricity == 1.0 / cop.clip(min=1.001)).all()
    assert ptes.to_dataset()["top_charging_booster_volume_efficiency"].dims == (
        "time",
        "name",
        "layer",
    )


@pytest.mark.parametrize(
    ("layer_temperatures", "reference_temperature", "expected"),
    [
        ([90.0, 70.0, 50.0, 30.0, 10.0], 34.0, [0.70, 0.60, 0.40, 0.0, 0.0]),
        ([90.0, 34.0, 10.0], 34.0, [0.70, 0.0, 0.0]),
        ([90.0, 50.0, 10.0], 10.0, [1.0, 1.0, 0.0]),
        ([90.0, 50.0, 10.0], None, [1.0, 1.0, 1.0]),
    ],
)
def test_standing_loss_weights_apply_the_rate_above_the_reference(
    layer_temperatures, reference_temperature, expected
):
    weights = standing_loss_weights(np.array(layer_temperatures), reference_temperature)

    np.testing.assert_allclose(weights, expected, rtol=1e-9, atol=0.0)


def test_standing_loss_weights_above_the_top_layer_raise():
    with pytest.raises(ValueError, match="standing_loss_reference_temperature"):
        standing_loss_weights(np.array([90.0, 50.0, 10.0]), 95.0)


def _layered_ptes(layer_temperatures, forward_values, **overrides):
    forward = xr.DataArray(
        [[value] for value in forward_values],
        dims=("time", "name"),
        coords={"time": range(len(forward_values)), "name": ["DE0"]},
    )
    kwargs = {
        "forward_temperature": forward,
        "return_temperature": xr.full_like(forward, 48.0),
        "layer_temperatures": layer_temperatures,
        "top_temperature": max(layer_temperatures),
        "bottom_temperature": min(layer_temperatures),
        "design_top_temperature": 90.0,
        "design_bottom_temperature": 35.0,
        "design_standing_losses": 0.0,
        "cop_approximation_params": COP_APPROXIMATION_PARAMS,
        "booster_source_dt": 6.0,
        "top_temperature_charging": True,
    }
    return PtesApproximator(**{**kwargs, **overrides})


def test_layered_top_charging_share_follows_each_source_layer_cold_end():
    ptes = _layered_ptes([90.0, 65.0, 45.0, 10.0], [80.0, 65.0, 95.0])
    share = ptes.top_charging_network_share.transpose("time", "name", "layer_source")

    np.testing.assert_allclose(
        share.sel(name="DE0", time=0), [0.6, 35.0 / 45.0, 70.0 / 80.0]
    )
    assert share.sel(name="DE0", time=1, layer_source=1).item() == 0.0
    np.testing.assert_allclose(share.sel(name="DE0", time=2), 1.0)
    assert share["layer_source"].values.tolist() == [1, 2, 3]


def test_simple_top_charging_splits_the_capacity_and_the_charge_reference():
    """Capacity is booked to the 35 degC bottom, the charge cap to the return."""
    forward = xr.DataArray(
        [[80.0], [95.0]],
        dims=("time", "name"),
        coords={"time": [0, 1], "name": ["DE0"]},
    )
    ptes = _simple_ptes(
        return_temperature=xr.full_like(forward, 48.0),
        forward_temperature=forward,
        top_temperature_charging=True,
    )

    assert ptes.bottom_temperature == 35.0
    share = ptes.top_charging_network_share.transpose("time", "name")
    np.testing.assert_allclose(
        share.sel(name="DE0"), [(80.0 - 48.0) / (90.0 - 48.0), 1.0]
    )
    # The 35-48 degC band holds energy but the network never reaches into it:
    # the simple store stands in for a cool-down it does not represent.
    assert ptes.nominal_m3_to_mwh == pytest.approx(1000 * 4184 / 3.6e9 * 55.0)


def test_simple_top_charging_requires_the_top_layer_at_the_top_temperature():
    forward = xr.DataArray(
        [[80.0]], dims=("time", "name"), coords={"time": [0], "name": ["DE0"]}
    )

    with pytest.raises(ValueError, match="hottest layer temperature"):
        _simple_ptes(
            return_temperature=xr.full_like(forward, 48.0),
            forward_temperature=forward,
            layer_temperatures=[85.0],
            top_temperature_charging=True,
        )


T110_LAYERS = [90.0, 83.0, 59.0, 34.0, 10.0]


def _t110_ptes(forward_values, **overrides):
    """T110 layers; the 59 degC return layer sets a 59 -> 34 degC evaporator."""
    return _layered_ptes(
        T110_LAYERS,
        forward_values,
        return_temperature=xr.DataArray([59.0], dims="name", coords={"name": ["DE0"]}),
        booster_min_lift=True,
        **overrides,
    )


@pytest.mark.parametrize(
    ("forward", "layer", "lift"),
    [(110.0, 0, 20.0), (110.0, 1, 27.0), (88.0, 1, 5.0)],
)
def test_min_lift_booster_supplies_only_the_lift_above_the_layer(forward, layer, lift):
    ptes = _t110_ptes([forward])
    at = {"name": "DE0", "layer": layer, "time": 0}
    cop = ptes.booster_cop.sel(at).item()
    phi = ptes.booster_volume_fraction.sel(at).item()

    # The evaporator needs lift * (COP - 1) / COP and gets 25 K per routed m3.
    assert phi == pytest.approx(lift * (cop - 1.0) / (cop * 25.0))
    assert 0.0 < phi < 1.0
    # The heat pump share of the boosted delivery is the lift share alone.
    booster_heat = phi / ptes.booster_volume_efficiency.sel(at).item()
    direct_heat = ptes.discharger_heat_efficiency.sel(name="DE0", layer=layer).item()
    assert booster_heat / (direct_heat + booster_heat) == pytest.approx(
        lift / (forward - 59.0)
    )


def test_min_lift_booster_keeps_direct_and_return_level_discharge():
    phi = _t110_ptes([110.0, 88.0]).booster_volume_fraction.sel(name="DE0")

    assert phi.sel(layer=0, time=1).item() == 0.0
    # Layers at or below the return layer have no direct heat: all volume boosts.
    np.testing.assert_array_equal(phi.sel(layer=[2, 3]), 1.0)


def test_min_lift_booster_is_net_energy_exact():
    ptes = _t110_ptes([110.0, 95.0, 88.0])
    phi = ptes.booster_volume_fraction.sel(name="DE0", layer=0)
    cop = ptes.booster_cop.sel(name="DE0", layer=0).clip(min=1.001)
    e = ptes.m3_to_mwh
    booster_heat = (
        phi / ptes.booster_volume_efficiency.sel(name="DE0", layer=0)
    ).fillna(0.0)

    debit = e.sel(layer=0) - (1.0 - phi) * e.sel(layer=2) - phi * e.sel(layer=3)
    delivered = ptes.discharger_heat_efficiency.sel(name="DE0", layer=0)
    np.testing.assert_allclose(debit, delivered + booster_heat * (1.0 - 1.0 / cop))


def _close_deposit_ptes(forward_de, forward_pl):
    """The deposit sits 5 K below the return layer: one m3 cannot carry a 20 K lift."""
    nodes = {"name": ["DE0", "PL0"]}
    return _layered_ptes(
        [90.0, 60.0, 55.0, 10.0],
        [0.0],
        forward_temperature=xr.DataArray(
            [[forward_de, forward_pl]],
            dims=("time", "name"),
            coords={"time": [0], **nodes},
        ),
        return_temperature=xr.DataArray([60.0, 60.0], dims="name", coords=nodes),
        booster_min_lift=True,
    )


def test_min_lift_booster_rejects_a_deposit_too_close_for_the_lift():
    with pytest.raises(ValueError, match=r"phi > 1.*layer 0 \(90 degC\) at DE0: 1"):
        _close_deposit_ptes(110.0, 90.0).booster_volume_fraction


def test_min_lift_booster_keeps_full_flow_outside_the_guarded_countries(caplog):
    phi = _close_deposit_ptes(90.0, 110.0).booster_volume_fraction

    assert phi.sel(layer=0, name="PL0").item() == 1.0
    assert phi.sel(layer=0, name="DE0").item() == 0.0
    assert "layer 0 (90 degC) at PL0: 1" in caplog.text


def test_min_lift_booster_requires_discharge_boosting():
    with pytest.raises(
        ValueError, match="booster_min_lift requires discharge_boosting"
    ):
        _simple_ptes(booster_min_lift=True, discharge_boosting=False)


def _unstrat_ptes(forward_values, **overrides):
    """Unstratified 90/35 store against the T110 return of 59 degC."""
    forward = xr.DataArray(
        [[value] for value in forward_values],
        dims=("time", "name"),
        coords={"time": range(len(forward_values)), "name": ["DE0"]},
    )
    return _simple_ptes(
        forward_temperature=forward,
        return_temperature=xr.full_like(forward, 59.0),
        **overrides,
    )


@pytest.mark.parametrize("forward", [92.0, 100.0, 110.0])
def test_min_lift_unstratified_booster_supplies_only_the_lift(forward):
    ptes = _unstrat_ptes([forward], booster_min_lift=True)
    at = {"name": "DE0", "time": 0}
    alpha = (forward - 90.0) / (90.0 - 59.0)
    cop = ptes.simple_hp_cop.sel(at).clip(min=1.0 + 1e-3).item()
    phi = ptes.simple_discharger_direct_efficiency.sel(at).item()
    evaporator = ptes.simple_discharger_hp_efficiency.sel(at).item()
    booster_heat = evaporator / ptes.simple_hp_input_efficiency.sel(at).item()

    assert phi == pytest.approx(1.0 / (1.0 + alpha * (1.0 - 1.0 / cop)))
    assert phi + evaporator == pytest.approx(1.0)
    assert booster_heat == pytest.approx(alpha * phi)
    assert booster_heat / (phi + booster_heat) == pytest.approx(
        (forward - 90.0) / (forward - 59.0)
    )


def test_min_lift_unstratified_store_is_direct_up_to_its_top_and_continuous():
    phi = _unstrat_ptes(
        [85.0, 90.0, 90.0 + 1e-6], booster_min_lift=True
    ).simple_discharger_direct_efficiency.sel(name="DE0")

    np.testing.assert_array_equal(phi.sel(time=[0, 1]), 1.0)
    assert phi.sel(time=2).item() == pytest.approx(1.0, abs=1e-6)


def test_unstratified_store_without_min_lift_keeps_the_fixed_split():
    forward = [85.0, 100.0, 110.0]
    default = _unstrat_ptes(forward)
    disabled = _unstrat_ptes(forward, booster_min_lift=False).to_dataset()
    enabled = _unstrat_ptes(forward, booster_min_lift=True).to_dataset()

    np.testing.assert_array_equal(
        default.simple_discharger_direct_efficiency.sel(name="DE0"),
        [1.0, 31.0 / 37.0, 31.0 / 37.0],
    )
    assert disabled.identical(default.to_dataset())
    changed = {v for v in enabled.data_vars if not enabled[v].identical(disabled[v])}
    assert changed == {
        "simple_discharger_direct_efficiency",
        "simple_discharger_hp_efficiency",
    }


def test_min_lift_booster_fraction_is_written_only_when_enabled():
    assert "booster_volume_fraction" in _t110_ptes([110.0]).to_dataset()

    default = _layered_ptes(T110_LAYERS, [110.0, 88.0]).to_dataset()
    disabled = _layered_ptes(
        T110_LAYERS, [110.0, 88.0], booster_min_lift=False
    ).to_dataset()
    assert "booster_volume_fraction" not in default
    assert disabled.identical(default)


def test_top_charging_share_is_written_only_when_charging_to_the_top():
    ptes = _layered_ptes([90.0, 65.0, 45.0, 10.0], [80.0])
    assert "top_charging_network_share" in ptes.to_dataset()

    without = _layered_ptes(
        [90.0, 65.0, 45.0, 10.0], [80.0], top_temperature_charging=False
    )
    assert "top_charging_network_share" not in without.to_dataset()

"""Opt-in booster sized by the lift (``ptes.booster_min_lift``), as in the national
model: a layer above the return layer sends only the share phi of each discharged m3
through the booster evaporator and returns the rest uncooled to the return layer.
Off by default, which keeps the series rule (all boosted volume through the
evaporator) unchanged."""

import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import layered_ptes as tp  # noqa: E402
from layered_ptes.approximators.ptes import PtesApproximator  # noqa: E402

COP_PARAMS = {
    "refrigerant": "ammonia",
    "heat_exchanger_pinch_point_temperature_difference": 5.0,
    "isentropic_compressor_efficiency": 0.8,
    "heat_loss": 0.0,
    "min_delta_t_lift": 10.0,
}
T110_LAYERS = [90.0, 83.0, 59.0, 34.0, 10.0]
DRONNINGLUND = ROOT / "config" / "dronninglund_2014.yaml"


def _ptes(layers, forward, return_temperature=59.0, **kwargs):
    """Single-node approximator with a forward-temperature series ``forward``."""
    fwd = xr.DataArray(
        np.asarray(forward, dtype=float)[:, None],
        dims=("time", "name"),
        coords={"time": np.arange(len(forward)), "name": ["Dronninglund"]},
    )
    ret = xr.DataArray([return_temperature], dims="name", coords={"name": ["Dronninglund"]})
    return PtesApproximator(
        forward_temperature=fwd,
        return_temperature=ret,
        layer_temperatures=layers,
        top_temperature=max(layers),
        bottom_temperature=min(layers),
        design_top_temperature=max(layers),
        design_bottom_temperature=min(layers),
        design_standing_losses=0.0,
        cop_approximation_params=COP_PARAMS,
        booster_source_dt=6.0,
        **kwargs,
    )


def _t110(forward):
    """Layers of the 110 degC national case; the 59 degC return layer sets a 59 -> 34 degC evaporator."""
    return _ptes(T110_LAYERS, forward, booster_min_lift=True)


@pytest.mark.parametrize(
    ("forward", "layer", "lift"),
    [(110.0, 0, 20.0), (110.0, 1, 27.0), (88.0, 1, 5.0)],
)
def test_min_lift_booster_supplies_only_the_lift_above_the_layer(forward, layer, lift):
    ptes = _t110([forward])
    at = {"name": "Dronninglund", "layer": layer, "time": 0}
    cop = ptes.booster_cop.sel(at).item()
    phi = ptes.booster_volume_fraction.sel(at).item()

    # The evaporator needs lift * (COP - 1) / COP and gets 25 K per routed m3.
    assert phi == pytest.approx(lift * (cop - 1.0) / (cop * 25.0))
    assert 0.0 < phi < 1.0
    # The heat pump share of the boosted delivery is the lift share alone.
    booster_heat = phi / ptes.booster_volume_efficiency.sel(at).item()
    direct_heat = ptes.discharger_heat_efficiency.sel(name="Dronninglund", layer=layer).item()
    assert booster_heat / (direct_heat + booster_heat) == pytest.approx(
        lift / (forward - 59.0)
    )


def test_min_lift_booster_keeps_direct_and_return_level_discharge():
    phi = _t110([110.0, 88.0]).booster_volume_fraction.sel(name="Dronninglund")

    assert phi.sel(layer=0, time=1).item() == 0.0
    # Layers at or below the return layer have no direct heat: all volume boosts.
    np.testing.assert_array_equal(phi.sel(layer=[2, 3]), 1.0)


def test_min_lift_booster_is_net_energy_exact():
    ptes = _t110([110.0, 95.0, 88.0])
    phi = ptes.booster_volume_fraction.sel(name="Dronninglund", layer=0)
    cop = ptes.booster_cop.sel(name="Dronninglund", layer=0).clip(min=1.001)
    e = ptes.m3_to_mwh
    booster_heat = (
        phi / ptes.booster_volume_efficiency.sel(name="Dronninglund", layer=0)
    ).fillna(0.0)

    debit = e.sel(layer=0) - (1.0 - phi) * e.sel(layer=2) - phi * e.sel(layer=3)
    delivered = ptes.discharger_heat_efficiency.sel(name="Dronninglund", layer=0)
    np.testing.assert_allclose(debit, delivered + booster_heat * (1.0 - 1.0 / cop))


def test_min_lift_booster_rejects_a_deposit_too_close_for_the_lift():
    """The deposit sits 5 K below the return layer: one m3 cannot carry a 20 K lift."""
    ptes = _ptes([90.0, 60.0, 55.0, 10.0], [110.0], return_temperature=60.0,
                 booster_min_lift=True)
    with pytest.raises(ValueError, match=r"phi > 1.*layer 0 \(90 degC\): 1"):
        _ = ptes.booster_volume_fraction


def test_min_lift_booster_requires_the_layered_model():
    with pytest.raises(ValueError, match="booster_min_lift"):
        _ptes([90.0, 10.0], [110.0], booster_min_lift=True)


def test_min_lift_booster_fraction_is_written_only_when_enabled():
    assert "booster_volume_fraction" in _t110([110.0]).to_dataset()

    default = _ptes(T110_LAYERS, [110.0, 88.0]).to_dataset()
    disabled = _ptes(T110_LAYERS, [110.0, 88.0], booster_min_lift=False).to_dataset()
    assert "booster_volume_fraction" not in default
    assert disabled.identical(default)


def _dronninglund(flag):
    return tp.run(DRONNINGLUND, overrides={"ptes": {"booster_min_lift": flag}}, solve=False)


def test_min_lift_booster_reroutes_only_the_layer_between_return_and_forward():
    """Dronninglund (86/66/45/28/10 degC, forward 80, return 45): only the 66 degC
    discharger changes; it returns 1 - phi to the 45 degC return layer."""
    off, on = _dronninglund(False), _dronninglund(True)
    disch = "Dronninglund urban central water pits discharger layer 1"
    phi = on.ptes_ds["booster_volume_fraction"].sel(layer=1, name="Dronninglund").to_pandas()

    eff2, eff3 = on.network.links_t.efficiency2[disch], on.network.links_t.efficiency3[disch]
    np.testing.assert_allclose(eff3.to_numpy(), phi.reindex(eff3.index).to_numpy())
    np.testing.assert_allclose(eff2 + eff3, 1.0)
    assert on.network.links.at[disch, "bus2"] == "Dronninglund urban central water pits layer 2"
    assert 0.0 < eff3.min() and eff3.max() < 1.0
    np.testing.assert_array_equal(off.network.links_t.efficiency3[disch], 1.0)

    for attr, frame in off.network.links_t.items():
        other = on.network.links_t[attr]
        changed = [c for c in frame.columns if not frame[c].equals(other[c])]
        assert changed == ([disch] if attr in ("efficiency2", "efficiency3") else []), attr
    # The time-varying efficiencies above carry the routing; their static
    # defaults differ only in fill values on links without that bus.
    routing = ["efficiency2", "efficiency3"]
    assert off.network.links.drop(columns=routing).equals(on.network.links.drop(columns=routing))

"""Network heat charges the hottest layer at or below the forward temperature:
water at the forward temperature cannot heat a layer above it."""

import sys
from pathlib import Path

import pytest
import xarray as xr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from layered_ptes.approximators.ptes import PtesApproximator  # noqa: E402

DRONNINGLUND_LAYERS = [86.0, 66.0, 45.0, 28.0, 10.0]


def _charged_layers(forward):
    """Temperatures of the layers that network heat at ``forward`` degC may fill."""
    fwd = xr.DataArray([[forward]], dims=("time", "name"),
                       coords={"time": [0], "name": ["Dronninglund"]})
    ret = xr.DataArray([45.0], dims="name", coords={"name": ["Dronninglund"]})
    ptes = PtesApproximator(
        forward_temperature=fwd,
        return_temperature=ret,
        layer_temperatures=DRONNINGLUND_LAYERS,
        top_temperature=86.0,
        bottom_temperature=10.0,
        design_top_temperature=86.0,
        design_bottom_temperature=10.0,
        design_standing_losses=0.0,
        cop_approximation_params={},
        booster_source_dt=6.0,
    )
    available = ptes.charging_availability.sel(name="Dronninglund", time=0).to_numpy()
    return [t for t, a in zip(DRONNINGLUND_LAYERS, available) if a]


@pytest.mark.parametrize(
    ("forward", "layers"),
    # Dronninglund: forward 80 degC fills the 66 degC layer, not the closer 86 degC one.
    [(80.0, [66.0]), (86.0, [86.0]), (95.0, [86.0]), (66.0, [66.0]), (50.0, [45.0]),
     (5.0, [])],
)
def test_network_heat_charges_the_hottest_layer_at_or_below_the_forward_temperature(
        forward, layers):
    assert _charged_layers(forward) == layers

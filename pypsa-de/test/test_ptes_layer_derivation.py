# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""Automatic (``auto``) PTES layer-temperature derivation."""

import numpy as np
import pytest
import xarray as xr

from scripts.build_tes_operations.ptes_approximator import (
    resolve_layer_temperatures,
    return_centered_layers,
)


@pytest.mark.parametrize(
    "top, bottom, ret, n, expected",
    [
        (90, 10, 53, 5, [90.0, 71.5, 53.0, 31.5, 10.0]),
        (90, 10, 48, 5, [90.0, 69.0, 48.0, 29.0, 10.0]),
        (90, 10, 50, 3, [90.0, 50.0, 10.0]),
        (90, 10, 50, 7, [90.0, 76.7, 63.3, 50.0, 36.7, 23.3, 10.0]),
    ],
)
def test_return_centered_layers(top, bottom, ret, n, expected):
    layers = return_centered_layers(top, bottom, ret, n)
    assert layers == pytest.approx(expected, abs=0.1)
    # return sits on the central layer; strictly decreasing, hottest first.
    assert layers[n // 2] == pytest.approx(ret)
    assert all(a > b for a, b in zip(layers, layers[1:]))


@pytest.mark.parametrize("n", [2, 4, 1, 0])
def test_return_centered_layers_rejects_even_or_tiny(n):
    with pytest.raises(ValueError):
        return_centered_layers(90, 10, 50, n)


def test_return_centered_layers_rejects_unordered():
    with pytest.raises(ValueError):
        return_centered_layers(90, 60, 50, 5)  # return below bottom


def _return_da(values_by_name):
    names = list(values_by_name)
    data = np.array([[values_by_name[n]] * 3 for n in names]).T  # (time=3, name)
    return xr.DataArray(
        data, dims=("time", "name"), coords={"name": names, "time": range(3)}
    )


def test_resolve_passthrough_for_list():
    da = _return_da({"DE1": 48.0})
    assert resolve_layer_temperatures([90, 60, 35], 3, 90, 35, da) == [90, 60, 35]


def test_resolve_auto_uses_country_mean_return():
    # DE nodes at 48, foreign at 60: DE mean 48 -> centred on 48.
    da = _return_da({"DE1 x": 48.0, "DE2 y": 48.0, "FR1 z": 60.0})
    layers = resolve_layer_temperatures("auto", 5, 90, 10, da, countries=("DE",))
    assert layers == pytest.approx([90.0, 69.0, 48.0, 29.0, 10.0], abs=0.1)


def test_resolve_auto_falls_back_to_all_nodes():
    da = _return_da({"FR1": 50.0, "AT1": 50.0})
    layers = resolve_layer_temperatures("auto", 3, 90, 10, da, countries=("DE",))
    assert layers == pytest.approx([90.0, 50.0, 10.0], abs=0.1)


def test_resolve_auto_requires_numeric_endpoints():
    da = _return_da({"DE1": 48.0})
    with pytest.raises(ValueError):
        resolve_layer_temperatures("auto", 5, "forward", 10, da)

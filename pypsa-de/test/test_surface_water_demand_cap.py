# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Tests for the per-DH-area demand cap of gridded surface-water potentials.

A 2x2 georeferenced grid (north-up, descending latitude) with row-aligned DH areas
verifies pixel-to-DH assignment, per-DH energy summation, the grossed-up demand cap,
and NaN-demand passthrough.
"""

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from shapely.geometry import box

from scripts.build_surface_water_heat_potentials.approximators.surface_water_heat_approximator import (
    SurfaceWaterHeatApproximator,
)
from scripts.build_surface_water_heat_potentials.demand_cap import demand_cap_factor


@pytest.fixture
def energy_per_pixel():
    # rows: latitude 1.5 (top) -> [100, 200]; latitude 0.5 (bottom) -> [300, 400]
    da = xr.DataArray(
        [[100.0, 200.0], [300.0, 400.0]],
        coords={"latitude": [1.5, 0.5], "longitude": [0.5, 1.5]},
        dims=("latitude", "longitude"),
    )
    return da.rio.write_crs("EPSG:4326")


@pytest.fixture
def dh_areas():
    # A covers the bottom row (lat 0..1) -> E_A = 300 + 400 = 700
    # B covers the top row (lat 1..2), demand NaN -> uncapped
    return gpd.GeoDataFrame(
        {"Dem_GWh": [0.35, float("nan")]},
        geometry=[box(0, 0, 2, 1), box(0, 1, 2, 2)],
        crs="EPSG:4326",
    )


@pytest.mark.parametrize(
    "loss, bottom_factor",
    [
        (0.0, 0.5),  # min(1, 350 / 700)
        (0.15, 0.575),  # min(1, 350 * 1.15 / 700)
    ],
)
def test_demand_cap_factor_row_assignment(
    energy_per_pixel, dh_areas, loss, bottom_factor
):
    factor = demand_cap_factor(energy_per_pixel, dh_areas, district_heating_loss=loss)

    assert factor.sel(latitude=0.5).values.tolist() == pytest.approx(
        [bottom_factor, bottom_factor]
    )
    # top row demand is NaN -> uncapped
    assert factor.sel(latitude=1.5).values.tolist() == pytest.approx([1.0, 1.0])


def test_demand_cap_factor_no_cap_when_demand_exceeds_supply(
    energy_per_pixel, dh_areas
):
    dh_areas = dh_areas.copy()
    dh_areas.loc[0, "Dem_GWh"] = 2.0  # 2000 MWh > E_A 700 -> no cap
    factor = demand_cap_factor(energy_per_pixel, dh_areas, district_heating_loss=0.0)
    assert (factor.values == 1.0).all()


class _GridApprox(SurfaceWaterHeatApproximator):
    """Minimal concrete approximator over a synthetic lon/lat/time grid."""


def _raster(value):
    lon = [0.5, 1.5]
    lat = [1.5, 0.5]
    time = pd.date_range("2013-01-01", periods=3, freq="h")
    da = xr.DataArray(
        np.full((2, 2, 3), value, dtype=float),
        coords={"latitude": lat, "longitude": lon, "time": time},
        dims=("latitude", "longitude", "time"),
    )
    return da.rio.set_spatial_dims(x_dim="longitude", y_dim="latitude").rio.write_crs(
        "EPSG:4326"
    )


def test_capped_total_power_reduces_only_capped_dh_area():
    approx = _GridApprox(
        volume_flow=_raster(100.0),
        water_temperature=_raster(15.0),
        region=gpd.GeoSeries([box(0, 0, 2, 2)], crs="EPSG:4326"),
    )
    uncapped = approx.get_spatial_aggregate()["total_power"].compute()

    # A caps the bottom row (tiny demand); B (top row) has NaN demand -> uncapped
    dh_areas = gpd.GeoDataFrame(
        {"Dem_GWh": [1e-4, float("nan")]},
        geometry=[box(0, 0, 2, 1), box(0, 1, 2, 2)],
        crs="EPSG:4326",
    )
    capped = approx.capped_total_power(dh_areas, district_heating_loss=0.0).compute()

    assert float(capped.sum()) < float(uncapped.sum())
    assert float(capped.sum()) > 0.0
    # a demand far above supply leaves the series unchanged
    generous = gpd.GeoDataFrame(
        {"Dem_GWh": [1e6, 1e6]},
        geometry=[box(0, 0, 2, 1), box(0, 1, 2, 2)],
        crs="EPSG:4326",
    )
    uncapped_again = approx.capped_total_power(
        generous, district_heating_loss=0.0
    ).compute()
    assert float(uncapped_again.sum()) == pytest.approx(float(uncapped.sum()))


def _sst_mask(values):
    lat = [1.5, 0.5]
    lon = [0.5, 1.5, 2.5]
    da = xr.DataArray(
        values,
        coords={"latitude": lat, "longitude": lon},
        dims=("latitude", "longitude"),
    )
    return da.rio.set_spatial_dims(x_dim="longitude", y_dim="latitude").rio.write_crs(
        "EPSG:4326"
    )


def test_coastal_demand_share_uses_sst_footprint():
    from scripts.build_surface_water_heat_potentials.demand_cap import (
        coastal_demand_share,
        raster_footprint,
    )

    nan = float("nan")
    # sea pixels only in the west column (lon 0..1)
    mask = _sst_mask([[15.0, nan, nan], [15.0, nan, nan]])
    footprint = raster_footprint(mask)

    dh = gpd.GeoDataFrame(
        {"Dem_GWh": [10.0, 30.0]},
        geometry=[box(0, 0, 1, 2), box(1.2, 0, 2, 2)],  # A coastal, B inland
        crs="EPSG:4326",
    )
    assert coastal_demand_share(footprint, dh) == pytest.approx(0.25)  # 10 / 40


def test_coastal_demand_share_zero_without_sea():
    from scripts.build_surface_water_heat_potentials.demand_cap import (
        coastal_demand_share,
        raster_footprint,
    )

    nan = float("nan")
    mask = _sst_mask([[nan, nan, nan], [nan, nan, nan]])
    assert raster_footprint(mask) is None
    dh = gpd.GeoDataFrame(
        {"Dem_GWh": [10.0]}, geometry=[box(0, 0, 1, 2)], crs="EPSG:4326"
    )
    assert coastal_demand_share(raster_footprint(mask), dh) == 0.0


@pytest.mark.parametrize(
    "geometries, expected",
    [
        ([box(0, 0, 1, 2), box(1.2, 0, 2, 2)], 1.0),  # A coastal, B inland -> uncapped
        ([box(1.2, 0, 2, 2)], 0.0),  # inland only -> no sea access
    ],
)
def test_coastal_demand_share_uncapped_without_demand(geometries, expected):
    from scripts.build_surface_water_heat_potentials.demand_cap import (
        coastal_demand_share,
        raster_footprint,
    )

    nan = float("nan")
    # sea pixels only in the west column (lon 0..1)
    footprint = raster_footprint(_sst_mask([[15.0, nan, nan], [15.0, nan, nan]]))

    # no DH area carries demand (handle_missing_countries: fill) -> nothing to cap on
    dh = gpd.GeoDataFrame(
        {"Dem_GWh": [nan] * len(geometries)}, geometry=geometries, crs="EPSG:4326"
    )
    assert coastal_demand_share(footprint, dh) == expected

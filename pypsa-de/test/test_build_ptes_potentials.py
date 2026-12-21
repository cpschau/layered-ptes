# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
import xarray as xr
from rasterio.transform import from_origin
from shapely.geometry import box

from scripts.build_ptes_potentials import (
    area_by_groundwater_criterion,
    area_to_volume,
    build_ptes_potentials,
    eligible_area_in_region,
    groundwater_thresholds,
    potential_table,
)
from scripts.lib.validation.config.sector import SectorConfig

# DEA reference unit: 70,000 m3 on a 10,000 m2 lid (water-surface) area.
_REFERENCE = {"min_area": 10000, "unit_volume_m3": 70000}

# 400 m x 400 m of 10 m land-cover pixels in central Germany (EPSG:3035).
_WEST, _SOUTH, _RES, _SIZE = 4_300_000, 3_000_000, 10, 40


@pytest.fixture
def land_cover(tmp_path):
    """Land cover with one lid-sized and one ground-plot-sized eligible patch."""
    codes = np.zeros((_SIZE, _SIZE), dtype="uint8")
    codes[5:15, 5:15] = 21  # 10,000 m2: one lid area, half a pit's ground plot
    codes[20:30, 10:30] = 21  # 20,000 m2: exactly one pit's ground plot
    path = tmp_path / "land_cover.tif"
    profile = {
        "driver": "GTiff",
        "height": _SIZE,
        "width": _SIZE,
        "count": 1,
        "dtype": "uint8",
        "crs": "EPSG:3035",
        "transform": from_origin(_WEST, _SOUTH + _SIZE * _RES, _RES, _RES),
    }
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(codes, 1)
    with rasterio.open(path) as src:
        yield src


@pytest.mark.parametrize(
    ("land_take_factor", "expected_volume"),
    [
        (1.0, 70000.0),  # lid area only (the pre-factor upper bound)
        (2.0, 35000.0),  # DEA plot incl. embankments + 10% site works (default)
        (1.82, 70000.0 / 1.82),
    ],
)
def test_area_to_volume_applies_land_take_factor(land_take_factor, expected_volume):
    params = {**_REFERENCE, "land_take_factor": land_take_factor}
    # One reference lid area (10,000 m2) of eligible land.
    assert area_to_volume(10000.0, params) == pytest.approx(expected_volume)


def test_area_to_volume_scales_linearly_with_area():
    params = {**_REFERENCE, "land_take_factor": 2.0}
    assert area_to_volume(50000.0, params) == pytest.approx(
        5 * area_to_volume(10000.0, params)
    )


def test_land_take_factor_defaults_to_two():
    params = SectorConfig().district_heating.ptes.potential_limit
    assert params["land_take_factor"] == 2.0


def test_groundwater_defaults_keep_the_surface_criterion():
    params = SectorConfig().district_heating.ptes.potential_limit
    assert params["groundwater_criterion"] == "surface"
    assert params["max_groundwater_depth"] == -10


@pytest.mark.parametrize(
    ("excavation_depth", "pit_bottom_threshold"), [(11.3, -24.3), (0.0, -13.0)]
)
def test_pit_bottom_criterion_asks_13_m_below_the_excavated_bottom(
    excavation_depth, pit_bottom_threshold
):
    params = {"max_groundwater_depth": -10, "pit_excavation_depth_m": excavation_depth}

    thresholds = groundwater_thresholds(params)

    assert thresholds == pytest.approx(
        {"surface": -10.0, "pit_bottom": pit_bottom_threshold}
    )


def test_components_are_kept_per_criterion_by_their_water_table_depth():
    pixel_counts = np.array([10, 20, 30, 40])
    # Water table at 5, 15 and 30 m below surface; the last component lies
    # outside the groundwater raster.
    depths = np.array([-5.0, -15.0, -30.0, np.nan])

    areas = area_by_groundwater_criterion(
        pixel_counts, depths, {"surface": -10.0, "pit_bottom": -24.3}, pixel_area=100.0
    )

    assert areas.to_dict() == pytest.approx(
        {"no_screen": 10000.0, "surface": 5000.0, "pit_bottom": 3000.0}
    )


@pytest.mark.parametrize("screened", [False, True])
def test_patches_smaller_than_one_pit_ground_plot_are_dropped(land_cover, screened):
    thresholds = {"surface": -10.0, "pit_bottom": -24.3} if screened else None
    # Water table 30 m below the surface: every criterion keeps a patch.
    groundwater = (
        xr.Dataset(
            {"WTD": (("lat", "lon"), np.full((2, 2), -30.0))},
            coords={"lat": [49.0, 51.0], "lon": [9.0, 11.0]},
        )
        if screened
        else None
    )
    region = box(_WEST, _SOUTH, _WEST + _SIZE * _RES, _SOUTH + _SIZE * _RES)

    areas = eligible_area_in_region(
        region,
        land_cover,
        None,
        _RES,
        [21],
        min_patch_area=20000.0,
        groundwater=groundwater,
        thresholds=thresholds,
    )

    expected = dict.fromkeys(["no_screen", *(thresholds or {})], 20000.0)
    assert areas.to_dict() == pytest.approx(expected)


def test_dh_land_across_a_border_or_outside_every_region_stays_in_its_country(
    land_cover, tmp_path
):
    # One German DH area over the whole raster (30,000 m2 eligible): 5,000 m2
    # in a French region, 2,500 m2 in a hole outside every region.
    w, s = _WEST, _SOUTH
    regions = gpd.GeoDataFrame(
        {"name": ["DE0 0", "DE0 1", "FR0 0"]},
        geometry=[
            box(w - 1000, s - 1000, w + 200, s + 1000).difference(
                box(w - 1000, s - 1000, w + 150, s + 150)
            ),
            box(w + 200, s - 1000, w + 250, s + 1000),
            box(w + 250, s - 1000, w + 1000, s + 1000),
        ],
        crs="EPSG:3035",
    )
    dh_areas = gpd.GeoDataFrame(
        {"country": ["DE"]},
        geometry=[box(w, s, w + _SIZE * _RES, s + _SIZE * _RES)],
        crs="EPSG:3035",
    )
    params = {
        "enable": True,
        "excluder_resolution": _RES,
        "osm_landcover_codes": [21],
        "min_area": 100,
        "unit_volume_m3": 700,
        "land_take_factor": 1.0,
    }

    volumes = build_ptes_potentials(
        regions, dh_areas, set(), params, str(tmp_path / "land_cover.tif"), None
    )["ptes_volume_m3"]

    assert volumes.to_dict() == pytest.approx(
        {
            "DE0 0": area_to_volume(20000.0, params),
            "DE0 1": area_to_volume(10000.0, params),
            "FR0 0": 0.0,
        }
    )


def test_potential_table_reports_the_active_criterion_and_every_criterion():
    volumes = pd.DataFrame(
        {
            "no_screen": [9.0, np.inf],
            "surface": [5.0, np.inf],
            "pit_bottom": [3.0, np.inf],
        },
        index=pd.Index(["a", "b"], name="name"),
    )

    table = potential_table(volumes, "pit_bottom")

    assert table["ptes_volume_m3"].tolist() == [3.0, np.inf]
    assert table.columns.tolist() == [
        "ptes_volume_m3",
        "ptes_volume_m3_no_screen",
        "ptes_volume_m3_surface",
        "ptes_volume_m3_pit_bottom",
    ]


def test_potential_table_without_groundwater_keeps_one_column():
    volumes = pd.DataFrame({"no_screen": [9.0]}, index=pd.Index(["a"], name="name"))

    table = potential_table(volumes, "no_screen")

    assert table.columns.tolist() == ["ptes_volume_m3"]

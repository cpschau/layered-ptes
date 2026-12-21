# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Tests for the DH-area restriction and demand cap of geothermal heat potentials.

Geometries are defined directly in the equal-area projection (EPSG:3035) with a zero
buffer, so overlap areas - and hence each LAU's largest-overlap DH area - are exact.
"""

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from shapely.geometry import box

from scripts.build_geothermal_heat_potential import (
    get_heat_source_power,
    restrict_supply_to_dh_areas,
    scale_heat_source_power,
)

CRS = "EPSG:3035"


@pytest.fixture
def lau_regions():
    # L1 (supply 120) sits in DE 1 and overlaps A more than B; L2 (supply 40) in DE 2.
    return gpd.GeoDataFrame(
        {"GISCO_ID": ["L1", "L2"]},
        geometry=[box(0, 0, 3, 1), box(3, 0, 5, 1)],
        crs=CRS,
    ).set_index("GISCO_ID")


@pytest.fixture
def supply_potentials():
    # per-LAU annual energy [GWh]
    return pd.Series({"L1": 120.0, "L2": 40.0}, name="geothermal")


@pytest.fixture
def dh_areas():
    # A, B inside DE 1; C inside DE 2. L1 overlaps A (area 2) more than B (area 1),
    # so its whole supply lands in A -> the demand cap picks A's Dem, not B's.
    return gpd.GeoDataFrame(
        {"Label": ["A", "B", "C"], "Dem_GWh": [30.0, 100.0, np.nan]},
        geometry=[box(0, 0, 2, 1), box(2, 0, 3, 1), box(3, 0, 4, 1)],
        crs=CRS,
    )


@pytest.fixture
def regions_onshore():
    # DE 3 has no DH area -> must end up as zero.
    return gpd.GeoDataFrame(
        {"name": ["DE 1", "DE 2", "DE 3"]},
        geometry=[box(0, 0, 3, 1), box(3, 0, 5, 1), box(5, 0, 7, 1)],
        crs=CRS,
    ).set_index("name")


@pytest.mark.parametrize(
    "limit_by_demand, district_heating_loss, expected",
    [
        # whole-LAU assignment: L1 (120) -> A (largest overlap); L2 (40) -> C
        (False, 0.0, {"DE 1": 120.0, "DE 2": 40.0}),
        # caps: A min(120, 30)=30; C uncapped (NaN demand) -> proves L1 landed in A
        (True, 0.0, {"DE 1": 30.0, "DE 2": 40.0}),
        # cap grossed up by (1+loss): A min(120, 34.5)=34.5
        (True, 0.15, {"DE 1": 34.5, "DE 2": 40.0}),
    ],
)
def test_restrict_supply_to_dh_areas(
    lau_regions,
    supply_potentials,
    dh_areas,
    regions_onshore,
    limit_by_demand,
    district_heating_loss,
    expected,
):
    result = restrict_supply_to_dh_areas(
        supply_potentials=supply_potentials,
        lau_regions=lau_regions,
        dh_areas=dh_areas,
        regions_onshore=regions_onshore,
        dh_area_buffer=0.0,
        input_unit="GWh",
        limit_by_demand=limit_by_demand,
        district_heating_loss=district_heating_loss,
    )
    assert result.to_dict() == pytest.approx(expected)


def test_get_heat_source_power_zero_fills_regions_without_dh_areas(
    lau_regions, supply_potentials, dh_areas, regions_onshore
):
    # scaling_factor = 1 (output_unit == input_unit, full_load_hours == 1)
    result = get_heat_source_power(
        regions_onshore=regions_onshore,
        supply_potentials=supply_potentials,
        full_load_hours=1.0,
        input_unit="GWh",
        ignore_missing_data=False,
        lau_regions=lau_regions,
        dh_areas=dh_areas,
        dh_area_buffer=0.0,
        restrict_to_dh_areas=True,
        limit_by_demand=False,
        output_unit="GWh",
    )
    values = result.squeeze()
    assert values.reindex(["DE 1", "DE 2", "DE 3"]).to_dict() == pytest.approx(
        {"DE 1": 120.0, "DE 2": 40.0, "DE 3": 0.0}
    )


def test_get_heat_source_power_requires_dh_areas(
    lau_regions, supply_potentials, regions_onshore
):
    with pytest.raises(ValueError, match="dh_areas must be provided"):
        get_heat_source_power(
            regions_onshore=regions_onshore,
            supply_potentials=supply_potentials,
            full_load_hours=1.0,
            input_unit="GWh",
            ignore_missing_data=False,
            lau_regions=lau_regions,
            dh_areas=None,
            restrict_to_dh_areas=True,
        )


def potential_factor(forward, return_temperature, cop):
    """Geothermal potential per unit of the 15 K design potential, source at 65 degC."""
    names = ["DE 1", "DE 2"]
    forward_temperature = xr.DataArray(
        [[forward, forward]], dims=("time", "name"), coords={"name": names}
    )
    scaled = scale_heat_source_power(
        heat_source_power=pd.DataFrame({"heat_source_power": [1.0, 1.0]}, index=names),
        forward_temperature=forward_temperature,
        return_temperature=xr.DataArray(
            [return_temperature] * 2, dims="name", coords={"name": names}
        ),
        source_temperature=65.0,
        heat_source_cooling=6.0,
        cop=None if cop is None else xr.full_like(forward_temperature, cop),
    )
    return scaled.sel(name="DE 1").item()


@pytest.mark.parametrize(
    "forward, return_temperature, cop, by_lift, fixed",
    [
        # high lift: E = 45 * 2/3 = 30 K >= 6 K, the full cooling below the return
        (110.0, 59.0, 3.0, 12 / 15, 12 / 15),
        # low lift: E = 5 * 5/6 K < 6 K, only E below the return
        (70.0, 37.0, 6.0, (28 + 25 / 6) / 15, 34 / 15),
        # source at the forward temperature: direct use, continuous with direct use
        (65.0 + 1e-6, 37.0, 4.0, 28 / 15, 34 / 15),
        (65.0, 37.0, 4.0, 28 / 15, 34 / 15),
        (60.0, 37.0, 4.0, 28 / 15, 28 / 15),
        # source below the return: heat pump only, unchanged
        (90.0, 70.0, 4.0, 6 / 15, 6 / 15),
    ],
)
def test_scale_heat_source_power_cools_below_the_return_by_the_lift(
    forward, return_temperature, cop, by_lift, fixed
):
    assert potential_factor(forward, return_temperature, cop) == pytest.approx(
        by_lift, abs=1e-6
    )
    assert potential_factor(forward, return_temperature, None) == pytest.approx(fixed)

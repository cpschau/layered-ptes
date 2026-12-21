# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Polygon, box

from scripts.build_district_heating_subnodes import (
    _normalize_demand_share,
    extend_regions_onshore,
    identify_largest_district_heating_systems,
)
from scripts.lib.validation.config.sector import _SubnodesConfig


def test_normalize_demand_share_accepts_percent_values():
    assert _normalize_demand_share(50) == pytest.approx(0.5)


def test_subnodes_config_validates_demand_share_range():
    assert _SubnodesConfig(demand_share=50).demand_share == 50

    with pytest.raises(ValueError, match="demand_share"):
        _SubnodesConfig(demand_share=101)


def test_identify_largest_district_heating_systems_by_demand_share():
    dh_areas = gpd.GeoDataFrame(
        {
            "country": ["DE", "DE", "DE"],
            "Label": ["Alpha", "Beta", "Gamma"],
            "Dem_GWh": [60.0, 30.0, 10.0],
            "_selection_demand_GWh": [60.0, 30.0, 10.0],
        },
        geometry=[
            box(0.0, 0.0, 1.0, 1.0),
            box(2.0, 0.0, 3.0, 1.0),
            box(4.0, 0.0, 5.0, 1.0),
        ],
        crs="EPSG:3035",
    )
    regions_onshore = gpd.GeoDataFrame(
        {"name": ["DE1", "DE2", "DE3"]},
        geometry=[
            box(-0.5, -0.5, 1.5, 1.5),
            box(1.5, -0.5, 3.5, 1.5),
            box(3.5, -0.5, 5.5, 1.5),
        ],
        crs="EPSG:3035",
    ).set_index("name")

    subnodes = identify_largest_district_heating_systems(
        dh_areas,
        regions_onshore,
        n_subnodes=0,
        countries=["DE"],
        demand_share=0.8,
        selection_column="_selection_demand_GWh",
    )

    assert list(subnodes["name"]) == ["DE1 Alpha", "DE2 Beta"]
    assert list(subnodes["yearly_heat_demand_MWh"]) == [60000.0, 30000.0]


def test_demand_share_is_resolved_within_country_subset():
    """The share denominator must exclude countries without explicit subnodes."""
    dh_areas = gpd.GeoDataFrame(
        {
            "country": ["DE", "DE", "FR"],
            "Label": ["Alpha", "Beta", "Paris"],
            "Dem_GWh": [60.0, 40.0, 900.0],
            "_selection_demand_GWh": [60.0, 40.0, 900.0],
        },
        geometry=[
            box(0.0, 0.0, 1.0, 1.0),
            box(2.0, 0.0, 3.0, 1.0),
            box(4.0, 0.0, 5.0, 1.0),
        ],
        crs="EPSG:3035",
    )
    regions_onshore = gpd.GeoDataFrame(
        {"name": ["DE1", "DE2", "FR1"]},
        geometry=[
            box(-0.5, -0.5, 1.5, 1.5),
            box(1.5, -0.5, 3.5, 1.5),
            box(3.5, -0.5, 5.5, 1.5),
        ],
        crs="EPSG:3035",
    ).set_index("name")

    subnodes = identify_largest_district_heating_systems(
        dh_areas,
        regions_onshore,
        n_subnodes=0,
        countries=["DE"],
        demand_share=0.8,
        selection_column="_selection_demand_GWh",
    )

    # 80% of DE-only demand requires both systems (60 + 40 GWh/a).
    # If FR leaked into the denominator, Paris would be selected as well.
    assert list(subnodes["name"]) == ["DE1 Alpha", "DE2 Beta"]
    assert set(subnodes["country"]) == {"DE"}


def test_extend_regions_preserves_subnode_across_base_region_boundary():
    regions = gpd.GeoDataFrame(
        {"country": ["DE", "DE"]},
        geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1)],
        index=pd.Index(["DE1", "DE2"], name="name"),
        crs="EPSG:3035",
    )
    subnodes = gpd.GeoDataFrame(
        {
            "name": ["DE1 city"],
            "cluster": ["DE1"],
            "country": ["DE"],
        },
        geometry=[box(0.5, 0, 1.5, 1)],
        crs=regions.crs,
    )

    extended = extend_regions_onshore(regions, subnodes)

    assert extended.loc["DE1 city", "geometry"].equals(box(0.5, 0, 1.5, 1))
    assert extended.loc["DE1", "geometry"].equals(box(0, 0, 0.5, 1))
    assert extended.loc["DE2", "geometry"].equals(box(1.5, 0, 2, 1))
    assert extended.loc["DE1 city", "country"] == "DE"
    assert extended["country"].notna().all()
    assert all(
        extended.geometry.iloc[left].intersection(extended.geometry.iloc[right]).area
        == 0
        for left in range(len(extended))
        for right in range(left + 1, len(extended))
    )


@pytest.mark.parametrize(
    "geometry",
    [box(2, 0, 3, 1), box(1, 0, 2, 1)],
    ids=["outside", "boundary-only"],
)
def test_extend_regions_rejects_subnode_without_areal_parent_overlap(geometry):
    regions = gpd.GeoDataFrame(
        geometry=[box(0, 0, 1, 1)],
        index=pd.Index(["parent"], name="name"),
        crs="EPSG:3035",
    )
    subnodes = gpd.GeoDataFrame(
        {"name": ["parent city"], "cluster": ["parent"]},
        geometry=[geometry],
        crs=regions.crs,
    )

    with pytest.raises(ValueError, match="modeled onshore domain"):
        extend_regions_onshore(regions, subnodes)


def test_extend_regions_rejects_subnode_mapped_to_wrong_parent():
    regions = gpd.GeoDataFrame(
        {"country": ["XX", "XX"]},
        geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1)],
        index=pd.Index(["parent", "neighbour"], name="name"),
        crs="EPSG:3035",
    )
    subnodes = gpd.GeoDataFrame(
        {"name": ["parent city"], "cluster": ["parent"], "country": ["XX"]},
        geometry=[box(1.25, 0, 1.75, 1)],
        crs=regions.crs,
    )

    with pytest.raises(ValueError, match="declared parent cluster 'parent'"):
        extend_regions_onshore(regions, subnodes)


def test_extend_regions_rejects_country_mismatch_with_parent():
    regions = gpd.GeoDataFrame(
        {"country": ["DE"]},
        geometry=[box(0, 0, 1, 1)],
        index=pd.Index(["DE1"], name="name"),
        crs="EPSG:3035",
    )
    subnodes = gpd.GeoDataFrame(
        {"name": ["DE1 city"], "cluster": ["DE1"], "country": ["FR"]},
        geometry=[box(0.25, 0, 0.75, 1)],
        crs=regions.crs,
    )

    with pytest.raises(ValueError, match="parent cluster 'DE1' is in 'DE'"):
        extend_regions_onshore(regions, subnodes)


def test_extend_regions_clips_subnode_at_country_boundary():
    regions = gpd.GeoDataFrame(
        {"country": ["DE", "FR"]},
        geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1)],
        index=pd.Index(["DE1", "FR1"], name="name"),
        crs="EPSG:3035",
    )
    subnodes = gpd.GeoDataFrame(
        {"name": ["DE1 city"], "cluster": ["DE1"], "country": ["DE"]},
        geometry=[box(0.5, 0, 1.5, 1)],
        crs=regions.crs,
    )

    extended = extend_regions_onshore(regions, subnodes)

    assert extended.loc["DE1 city", "geometry"].equals(box(0.5, 0, 1, 1))
    assert extended.loc["DE1", "geometry"].equals(box(0, 0, 0.5, 1))
    assert extended.loc["FR1", "geometry"].equals(box(1, 0, 2, 1))


def test_extend_regions_rejects_overlapping_subnodes():
    regions = gpd.GeoDataFrame(
        geometry=[box(0, 0, 3000, 1000)],
        index=pd.Index(["parent"], name="name"),
        crs="EPSG:3035",
    )
    subnodes = gpd.GeoDataFrame(
        {
            "name": ["parent city-a", "parent city-b"],
            "cluster": ["parent", "parent"],
        },
        geometry=[box(0, 0, 1250, 1000), box(750, 0, 2000, 1000)],
        crs=regions.crs,
    )

    with pytest.raises(ValueError, match="must not materially overlap"):
        extend_regions_onshore(regions, subnodes)


def test_extend_regions_rejects_invalid_source_subnode_before_intersection():
    regions = gpd.GeoDataFrame(
        geometry=[box(0, 0, 2, 2)],
        index=pd.Index(["parent"], name="name"),
        crs="EPSG:3035",
    )
    bow_tie = Polygon([(0, 0), (2, 2), (2, 0), (0, 2), (0, 0)])
    subnodes = gpd.GeoDataFrame(
        {"name": ["parent city"], "cluster": ["parent"]},
        geometry=[bow_tie],
        crs=regions.crs,
    )

    with pytest.raises(ValueError, match="invalid or empty source geometry"):
        extend_regions_onshore(regions, subnodes)


def test_extend_regions_rejects_fully_covered_parent():
    regions = gpd.GeoDataFrame(
        geometry=[box(0, 0, 1, 1)],
        index=pd.Index(["parent"], name="name"),
        crs="EPSG:3035",
    )
    subnodes = gpd.GeoDataFrame(
        {"name": ["parent city"], "cluster": ["parent"]},
        geometry=[box(0, 0, 1, 1)],
        crs=regions.crs,
    )

    with pytest.raises(ValueError, match="residual base region must retain"):
        extend_regions_onshore(regions, subnodes)


def test_extend_regions_ignores_relative_precision_overlap_slivers():
    regions = gpd.GeoDataFrame(
        geometry=[box(0, 0, 3, 1)],
        index=pd.Index(["parent"], name="name"),
        crs="EPSG:3035",
    )
    subnodes = gpd.GeoDataFrame(
        {
            "name": ["parent city-a", "parent city-b"],
            "cluster": ["parent", "parent"],
        },
        geometry=[box(0, 0, 1 + 1e-12, 1), box(1, 0, 2, 1)],
        crs=regions.crs,
    )

    extended = extend_regions_onshore(regions, subnodes)

    assert extended.index.tolist() == [
        "parent",
        "parent city-a",
        "parent city-b",
    ]

# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Build per-region PTES storage-volume potentials.

This script computes an upper bound on pit thermal energy storage (PTES)
physical volume for each modeled onshore region (subnodes and base remnants
alike, when subnode modelling is enabled) by:

1. clipping district-heating (DH) areas to the regions of their own country;
   a piece in a foreign region or outside every region goes to the nearest
   own-country region, so no DH land is lost or exported across a border, and
   DH areas of countries outside the model drop out,
2. excluding non-eligible land within the clipped area using a LUISA
   land-cover raster (and optionally a Natura 2000 raster),
3. dropping connected patches of eligible land smaller than the ground plot
   of one reference pit, ``min_area * land_take_factor`` (20,000 m2 by
   default), because such a site cannot host a pit,
4. optionally filtering out sub-areas with shallow groundwater, and
5. converting the remaining eligible area to a storage volume using the
   lid area (``min_area``) and volume (``unit_volume_m3``) of a typical DEA
   reference PTES unit, divided by ``land_take_factor`` because the ground a
   pit occupies (embankments and site works) exceeds its water surface.

A patch is a 4-connected component of eligible pixels, measured within one
DH-area polygon clipped to its region and one ``TILE_SIZE`` (100 km) tile, so
a site cut by a region border, the edge between two DH-area polygons or a tile
edge is measured per piece and can fall below the minimum.

The groundwater screen keeps a connected patch of eligible land when the
water table at its centroid lies deeper than a threshold. ``groundwater_criterion``
selects it: ``surface`` (default) uses ``max_groundwater_depth`` below the
surface; ``pit_bottom`` requires the water table more than 13 m below the
excavated pit bottom, where the heat losses of a pit no longer depend on the
groundwater (Sifnaios et al. 2023 [1]_), i.e. deeper than
``pit_excavation_depth_m + 13`` m below the surface. With the screen on, the
output also carries the volume under every criterion and without the screen
(``ptes_volume_m3_<no_screen|surface|pit_bottom>``).

The result is a physical volume in m3; the energy ceiling is derived later
in ``add_ptes`` by multiplying with the model's effective volume->energy
factor (``nominal_m3_to_mwh = rho*c_p*dT_eff``), so a colder bottom
temperature correctly raises the energy a given volume can hold rather than
shrinking the ceiling. Regions for which no limit applies (feature disabled,
or region not selected as a target) carry ``np.inf``.

Mirrors the way geothermal/river-water potentials are constrained per
district-heating area, so PTES is treated consistently with the other
limited heat sources.

Relevant settings
-----------------
.. code:: yaml

    sector:
        district_heating:
            ptes:
                potential_limit:
                    enable: true
                    explicit_subnodes: true
                    remaining_regions: true
                    land_cover_codes: [21, 23, 32, 33]
                    excluder_resolution: 10
                    min_area: 10000
                    unit_volume_m3: 70000
                    land_take_factor: 2.0
                    natura: true
                    groundwater_depth: true
                    max_groundwater_depth: -10
                    groundwater_criterion: surface
                    pit_excavation_depth_m: 11.3

References
----------
.. [1] Sifnaios, I., Jensen, A. R., Furbo, S., Fan, J. (2023): Heat losses in
   water pit thermal energy storage systems in the presence of groundwater,
   Applied Thermal Engineering 235, 121382,
   https://doi.org/10.1016/j.applthermaleng.2023.121382.
"""

import logging
import os
import shutil
import sys
import tempfile
from contextlib import ExitStack

import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj
import rasterio
import xarray as xr
from atlite.gis import ExclusionContainer, shape_availability
from rasterio.windows import Window
from scipy import ndimage
from shapely.geometry import box as shapely_box

from scripts._helpers import configure_logging, set_scenario_config

# Cap GDAL's block cache before any raster driver initialises. The default is
# ~5% of physical RAM, which is tens of GB on large compute nodes and counts
# against the job's memory cgroup; a small fixed cache is ample for the windowed
# reads here.
os.environ.setdefault("GDAL_CACHEMAX", "512")  # megabytes

logger = logging.getLogger(__name__)

PTES_VOLUME = "ptes_volume_m3"
NO_SCREEN = "no_screen"
# Water table below the pit bottom beyond which groundwater no longer raises
# the heat losses (Sifnaios et al. 2023).
PIT_BOTTOM_CLEARANCE_M = 13.0


def stage_gdal_proj_data() -> str:
    """
    Copy the GDAL and PROJ resource directories (~4 MB) to node-local temp
    and point GDAL, rasterio and pyproj at the copies.

    GDAL stats its data directory and PROJ reads its sqlite database on every
    dataset open; this script opens several small datasets per polygon chunk.
    From a parallel file system under load each such access is a ~20 ms
    round trip, which dominated the runtime. Must run before the
    first raster is opened.
    """
    root = tempfile.mkdtemp(prefix="gdal_proj_data_")
    gdal_dst = os.path.join(root, "gdal")
    proj_dst = os.path.join(root, "proj")
    gdal_src = os.environ.get("GDAL_DATA", os.path.join(sys.prefix, "share", "gdal"))
    shutil.copytree(gdal_src, gdal_dst)
    shutil.copytree(pyproj.datadir.get_data_dir(), proj_dst)
    os.environ["GDAL_DATA"] = gdal_dst
    os.environ["PROJ_DATA"] = proj_dst
    pyproj.datadir.set_data_dir(proj_dst)
    return root


def _read_subnode_names(path: str | None) -> set[str]:
    if not path:
        return set()

    dh_subnodes = gpd.read_file(path)
    if dh_subnodes.empty:
        return set()
    if "name" not in dh_subnodes.columns:
        raise KeyError(
            f"Expected 'name' column in non-empty dh_subnodes file {path}, got columns {list(dh_subnodes.columns)}"
        )

    return set(dh_subnodes["name"].dropna())


def get_chunked_raster(
    src: rasterio.io.DatasetReader,
    bounds: tuple[float, float, float, float],
    buffer_distance: float = 1000,
) -> tuple[rasterio.io.DatasetReader | None, str | None]:
    """
    Return a windowed copy of the open raster ``src`` around ``bounds``
    (CRS-native units).

    A small temporary GeoTIFF is written to disk and opened for reading.
    Returns ``(dataset, temp_path)``, or ``(None, None)`` when ``bounds`` lies
    entirely outside the raster extent. The caller MUST close the dataset and
    ``os.unlink`` the temp path when done: the node's ``/tmp`` is tmpfs
    (RAM-backed), so undeleted temp rasters accumulate in memory and OOM the job.
    ``src`` stays open across calls: re-opening the source per chunk costs
    dozens of small metadata reads, which on a parallel file system under load
    dominate the runtime (~1 s per chunk, hours per run).
    """
    buffered_bounds = (
        bounds[0] - buffer_distance,
        bounds[1] - buffer_distance,
        bounds[2] + buffer_distance,
        bounds[3] + buffer_distance,
    )
    window = rasterio.windows.from_bounds(*buffered_bounds, transform=src.transform)
    # Compute the true intersection of the geometry window with the raster.
    # Clamping col_off/row_off alone is not enough: when the window starts far
    # before the raster origin (col_off << 0) and also ends before it
    # (col_off + width < 0), min(src.width - col_off_clamped, width) is
    # spuriously positive. Use explicit start/end clamping instead.
    col_start = max(0, int(window.col_off))
    col_end = min(src.width, int(window.col_off + window.width))
    row_start = max(0, int(window.row_off))
    row_end = min(src.height, int(window.row_off + window.height))
    width = max(0, col_end - col_start)
    height = max(0, row_end - row_start)
    if width == 0 or height == 0:
        return None, None
    window = Window(col_start, row_start, width, height)

    with tempfile.NamedTemporaryFile(suffix=".tif", delete=False) as temp:
        temp_path = temp.name

    with rasterio.open(
        temp_path,
        "w",
        driver="GTiff",
        height=window.height,
        width=window.width,
        count=src.count,
        dtype=src.dtypes[0],
        crs=src.crs,
        transform=src.window_transform(window),
        nodata=src.nodata,
    ) as dst:
        dst.write(src.read(window=window))

    return rasterio.open(temp_path), temp_path


def _release_raster(
    dataset: rasterio.io.DatasetReader | None, temp_path: str | None
) -> None:
    """Close a windowed raster and delete its temp file (tmpfs-safe cleanup)."""
    if dataset is not None:
        dataset.close()
    if temp_path is not None:
        try:
            os.unlink(temp_path)
        except OSError:
            pass


TILE_SIZE = 100_000  # metres (EPSG:3035); caps the shape_availability raster per call


def groundwater_thresholds(params: dict) -> dict[str, float]:
    """
    Return the water-table depth each groundwater criterion requires.

    Depths are in m, negative below the surface; land is kept where the water
    table lies deeper (more negative) than the threshold.
    """
    return {
        "surface": float(params["max_groundwater_depth"]),
        "pit_bottom": -(
            float(params["pit_excavation_depth_m"]) + PIT_BOTTOM_CLEARANCE_M
        ),
    }


def area_by_groundwater_criterion(
    pixel_counts: np.ndarray,
    water_table_depths: np.ndarray,
    thresholds: dict[str, float],
    pixel_area: float,
) -> pd.Series:
    """
    Return the eligible area in m2 per groundwater criterion.

    Each connected component of eligible pixels is kept under a criterion when
    the water table at its centroid lies deeper than the criterion's threshold;
    a component without a water-table value (NaN) is dropped under every
    criterion and kept only in ``no_screen``.
    """
    areas = {NO_SCREEN: pixel_counts.sum() * pixel_area}
    for criterion, threshold in thresholds.items():
        kept = water_table_depths < threshold
        areas[criterion] = pixel_counts[kept].sum() * pixel_area
    return pd.Series(areas, dtype=float)


def potential_table(volumes: pd.DataFrame, active: str) -> pd.DataFrame:
    """Return the active criterion's volume and, with a screen, every criterion's."""
    table = volumes[[active]].rename(columns={active: PTES_VOLUME})
    if volumes.columns.tolist() == [NO_SCREEN]:
        return table
    return table.join(volumes.add_prefix(f"{PTES_VOLUME}_"))


def eligible_area_in_region(
    geometry,
    land_cover_src: rasterio.io.DatasetReader,
    natura_src: rasterio.io.DatasetReader | None,
    excluder_resolution: int,
    osm_landcover_codes: list[int],
    min_patch_area: float,
    groundwater: xr.Dataset | None = None,
    thresholds: dict[str, float] | None = None,
) -> float | pd.Series:
    """
    Eligible PTES land area inside ``geometry`` in m², tiled to bound memory.

    Returns the area per groundwater criterion (see
    :func:`area_by_groundwater_criterion`) of the connected patches of at
    least ``min_patch_area`` m², or 0.0 when no such patch exists.

    ``shape_availability`` allocates a raster sized by the geometry's bounding
    box at ``excluder_resolution``; some DH-area parts have a bbox spanning
    ~1500 km (data artefacts), which would need ~90 GB and OOM. When a geometry's
    bbox exceeds ``TILE_SIZE`` in either dimension, it is split into a grid of
    ``TILE_SIZE`` tiles, each processed independently and the areas summed. Tiles
    partition space, so every eligible pixel is counted at most once; a patch
    cut by a tile edge is measured per piece, so a site straddling an edge can
    fall below ``min_patch_area``.
    """
    minx, miny, maxx, maxy = geometry.bounds
    if (maxx - minx) <= TILE_SIZE and (maxy - miny) <= TILE_SIZE:
        return _eligible_area_bounded(
            geometry,
            land_cover_src,
            natura_src,
            excluder_resolution,
            osm_landcover_codes,
            min_patch_area,
            groundwater,
            thresholds,
        )

    total = 0.0
    x = minx
    while x < maxx:
        y = miny
        while y < maxy:
            tile = shapely_box(x, y, min(x + TILE_SIZE, maxx), min(y + TILE_SIZE, maxy))
            piece = geometry.intersection(tile)
            if not piece.is_empty:
                total += _eligible_area_bounded(
                    piece,
                    land_cover_src,
                    natura_src,
                    excluder_resolution,
                    osm_landcover_codes,
                    min_patch_area,
                    groundwater,
                    thresholds,
                )
            y += TILE_SIZE
        x += TILE_SIZE
    return total


def _eligible_area_bounded(
    geometry,
    land_cover_src: rasterio.io.DatasetReader,
    natura_src: rasterio.io.DatasetReader | None,
    excluder_resolution: int,
    osm_landcover_codes: list[int],
    min_patch_area: float,
    groundwater: xr.Dataset | None = None,
    thresholds: dict[str, float] | None = None,
) -> float | pd.Series:
    """
    Compute the eligible PTES land area inside ``geometry`` in m².

    Eligibility is defined as land-cover pixels matching ``osm_landcover_codes``
    (OSM-based land cover raster from HeiDATA, Heidelberg University),
    optionally outside any Natura 2000 protected area, inside a connected
    patch of at least ``min_patch_area`` m², and optionally with a
    sufficiently deep groundwater table.

    The eligible area is derived directly from the boolean availability raster
    returned by :func:`atlite.gis.shape_availability`: each ``True`` pixel
    represents ``excluder_resolution**2`` m² of eligible land, so the area is a
    pixel count. This avoids vectorising every eligible pixel into a shapely
    square and dissolving millions of them with ``union_all`` (the dominant
    memory cost for large DH areas). Connected components and their centroids
    come from ``scipy.ndimage`` rather than polygon unions, preserving the
    original per-component-centroid groundwater test.
    """
    bounds = geometry.bounds
    land_cover, lc_tmp = get_chunked_raster(land_cover_src, bounds)
    if land_cover is None:
        return 0.0

    natura, nat_tmp = None, None
    try:
        # Clip geometry to the chunked raster's extent (EPSG:3035).
        geometry = geometry.intersection(shapely_box(*land_cover.bounds))
        if geometry.is_empty:
            return 0.0
        if natura_src is not None:
            natura, nat_tmp = get_chunked_raster(natura_src, bounds)

        excluder = ExclusionContainer(crs=3035, res=excluder_resolution)
        excluder.add_raster(
            land_cover,
            codes=osm_landcover_codes,
            invert=True,
            crs=3035,
        )
        if natura is not None:
            excluder.add_raster(
                natura,
                codes=[1],
                invert=False,
                crs=3035,
            )

        region = gpd.GeoDataFrame(geometry=[geometry], crs="EPSG:3035")
        # shape_availability returns a boolean array: True = eligible, False =
        # excluded/outside. Grid resolution is excluder_resolution (metres,
        # EPSG:3035), so each True pixel is excluder_resolution**2 m².
        band, transform = shape_availability(region.geometry, excluder)
        pixel_area = float(excluder_resolution) ** 2

        # Keep only connected eligible components that hold one pit's ground
        # plot. ndimage.label uses 4-connectivity by default, matching the
        # original behaviour where per-pixel squares merge across shared edges
        # (but not shared corners) under union_all + explode.
        labeled, n_components = ndimage.label(band)
        pixel_counts = np.bincount(labeled.ravel(), minlength=n_components + 1)[1:]
        labels = np.flatnonzero(pixel_counts * pixel_area >= min_patch_area) + 1
        if labels.size == 0:
            return 0.0
        pixel_counts = pixel_counts[labels - 1]

        if groundwater is None or thresholds is None:
            return pd.Series({NO_SCREEN: pixel_counts.sum() * pixel_area})

        # Groundwater constraint: keep only components whose centroid
        # water-table depth is deeper than each criterion's threshold.
        centroids = ndimage.center_of_mass(band, labeled, index=labels)
        rows = [c[0] for c in centroids]
        cols = [c[1] for c in centroids]
        xs, ys = rasterio.transform.xy(transform, rows, cols)
        centroids_4326 = gpd.GeoSeries(
            gpd.points_from_xy(np.atleast_1d(xs), np.atleast_1d(ys)),
            crs=land_cover.crs,
        ).to_crs("EPSG:4326")

        lon_bounds = groundwater["lon"].values
        lat_bounds = groundwater["lat"].values
        min_lon, max_lon = float(np.min(lon_bounds)), float(np.max(lon_bounds))
        min_lat, max_lat = float(np.min(lat_bounds)), float(np.max(lat_bounds))

        depths = np.full(labels.size, np.nan)
        for comp_idx, point in enumerate(centroids_4326):
            if not (min_lon <= point.x <= max_lon and min_lat <= point.y <= max_lat):
                continue
            try:
                depths[comp_idx] = float(
                    groundwater["WTD"]
                    .sel(lon=point.x, lat=point.y, method="nearest")
                    .item()
                )
            except (KeyError, ValueError, IndexError):
                continue

        return area_by_groundwater_criterion(
            pixel_counts, depths, thresholds, pixel_area
        )
    finally:
        _release_raster(land_cover, lc_tmp)
        _release_raster(natura, nat_tmp)


def build_ptes_potentials(
    regions_onshore: gpd.GeoDataFrame,
    dh_areas: gpd.GeoDataFrame,
    subnode_names: set[str],
    params: dict,
    osm_land_cover_path: str,
    natura_path: str | None,
    groundwater_path: str | None = None,
) -> pd.DataFrame:
    """
    Build a per-region PTES energy capacity potential table.

    Parameters
    ----------
    regions_onshore : geopandas.GeoDataFrame
        Onshore region geometries (extended with subnodes when subnode
        modelling is enabled). Must contain a ``name`` column or a
        ``name``-named index.
    dh_areas : geopandas.GeoDataFrame
        District-heating area geometries (one row per DH area) with a
        ``country`` column.
    subnode_names : set[str]
        Names of regions corresponding to explicit DH subnodes. Used to
        decide whether to apply the limit per region (vs. the aggregated
        base-region remnants).
    params : dict
        Contents of ``sector.district_heating.ptes.potential_limit``.
        Switches ``explicit_subnodes`` and ``remaining_regions`` decide
        which set of regions is limited.
    osm_land_cover_path : str
        Path to the OSM-based land-cover raster (EPSG:3035, from HeiDATA).
    natura_path : str | None
        Path to the Natura 2000 raster, or ``None`` when not used.
    groundwater_path : str | None
        Path to a NetCDF dataset providing water-table depth (variable
        ``WTD``, dims ``lon``/``lat``, in metres, sign convention with
        ``WTD < 0`` for "below surface"), or ``None`` to skip the
        groundwater filter.

    Returns
    -------
    pandas.DataFrame
        Column ``ptes_volume_m3`` (m3) under the active groundwater criterion,
        indexed by region name, plus ``ptes_volume_m3_<criterion>`` for every
        criterion when the groundwater screen is on. Regions outside the
        targeted set carry ``np.inf`` (no limit).
    """
    regions = regions_onshore.to_crs("EPSG:3035").copy()
    if "name" not in regions.columns:
        regions = regions.reset_index()
    regions = regions[["name", "geometry"]]

    unlimited = pd.DataFrame({PTES_VOLUME: np.inf}, index=regions["name"])
    if not params.get("enable", False):
        return unlimited

    limit_explicit_subnodes = params.get("explicit_subnodes", True)
    limit_remaining_regions = params.get("remaining_regions", True)
    if not limit_explicit_subnodes and not limit_remaining_regions:
        return unlimited

    if not osm_land_cover_path:
        raise ValueError(
            "PTES potential limiting is enabled but no OSM land-cover raster path "
            "was provided. Check that the HeiDATA storage input is wired in."
        )

    target_names = []
    if limit_explicit_subnodes:
        target_names.extend(name for name in regions["name"] if name in subnode_names)
    if limit_remaining_regions:
        target_names.extend(
            name for name in regions["name"] if name not in subnode_names
        )
    target_names = pd.Index(dict.fromkeys(target_names))

    if target_names.empty:
        return unlimited

    thresholds = (
        groundwater_thresholds(params)
        if groundwater_path and params.get("max_groundwater_depth") is not None
        else None
    )
    active = params.get("groundwater_criterion", "surface") if thresholds else NO_SCREEN
    potentials = pd.DataFrame(
        np.inf, index=regions["name"], columns=[NO_SCREEN, *(thresholds or {})]
    )
    # Targets get 0 by default; eligible area found below lifts that.
    potentials.loc[target_names] = 0.0

    dh_regions = assign_dh_land(dh_areas.to_crs(regions.crs), regions)
    dh_regions = dh_regions[dh_regions["name"].isin(target_names)]

    if dh_regions.empty:
        return potential_table(potentials, active)

    # Split MultiPolygon overlay rows into individual polygons. A DH area whose
    # parts are scattered across the map is stored as one MultiPolygon whose
    # bounding box can span a continent; shape_availability then allocates a
    # raster sized by that bbox (~90 GB at 10 m -> OOM), even though each part is
    # small. Per-part bboxes are compact and the eligible area is additive over
    # parts, so the result is unchanged.
    dh_regions = dh_regions.explode(index_parts=False).reset_index(drop=True)

    groundwater = xr.open_dataset(groundwater_path) if thresholds else None
    cwd = os.getcwd()
    try:
        with ExitStack() as rasters:
            land_cover_src = rasters.enter_context(rasterio.open(osm_land_cover_path))
            natura_src = (
                rasters.enter_context(rasterio.open(natura_path))
                if natura_path
                else None
            )
            # GDAL probes its in-memory dataset names ("MEM:::...") as relative
            # paths on every open; keep those lookups on node-local disk rather
            # than on the parallel file system holding the working directory.
            os.chdir(tempfile.gettempdir())
            _accumulate_potentials(
                potentials,
                dh_regions,
                land_cover_src,
                natura_src,
                params,
                groundwater,
                thresholds,
            )
    finally:
        os.chdir(cwd)
        if groundwater is not None:
            groundwater.close()

    return potential_table(potentials, active)


def assign_dh_land(
    dh_areas: gpd.GeoDataFrame, regions: gpd.GeoDataFrame
) -> gpd.GeoDataFrame:
    """
    Split DH areas into pieces, each on a region of the area's own country.

    A piece inside an own-country region keeps that region; the rest of the
    area (in a foreign region or outside every region) goes to the nearest
    own-country region. DH areas of countries outside the model are dropped.

    Parameters
    ----------
    dh_areas : geopandas.GeoDataFrame
        DH area geometries with a ``country`` column.
    regions : geopandas.GeoDataFrame
        Regions with ``name`` and ``geometry`` columns and the country code as
        the first two characters of ``name``.

    Returns
    -------
    geopandas.GeoDataFrame
        Single-part pieces with columns ``name`` and ``geometry``.
    """
    countries = regions["name"].str[:2]
    dropped = ~dh_areas["country"].isin(countries)
    logger.info(f"Dropping {dropped.sum()} DH areas of countries outside the model")
    pieces = []
    for country, areas in dh_areas[~dropped].groupby("country"):
        own = regions[countries == country]
        areas = areas[["geometry"]]
        inside = gpd.overlay(areas, own, how="intersection")
        rest = gpd.overlay(areas, own[["geometry"]], how="difference")
        rest = rest.explode(index_parts=False).reset_index(drop=True)
        nearest = gpd.sjoin_nearest(rest, own)
        pieces += [inside, nearest[~nearest.index.duplicated()][["name", "geometry"]]]
    return pd.concat(pieces, ignore_index=True)


def area_to_volume(area_m2: float | pd.Series, params: dict) -> float | pd.Series:
    """
    Convert eligible land area (m2) to buildable PTES volume (m3).

    ``min_area``/``unit_volume_m3`` give the lid (water-surface) footprint of the
    DEA reference unit, but the clipped land is a ground plot. The ground a pit
    occupies - outer edge of the embankment plus site works - is larger, so the
    lid density is divided by ``land_take_factor`` (ground plot / lid area).
    """
    lid_density = params["unit_volume_m3"] / params["min_area"]
    return area_m2 * lid_density / params["land_take_factor"]


def _accumulate_potentials(
    potentials: pd.DataFrame,
    dh_regions: gpd.GeoDataFrame,
    land_cover_src: rasterio.io.DatasetReader,
    natura_src: rasterio.io.DatasetReader | None,
    params: dict,
    groundwater: xr.Dataset | None,
    thresholds: dict[str, float] | None,
) -> None:
    """Fill ``potentials`` in place with the eligible volume per DH region."""
    # A patch must fit the ground plot of one reference pit.
    min_patch_area = params["min_area"] * params["land_take_factor"]
    # Iterate per individual DH area polygon clipped to each region.
    # Dissolving by name first would merge all DH areas in a large cluster
    # into one multi-polygon whose bounding box can be hundreds of km wide,
    # causing atlite's projected_mask to allocate a huge array (OOM).
    for region_name, group in dh_regions.groupby("name"):
        total_area_m2 = 0.0
        for geom in group.geometry:
            total_area_m2 += eligible_area_in_region(
                geom,
                land_cover_src,
                natura_src,
                params["excluder_resolution"],
                params["osm_landcover_codes"],
                min_patch_area,
                groundwater=groundwater,
                thresholds=thresholds,
            )
        potentials.loc[region_name] = area_to_volume(total_area_m2, params)


if __name__ == "__main__":
    if "snakemake" not in globals():
        from scripts._helpers import mock_snakemake

        snakemake = mock_snakemake(
            "build_ptes_potentials",
            clusters=48,
            planning_horizons=2045,
        )

    configure_logging(snakemake)
    set_scenario_config(snakemake)
    data_dir = stage_gdal_proj_data()
    # one CPLE_AppDefined nodata warning per chunk, ~40 k lines per run
    logging.getLogger("rasterio._err").setLevel(logging.ERROR)

    params = snakemake.params.potential_limit
    regions_onshore = gpd.read_file(snakemake.input.regions_onshore)
    dh_areas = gpd.read_file(snakemake.input.dh_areas)

    subnode_names = _read_subnode_names(snakemake.input.get("dh_subnodes"))

    natura_path = snakemake.input.get("natura") or None
    groundwater_path = snakemake.input.get("groundwater_depth") or None
    ptes_potentials = build_ptes_potentials(
        regions_onshore,
        dh_areas,
        subnode_names,
        params,
        snakemake.input.get("osm_land_cover", ""),
        natura_path,
        groundwater_path,
    )

    logger.info(f"Writing PTES potentials to {snakemake.output.ptes_potentials}")
    ptes_potentials.to_csv(snakemake.output.ptes_potentials, index_label="name")
    shutil.rmtree(data_dir, ignore_errors=True)

# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Per-DH-area demand cap for gridded surface-water heat potentials.

Each district-heating (DH) area can absorb at most its annual generated heat,
``Dem_GWh * (1 + district_heating_loss)`` (useful demand grossed up for network
losses). The gridded source potential attributed to a DH area is scaled down to
that ceiling, giving the utilisation potential of Manz et al. (2024) at the DH-area
resolution. The cap is a per-pixel factor in (0, 1], so it only ever reduces power.
"""

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio.features
import rioxarray  # noqa: F401  # register the xarray ``.rio`` accessor
import xarray as xr
from shapely import union_all
from shapely.geometry import shape

GWH_TO_MWH = 1e3


def raster_footprint(mask: xr.DataArray):
    """
    Vectorise the valid (non-zero, non-NaN) pixels of a georeferenced 2D raster.

    Parameters
    ----------
    mask : xr.DataArray
        2D raster (``latitude``/``longitude``) with a rioxarray CRS; used to mark
        where data exists (e.g. sea-water temperature pixels).

    Returns
    -------
    shapely geometry or None
        Union of the valid-pixel footprints, or None if there are none.
    """
    mask = mask.transpose("latitude", "longitude").rio.set_spatial_dims(
        x_dim="longitude", y_dim="latitude"
    )
    valid = np.isfinite(mask.values) & (mask.values != 0)
    if not valid.any():
        return None
    geoms = [
        shape(geom)
        for geom, value in rasterio.features.shapes(
            valid.astype("uint8"), mask=valid, transform=mask.rio.transform()
        )
        if value == 1
    ]
    return union_all(geoms) if geoms else None


def coastal_demand_share(footprint, dh_in_region: gpd.GeoDataFrame) -> float:
    """
    Demand share of the DH areas that reach a source footprint (e.g. the sea).

    Parameters
    ----------
    footprint : shapely geometry or None
        Geometry a DH area must intersect to count (e.g. the sea-water footprint).
    dh_in_region : gpd.GeoDataFrame
        DH-area polygons assigned to the region, with a ``Dem_GWh`` column (may be NaN).

    Returns
    -------
    float
        ``sum Dem_GWh(coastal) / sum Dem_GWh(all)`` in [0, 1]. When no DH area carries
        demand (e.g. ``handle_missing_countries: fill``) there is nothing to cap on, so
        a region that reaches the footprint is left uncapped (1.0, the sea heat pump is
        bounded only by the node's own DH peak) -- matching the NaN-demand passthrough
        of the other surface-water sources. Returns 0 if there is no footprint, no DH
        area, or no DH area reaches the footprint.
    """
    if footprint is None or dh_in_region.empty:
        return 0.0
    coastal = dh_in_region[dh_in_region.intersects(footprint)]
    if coastal.empty:
        return 0.0
    total_demand = float(dh_in_region["Dem_GWh"].sum())
    if total_demand <= 0:
        return 1.0
    return float(coastal["Dem_GWh"].sum()) / total_demand


def _rasterize_dh_ids(energy_per_pixel: xr.DataArray, dh_areas) -> xr.DataArray:
    """Map each grid pixel to the row index of the DH area covering it (-1 if none)."""
    dh_ids = rasterio.features.rasterize(
        ((geom, i) for i, geom in enumerate(dh_areas.geometry)),
        out_shape=(energy_per_pixel.rio.height, energy_per_pixel.rio.width),
        transform=energy_per_pixel.rio.transform(),
        fill=-1,
        dtype="int32",
    )
    return xr.DataArray(
        dh_ids,
        coords={
            "latitude": energy_per_pixel["latitude"],
            "longitude": energy_per_pixel["longitude"],
        },
        dims=("latitude", "longitude"),
        name="dh_id",
    )


def demand_cap_factor(
    energy_per_pixel: xr.DataArray,
    dh_areas,
    district_heating_loss: float,
) -> xr.DataArray:
    """
    Per-pixel scaling in (0, 1] capping each DH area at its grossed-up demand.

    Parameters
    ----------
    energy_per_pixel : xr.DataArray
        Annual heat energy per grid pixel [MWh], dims ``latitude``/``longitude``,
        georeferenced (rioxarray ``.rio`` accessor with a CRS written).
    dh_areas : gpd.GeoDataFrame
        DH-area polygons with a ``Dem_GWh`` column (annual demand, may be NaN).
    district_heating_loss : float
        Fractional DH distribution loss; the cap is on generated heat.

    Returns
    -------
    xr.DataArray
        Per-pixel factor (``latitude``/``longitude``), 1 where uncapped.
    """
    energy_per_pixel = energy_per_pixel.transpose("latitude", "longitude")
    energy_per_pixel = energy_per_pixel.rio.set_spatial_dims(
        x_dim="longitude", y_dim="latitude"
    )
    dh_areas = dh_areas.to_crs(energy_per_pixel.rio.crs)

    dh_id = _rasterize_dh_ids(energy_per_pixel, dh_areas)
    energy_by_dh = energy_per_pixel.groupby(dh_id).sum()
    energy_by_dh = energy_by_dh.compute()

    demand_mwh = (
        dh_areas["Dem_GWh"].to_numpy() * (1.0 + district_heating_loss) * GWH_TO_MWH
    )

    factor_by_id: dict[int, float] = {}
    for group in np.asarray(energy_by_dh["dh_id"].values):
        group = int(group)
        energy = float(energy_by_dh.sel(dh_id=group))
        if group < 0 or energy <= 0:
            factor_by_id[group] = 1.0
            continue
        demand = demand_mwh[group]
        factor_by_id[group] = min(1.0, demand / energy) if np.isfinite(demand) else 1.0

    factors = pd.Series(dh_id.values.ravel()).map(factor_by_id).fillna(1.0).to_numpy()
    return xr.DataArray(
        factors.reshape(dh_id.shape),
        coords=dh_id.coords,
        dims=dh_id.dims,
    )


def volume_share_cap_factor(
    parts: gpd.GeoDataFrame,
    value_col: str,
    dh_areas: gpd.GeoDataFrame,
    energy_total: float,
    district_heating_loss: float,
) -> float:
    """
    Scalar cap factor for a source whose energy scales with a region-total ``value``.

    Used for the lake model, where a region's heat power is one time series proportional
    to total lake volume and driven by a region-averaged temperature (so the temporal
    shape is uniform). Each source part (lake) is assigned to the DH area containing its
    representative point; the part's energy is ``energy_total * value_part / value_total``
    and is capped at ``Dem_GWh * (1 + district_heating_loss)``. The returned factor is the
    capped-to-uncapped energy ratio and is applied uniformly to the time series.

    Parameters
    ----------
    parts : gpd.GeoDataFrame
        Source parts (e.g. lake polygons) with a ``value_col`` column and geometry.
    value_col : str
        Column whose sum the region energy is proportional to (e.g. lake volume).
    dh_areas : gpd.GeoDataFrame
        DH-area polygons with a ``Dem_GWh`` column (annual demand, may be NaN).
    energy_total : float
        Annual energy of the whole region [MWh].
    district_heating_loss : float
        Fractional DH distribution loss; the cap is on generated heat.

    Returns
    -------
    float
        Uniform scaling factor in (0, 1].
    """
    value_total = float(parts[value_col].sum())
    if value_total <= 0 or energy_total <= 0:
        return 1.0

    points = parts.copy()
    points["geometry"] = parts.representative_point()
    joined = gpd.sjoin(
        points, dh_areas.to_crs(parts.crs), how="left", predicate="within"
    )
    joined = joined[~joined.index.duplicated(keep="first")]

    capped_value = 0.0
    for dem_gwh, value in zip(joined["Dem_GWh"], joined[value_col]):
        energy = energy_total * value / value_total
        if not np.isfinite(dem_gwh) or energy <= 0:
            capped_value += value
            continue
        demand = dem_gwh * (1.0 + district_heating_loss) * GWH_TO_MWH
        capped_value += value * min(1.0, demand / energy)

    return capped_value / value_total

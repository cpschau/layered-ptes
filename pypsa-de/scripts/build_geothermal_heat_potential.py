# SPDX-FileCopyrightText: : 2020-2024 The PyPSA-Eur Authors
#
# SPDX-License-Identifier: MIT
"""
Build geothermal heat source potentials for district heating networks.

This script maps and aggregates geothermal heat source potentials from LAU-level
data to onshore regions. It converts supply potentials from Manz et al. (2024)
to technical potentials (MW) and scales them based on the actual temperature
differences in the district heating system.

Temperature-Based Scaling
-------------------------
Manz et al. (2024) assume a design temperature difference of 15 K when computing
geothermal heat potentials. This script scales the potentials based on the actual
temperature delta achievable in the district heating system:

a) If source_temperature > forward_temperature (direct utilisation), potentials simply scale linearly in both directions, depending on the actual temperature difference (source_temperature - return_temperature):
   scale_factor = (source_temperature - return_temperature) / 15 K

b) If forward_temperature >= source_temperature > return_temperature (preheating), the actual temperature difference is increased by the additional cooling through the geothermal-sourced heat pump (solved per time step in `build_heat_source_profiles`):
   scale_factor = (source_temperature - return_temperature + heat_source_cooling) / 15 K

   With ``heat_source_cooling_by_lift`` the cooling below the return is the one the lift-sized split (``heat_source_boosting_by_lift``) extracts, min(heat_source_cooling, (forward_temperature - source_temperature)(1 - 1/COP)), with the geothermal heat-pump COP from `build_heat_source_profiles`; case b then meets case a at source_temperature = forward_temperature.

c) If source_temperature <= return_temperature (heat pump only), the actual temperature difference is only the exploitation induced by the heat pump:
   scale_factor = heat_source_cooling / 15 K

This results in time-varying heat source power profiles that reflect the actual
extractable heat capacity at each timestep.

Relevant Settings
-----------------
.. code:: yaml

    sector:
        district_heating:
            heat_source_cooling: 6  # K
            heat_source_cooling_by_lift: false
            geothermal:
                constant_temperature_celsius: 65
            limited_heat_sources:
                geothermal:
                    ignore_missing_regions: false
            restrict_geothermal_potential_to_dh_areas: false
            limit_potential_by_demand: false

Inputs
------
- ``data/isi_heat_utilisation_potentials.xlsx``: Heat potentials from Manz et al. (2024)
- ``resources/<run_name>/regions_onshore_base_s_{clusters}.geojson``: Onshore regions
- ``resources/<run_name>/dh_areas_base_s_{clusters}.geojson``: District-heating area polygons
- ``resources/<run_name>/central_heating_forward_temperature_profiles_base_s_{clusters}_{planning_horizons}.nc``: Forward temperature profiles
- ``resources/<run_name>/central_heating_return_temperature_profiles_base_s_{clusters}_{planning_horizons}.nc``: Return temperature profiles
- ``resources/<run_name>/heat_source_cooling_profiles_base_s_{clusters}_{planning_horizons}.nc``: Heat-pump source cooling
- ``resources/<run_name>/cop_profiles_base_s_{clusters}_{planning_horizons}.nc``: Heat-pump COP, read with ``heat_source_cooling_by_lift``
- ``data/lau_regions.zip``: LAU region geometries

Outputs
-------
- ``resources/<run_name>/heat_source_power_geothermal_base_s_{clusters}_{planning_horizons}.csv``:
  Time-varying geothermal heat source power (MW) with time as index and regions as columns.

Raises
------
ValueError
    If LAU regions in ISI heat potentials are missing from the LAU Regions data.
ValueError
    If onshore regions outside EU-27 have no heat source power and ignore_missing_regions is False.

Source
------
Manz et al. 2024: "Spatial analysis of renewable and excess heat potentials for
climate-neutral district heating in Europe", Renewable Energy, vol. 224, no. 120111,
https://doi.org/10.1016/j.renene.2024.120111
"""

import logging

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr

from scripts._helpers import configure_logging, set_scenario_config

logger = logging.getLogger(__name__)

ISI_TEMPERATURE_SCENARIOS = {
    65: "low_temperatures",
    85: "high_temperatures",
}
FULL_LOAD_HOURS = 4000
# 3000 for petrothermal

PYPSA_EUR_UNIT = "MWh"

GEOTHERMAL_SOURCE = (
    "Hydrothermal "  # trailing space for hydrothermal necessary to get correct column
)

DESIGN_TEMPERATURE_DIFFERENCE = (
    15  # K - assumed temperature difference for geothermal sources in Manz et al. 2024
)

# Equal-area projection for buffering DH areas and measuring LAU-DH overlap areas.
EQUAL_AREA_CRS = "EPSG:3035"


def scale_heat_source_power(
    heat_source_power: pd.Series,
    forward_temperature: xr.DataArray,
    return_temperature: xr.DataArray,
    source_temperature: float,
    heat_source_cooling: float,
    cop: xr.DataArray | None = None,
) -> xr.DataArray:
    """
    Scale heat source power based on temperature differences.

    Manz et al. 2024 assume a temperature difference of 15K for geothermal heat
    sources. This function scales the heat source power based on the actual
    temperature difference in the district heating system.

    The scaling logic follows three cases:
    a) If source_temperature > forward_temperature:
       scale_factor = (source_temperature - return_temperature) / 15K
    b) Elif source_temperature > return_temperature:
       scale_factor = (source_temperature - return_temperature + heat_source_cooling) / 15K
    c) Else:
       scale_factor = heat_source_cooling / 15K

    With ``cop`` (``heat_source_cooling_by_lift``) case b cools the source
    below the return only as far as the lift-sized split of
    ``build_heat_source_profiles`` needs: the evaporator takes
    E = (forward_temperature - source_temperature)(1 - 1/COP) per unit of
    source water, so the cooling below the return is
    min(heat_source_cooling, E). Case b then meets case a at
    source_temperature = forward_temperature.

    Parameters
    ----------
    heat_source_power : pd.Series
        Base heat source power per region [MW]. Index: region names.
    forward_temperature : xr.DataArray
        Forward temperature profiles [°C]. Dims: (time, name).
    return_temperature : xr.DataArray
        Return temperature profiles [°C]. Dims: (name,).
    source_temperature : float
        Constant geothermal source temperature [°C].
    heat_source_cooling : float | xr.DataArray
        Temperature drop in heat source when extracting heat via heat pump [K].
        Either a flat value or the solved cooling profile with dims (time, name).
    cop : xr.DataArray, optional
        COP profile of the geothermal heat pump [-]. Dims: (time, name). If
        given, case b uses the lift-sized cooling below the return.

    Returns
    -------
    xr.DataArray
        Scaled heat source power [MW]. Dims: (time, name).
    """
    # Ensure alignment of regions
    regions = heat_source_power.index
    forward_temp = forward_temperature.sel(name=regions)
    return_temp = return_temperature.sel(name=regions)
    if isinstance(heat_source_cooling, xr.DataArray):
        heat_source_cooling = heat_source_cooling.sel(name=regions)

    # Broadcast return_temperature to match forward_temperature dimensions
    return_temp_broadcast = return_temp.broadcast_like(forward_temp)

    # Compute scale factors for each case
    # Case a: source_temp > forward_temp (direct utilisation possible)
    scale_a = (
        source_temperature - return_temp_broadcast
    ) / DESIGN_TEMPERATURE_DIFFERENCE

    # Case b: forward_temp >= source_temp > return_temp (preheating mode)
    preheat_cooling = heat_source_cooling
    if cop is not None:
        evaporator_heat = (forward_temp - source_temperature) * (
            1 - 1 / cop.sel(name=regions).clip(min=1)
        )
        preheat_cooling = np.minimum(heat_source_cooling, evaporator_heat)
    scale_b = (
        source_temperature - return_temp_broadcast + preheat_cooling
    ) / DESIGN_TEMPERATURE_DIFFERENCE

    # Case c: source_temp <= return_temp (HP-only mode)
    scale_c = heat_source_cooling / DESIGN_TEMPERATURE_DIFFERENCE

    # Apply conditional logic
    scale_factor = xr.where(
        source_temperature > forward_temp,
        scale_a,
        xr.where(
            source_temperature > return_temp_broadcast,
            scale_b,
            scale_c,
        ),
    )

    # Convert heat_source_power to DataArray and broadcast
    heat_source_power_da = xr.DataArray(
        heat_source_power.squeeze().values,
        dims=["name"],
        coords={"name": regions},
    )

    # Scale the heat source power
    scaled_power = heat_source_power_da * scale_factor

    # Transpose to (time, name) for consistency with other profiles
    scaled_power = scaled_power.transpose("time", "name")

    return scaled_power


def get_unit_conversion_factor(
    input_unit: str,
    output_unit: str,
    unit_scaling: dict = {"Wh": 1, "kWh": 1e3, "MWh": 1e6, "GWh": 1e9, "TWh": 1e12},
) -> float:
    """
    Get the unit conversion factor between two units.

    Parameters
    ----------
    input_unit : str
        Input unit. Must be one of the keys in `unit_scaling`.
    output_unit : str
        Output unit. Must be one of the keys in `unit_scaling`.
    unit_scaling : dict, optional
        Dictionary of unit scaling factors. Default: {"Wh": 1, "kWh": 1e3, "MWh": 1e6, "GWh": 1e9, "TWh": 1e12}.
    """

    if input_unit not in unit_scaling.keys():
        raise ValueError(
            f"Input unit {input_unit} not allowed. Must be one of {unit_scaling.keys()}"
        )
    elif output_unit not in unit_scaling.keys():
        raise ValueError(
            f"Output unit {output_unit} not allowed. Must be one of {
                unit_scaling.keys()
            }"
        )

    return unit_scaling[input_unit] / unit_scaling[output_unit]


def identify_non_covered_regions(
    regions_onshore: gpd.GeoDataFrame, heat_source_power: pd.DataFrame
) -> pd.Index:
    """
    Identify regions without heat source power data.

    Parameters
    ----------
    regions_onshore : gpd.GeoDataFrame
        GeoDataFrame of the onshore regions, indexed by region name.
    heat_source_power : pd.DataFrame
        Heat source power data, indexed by region name.

    Returns
    -------
    pd.Index
        Index of regions that have no heat source power data.
    """
    return regions_onshore.index.difference(heat_source_power.index)


def restrict_supply_to_dh_areas(
    supply_potentials: pd.Series,
    lau_regions: gpd.GeoDataFrame,
    dh_areas: gpd.GeoDataFrame,
    regions_onshore: gpd.GeoDataFrame,
    dh_area_buffer: float,
    input_unit: str,
    limit_by_demand: bool,
    district_heating_loss: float,
) -> pd.Series:
    """
    Allocate per-LAU supply potentials to onshore regions through DH-area polygons.

    Each LAU's full supply potential is assigned to the single DH area it overlaps most
    (no area weighting -- the Manz et al. 2024 per-LAU supply is already DH-relevant).
    Every DH area is then assigned to the onshore region containing its representative
    point, optionally capped by its annual generated heat
    ``Dem_GWh * (1 + district_heating_loss)`` (the demand grossed up to the network heat
    that must be fed in), and summed per region. This restricts the base (residual)
    node's potential to the implicit DH areas and removes the double-counting of LAUs
    straddling region borders.

    Parameters
    ----------
    supply_potentials : pd.Series
        Per-LAU supply potentials [``input_unit``], indexed by LAU GISCO_ID.
    lau_regions : gpd.GeoDataFrame
        LAU geometries, indexed by GISCO_ID.
    dh_areas : gpd.GeoDataFrame
        DH-area polygons with a ``Dem_GWh`` column (annual demand, may be NaN).
    regions_onshore : gpd.GeoDataFrame
        Onshore regions, indexed by region name.
    dh_area_buffer : float
        Buffer [m] applied to the DH areas in the equal-area projection.
    input_unit : str
        Unit of ``supply_potentials`` and of the returned potential.
    limit_by_demand : bool
        If True, cap each DH area's potential by its demand grossed up for grid losses,
        ``Dem_GWh * (1 + district_heating_loss)`` (skipped where ``Dem_GWh`` is NaN).
    district_heating_loss : float
        Fractional distribution loss of the DH network; the cap is on generated heat.

    Returns
    -------
    pd.Series
        Per-region supply potential [``input_unit``], indexed by region name. Regions
        without DH-area overlap are absent (zero-filled by the caller).
    """
    lau = lau_regions.loc[supply_potentials.index, ["geometry"]].to_crs(EQUAL_AREA_CRS)
    lau["supply"] = supply_potentials.to_numpy()
    lau["lau_id"] = lau.index

    dh = dh_areas[["Dem_GWh", "geometry"]].to_crs(EQUAL_AREA_CRS).reset_index(drop=True)
    dh["geometry"] = dh.geometry.buffer(dh_area_buffer)
    dh["dh_id"] = dh.index

    regions = regions_onshore.reset_index()[["name", "geometry"]].to_crs(EQUAL_AREA_CRS)

    # assign each LAU's full supply to the DH area it overlaps most (no area weighting)
    lau_dh = gpd.overlay(lau, dh[["dh_id", "geometry"]], how="intersection")
    lau_dh["overlap_area"] = lau_dh.area
    winners = lau_dh.loc[lau_dh.groupby("lau_id")["overlap_area"].idxmax()]
    supply_per_dh = winners.groupby("dh_id")["supply"].sum()

    # assign every DH area to the region containing its representative point
    dh_points = dh.copy()
    dh_points["geometry"] = dh.representative_point()
    dh_region = gpd.sjoin(dh_points, regions, how="left", predicate="within")
    # a point on a region border can match two regions; keep one
    dh_region = dh_region[~dh_region["dh_id"].duplicated(keep="first")]

    allocation = pd.DataFrame(
        {
            "supply": supply_per_dh,
            "Dem_GWh": dh.set_index("dh_id")["Dem_GWh"],
            "name": dh_region.set_index("dh_id")["name"],
        }
    ).dropna(subset=["name"])

    if limit_by_demand:
        demand = (
            allocation["Dem_GWh"]
            * (1 + district_heating_loss)
            * get_unit_conversion_factor("GWh", input_unit)
        )
        allocation["supply"] = np.where(
            demand.notna(),
            np.minimum(allocation["supply"], demand),
            allocation["supply"],
        )

    return allocation.groupby("name")["supply"].sum()


def get_heat_source_power(
    regions_onshore: gpd.GeoDataFrame,
    supply_potentials: gpd.GeoDataFrame,
    full_load_hours: float,
    input_unit: str,
    ignore_missing_data: bool,
    lau_regions: gpd.GeoDataFrame,
    dh_areas: gpd.GeoDataFrame | None = None,
    dh_area_buffer: float = 0.0,
    restrict_to_dh_areas: bool = False,
    limit_by_demand: bool = False,
    district_heating_loss: float = 0.0,
    output_unit: str = "MWh",
) -> pd.DataFrame:
    """
    Get the heat source power from supply potentials.

    Note
    ----
    Broadcasts to repeat constant heat source power across snapshots.

    Parameters
    ----------
    regions_onshore : gpd.GeoDataFrame
        GeoDataFrame of the onshore regions.
    supply_potentials : gpd.GeoDataFrame
        GeoDataFrame of the heat source supply potentials.
    full_load_hours : float
        Full load hours assumed in the supply potential computation. Used to scale the supply potentials to technical potentials.
    input_unit : str
        Unit of the supply potentials. Used to convert to the output unit.
    lau_regions : gpd.GeoDataFrame
        LAU geometries indexed by GISCO_ID, used to place the LAU-level potentials.
    dh_areas : gpd.GeoDataFrame, optional
        DH-area polygons with a ``Dem_GWh`` column. Required if ``restrict_to_dh_areas``
        or ``limit_by_demand`` is True.
    dh_area_buffer : float, optional
        Buffer [m] applied to the DH areas in the equal-area projection. Default: 0.
    restrict_to_dh_areas : bool, optional
        If True, assign each LAU's full potential to the DH area it overlaps most (and
        each DH area to one region) instead of the binary LAU-region intersection.
        Default: False.
    limit_by_demand : bool, optional
        If True, cap each DH area's potential by its annual generated heat
        ``Dem_GWh * (1 + district_heating_loss)``. Implies ``restrict_to_dh_areas``.
        Default: False.
    district_heating_loss : float, optional
        Fractional DH distribution loss used to gross up the demand cap. Default: 0.
    output_unit : str, optional
        Unit of the technical potentials. Default: "MWh".

    Returns
    -------
    pd.DataFrame
        Heat source power in the onshore regions. Indexed by name (onshore region).
    """

    unit_conversion_factor = get_unit_conversion_factor(
        input_unit=input_unit,
        output_unit=output_unit,
    )
    scaling_factor = unit_conversion_factor / full_load_hours

    if restrict_to_dh_areas or limit_by_demand:
        if dh_areas is None:
            raise ValueError(
                "dh_areas must be provided when restrict_to_dh_areas or limit_by_demand is enabled."
            )
        supply_per_region = restrict_supply_to_dh_areas(
            supply_potentials=supply_potentials,
            lau_regions=lau_regions,
            dh_areas=dh_areas,
            regions_onshore=regions_onshore,
            dh_area_buffer=dh_area_buffer,
            input_unit=input_unit,
            limit_by_demand=limit_by_demand,
            district_heating_loss=district_heating_loss,
        )
        # the DH-area restriction legitimately zeroes regions without DH areas
        return (
            supply_per_region.reindex(regions_onshore.index, fill_value=0)
            * scaling_factor
        ).to_frame(name="heat_source_power")

    heat_potentials_in_lau = gpd.GeoDataFrame(
        supply_potentials,
        geometry=lau_regions.geometry[supply_potentials.index],
    )

    heat_potentials_in_onshore_regions = gpd.sjoin(
        heat_potentials_in_lau, regions_onshore, how="inner", predicate="intersects"
    )
    heat_potentials_in_onshore_regions_aggregated = (
        heat_potentials_in_onshore_regions.groupby("name").sum(numeric_only=True)
    )

    heat_source_power = heat_potentials_in_onshore_regions_aggregated * scaling_factor

    non_covered_regions = identify_non_covered_regions(
        regions_onshore, heat_source_power
    )

    not_eu_27 = [
        "GB",
        "UA",
        "MD",
        "AL",
        "RS",
        "BA",
        "ME",
        "MK",
        "XK",
    ]

    if not non_covered_regions.empty:
        if all(non_covered_regions.str.contains("|".join(not_eu_27))):
            if ignore_missing_data:
                logger.warning(
                    f"The onshore regions outside EU 27 ({non_covered_regions.to_list()}) have no heat source power. Filling with zeros."
                )
                heat_source_power = heat_source_power.reindex(
                    regions_onshore.index, fill_value=0
                )
            else:
                raise ValueError(
                    f"The onshore regions outside EU 27 {non_covered_regions.to_list()} have no heat source power. Set the ignore_missing_geothermal_data parameter in the config to true if you want to include these countries in your analysis despite missing geothermal data."
                )
        else:
            raise ValueError(
                f"The onshore regions {non_covered_regions.to_list()} have no heat source power. The pre-processing of the potential data might be faulty."
            )

    return heat_source_power


if __name__ == "__main__":
    if "snakemake" not in globals():
        from scripts._helpers import mock_snakemake

        snakemake = mock_snakemake(
            "build_geothermal_heat_potential",
            clusters=48,
            planning_horizons=2040,
        )

    configure_logging(snakemake)
    set_scenario_config(snakemake)

    # get onshore regions and index them by region name
    regions_onshore = gpd.read_file(snakemake.input.regions_onshore).to_crs("EPSG:4326")
    regions_onshore.index = regions_onshore.name
    regions_onshore.drop(columns=["name"], inplace=True)

    # get LAU regions and index them by LAU-ID
    lau_regions = gpd.read_file(
        f"{snakemake.input.lau_regions}!LAU_RG_01M_2019_3035.geojson",
        crs="EPSG:3035",
    ).to_crs("EPSG:4326")
    lau_regions.index = lau_regions.GISCO_ID

    # temperature scenario that was assumed by Manz et al. when computing potentials is 65C (default) or 85C
    this_temperature_scenario = ISI_TEMPERATURE_SCENARIOS[
        snakemake.params.source_temperature
    ]

    # get heat potentials, index them by LAU-ID and get the geothermal potentials
    isi_heat_potentials = pd.read_excel(
        snakemake.input.isi_heat_potentials,
        sheet_name="Matching_results",
        index_col=0,
        header=[0, 1],
    )
    input_unit = isi_heat_potentials[
        (
            "Unnamed: 2_level_0",
            "Unit",
        )
    ][0]
    geothermal_supply_potentials = isi_heat_potentials[
        (
            f"Supply_potentials_{this_temperature_scenario}",
            GEOTHERMAL_SOURCE,
        )
    ].drop(index="Total")

    # check if all LAU regions in ISI heat potentials are present in LAU Regions data
    if not geothermal_supply_potentials.index.isin(lau_regions.index).all():
        raise ValueError(
            "Some LAU regions in ISI heat potentials are missing from the LAU Regions data."
        )

    restrict_to_dh_areas = snakemake.params.restrict_geothermal_potential_to_dh_areas
    limit_by_demand = snakemake.params.limit_potential_by_demand
    dh_areas = gpd.read_file(snakemake.input.dh_areas)

    # get heat source power by mapping heat potentials to onshore regions and scaling to from supply potentials to technical potentials
    heat_source_power = get_heat_source_power(
        regions_onshore=regions_onshore,
        supply_potentials=geothermal_supply_potentials,
        full_load_hours=FULL_LOAD_HOURS,
        input_unit=input_unit,
        ignore_missing_data=snakemake.params.ignore_missing_geothermal_data,
        lau_regions=lau_regions,
        dh_areas=dh_areas,
        dh_area_buffer=snakemake.params.dh_area_buffer,
        restrict_to_dh_areas=restrict_to_dh_areas,
        limit_by_demand=limit_by_demand,
        district_heating_loss=snakemake.params.district_heating_loss,
    )

    # Load temperature profiles for scaling
    forward_temperature = xr.open_dataarray(
        snakemake.input.central_heating_forward_temperature_profiles
    )
    return_temperature = xr.open_dataarray(
        snakemake.input.central_heating_return_temperature_profiles
    )

    # Solved heat-pump cooling, consistent with the COP and boosting profiles
    # (see build_heat_source_profiles).
    heat_source_cooling = xr.open_dataarray(
        snakemake.input.heat_source_cooling_profiles
    ).sel(heat_source="geothermal", heat_system="urban central")

    cop = (
        xr.open_dataarray(snakemake.input.cop_profiles).sel(
            heat_source="geothermal", heat_system="urban central"
        )
        if snakemake.params.heat_source_cooling_by_lift
        else None
    )

    # Scale heat source power based on temperature differences
    scaled_heat_source_power = scale_heat_source_power(
        heat_source_power=heat_source_power,
        forward_temperature=forward_temperature,
        return_temperature=return_temperature,
        source_temperature=snakemake.params.source_temperature,
        heat_source_cooling=heat_source_cooling,
        cop=cop,
    )

    # Convert to DataFrame (time x regions) and save as CSV
    scaled_heat_source_power.to_pandas().to_csv(snakemake.output.heat_source_power)

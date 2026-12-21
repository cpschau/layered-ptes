# SPDX-FileCopyrightText: : 2024- The PyPSA-Eur Authors
#
# SPDX-License-Identifier: MIT
"""
Using BNetzA data to get a high resolution map of German CHP plants.

(https://open-mastr.readthedocs.io/en/latest/).
"""

import logging

import geopandas as gpd
import numpy as np
import pandas as pd

from scripts._helpers import (
    configure_logging,
    mock_snakemake,
    set_scenario_config,
    update_config_from_wildcards,
)

logger = logging.getLogger(__name__)

_EARTH_DEGREES_TO_KM = 111.32
_INCONSISTENT_COORDINATE_RADIUS_KM = 1.0
_GERMANY_LONGITUDE_BOUNDS = (5.0, 16.0)
_GERMANY_LATITUDE_BOUNDS = (47.0, 56.0)


def _representative_mastr_coordinates(chp: pd.DataFrame) -> pd.DataFrame:
    """
    Select one robust, valid MaStR coordinate pair per CHP installation.

    Coordinates are grouped by ``ID`` (``KwkMastrNummer``). The retained point
    is the observed coordinate closest to the group median, so a single bad
    unit coordinate cannot pull the installation location away from its site.
    Groups with a valid unit coordinate more than 1 km from the group median
    are logged for review.
    """
    coordinates = chp[["ID", "lat", "lon"]].copy()
    coordinates[["lat", "lon"]] = coordinates[["lat", "lon"]].apply(
        pd.to_numeric, errors="coerce"
    )
    complete = coordinates[["lat", "lon"]].notna().all(axis=1)
    valid = coordinates["lat"].between(*_GERMANY_LATITUDE_BOUNDS) & coordinates[
        "lon"
    ].between(*_GERMANY_LONGITUDE_BOUNDS)
    invalid = coordinates.loc[complete & ~valid, "ID"].nunique()
    if invalid:
        logger.warning(
            "Ignoring implausible MaStR coordinates outside the broad Germany "
            "bounding box for %d CHP installations.",
            invalid,
        )
    coordinates = coordinates.loc[valid].copy()
    if coordinates.empty:
        return pd.DataFrame(columns=["lat", "lon"], dtype=float)

    medians = coordinates.groupby("ID")[["lat", "lon"]].transform("median")
    latitude_km = (coordinates["lat"] - medians["lat"]) * _EARTH_DEGREES_TO_KM
    longitude_km = (
        (coordinates["lon"] - medians["lon"])
        * _EARTH_DEGREES_TO_KM
        * np.cos(np.deg2rad(medians["lat"]))
    )
    coordinates["distance_to_median_km"] = np.hypot(latitude_km, longitude_km)

    spread = coordinates.groupby("ID")["distance_to_median_km"].max()
    inconsistent = spread[spread > _INCONSISTENT_COORDINATE_RADIUS_KM]
    if not inconsistent.empty:
        examples = ", ".join(map(str, inconsistent.index[:10]))
        logger.warning(
            "%d CHP installations have a MaStR unit coordinate more than "
            "%.1f km from the group median; using the observed coordinate "
            "nearest that median. Examples: %s",
            len(inconsistent),
            _INCONSISTENT_COORDINATE_RADIUS_KM,
            examples,
        )

    return (
        coordinates.sort_values("distance_to_median_km", kind="stable")
        .drop_duplicates("ID")
        .set_index("ID")[["lat", "lon"]]
    )


def clean_data(combustion, biomass, geodata):
    """
    Clean the data and return a dataframe with the relevant information.

    MaStR coordinates are retained per CHP installation. Postcode centroids
    from pyGeoDb are used only where no valid MaStR coordinate pair exists.
    """
    biomass = biomass.copy()
    combustion = combustion.copy()
    biomass.rename(
        columns={"NameStromerzeugungseinheit": "NameKraftwerk"}, inplace=True
    )
    biomass["Einsatzort"] = ""

    data = pd.concat([biomass, combustion], join="inner", ignore_index=True)

    data["IndustryStatus"] = data["Einsatzort"].str.contains("Industrie")
    data["IndustryStatus"] = data["IndustryStatus"].apply(
        lambda x: False if pd.isna(x) else x
    )

    # Get only CHP plants
    CHP_raw = data.query("ThermischeNutzleistung > 0").copy()
    CHP_raw.NameKraftwerk = CHP_raw.apply(
        lambda x: x.EinheitMastrNummer if pd.isna(x.NameKraftwerk) else x.NameKraftwerk,
        axis=1,
    )

    rename_columns = {
        "KwkMastrNummer": "ID",
        "NameKraftwerk": "Name",
        "Energietraeger": "Fueltype",
        "Technologie": "Technology",
        "ElektrischeKwkLeistung": "Capacity",
        "ThermischeNutzleistung": "Capacity_thermal",
        "Inbetriebnahmedatum": "DateIn",
        "DatumEndgueltigeStilllegung": "DateOut",
        "Postleitzahl": "Postleitzahl",
        "Breitengrad": "lat",
        "Laengengrad": "lon",
        "IndustryStatus": "Industry",
    }
    CHP_sel = CHP_raw[rename_columns.keys()].rename(columns=rename_columns)

    # change date format
    CHP_sel.DateIn = CHP_sel.DateIn.str[:4].astype(float)
    CHP_sel.DateOut = CHP_sel.DateOut.str[:4].astype(float)

    representative_coordinates = _representative_mastr_coordinates(CHP_sel)

    # delete duplicates identified by KwkMastrNummer
    strategies = {
        "Name": "first",
        "Fueltype": "first",
        "Technology": "first",
        "Capacity": "mean",  # dataset duplicates full KWK capacity for each block
        "Capacity_thermal": "mean",  # dataset duplicates full KWK capacity for each block
        "DateIn": "mean",
        "DateOut": "mean",
        "Postleitzahl": "first",
        "Industry": "first",
    }
    CHP_sel = CHP_sel.groupby("ID").agg(strategies).reset_index()
    CHP_sel = CHP_sel.join(representative_coordinates, on="ID")

    # set missing information to match the powerplant data format
    CHP_sel[["Set", "Country", "Efficiency"]] = ["CHP", "DE", ""]

    # Use postcode centroids only where no complete, valid MaStR pair exists.
    CHP_sel.fillna({"lat": CHP_sel.Postleitzahl.map(geodata.lat)}, inplace=True)
    CHP_sel.fillna({"lon": CHP_sel.Postleitzahl.map(geodata.lon)}, inplace=True)

    fueltype = {
        "Erdgas": "Natural Gas",
        "Mineralölprodukte": "Oil",
        "Steinkohle": "Coal",
        "Braunkohle": "Lignite",
        "andere Gase": "Natural Gas",
        "nicht biogenere Abfälle": "Waste",
        "nicht biogener Abfall": "Waste",
        "Wärme": "Other",
        "Biomasse": "Bioenergy",
        "Wasserstoff": "Hydrogen",
    }
    technology = {
        "Verbrennungsmotor": "",
        "Gasturbinen mit Abhitzekessel": "CCGT",
        "Brennstoffzelle": "Fuel Cell",
        "Strilingmotor": "",
        "Stirlingmotor": "",
        "Kondensationsmaschine mit Entnahme": "Steam Turbine",
        "Sonstige": "",
        "Gasturbinen ohne Abhitzekessel": "OCGT",
        "Dampfmotor": "Steam Turbine",
        "Gegendruckmaschine mit Entnahme": "Steam Turbine",
        "Gegendruckmaschine ohne Entnahme": "Steam Turbine",
        "Gasturbinen mit nachgeschalteter Dampfturbine": "CCGT",
        "ORC (Organic Rankine Cycle)-Anlage": "Steam Turbine",
        "Kondensationsmaschine ohne Entnahme": "Steam Turbine",
    }

    CHP_sel.replace({"Fueltype": fueltype, "Technology": technology}, inplace=True)

    def lookup_geodata(missing_plz):
        if pd.isna(missing_plz):
            return pd.Series((pd.NA, pd.NA))
        missing_plz = str(missing_plz)
        for i in range(10):
            plz = missing_plz[:-1] + str(i)
            if plz in geodata.index:
                return geodata.loc[plz]
        for i in range(100):
            prefix = "0" if i < 10 else ""
            plz = missing_plz[:-2] + prefix + str(i)
            if plz in geodata.index:
                return geodata.loc[plz]

        return pd.Series((pd.NA, pd.NA))

    missing_i = CHP_sel.lat.isna() | CHP_sel.lon.isna()
    CHP_sel.loc[missing_i, ["lat", "lon"]] = CHP_sel.loc[
        missing_i, "Postleitzahl"
    ].apply(lookup_geodata)
    unlocated = CHP_sel[["lat", "lon"]].isna().any(axis=1)
    if unlocated.any():
        logger.warning(
            "Dropping %d CHP installations without usable MaStR coordinates "
            "or a resolvable postcode.",
            unlocated.sum(),
        )
        CHP_sel = CHP_sel.loc[~unlocated].copy()

    cols = [
        "Name",
        "Fueltype",
        "Technology",
        "Set",
        "Country",
        "Capacity",
        "Efficiency",
        "DateIn",
        "DateOut",
        "lat",
        "lon",
        "Capacity_thermal",
        "Industry",
    ]

    # convert unit of capacities from kW to MW
    CHP_sel.loc[:, ["Capacity", "Capacity_thermal"]] /= 1e3

    # add missing Fueltype for plants > 100 MW
    fuelmap = {
        "GuD Mitte": "Natural Gas",
        "HKW Mitte": "Natural Gas",
        "GuD Süd": "Natural Gas",
        "HKW Lichterfelde": "Natural Gas",
        "GuD Niehl 2 RheinEnergie": "Natural Gas",
        "HKW Marzahn": "Natural Gas",
        "Gasturbinen Heizkraftwerk Nossener Brücke": "Natural Gas",
        "SEE916495905242": "Natural Gas",
        "HKW Leipzig Nord": "Natural Gas",
        "HKW Reuter": "Waste",
        "Solvay Rb Kraftwerk": "Lignite",
        "GuD Süd Wolfsburg": "Natural Gas",
        "GuD Erfurt Ost": "Natural Gas",
        "KW Nord": "Natural Gas",
        "SEE904887370686": "Oil",
        "GuD2": "Natural Gas",
        "Heizkrafwerk Hafen der Stadtwerke Münster GmbH": "Waste",
        "Kraftwerk Ha": "Natural Gas",
        "Kraftwerk HA": "Natural Gas",
        "PKV Dampfsammelschienen-KWK-Anlage": "Natural Gas",
    }
    CHP_sel["Fueltype"] = (
        CHP_sel["Name"].map(fuelmap).combine_first(CHP_sel["Fueltype"])
    )

    return CHP_sel[cols].copy()


def calculate_efficiency(CHP_de):
    """
    Calculate the efficiency of the CHP plants depending on Capacity and
    DateIn.

    Following Triebs et al. (
    https://doi.org/10.1016/j.ecmx.2020.100068)
    """

    def EXT(cap, year):
        # returns the efficiency for extraction condensing turbine
        return ((44 / 2400) * cap + 0.125 * year - 204.75) / 100

    def BP(cap, year):
        # returns the efficiency for back pressure turbine
        return ((5e-3) * cap + 0.325 * year - 611.75) / 100

    # TODO: differentiate between extraction condensing turbine and back pressure turbine
    CHP_de["Efficiency"] = CHP_de.apply(
        lambda row: BP(row["Capacity"], row["DateIn"]), axis=1
    )

    return CHP_de


def assign_base_region(CHP_de: pd.DataFrame, regions: gpd.GeoDataFrame) -> pd.DataFrame:
    """Assign every CHP exactly once to its nearest base region."""
    if not regions.index.is_unique:
        raise ValueError("Base-region names must be unique.")

    result = CHP_de.copy()
    if regions.crs.is_geographic:
        regions = regions.to_crs(3035)
    points = gpd.GeoDataFrame(
        {"_chp_row": np.arange(len(result))},
        geometry=gpd.points_from_xy(result.lon, result.lat),
        crs=4326,
    ).to_crs(regions.crs)
    region_geometries = regions[["geometry"]].rename_axis("_base_bus").reset_index()
    matches = points.sjoin_nearest(
        region_geometries, how="left", distance_col="_distance"
    )
    matches["_base_bus"] = matches["_base_bus"].astype("string")
    matches = matches.sort_values(
        ["_chp_row", "_distance", "_base_bus"], kind="stable"
    ).drop_duplicates("_chp_row")
    base_bus = matches.set_index("_chp_row")["_base_bus"].reindex(range(len(result)))
    if base_bus.isna().any():
        raise ValueError("Could not assign every CHP to a base region.")
    result["bus"] = base_bus.to_numpy()
    return result


def assign_subnode(
    CHP_de: pd.DataFrame, subnodes: gpd.GeoDataFrame, n_subnodes: int = 40
) -> pd.DataFrame:
    """
    Assign subnodes to the CHP plants based on their location.

    Parameters
    ----------
    CHP_de : pd.DataFrame
        DataFrame containing CHP plant data with latitude and longitude.
    subnodes : gpd.GeoDataFrame
        GeoDataFrame containing subnode data with geometries.
    n_subnodes : int, optional
        Number of largest subnodes to consider for assignment.

    Returns
    -------
    pd.DataFrame
        DataFrame with assigned subnodes.
    """

    if "bus" not in CHP_de:
        raise KeyError("CHP data must be assigned to a base-region bus first.")

    result = CHP_de.copy()
    points = gpd.GeoDataFrame(
        {"_chp_row": np.arange(len(result))},
        geometry=gpd.points_from_xy(result.lon, result.lat),
        crs=4326,
    )
    points = points.to_crs(subnodes.crs)

    # Select largest subnodes
    subnodes = subnodes.sort_values(by="yearly_heat_demand_MWh", ascending=False).head(
        n_subnodes
    )
    subnodes = subnodes[["name", "yearly_heat_demand_MWh", "geometry"]].rename(
        columns={"name": "subnode_name"}
    )

    # Assign full subnode names directly so the CHP buses follow the same naming
    # convention as the prepare_sector_network route.
    matches = points.sjoin(subnodes, how="left", predicate="within")
    matches = matches.dropna(subset=["subnode_name"])
    assignment_counts = matches.groupby("_chp_row")["subnode_name"].nunique()
    ambiguous = assignment_counts[assignment_counts > 1]
    if not ambiguous.empty:
        names = (
            matches.loc[matches["_chp_row"].isin(ambiguous.index)]
            .groupby("_chp_row")["subnode_name"]
            .agg(lambda values: ", ".join(sorted(set(values))))
        )
        details = "; ".join(
            f"row {row}: {subnode_names}" for row, subnode_names in names.items()
        )
        raise ValueError(
            "CHP coordinates fall within multiple explicit district-heating "
            f"subnodes: {details}"
        )

    city_bus = (
        matches.drop_duplicates("_chp_row")
        .set_index("_chp_row")["subnode_name"]
        .reindex(range(len(result)))
    )
    result["bus"] = city_bus.combine_first(
        pd.Series(result["bus"].to_numpy(), index=range(len(result)))
    ).to_numpy()

    return result


if __name__ == "__main__":
    if "snakemake" not in globals():
        snakemake = mock_snakemake(
            "build_existing_chp_de",
            clusters=27,
            run="KN2045_Mix",
        )

    configure_logging(snakemake)
    set_scenario_config(snakemake)
    update_config_from_wildcards(snakemake.config, snakemake.wildcards)

    logger.info("Retrieving and cleaning CHP data from BNetzA")
    biomass = pd.read_csv(
        snakemake.input.mastr_biomass, dtype={"Postleitzahl": str}, low_memory=False
    )
    combustion = pd.read_csv(
        snakemake.input.mastr_combustion, dtype={"Postleitzahl": str}, low_memory=False
    )

    geodata = pd.read_csv(
        snakemake.input.plz_mapping,
        index_col="plz",
        dtype={"plz": str},
        names=["plz", "lat", "lon"],
        skiprows=1,
    )

    logger.info("Cleaning data")
    CHP_de = clean_data(combustion, biomass, geodata)

    logger.info(
        "Calculating efficiency of CHP plants depending on capacity and build year."
    )
    CHP_de = calculate_efficiency(CHP_de)

    logger.info("Mapping CHP plants to regions")
    regions = gpd.read_file(snakemake.input.regions).set_index("name")
    CHP_de = assign_base_region(CHP_de, regions)

    if snakemake.params.district_heating_subnodes["enable"]:
        subnodes = gpd.read_file(snakemake.input.district_heating_subnodes)
        CHP_de = assign_subnode(
            CHP_de,
            subnodes,
            n_subnodes=snakemake.params.district_heating_subnodes["n_subnodes"],
        )

    CHP_de.to_csv(snakemake.output.german_chp, index=False)

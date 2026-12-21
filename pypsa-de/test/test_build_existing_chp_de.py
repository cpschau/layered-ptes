# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import box


def _load_build_existing_chp_de_module():
    module_path = Path("scripts/pypsa-de/build_existing_chp_de.py")
    spec = spec_from_file_location("build_existing_chp_de", module_path)
    module = module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _raw_chp_row(**overrides):
    row = {
        "KwkMastrNummer": "KWK1",
        "EinheitMastrNummer": "SEE1",
        "NameKraftwerk": "Plant one",
        "Energietraeger": "Erdgas",
        "Technologie": "Verbrennungsmotor",
        "ElektrischeKwkLeistung": 1000.0,
        "ThermischeNutzleistung": 1200.0,
        "Inbetriebnahmedatum": "2010-01-01",
        "DatumEndgueltigeStilllegung": None,
        "Postleitzahl": "10115",
        "Breitengrad": 52.53,
        "Laengengrad": 13.38,
        "Einsatzort": "",
    }
    row.update(overrides)
    return row


def test_clean_data_keeps_representative_mastr_coordinates_with_postcode_fallback(
    caplog,
):
    module = _load_build_existing_chp_de_module()
    combustion = pd.DataFrame(
        [
            _raw_chp_row(Breitengrad=52.5300, Laengengrad=13.3800),
            _raw_chp_row(Breitengrad=52.5301, Laengengrad=13.3801),
            _raw_chp_row(Breitengrad=48.0, Laengengrad=8.0),
            _raw_chp_row(
                KwkMastrNummer="KWK2",
                EinheitMastrNummer="SEE2",
                NameKraftwerk="Plant two",
                Postleitzahl="04109",
                Breitengrad=None,
                Laengengrad=None,
            ),
            _raw_chp_row(
                KwkMastrNummer="KWK3",
                EinheitMastrNummer="SEE3",
                NameKraftwerk="Plant three",
                Breitengrad=0.0,
                Laengengrad=0.0,
            ),
        ]
    )
    biomass = pd.DataFrame(
        columns=combustion.columns.drop("NameKraftwerk").tolist()
        + ["NameStromerzeugungseinheit"]
    )
    geodata = pd.DataFrame(
        {"lat": [52.52, 51.34], "lon": [13.40, 12.37]},
        index=pd.Index(["10115", "04109"], name="plz"),
    )

    with caplog.at_level("WARNING"):
        cleaned = module.clean_data(combustion, biomass, geodata).set_index("Name")

    assert cleaned.loc["Plant one", "lat"] == pytest.approx(52.53)
    assert cleaned.loc["Plant one", "lon"] == pytest.approx(13.38)
    assert cleaned.loc["Plant two", "lat"] == pytest.approx(51.34)
    assert cleaned.loc["Plant two", "lon"] == pytest.approx(12.37)
    assert cleaned.loc["Plant three", "lat"] == pytest.approx(52.52)
    assert cleaned.loc["Plant three", "lon"] == pytest.approx(13.40)
    assert "KWK1" in caplog.text
    assert "implausible MaStR coordinates" in caplog.text


def test_clean_data_keeps_located_biomass_and_drops_only_unlocated_rows(caplog):
    module = _load_build_existing_chp_de_module()
    biomass_row = _raw_chp_row(
        KwkMastrNummer="KWKBIO",
        NameKraftwerk=None,
        Postleitzahl=None,
        Breitengrad=52.4,
        Laengengrad=13.2,
    )
    biomass_row["NameStromerzeugungseinheit"] = "Biomass CHP"
    missing_location = biomass_row | {
        "KwkMastrNummer": "KWKUNKNOWN",
        "EinheitMastrNummer": "SEEUNKNOWN",
        "NameStromerzeugungseinheit": "Unknown CHP",
        "Breitengrad": None,
        "Laengengrad": None,
    }
    biomass = pd.DataFrame([biomass_row, missing_location]).drop(
        columns="NameKraftwerk"
    )
    combustion = pd.DataFrame(
        columns=biomass.columns.drop("NameStromerzeugungseinheit").tolist()
        + ["NameKraftwerk"]
    )
    geodata = pd.DataFrame(columns=["lat", "lon"])

    with caplog.at_level("WARNING"):
        cleaned = module.clean_data(combustion, biomass, geodata)

    assert len(cleaned) == 1
    assert cleaned.loc[0, "lat"] == pytest.approx(52.4)
    assert cleaned.loc[0, "lon"] == pytest.approx(13.2)
    assert "without usable MaStR coordinates" in caplog.text


def test_assign_subnode_replaces_base_bus_once_using_strict_containment():
    module = _load_build_existing_chp_de_module()
    chp = pd.DataFrame(
        {
            "Name": ["inside", "outside", "boundary"],
            "lat": [0.5, 2.0, 0.5],
            "lon": [0.5, 2.0, 1.0],
            "bus": ["DE0", "DE0", "DE0"],
        },
        index=[10, 20, 30],
    )
    subnodes = gpd.GeoDataFrame(
        {"name": ["DE0 City"], "yearly_heat_demand_MWh": [1000.0]},
        geometry=[box(0.0, 0.0, 1.0, 1.0)],
        crs=4326,
    )

    assigned = module.assign_subnode(chp, subnodes)

    assert assigned.index.equals(chp.index)
    assert assigned.columns.equals(chp.columns)
    assert assigned["bus"].tolist() == ["DE0 City", "DE0", "DE0"]


def test_assign_base_region_resolves_boundary_tie_once_and_deterministically():
    module = _load_build_existing_chp_de_module()
    chp = pd.DataFrame({"Name": ["boundary"], "lat": [0.5], "lon": [1.0]})
    regions = gpd.GeoDataFrame(
        {"name": ["DE B", "DE A"]},
        geometry=[box(0.0, 0.0, 1.0, 1.0), box(1.0, 0.0, 2.0, 1.0)],
        crs=4326,
    ).set_index("name")
    regions = regions.to_crs(3857)

    assigned = module.assign_base_region(chp, regions)

    assert len(assigned) == 1
    assert assigned.loc[0, "bus"] == "DE A"


def test_assign_subnode_rejects_overlapping_city_assignments():
    module = _load_build_existing_chp_de_module()
    chp = pd.DataFrame(
        {"Name": ["ambiguous"], "lat": [0.75], "lon": [0.75], "bus": ["DE0"]}
    )
    subnodes = gpd.GeoDataFrame(
        {
            "name": ["DE0 City A", "DE0 City B"],
            "yearly_heat_demand_MWh": [1000.0, 900.0],
        },
        geometry=[box(0.0, 0.0, 1.0, 1.0), box(0.5, 0.5, 1.5, 1.5)],
        crs=4326,
    )

    with pytest.raises(ValueError, match="multiple explicit district-heating"):
        module.assign_subnode(chp, subnodes)

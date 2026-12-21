# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT

from pathlib import Path

import pytest
from pydantic import ValidationError

from scripts.lib.validation.config.sector import SectorConfig


def test_ptes_potentials_use_heidata_land_cover():
    """
    Pin the PTES land-cover input to the HeiDATA OSM dataset.

    The retrieved LUISA raster yields zero eligible area at every node, so PTES
    collapses to a zero energy ceiling everywhere and no charging route is used.
    """
    source = (Path(__file__).parents[1] / "rules" / "build_sector.smk").read_text()
    rule = source.split("rule build_ptes_potentials:", 1)[1].split(
        "\n\ndef input_hera_data", 1
    )[0]

    assert "datafile/23053" in rule
    assert "retrieve_luisa_land_cover" not in rule


def test_ptes_booster_cost_defaults_to_cost_database():
    assert SectorConfig().district_heating.ptes.booster_capital_cost is None


def test_ptes_booster_cost_accepts_nonnegative_sensitivity():
    sector = SectorConfig(district_heating={"ptes": {"booster_capital_cost": 25_000.0}})
    assert sector.district_heating.ptes.booster_capital_cost == 25_000.0

    with pytest.raises(ValidationError):
        SectorConfig(district_heating={"ptes": {"booster_capital_cost": -1.0}})


@pytest.mark.parametrize(
    "layered",
    [
        {"enable": True, "layer_temperatures": [90.0, 60.0, 35.0]},
        {"enable": False, "layer_temperatures": [90.0]},
    ],
)
def test_top_temperature_charging_needs_ptes_in_every_representation(layered):
    valid = SectorConfig(
        district_heating={
            "ptes": {"top_temperature_charging": True, "layered": layered}
        }
    )
    assert valid.district_heating.ptes.top_temperature_charging

    # ptes.enable is the only remaining requirement; layered.enable is not.
    with pytest.raises(ValidationError, match="top_temperature_charging"):
        SectorConfig(
            district_heating={
                "ptes": {
                    "enable": False,
                    "top_temperature_charging": True,
                    "layered": {"enable": False, "layer_temperatures": [90.0]},
                }
            }
        )


LAYERED = {"enable": True, "layer_temperatures": [90.0, 60.0, 35.0]}
SIMPLE = {"enable": False, "layer_temperatures": [90.0]}


@pytest.mark.parametrize("layered", [LAYERED, SIMPLE])
def test_booster_min_lift_is_off_by_default_and_valid_on_booster_heat_pumps(layered):
    assert SectorConfig().district_heating.ptes.booster_min_lift is False
    sector = SectorConfig(
        district_heating={"ptes": {"booster_min_lift": True, "layered": layered}}
    )
    assert sector.district_heating.ptes.booster_min_lift


@pytest.mark.parametrize(
    "ptes",
    [
        {"discharge_resistive_boosting": True, "layered": LAYERED},
        {"discharge_resistive_boosting": True, "layered": SIMPLE},
        {"discharge_boosting": False, "layered": SIMPLE},
    ],
)
def test_booster_min_lift_requires_boosting_booster_heat_pumps(ptes):
    with pytest.raises(ValidationError, match="booster_min_lift requires booster heat"):
        SectorConfig(district_heating={"ptes": {"booster_min_lift": True, **ptes}})


def test_booster_shared_capacity_is_off_by_default_and_valid_on_layered_boosters():
    assert SectorConfig().district_heating.ptes.booster_shared_capacity is False
    sector = SectorConfig(
        district_heating={"ptes": {"booster_shared_capacity": True, "layered": LAYERED}}
    )
    assert sector.district_heating.ptes.booster_shared_capacity


@pytest.mark.parametrize(
    "ptes",
    [
        {"layered": SIMPLE},
        {"discharge_resistive_boosting": True, "layered": LAYERED},
    ],
)
def test_booster_shared_capacity_requires_layered_booster_heat_pumps(ptes):
    with pytest.raises(ValidationError, match="booster_shared_capacity requires"):
        SectorConfig(
            district_heating={"ptes": {"booster_shared_capacity": True, **ptes}}
        )


def test_top_charging_booster_is_retired():
    with pytest.raises(ValidationError, match="top_charging_booster is retired"):
        SectorConfig(
            district_heating={
                "ptes": {
                    "top_temperature_charging": True,
                    "top_charging_booster": True,
                    "layered": {
                        "enable": True,
                        "layer_temperatures": [90.0, 60.0, 35.0],
                    },
                }
            }
        )


def test_disabled_discharge_boosting_requires_the_simple_direct_store():
    valid = SectorConfig(district_heating={"ptes": {"discharge_boosting": False}})
    assert not valid.district_heating.ptes.discharge_boosting

    for ptes in [
        {"layered": {"enable": True, "layer_temperatures": [90.0, 60.0, 35.0]}},
        {"discharge_resistive_boosting": True},
        {"top_temperature": "forward"},
    ]:
        ptes["discharge_boosting"] = False
        with pytest.raises(ValidationError, match="discharge_boosting"):
            SectorConfig(district_heating={"ptes": ptes})


def test_ptes_standing_loss_law_defaults_to_the_cost_database():
    ptes = SectorConfig().district_heating.ptes
    assert ptes.standing_loss_per_hour is None
    assert ptes.standing_loss_reference_temperature is None


def test_ptes_standing_loss_law_accepts_the_catalogue_constants():
    sector = SectorConfig(
        district_heating={
            "ptes": {
                "standing_loss_per_hour": 7.58e-5,
                "standing_loss_reference_temperature": 34.0,
            }
        }
    )
    ptes = sector.district_heating.ptes
    assert ptes.standing_loss_per_hour == pytest.approx(7.58e-5)
    assert ptes.standing_loss_reference_temperature == 34.0

    with pytest.raises(ValidationError):
        SectorConfig(district_heating={"ptes": {"standing_loss_per_hour": -1e-5}})


@pytest.mark.parametrize(
    "ptes",
    [
        {"top_temperature": 35.0, "bottom_temperature": 35.0},
        {"design_top_temperature": 35.0, "design_bottom_temperature": 35.0},
        {"design_top_temperature": 34.0, "design_bottom_temperature": 35.0},
    ],
)
def test_ptes_requires_positive_temperature_spreads(ptes):
    with pytest.raises(ValidationError, match="must be >"):
        SectorConfig(district_heating={"ptes": ptes})


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize(
    "field",
    [
        "top_temperature",
        "bottom_temperature",
        "design_top_temperature",
        "design_bottom_temperature",
    ],
)
def test_ptes_rejects_nonfinite_temperatures(field, value):
    with pytest.raises(ValidationError):
        SectorConfig(district_heating={"ptes": {field: value}})


def test_layered_ptes_rejects_nonfinite_temperature():
    with pytest.raises(ValidationError):
        SectorConfig(
            district_heating={
                "ptes": {"layered": {"layer_temperatures": [90, float("inf"), 35]}}
            }
        )


@pytest.mark.parametrize("spec", ["auto"])
def test_layered_layer_temperatures_accept_auto(spec):
    sector = SectorConfig(
        district_heating={
            "ptes": {
                "top_temperature": 90.0,
                "bottom_temperature": 10.0,
                "layered": {
                    "enable": True,
                    "layer_temperatures": spec,
                    "num_layers": 5,
                },
            }
        }
    )
    layered = sector.district_heating.ptes.layered
    assert layered.layer_temperatures == spec
    assert layered.effective_num_layers == 5


def test_layered_layer_temperatures_reject_unknown_literal():
    with pytest.raises(ValidationError):
        SectorConfig(
            district_heating={"ptes": {"layered": {"layer_temperatures": "automatic"}}}
        )


def test_auto_layers_reject_even_or_out_of_range_num_layers():
    for n in (4, 2, 11):
        with pytest.raises(ValidationError, match="num_layers"):
            SectorConfig(
                district_heating={
                    "ptes": {"layered": {"layer_temperatures": "auto", "num_layers": n}}
                }
            )


def test_top_temperature_charging_accepts_auto_layers():
    sector = SectorConfig(
        district_heating={
            "ptes": {
                "top_temperature": 90.0,
                "bottom_temperature": 10.0,
                "top_temperature_charging": True,
                "layered": {
                    "enable": True,
                    "layer_temperatures": "auto",
                    "num_layers": 5,
                },
            }
        }
    )
    assert sector.district_heating.ptes.top_temperature_charging

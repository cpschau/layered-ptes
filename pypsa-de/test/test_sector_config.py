# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT

import pytest
from pydantic import ValidationError

from scripts.lib.validation.config.sector import SectorConfig


def test_heat_generator_overdimension_defaults_preserve_yaml_shape():
    factors = SectorConfig().overdimension_heat_generators

    assert factors.model_dump() == {"decentral": 1.1, "central": 1.0}


@pytest.mark.parametrize(
    "factors",
    [
        {"decentral": 0.0, "central": 1.0},
        {"decentral": 1.1, "central": -1.0},
        {"decentral": float("inf"), "central": 1.0},
        {"decentral": 1.1},
        {"central": 1.0},
    ],
)
def test_heat_generator_overdimension_requires_both_positive_factors(factors):
    with pytest.raises(ValidationError, match="overdimension_heat_generators"):
        SectorConfig(overdimension_heat_generators=factors)


def test_lift_sized_heat_source_boosting_is_off_by_default():
    assert SectorConfig().district_heating.heat_source_boosting_by_lift is False


def test_lift_sized_geothermal_cooling_requires_the_lift_sized_split():
    district_heating = {
        "heat_source_boosting_by_lift": True,
        "heat_source_cooling_by_lift": True,
    }
    assert SectorConfig(district_heating=district_heating)
    assert SectorConfig().district_heating.heat_source_cooling_by_lift is False
    with pytest.raises(ValidationError, match="heat_source_cooling_by_lift"):
        SectorConfig(district_heating={"heat_source_cooling_by_lift": True})

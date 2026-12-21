# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT

import pytest

from scripts.definitions.heat_system import HeatSystem
from scripts.lib.validation.config.sector import SectorConfig
from scripts.prepare_sector_network import _ttes_enabled_for_heat_system


def test_ttes_individual_heating_defaults_to_enabled():
    assert SectorConfig().ttes_individual_heating is True


def test_ttes_district_heating_defaults_to_enabled():
    assert SectorConfig().ttes_district_heating is True


@pytest.mark.parametrize(
    ("options", "heat_system", "expected"),
    [
        ({"ttes": False}, HeatSystem.URBAN_CENTRAL, False),
        ({"ttes": False}, HeatSystem.RESIDENTIAL_RURAL, False),
        ({"ttes": True}, HeatSystem.RESIDENTIAL_RURAL, True),
        (
            {"ttes": True, "ttes_individual_heating": True},
            HeatSystem.RESIDENTIAL_RURAL,
            True,
        ),
        (
            {"ttes": True, "ttes_individual_heating": False},
            HeatSystem.RESIDENTIAL_RURAL,
            False,
        ),
        (
            {"ttes": True, "ttes_individual_heating": False},
            HeatSystem.URBAN_CENTRAL,
            True,
        ),
        # ttes_district_heating gates the urban-central (DH) side only.
        (
            {"ttes": True, "ttes_district_heating": False},
            HeatSystem.URBAN_CENTRAL,
            False,
        ),
        (
            {"ttes": True, "ttes_district_heating": False},
            HeatSystem.RESIDENTIAL_RURAL,
            True,
        ),
        (
            {"ttes": True, "ttes_district_heating": True},
            HeatSystem.URBAN_CENTRAL,
            True,
        ),
        (
            {"ttes": False, "ttes_district_heating": True},
            HeatSystem.URBAN_CENTRAL,
            False,
        ),
    ],
)
def test_ttes_scope(options, heat_system, expected):
    assert _ttes_enabled_for_heat_system(options, heat_system) is expected

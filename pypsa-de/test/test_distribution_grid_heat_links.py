# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT

import pandas as pd

from scripts.prepare_sector_network import _decentral_heat_link_mask


def test_only_decentral_heat_links_move_to_distribution_grid():
    carriers = pd.Series(
        [
            "urban central air heat pump",
            "urban central resistive heater",
            "urban decentral air heat pump",
            "rural ground heat pump",
            "urban decentral resistive heater",
            "BEV charger",
        ]
    )

    heat_pumps = carriers[_decentral_heat_link_mask(carriers, "heat pump")]
    resistive = carriers[_decentral_heat_link_mask(carriers, "resistive heater")]

    assert heat_pumps.tolist() == [
        "urban decentral air heat pump",
        "rural ground heat pump",
    ]
    assert resistive.tolist() == ["urban decentral resistive heater"]

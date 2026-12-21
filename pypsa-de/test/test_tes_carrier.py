# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT

import re

from scripts.definitions.tes_carrier import TesCarrier


def test_tes_carriers_follow_existing_network_names():
    assert str(TesCarrier.TTES_STORE) == "urban central water tanks"
    assert str(TesCarrier.PTES_STORE) == "urban central water pits"
    assert str(TesCarrier.CENTRAL_RESISTIVE_HEATER) == "urban central resistive heater"
    assert str(TesCarrier.PTES_NETWORK_BASE) == "urban central water pits network base"


def test_layer_carriers_and_patterns_share_one_contract():
    cases = [
        (TesCarrier.ptes_layer_store(3), TesCarrier.ptes_layer_store_pattern()),
        (TesCarrier.ptes_layer_charger(3), TesCarrier.ptes_layer_charger_pattern()),
        (
            TesCarrier.ptes_layer_discharger(3),
            TesCarrier.ptes_layer_discharger_pattern(),
        ),
        (
            TesCarrier.ptes_layer_heat_pump(3),
            TesCarrier.ptes_layer_heat_pump_pattern(),
        ),
        (
            TesCarrier.ptes_layer_top_charging_heat_pump(3),
            TesCarrier.ptes_layer_heat_pump_pattern(),
        ),
    ]
    for carrier, pattern in cases:
        assert re.fullmatch(pattern, carrier)
        assert not re.fullmatch(pattern, carrier.replace("3", "x"))


def test_shared_operating_pattern_excludes_paid_components():
    pattern = TesCarrier.shared_operating_link_pattern()
    assert re.fullmatch(pattern, str(TesCarrier.TTES_CHARGER))
    assert re.fullmatch(pattern, "residential rural water tanks charger")
    assert re.fullmatch(pattern, "residential rural water pits charger")
    assert re.fullmatch(pattern, "urban decentral water pits discharger layer 2")
    assert re.fullmatch(pattern, str(TesCarrier.PTES_DISCHARGER))
    assert re.fullmatch(pattern, TesCarrier.ptes_layer_charger(2))
    assert re.fullmatch(pattern, TesCarrier.ptes_layer_heat_pump(2))
    assert re.fullmatch(pattern, TesCarrier.ptes_layer_top_charging_heat_pump(2))
    assert re.fullmatch(pattern, str(TesCarrier.PTES_TOP_CHARGING_ASHP))
    assert re.fullmatch(pattern, str(TesCarrier.PTES_TOP_CHARGING_RESISTIVE))
    assert re.fullmatch(pattern, str(TesCarrier.PTES_NETWORK_BASE))
    assert re.fullmatch(pattern, str(TesCarrier.PTES_RESISTIVE_BOOSTER))
    assert re.fullmatch(pattern, str(TesCarrier.CENTRAL_RESISTIVE_HEATER_STANDALONE))
    assert not re.fullmatch(pattern, str(TesCarrier.CENTRAL_RESISTIVE_HEATER))
    assert not re.fullmatch(pattern, str(TesCarrier.PTES_DUMMY_HEAT_PUMP))

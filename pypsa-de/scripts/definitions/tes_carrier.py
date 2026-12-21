# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT

"""Carrier names shared by thermal-energy-storage components."""

import re
from enum import Enum

from scripts.definitions.heat_system import HeatSystem


class TesCarrier(Enum):
    """Canonical PyPSA carrier names used by TTES and PTES."""

    TTES_STORE = f"{HeatSystem.URBAN_CENTRAL} water tanks"
    TTES_CHARGER = f"{TTES_STORE} charger"
    TTES_DISCHARGER = f"{TTES_STORE} discharger"

    PTES_STORE = f"{HeatSystem.URBAN_CENTRAL} water pits"
    PTES_CHARGER = f"{PTES_STORE} charger"
    PTES_DISCHARGER = f"{PTES_STORE} discharger"
    PTES_INTERLAYER = f"{PTES_STORE} interlayer"
    PTES_DUMMY_HEAT_PUMP = f"{HeatSystem.URBAN_CENTRAL} ptes heat pump"
    PTES_HEAT_PUMP_SOURCE = f"{HeatSystem.URBAN_CENTRAL} ptes hp source"
    PTES_HEAT_PUMP_INPUT = f"{HeatSystem.URBAN_CENTRAL} ptes hp input"
    PTES_BOOST_DEMAND = f"{HeatSystem.URBAN_CENTRAL} ptes boost demand"
    PTES_RESISTIVE_BOOSTER = f"{PTES_STORE} resistive booster"
    CENTRAL_RESISTIVE_HEATER = f"{HeatSystem.URBAN_CENTRAL} resistive heater"
    CENTRAL_RESISTIVE_HEATER_STANDALONE = f"{CENTRAL_RESISTIVE_HEATER} stand-alone"
    PTES_TOP_CHARGING_HEAT = f"{HeatSystem.URBAN_CENTRAL} ptes top charging heat"
    PTES_TOP_CHARGING_ASHP = (
        f"{HeatSystem.URBAN_CENTRAL} air heat pump ptes top charging"
    )
    PTES_TOP_CHARGING_RESISTIVE = f"{CENTRAL_RESISTIVE_HEATER} ptes top charging"
    PTES_NETWORK_BASE = f"{PTES_STORE} network base"

    def __str__(self) -> str:
        """Return the carrier name used in PyPSA component tables."""
        return self.value

    @classmethod
    def ptes_layer_store(cls, layer: int) -> str:
        """Return the virtual PTES Store carrier for one temperature layer."""
        return f"{cls.PTES_STORE} layer {layer}"

    @classmethod
    def ptes_layer_charger(cls, layer: int) -> str:
        """Return the PTES charger carrier ending in a destination layer."""
        return f"{cls.PTES_CHARGER} layer {layer}"

    @classmethod
    def ptes_layer_discharger(cls, layer: int) -> str:
        """Return the PTES discharger carrier for one source layer."""
        return f"{cls.PTES_DISCHARGER} layer {layer}"

    @classmethod
    def ptes_layer_heat_pump(cls, layer: int) -> str:
        """Return the PTES booster-heat-pump carrier for one source layer."""
        return f"{HeatSystem.URBAN_CENTRAL} ptes layer {layer} heat pump"

    @classmethod
    def ptes_layer_top_charging_heat_pump(cls, layer: int) -> str:
        """Return the booster carrier lifting one source layer to the top temperature."""
        return f"{HeatSystem.URBAN_CENTRAL} ptes layer {layer} top charging heat pump"

    @classmethod
    def ptes_layer_store_pattern(cls) -> str:
        """Return the regex selecting virtual PTES layer Stores."""
        return rf"^{re.escape(str(cls.PTES_STORE))} layer \d+$"

    @classmethod
    def ptes_layer_charger_pattern(cls) -> str:
        """Return the regex selecting layered PTES charger routes."""
        return rf"^{re.escape(str(cls.PTES_CHARGER))} layer \d+$"

    @classmethod
    def ptes_layer_discharger_pattern(cls) -> str:
        """Return the regex selecting layered PTES discharger routes."""
        return rf"^{re.escape(str(cls.PTES_DISCHARGER))} layer \d+$"

    @classmethod
    def ptes_layer_heat_pump_pattern(cls) -> str:
        """Return the regex selecting layered PTES booster routes of both condenser targets."""
        central = re.escape(str(HeatSystem.URBAN_CENTRAL))
        return rf"^{central} ptes layer \d+(?: top charging)? heat pump$"

    @classmethod
    def shared_operating_link_pattern(cls) -> str:
        """Return the regex selecting free TTES/PTES period routing Links."""
        layer_heat_pump = (
            cls.ptes_layer_heat_pump_pattern().removeprefix("^").removesuffix("$")
        )
        direct_routes = "|".join(
            re.escape(str(carrier))
            for carrier in (
                cls.CENTRAL_RESISTIVE_HEATER_STANDALONE,
                cls.PTES_RESISTIVE_BOOSTER,
                cls.PTES_TOP_CHARGING_ASHP,
                cls.PTES_TOP_CHARGING_RESISTIVE,
                cls.PTES_NETWORK_BASE,
            )
        )
        return (
            rf"^(?:.+ water (?:tanks|pits) (?:charger|discharger)"
            rf"(?: layer \d+)?|{layer_heat_pump}|{direct_routes})$"
        )

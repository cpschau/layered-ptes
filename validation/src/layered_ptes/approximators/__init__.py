"""Temperature, COP and PTES approximators.

``CentralHeatingTemperatureApproximator``, ``CentralHeatingCopApproximator`` and
``BaseCopApproximator`` are copies of the PyPSA-Eur classes of the same name;
``PtesApproximator`` computes the parameters of the layered PTES.
"""

from .base_cop import BaseCopApproximator
from .central_heating_cop import CentralHeatingCopApproximator
from .central_heating_temperature import CentralHeatingTemperatureApproximator
from .ptes import PtesApproximator

__all__ = [
    "BaseCopApproximator",
    "CentralHeatingCopApproximator",
    "CentralHeatingTemperatureApproximator",
    "PtesApproximator",
]

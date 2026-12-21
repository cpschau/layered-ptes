# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Build PTES (Pit Thermal Energy Storage) operational profiles.

This script pre-computes temperature-dependent parameters for pit thermal
energy storage systems integrated with district heating networks, using the
unified ``PtesApproximator`` class.

Outputs are consumed by ``prepare_sector_network.py`` and by the COP / heat
source utilisation profile builders.

Relevant Settings
-----------------
.. code:: yaml

    sector:
        district_heating:
            ptes:
                enable: true
                temperature_dependent_capacity: false
                discharge_boosting: true
                top_temperature_charging: false
                top_temperature: 90       # or 'forward' for a dynamic profile
                bottom_temperature: 35    # or 'return' for a dynamic profile
                design_top_temperature: 90
                design_bottom_temperature: 35
                booster_source_dt: 6
                booster_min_lift: false
                layered:
                    layer_temperatures: [90]  # or 'auto'
                    num_layers: 5

Inputs
------
- ``resources/<run_name>/central_heating_forward_temperature_profiles_base_s_{clusters}_{planning_horizons}.nc``
- ``resources/<run_name>/central_heating_return_temperature_profiles_base_s_{clusters}_{planning_horizons}.nc``

Outputs
-------
- ``resources/<run_name>/ptes_operations_base_s_{clusters}_{planning_horizons}.nc``
    Pre-computed parameter dataset for the PTES model (layer temperatures,
    charger/discharger efficiencies, booster terms, e_max_pu), consumed by
    ``prepare_sector_network`` and the layered constraints in ``solve_network``.

References
----------
Sorknæs, P. (2018). "Simulation method for a pit seasonal thermal energy storage
system with a heat pump in a district heating system." Energy, Volume 152.
https://doi.org/10.1016/j.energy.2018.03.152
"""

import logging

import xarray as xr

from scripts._helpers import set_scenario_config
from scripts.build_tes_operations.ptes_approximator import (
    PtesApproximator,
    resolve_layer_temperatures,
)

logger = logging.getLogger(__name__)

if __name__ == "__main__":
    if "snakemake" not in globals():
        from scripts._helpers import mock_snakemake

        snakemake = mock_snakemake(
            "build_ptes_operations",
            clusters=5,
            planning_horizons="2030",
        )

    set_scenario_config(snakemake)

    logger.info("Building PTES operational profiles")
    logger.info(f"PTES configuration: {snakemake.params}")

    forward_temperature = xr.open_dataarray(
        snakemake.input.central_heating_forward_temperature_profiles
    )
    return_temperature = xr.open_dataarray(
        snakemake.input.central_heating_return_temperature_profiles
    )

    # ``layer_temperatures: auto`` centres the layers on this horizon's mean
    # network return so the stratification tracks the declining return level.
    # An explicit list passes through unchanged.
    layer_temperatures = resolve_layer_temperatures(
        snakemake.params.layer_temperatures,
        snakemake.params.num_layers,
        snakemake.params.top_temperature,
        snakemake.params.bottom_temperature,
        return_temperature,
        countries=tuple(snakemake.params.dh_countries),
    )

    approximator = PtesApproximator(
        forward_temperature=forward_temperature,
        return_temperature=return_temperature,
        layer_temperatures=layer_temperatures,
        top_temperature=snakemake.params.top_temperature,
        bottom_temperature=snakemake.params.bottom_temperature,
        design_top_temperature=snakemake.params.design_top_temperature,
        design_bottom_temperature=snakemake.params.design_bottom_temperature,
        design_standing_losses=0.0,  # placeholder; actual value set from costs data
        cop_approximation_params=snakemake.params.heat_pump_cop_approximation,
        booster_source_dt=snakemake.params.booster_source_dt,
        temperature_dependent_capacity=snakemake.params.temperature_dependent_capacity,
        discharge_boosting=snakemake.params.discharge_boosting,
        top_temperature_charging=snakemake.params.top_temperature_charging,
        booster_min_lift=snakemake.params.booster_min_lift,
        countries=tuple(snakemake.params.dh_countries),
    )

    # Write single dataset with all pre-computed PTES parameters
    approximator.to_dataset().to_netcdf(snakemake.output.ptes_operations)

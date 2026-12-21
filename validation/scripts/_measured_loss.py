"""Dronninglund energy balances over the comparison window of Table 1."""

import numpy as np
from scipy.integrate import trapezoid

from _loss_law import cooling_rate
from _validation import DRONNINGLUND_GEO, load_dronninglund, operating_window


def water_energy_density(temperature: np.ndarray) -> np.ndarray:
    """Return the energy above 10 degC in MWh/m3, using saturated liquid as an approximation."""
    # NISTIR 5078, Table 1, liquid density [kg/m3] and enthalpy [kJ/kg].
    # https://www.nist.gov/system/files/documents/srd/NISTIR5078-Tab1.pdf
    grid = np.arange(10, 101, 10)
    rho = [999.65, 998.16, 995.61, 992.18, 988.00, 983.16, 977.73, 971.77, 965.30, 958.35]
    h = [42.02, 83.91, 125.73, 167.53, 209.34, 251.18, 293.07, 335.01, 377.04, 419.17]
    if not np.all((temperature >= grid[0]) & (temperature <= grid[-1])):
        raise ValueError("Temperature outside the tabulated range of 10 to 100 degC")
    density = np.interp(temperature, grid, rho)
    heat = np.interp(temperature, grid, h) - h[0]
    return density * heat / 3.6e6


def measured_losses() -> dict[str, float]:
    """Compute both meter balances, mean temperature and catalogue loss from hourly profiles."""
    site, geo = load_dronninglund(), DRONNINGLUND_GEO
    window = operating_window(site)
    profiles = site.temperatures.loc[window]
    grid = geo._augmented_grid(site.heights)
    temps = profiles.reindex(columns=grid).interpolate(axis=1, limit_direction="both").to_numpy()
    area = geo.area(grid)
    volume = trapezoid(area, grid)
    capacity = geo.rho * geo.c_p
    mean_temperature = trapezoid(temps * area, grid, axis=1).mean() / volume
    loss = trapezoid(cooling_rate(temps) * area, grid, axis=1).sum() * capacity

    energy = geo.energy_from_profile(profiles.iloc[[0, -1]], site.heights, t_ref=10.0)
    net = site.charge.loc[window].sum() - site.discharge.loc[window].sum()
    counters = site.plant_meters.loc[window].iloc[[0, -1]]
    charged, discharged = counters.iloc[1] - counters.iloc[0]
    variable = trapezoid(water_energy_density(temps[[0, -1]]) * area, grid, axis=1)
    return {
        "hours": len(profiles),
        "mean_temperature_C": float(mean_temperature),
        "catalogue_loss_MWh": float(loss),
        "dataset_loss_MWh": float(net - (energy.iloc[1] - energy.iloc[0])),
        "plant_loss_MWh": float(charged - discharged - (variable[1] - variable[0])),
    }

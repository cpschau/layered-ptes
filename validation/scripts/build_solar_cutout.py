"""Build the atlite ERA5 inputs for the Dronninglund 2014 system validation.

Produces two hourly CSVs in ``data/`` (same one-column format the model's
``preprocessing.build_solar_thermal_cf`` / ``build_ambient`` already read):

* ``solar_thermal_dronninglund_2014.csv`` -- in-plane (35 deg tilt, due south)
  irradiance [W/m2] from ERA5, via ``atlite.Cutout.irradiation``. The model
  then applies its own flat-plate efficiency ``c0*I - c1*(T_sink - T_amb)`` with
  the PTES top-layer temperature as the sink, so we export the *irradiance*, not
  the collector output.
* ``ambient_dronninglund_2014.csv`` -- 2014 ambient temperature [degC]. Taken
  from the measured on-site ``temp_dry``, resampled to hourly means.

Requires CDS credentials in ``~/.cdsapirc`` (ERA5 download via cdsapi).

Needs ``atlite`` and the measured data of ``scripts/fetch_dronninglund_data.py``.

Run:  python scripts/build_solar_cutout.py
"""

from __future__ import annotations

from pathlib import Path

import atlite
import numpy as np
import pandas as pd
import xarray as xr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "data"
CUTOUT_DIR = DATA / "cutouts"

# Dronninglund (Nordjylland, DK)
LAT, LON = 57.17, 10.30
YEAR = 2014
TILT, AZIMUTH = 35.0, 180.0  # solar collector inclination 35 deg, due south


def build_cutout() -> atlite.Cutout:
    CUTOUT_DIR.mkdir(parents=True, exist_ok=True)
    path = CUTOUT_DIR / f"dronninglund_era5_{YEAR}.nc"
    # small bbox around the site (ERA5 is 0.25 deg; ~2x2 cells)
    cutout = atlite.Cutout(
        path=str(path),
        module="era5",
        x=slice(LON - 0.3, LON + 0.3),
        y=slice(LAT - 0.2, LAT + 0.2),
        time=str(YEAR),
    )
    cutout.prepare(features=["influx", "temperature"])
    return cutout


def in_plane_irradiance(cutout: atlite.Cutout) -> pd.Series:
    """Hourly total in-plane irradiance [W/m2], averaged over the cutout cells.

    The convert methods aggregate over *time* unless a spatial ``layout`` is given (it
    then aggregates over space, keeping the time axis). We pass a unit layout and divide
    by the cell count to recover the mean per-cell irradiance time series.
    """
    ny, nx = len(cutout.coords["y"]), len(cutout.coords["x"])
    layout = xr.DataArray(np.ones((ny, nx)),
                          coords={"y": cutout.coords["y"], "x": cutout.coords["x"]},
                          dims=["y", "x"])
    ts = cutout.irradiation(orientation={"slope": TILT, "azimuth": AZIMUTH},
                            irradiation="total", layout=layout)
    df = ts.to_pandas()
    s = (df.iloc[:, 0] if df.ndim == 2 else df) / (ny * nx)
    s.index = pd.DatetimeIndex(pd.to_datetime(s.index, utc=True)).tz_localize(None)
    return s.clip(lower=0.0).rename("inplane_irradiance_Wm2")


def measured_ambient() -> pd.Series:
    """2014 ambient [degC] from the on-site measured ``temp_dry`` (hourly mean)."""
    src = DATA / "external" / "dronninglund" / "Dronninglund_treated_data_and_flow_rates_2014.csv"
    df = pd.read_csv(src, index_col=0, usecols=["Unnamed: 0", "temp_dry"], parse_dates=True)
    df.index = pd.to_datetime(df.index, utc=True).tz_localize(None)
    amb = df["temp_dry"].resample("1h").mean().interpolate().ffill().bfill()
    return amb.rename("ambient_temperature_degC")


def main() -> None:
    print(f"Building ERA5 cutout for Dronninglund {YEAR} (this downloads ERA5)...")
    cutout = build_cutout()

    irr = in_plane_irradiance(cutout)
    out_solar = DATA / f"solar_thermal_dronninglund_{YEAR}.csv"
    irr.to_frame().rename_axis("snapshot").to_csv(out_solar)
    print(f"  solar  -> {out_solar}  ({len(irr)} h, peak {irr.max():.0f} W/m2, "
          f"sum {irr.sum()/1e3:.0f} kWh/m2)")

    amb = measured_ambient().reindex(irr.index).interpolate().ffill().bfill()
    out_amb = DATA / f"ambient_dronninglund_{YEAR}.csv"
    amb.to_frame().rename_axis("snapshot").to_csv(out_amb)
    print(f"  ambient-> {out_amb}  (mean {amb.mean():.1f} degC, min {amb.min():.1f}, "
          f"max {amb.max():.1f})")


if __name__ == "__main__":
    main()

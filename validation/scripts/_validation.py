"""Pit geometry, Dronninglund monitoring data and comparison with the model."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data" / "external"

# rho [kg/m3] and c_p [MWh/kg/K] so that rho*c_p*dT*volume is in MWh (match the model).
RHO, C_P = 1000.0, 4184 / 3.6e9


# ===========================================================================
# Geometry -- truncated pyramid as a frustum parametrised by cross-section AREA
# ===========================================================================
@dataclass
class PitGeometry:
    """Square-frustum pit defined by floor and lid AREAS and depth.

    ``side(z) = √A_bot + (√A_top − √A_bot)·z/depth``; ``A(z) = side(z)²``. Area is
    the bridge from a measured vertical temperature string ``T(z)`` to a stored
    energy ``E = ∫ ρc_p (T(z)−T_ref) A(z) dz``.
    """

    bottom_area: float   # m² at the floor (z=0)
    top_area: float      # m² at the lid (z=depth)
    depth: float         # m
    rho: float = RHO
    c_p: float = C_P

    @property
    def volume(self) -> float:
        return (self.depth / 3.0) * (
            self.bottom_area + self.top_area + np.sqrt(self.bottom_area * self.top_area)
        )

    def area(self, z):
        z = np.asarray(z, dtype=float)
        s_bot, s_top = np.sqrt(self.bottom_area), np.sqrt(self.top_area)
        return (s_bot + (s_top - s_bot) * z / self.depth) ** 2

    def _cum_from_floor(self, n: int = 4001):
        zf = np.linspace(0.0, self.depth, n)
        cum = np.concatenate(
            [[0.0], np.cumsum((self.area(zf[1:]) + self.area(zf[:-1])) / 2 * np.diff(zf))]
        )
        return zf, cum

    def energy_from_profile(self, temperatures: pd.DataFrame, heights, t_ref: float) -> pd.Series:
        """E_meas(t) [MWh] from a (time × height) frame, referenced to ``t_ref``.

        Trapezoidal in z over an [0, depth] grid with constant-T end caps; NaNs
        interpolated along z."""
        heights = np.asarray(heights, dtype=float)
        order = np.argsort(heights)
        heights = heights[order]
        T = temperatures.to_numpy()[:, order]
        grid = self._augmented_grid(heights)
        col = np.array([int(np.argmin(np.abs(heights - g))) for g in grid])
        A = self.area(grid)
        Tn = pd.DataFrame(T[:, col], columns=grid).interpolate(axis=1, limit_direction="both").to_numpy()
        e = trapezoid(self.rho * self.c_p * (Tn - t_ref) * A, grid, axis=1)
        return pd.Series(e, index=temperatures.index, name="E_meas")

    def _augmented_grid(self, heights):
        grid = list(heights)
        if heights[0] > 0.0:
            grid = [0.0] + grid
        if heights[-1] < self.depth:
            grid = grid + [self.depth]
        return np.asarray(grid, dtype=float)

    def project_profile_to_layers(self, temperatures, heights, layer_temperatures) -> np.ndarray:
        """Energy-conserving projection of a measured profile onto fixed layers.

        Each slice's volume is split between its two bracketing layer temperatures
        so the slice temperature and energy are preserved. For example, an 80 °C slice
        between 66 and 86 °C contributes 30 % to the cooler layer and 70 % to
        the hotter layer. Returns per-layer m³ (hottest-first), summing to the volume.
        Values outside the layer temperature range map to the nearest endpoint."""
        heights = np.asarray(heights, dtype=float)
        order = np.argsort(heights)
        heights, T = heights[order], np.asarray(temperatures, float)[order]
        lt = np.asarray(layer_temperatures, dtype=float)
        edges = np.concatenate([[0.0], (heights[1:] + heights[:-1]) / 2, [self.depth]])
        zf, cum = self._cum_from_floor()
        slice_vol = np.interp(edges[1:], zf, cum) - np.interp(edges[:-1], zf, cum)
        V = np.zeros(len(lt))
        for Ti, vi in zip(T, slice_vol):
            if np.isnan(Ti):
                continue
            if Ti >= lt[0]:
                V[0] += vi
            elif Ti <= lt[-1]:
                V[-1] += vi
            else:
                layer_idx = int(np.searchsorted(-lt, -Ti)) - 1
                f = (Ti - lt[layer_idx + 1]) / (lt[layer_idx] - lt[layer_idx + 1])
                V[layer_idx] += f * vi
                V[layer_idx + 1] += (1.0 - f) * vi
        tot = V.sum()
        return V * (self.volume / tot) if tot > 0 else V

    def snap_profile_to_layers(self, temperatures, heights, layer_temperatures) -> np.ndarray:
        """Nearest-layer projection of a measured profile onto fixed layers: each slice's
        full volume is assigned to the layer whose temperature is closest (the volume
        analogue of the nearest-layer temperature snapping used in the profile plots), not
        split energy-conservingly. Returns per-layer m³ (hottest-first), summing to the
        volume. Used for the stratification number, where the comparison is by layer mass."""
        heights = np.asarray(heights, dtype=float)
        order = np.argsort(heights)
        heights, T = heights[order], np.asarray(temperatures, float)[order]
        lt = np.asarray(layer_temperatures, dtype=float)
        edges = np.concatenate([[0.0], (heights[1:] + heights[:-1]) / 2, [self.depth]])
        zf, cum = self._cum_from_floor()
        slice_vol = np.interp(edges[1:], zf, cum) - np.interp(edges[:-1], zf, cum)
        V = np.zeros(len(lt))
        for Ti, vi in zip(T, slice_vol):
            if np.isnan(Ti):
                continue
            V[int(np.argmin(np.abs(lt - Ti)))] += vi
        tot = V.sum()
        return V * (self.volume / tot) if tot > 0 else V

    def volumes_to_profile(self, layer_volumes, layer_temperatures, z) -> np.ndarray:
        """Step temperature profile T(z) from per-layer volumes (hottest-first).

        Hot water floats: layer 0 fills the top; each layer's volume is converted
        to a height band by inverting the cumulative volume from the top through
        A(z). Returns the layer temperature at each height in ``z``."""
        V = np.asarray(layer_volumes, dtype=float)
        lt = np.asarray(layer_temperatures, dtype=float)
        zf, cum = self._cum_from_floor()
        total = cum[-1]
        # The model pit (config e_nom, e.g. 60 000 m3) can be slightly smaller than the
        # geometry's volume (60 389 m3 for Dronninglund). Without rescaling, the
        # unassigned volume at the floor would be drawn as the coldest layer -- a
        # spurious 10 degC sliver in every profile and thermocline plot. Scale the
        # (mass-conserving, always full) layer volumes to the geometry instead.
        if 0.0 < V.sum() < total:
            V = V * (total / V.sum())
        targets = np.clip(total - np.cumsum(V), 0.0, total)
        boundaries = np.interp(targets, cum, zf)
        z = np.asarray(z, dtype=float)
        out = np.full(z.shape, lt[-1], dtype=float)
        upper = self.depth
        for k, t in enumerate(lt):
            out[(z > boundaries[k]) & (z <= upper)] = t
            upper = boundaries[k]
        return out

DRONNINGLUND_GEO = PitGeometry(bottom_area=26.0**2, top_area=91.0**2, depth=16.0)
DRONNINGLUND_CSV = DATA / "dronninglund" / "Dronninglund_treated_data_and_flow_rates_2014.csv"


@dataclass
class SiteData:
    temperatures: pd.DataFrame
    heights: np.ndarray
    charge: pd.Series
    discharge: pd.Series
    plant_meters: pd.DataFrame


def load_dronninglund(path=DRONNINGLUND_CSV) -> SiteData:
    """Read hourly profiles, net charge/discharge and cumulative plant meters in UTC."""
    if not path.exists():
        raise FileNotFoundError(f"{path}: run python scripts/fetch_dronninglund_data.py")
    heights = np.arange(0.5, 16.01, 0.5)
    tcols = [f"T_{h:04.1f}" for h in heights]
    meters = ["SO.LA.ENERGI.TIL.LAGER.T", "SO.LA.ENERGI.FRA.LAGER.T"]
    cols = ["Unnamed: 0", *tcols, "Q_ch_net", "Q_dis_net", *meters]
    df = pd.read_csv(path, index_col=0, usecols=cols)
    df.index = pd.to_datetime(df.index, utc=True).tz_localize(None)
    temps = df[tcols].where(df[tcols] > 0).resample("1h").mean()
    temps.columns = heights
    flows = df[["Q_ch_net", "Q_dis_net"]].resample("1h").sum().clip(lower=0)
    return SiteData(temps, heights, flows.Q_ch_net, flows.Q_dis_net, df[meters])


def operating_window(site: SiteData) -> slice:
    """Start at the first hour with recorded flow through the pit."""
    active = (site.charge + site.discharge) > 0
    return slice(active.idxmax(), None)


def soc_metrics(E_model, E_meas) -> dict:
    err = (E_model - E_meas).dropna()
    span = float(E_meas.max() - E_meas.min())
    rmse = float(np.sqrt((err**2).mean()))
    return {"RMSE": rmse, "NRMSE": rmse / span, "MAE": float(err.abs().mean()), "bias": float(err.mean())}


# ===========================================================================
# Plots (matplotlib; each returns a Figure)
# ===========================================================================
def _mpl():
    import matplotlib.pyplot as plt  # backend left to the caller
    return plt


def _model_temperature_field(out, site, geo):
    """Reconstruct the model temperature field ``T(z,t)`` (daily mean) by projecting
    the per-layer volumes onto the vertical height grid, so it can be compared with
    the measured string on the same height axis (hot water at the top)."""
    res = out["res"]
    lt, z = res.layer_temperatures, site.heights
    vol_d = res.layer_volumes.resample("1D").mean()
    Tmod = np.array([geo.volumes_to_profile(vol_d.loc[t].to_numpy(), lt, z) for t in vol_d.index])
    return vol_d.index, Tmod


MODEL_C = "#E8730C"   # the layered model in every line plot of the paper


def plot_step_profile(ax, tz, z, lw=2.0, vmin=10.0, vmax=90.0):
    """Model step profile coloured by temperature: each layer's height span in its own
    colour, the jump between two layers fading from one colour to the other."""
    from matplotlib.collections import LineCollection
    cmap = _mpl().get_cmap("coolwarm")
    jumps = np.flatnonzero(np.diff(tz)) + 1
    segs, temps = [], []
    for k0, k1 in zip(np.r_[0, jumps], np.r_[jumps, len(tz)]):
        segs.append([(tz[k0], z[max(k0 - 1, 0)]), (tz[k0], z[k1 - 1])])
        temps.append(tz[k0])
    for k in jumps:
        t = np.linspace(tz[k - 1], tz[k], 40)
        segs += [[(a, z[k - 1]), (b, z[k - 1])] for a, b in zip(t[:-1], t[1:])]
        temps += list((t[:-1] + t[1:]) / 2)
    cols = cmap((np.asarray(temps) - vmin) / (vmax - vmin))
    ax.add_collection(LineCollection(segs, colors="0.45", linewidths=lw + 1.0, capstyle="round"))
    ax.add_collection(LineCollection(segs, colors=cols, linewidths=lw, capstyle="round"))


def _dual_ticks(ticks, cap):
    """Tick labels 'absolute | share of capacity' for an energy axis in GWh."""
    labels = [f"{v:+.1f} | {100 * v / cap:+.0f} %" if v else "0" for v in ticks]
    return [t.replace("-", "\N{MINUS SIGN}") for t in labels]


def plot_thermocline_split(out, site, geo, vmin=10.0, vmax=90.0, side_by_side=False):
    """Measured (a) and modelled (b) temperature fields ``T(z,t)`` as heatmaps with height
    on the y-axis, on one blue (cold) to red (hot) scale fixed to 10-90 degC
    so figures are comparable across sites. The model has no geometry: its layer volumes
    are projected onto the pit shape to give a vertical profile (hot water on top), hence
    the asterisk on its height axis. The right axes carry the energy: (a) the measured
    energy content, (b) the model's SOC error, absolute and as a share of the usable
    capacity V rho c_p (T_top - T_bottom), the normalisation of the NRMSE / NMAE metrics.
    ``side_by_side`` places the panels in one row instead of one column."""
    plt = _mpl()
    import matplotlib.dates as mdates
    import matplotlib.patheffects as pe
    res = out["res"]
    z, lt = site.heights, res.layer_temperatures
    meas_d = site.temperatures.loc[res.energy.index].resample("1D").mean()
    idx, Tmod = _model_temperature_field(out, site, geo)
    cmap = plt.get_cmap("coolwarm")
    halo = [pe.Stroke(linewidth=2.6, foreground="white"), pe.Normal()]
    rc = {"font.size": 8.5, "axes.titlesize": 8.5, "axes.labelsize": 8.5,
          "xtick.labelsize": 8, "ytick.labelsize": 8}
    with plt.rc_context(rc):
        shape, size = ((1, 2), (7.0, 2.9)) if side_by_side else ((2, 1), (3.7, 4.6))
        fig, (a, b) = plt.subplots(*shape, figsize=size, sharex=True, layout="constrained")
        mesh = a.pcolormesh(mdates.date2num(meas_d.index.to_pydatetime()), z, meas_d.to_numpy().T,
                            shading="auto", cmap=cmap, vmin=vmin, vmax=vmax, rasterized=True)
        b.pcolormesh(mdates.date2num(idx.to_pydatetime()), z, Tmod.T, shading="auto",
                     cmap=cmap, vmin=vmin, vmax=vmax, rasterized=True)
        a.set_title("(a) measured", loc="left")
        b.set_title("(b) model, five layers", loc="left")
        a.set_ylabel("height [m]")
        b.set_ylabel("height* [m]")
        for ax in (a, b):
            ax.set_ylim(0, geo.depth)
            ax.xaxis.set_major_locator(mdates.MonthLocator())
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        cbar = fig.colorbar(mesh, ax=[a, b], label="temperature [°C]", location="bottom",
                            aspect=50 if side_by_side else 28, pad=0.03)
        # the discrete model layer temperatures, marked on the colour scale
        cbar.ax.vlines(list(map(float, lt)), 0, 1, transform=cbar.ax.get_xaxis_transform(),
                       color="k", lw=0.7)
        cbar.ax.set_xticks(sorted(map(float, lt)))

        cap = geo.volume * RHO * C_P * (float(np.max(lt)) - float(np.min(lt))) / 1e3   # GWh
        e_meas = out["E_meas"].resample("1D").mean() / 1e3
        a2 = a.twinx()
        a2.plot(e_meas.index, e_meas.to_numpy(), color="k", lw=1.1, path_effects=halo)
        a2.set_ylim(0, cap)
        a2.set_ylabel("energy content [GWh]")
        err = (res.energy - out["E_meas"]).resample("1D").mean() / 1e3
        b2 = b.twinx()
        b2.axhline(0, color="k", lw=0.6, path_effects=halo)
        b2.plot(err.index, err.to_numpy(), color="k", lw=1.1, path_effects=halo)
        b2.set_ylim(-cap / 2, cap / 2)
        ticks = np.array([-1.0, 0.0, 1.0])
        b2.set_yticks(ticks, _dual_ticks(ticks, cap))
        b2.set_ylabel("SOC error [GWh | % of capacity]")
    return fig


def _strat_layer_contributions(volumes, layer_temperatures):
    """Per-layer contributions to the Sifnaios stratification number from layer volumes
    (rows = time, cols = layers): ``(V_l/ΣV)(T_l−T_avg)²``; the row sum is ``St(t)``."""
    Vn = np.asarray(volumes, dtype=float)
    lt = np.asarray(layer_temperatures, dtype=float)
    W = Vn.sum(axis=1)
    mean = (Vn * lt).sum(axis=1) / W
    return Vn * (lt - mean[:, None]) ** 2 / W[:, None]


def _vol_weighted_mean_std(geo, temperatures, heights):
    """Per-timestep volume-weighted mean and std of the measured profile T(z) [°C].

    For each timestep the pit is sliced vertically; slice ``i`` has temperature
    ``T_i`` (the sensor reading) and volume ``w_i = A(z_i)·dz_i`` (so the wide top
    of the pyramid counts for more). The volume-weighted moments are

        mean = Σ_i w_i·T_i / Σ_i w_i
        std  = sqrt( Σ_i w_i·(T_i − mean)² / Σ_i w_i )      [°C / K]

    The **std is the stratification / vertical-gradient metric**: 0 K = isothermal
    (fully mixed), large = strongly stratified (hot top over cold bottom). NaN
    sensors get weight 0."""
    h = np.asarray(heights, dtype=float)
    order = np.argsort(h)
    h = h[order]
    T = temperatures.to_numpy()[:, order]
    grid = geo._augmented_grid(h)
    col = np.array([int(np.argmin(np.abs(h - g))) for g in grid])
    sv = geo.area(grid) * np.gradient(grid)                 # slice volume per node
    Tn = T[:, col]
    w = np.where(np.isnan(Tn), 0.0, sv)
    Tn0 = np.nan_to_num(Tn)
    W = w.sum(axis=1)
    mean = (w * Tn0).sum(axis=1) / W
    var = (w * (Tn0 - mean[:, None]) ** 2).sum(axis=1) / W
    return (pd.Series(mean, index=temperatures.index),
            pd.Series(np.sqrt(var), index=temperatures.index))

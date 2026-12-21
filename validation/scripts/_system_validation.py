"""Dronninglund 2014: optimise the district-heating system and compare it with the pit.

The system of ``config/dronninglund_2014.yaml`` (solar-thermal field, PTES with a
booster heat pump, oil boiler, real capacities) is optimised from the measured pit
state at the first snapshot to the measured stored energy at the last one. The
metrics of Table 1 and Figures 3 and D.2 compare the layer volumes of the solution
with the measured temperature profiles of the pit (``_validation.py``).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))

import _validation as V  # noqa: E402
from layered_ptes import analysis  # noqa: E402
from layered_ptes.main import run  # noqa: E402
from layered_ptes.solve import add_all_constraints  # noqa: E402

CONFIG = ROOT / "config" / "dronninglund_2014.yaml"


# ---------------------------------------------------------------------------
# Run the system model
# ---------------------------------------------------------------------------
def run_system(config=CONFIG):
    """Optimise the Dronninglund 2014 system and return the ``Result``.

    The pit starts, not cyclic, from the measured state at the first snapshot (the
    measured profile projected onto the layers), and its stored energy at the last
    snapshot is fixed to the measured value. The measured period, June to December,
    is mainly the discharge phase of the pit, so a cyclic store would not fit it.
    """
    cfg_arg = str(config) if isinstance(config, (str, Path)) else config
    res = run(config=cfg_arg, solve=False)
    n, cfg, ptes_ds = res.network, res.cfg, res.ptes_ds
    _set_measured_initial_state(n, cfg)
    anchors = _soc_data_anchors(res)

    def _extra(nn, _sn):
        add_all_constraints(nn, ptes_ds, cfg)
        _add_soc_anchors(nn, cfg, ptes_ds, anchors)

    s = cfg["solver"]
    status, condition = n.optimize(solver_name=s["name"], solver_options=s.get("options", {}),
               extra_functionality=_extra)
    if (status, condition) != ("ok", "optimal"):
        raise RuntimeError(f"Optimisation failed: {status}, {condition}")
    return res


def _set_measured_initial_state(n, cfg):
    """Start the pit, not cyclic, from the measured profile at the first snapshot:
    per-layer ``e_initial`` is the energy-conserving projection of the measured T(z)."""
    node, hs = cfg["node"], cfg["heat_system"]
    lt = np.asarray(cfg["ptes"]["layer_temperatures"], dtype=float)
    site = V.load_dronninglund()
    t0 = n.snapshots[0]
    prof = site.temperatures.loc[:t0].dropna(how="all")
    prof = prof.iloc[-1] if len(prof) else site.temperatures.dropna(how="all").iloc[0]
    V0 = V.DRONNINGLUND_GEO.project_profile_to_layers(prof.to_numpy(), site.heights, lt)
    agg = f"{node} {hs} water pits"
    e_nom = float(n.stores.loc[agg, "e_nom"])      # scale to the model pit volume
    V0 = V0 * (e_nom / V0.sum())                    # (the projection sums to geo.volume)
    for li in range(len(lt)):
        s = f"{node} {hs} water pits layer {li}"
        n.stores.loc[s, "e_cyclic"] = False
        n.stores.loc[s, "e_initial"] = float(V0[li])
    n.stores.loc[agg, "e_cyclic"] = False


def _soc_data_anchors(res):
    """[(snapshot, E_meas_MWh)] at the last snapshot of the measured window: the stored
    energy that the optimisation must reach there."""
    t_ref = float(min(res.cfg["ptes"]["layer_temperatures"]))
    soc_meas = measured_soc_energy(t_ref).reindex(res.network.snapshots)
    last = res.network.snapshots[-1]
    if pd.isna(soc_meas.at[last]):
        raise ValueError(f"No measured energy at the last snapshot ({last})")
    return [(last, float(soc_meas.at[last]))]


def _add_soc_anchors(nn, cfg, ptes_ds, anchors):
    """Fix sum_l m3_to_mwh_l e_l(t) = E_meas(t) at the given snapshots."""
    node, hs = cfg["node"], cfg["heat_system"]
    L = len(cfg["ptes"]["layer_temperatures"])
    m3 = np.asarray(ptes_ds["m3_to_mwh"].values, dtype=float)
    var = nn.model["Store-e"]
    for i, (t, E) in enumerate(anchors):
        expr = sum(float(m3[li]) * var.loc[t, f"{node} {hs} water pits layer {li}"]
                   for li in range(L))
        nn.model.add_constraints(expr == float(E), name=f"soc_data_anchor_{i}")


def model_soc_energy(res) -> pd.Series:
    """Model PTES energy content E_s(t) [MWh], referenced to the bottom layer."""
    return analysis.total_soc_energy(res.network, res.cfg, res.ptes_ds)


def _plot_data(res):
    """Wrap the ``Result`` as the ``out`` dict of the ``_validation`` plot helpers
    (``res`` with ``layer_volumes`` [m3], ``layer_temperatures`` and ``energy``)."""
    from types import SimpleNamespace
    n, cfg, ptes_ds = res.network, res.cfg, res.ptes_ds
    lt = np.asarray(cfg["ptes"]["layer_temperatures"], dtype=float)
    # restrict to snapshots where the measured temperature string exists (the plot
    # indexes the measured profile by res.energy.index)
    idx = n.snapshots.intersection(V.load_dronninglund().temperatures.index)
    fr = SimpleNamespace(
        layer_volumes=analysis.layer_soc_m3(n, cfg).reindex(idx),   # m3 per layer, cols 0..L-1
        layer_temperatures=lt,
        energy=analysis.total_soc_energy(n, cfg, ptes_ds).reindex(idx),
    )
    return {"res": fr, "E_meas": measured_soc_energy(float(lt.min())).reindex(idx),
            "forward": cfg["dh"].get("max_forward_T"), "method": "system"}


def plot_thermocline_split(res):
    """Figure 3: measured and modelled temperature field T(z,t) with the energy content
    and the SOC error (``_validation.plot_thermocline_split``)."""
    return V.plot_thermocline_split(_plot_data(res), V.load_dronninglund(), V.DRONNINGLUND_GEO)


# ---------------------------------------------------------------------------
# Measured Dronninglund references
# ---------------------------------------------------------------------------
def measured_soc_energy(t_ref: float) -> pd.Series:
    """Measured pit energy content E_s(t) [MWh] from the temperature string,
    referenced to ``t_ref`` (= the model's bottom-layer temperature)."""
    site = V.load_dronninglund()
    return V.DRONNINGLUND_GEO.energy_from_profile(
        site.temperatures, site.heights, t_ref=t_ref
    ).rename("E_meas")


def measured_window(res) -> pd.DatetimeIndex:
    """Model snapshots within the measured period of the pit charge and discharge."""
    site = V.load_dronninglund()
    win = V.operating_window(site)
    return res.network.snapshots.intersection(site.charge[win].index)


# ---------------------------------------------------------------------------
# Comparison / metrics
# ---------------------------------------------------------------------------
def interlayer_loss_mwh(res, window=None) -> float:
    """Standing loss of the model [MWh]: the energy removed by the downward interlayer
    volume flux, sum_t sum_l p_{l->l+1}(t) (C_l - C_{l+1}), over ``window`` (default:
    all snapshots)."""
    n = res.network
    c = np.asarray(res.ptes_ds["m3_to_mwh"].values, dtype=float)
    idx = n.snapshots if window is None else window
    loss = 0.0
    for link in n.links.index[n.links.index.str.contains("water pits inter")]:
        upper = int(n.links.at[link, "bus0"].split("layer")[-1].strip())
        loss += float(n.links_t.p0[link].reindex(idx).sum() * (c[upper] - c[upper + 1]))
    return loss


def directly_usable_hours(
    temperatures: pd.DataFrame,
    depth: float,
    volumes: pd.DataFrame,
    layers: np.ndarray,
    forward: float,
) -> tuple[float, float]:
    """Return modelled and measured fractions of hours suitable for direct use."""
    upper = temperatures.loc[:, temperatures.columns >= depth / 2]
    measured = upper.max(axis=1) >= forward
    # Ignore numerical residue in empty layers (m3).
    model = (volumes.loc[:, layers >= forward] > 1e-6).any(axis=1)
    return float(model.mean()), float(measured.mean())


def metrics(res) -> dict:
    """Metrics on the measured window (Table 1 and the text of Section 3 and Appendix D):
    SOC and mean-temperature errors, heat charged and discharged, cycles, directly
    usable hours, stratification index St (model; measured projected onto the layers
    and at full resolution), standing loss, measured initial and final stored energy
    and the heat the booster draws from the pit."""
    cfg, n = res.cfg, res.network
    geo, site = V.DRONNINGLUND_GEO, V.load_dronninglund()
    lt = np.asarray(cfg["ptes"]["layer_temperatures"], dtype=float)
    t_ref = float(lt.min())
    vrc = geo.volume * V.RHO * V.C_P                       # MWh per K (mean-temperature conversion)
    win = measured_window(res)

    # --- SOC and mean-temperature errors ---
    sm = model_soc_energy(res).reindex(win)
    e_meas = measured_soc_energy(t_ref)
    ms = e_meas.reindex(win)
    soc = V.soc_metrics(sm, ms)
    # The SOC errors are normalised by the usable energy capacity of the pit,
    # V rho c_p (T_top - T_bottom).
    cap_soc = vrc * (float(lt.max()) - float(lt.min()))

    # --- heat charged and discharged, cycles: from daily changes of the stored energy ---
    # Net daily changes are free of circular flows within a day and treat model and
    # measurement alike; equivalent full cycles = discharged heat / cap_soc.
    dE_mod = sm.resample("1D").mean().diff()
    dE_meas = ms.resample("1D").mean().diff()
    charge_model = float(dE_mod.clip(lower=0).sum())
    discharge_model = float((-dE_mod).clip(lower=0).sum())
    charge_meas = float(dE_meas.clip(lower=0).sum())
    discharge_meas = float((-dE_meas).clip(lower=0).sum())
    hp = [layer_idx for layer_idx in n.links.index if "ptes layer" in layer_idx and "heat pump" in layer_idx]
    from_pit = -(n.links_t.p0[hp] + n.links_t.p1[hp]).sum(axis=1)  # booster heat minus its electricity

    # --- stratification index St [K2] over the window ---
    volumes = analysis.layer_soc_m3(n, cfg).reindex(win)
    Vd = volumes.resample("1D").mean()
    St_model = float(np.nanmean(V._strat_layer_contributions(Vd.to_numpy(), lt).sum(1)))
    md_prof = site.temperatures.reindex(win).resample("1D").mean()
    # Measured St on the layer basis: each sensor snaps to its nearest layer temperature
    # and is weighted by the resulting layer volumes (the energy-conserving projection is
    # used for the SOC, where energy must be preserved).
    Vsnap = np.array([geo.snap_profile_to_layers(md_prof.loc[t].to_numpy(), site.heights, lt)
                      for t in md_prof.index])
    St_meas = float(np.nanmean(V._strat_layer_contributions(Vsnap, lt).sum(1)))
    _, std_full = V._vol_weighted_mean_std(geo, md_prof, site.heights)
    St_full = float(np.nanmean(std_full ** 2))

    # --- directly usable hours: the top of the pit can supply the network directly ---
    fwd = float(cfg["dh"]["max_forward_T"])
    direct_model, direct_meas = directly_usable_hours(
        site.temperatures.reindex(win), geo.depth, volumes, lt, fwd,
    )

    # --- solar heat and demand over the window ---
    gen = n.generators_t.p
    solar_col = [c for c in gen.columns if "solar thermal" in c]
    solar_real = gen[solar_col[0]].clip(lower=0) if solar_col else pd.Series(0.0, index=n.snapshots)
    demand_model = res.profiles["heat_load"].reindex(n.snapshots)

    return {
        "SOC_NRMSE_%": 100 * soc["RMSE"] / cap_soc,
        "SOC_NMAE_%": 100 * soc["MAE"] / cap_soc,
        "SOC_RMSE_MWh": soc["RMSE"],
        "SOC_MAE_MWh": soc["MAE"],
        "SOC_bias_MWh": soc["bias"],
        "meanT_RMSE_K": soc["RMSE"] / vrc,
        "meanT_MAE_K": soc["MAE"] / vrc,
        "direct_frac_model_%": 100 * direct_model,
        "direct_frac_meas_%": 100 * direct_meas,
        "charge_model_GWh": charge_model / 1e3,
        "charge_meas_GWh": charge_meas / 1e3,
        "discharge_model_GWh": discharge_model / 1e3,
        "discharge_meas_GWh": discharge_meas / 1e3,
        "cycles_model": discharge_model / cap_soc,
        "cycles_meas": discharge_meas / cap_soc,
        # measured SOC at the first snapshot (sets the initial state) and at the window end
        "soc_initial_meas_%": float(100 * e_meas.reindex(n.snapshots).dropna().iloc[0] / cap_soc),
        "soc_end_meas_%": float(100 * ms.dropna().iloc[-1] / cap_soc),
        "booster_from_pit_GWh": float(from_pit.sum() / 1e3),
        "booster_from_pit_Nov_GWh": float(from_pit[from_pit.index.month == 11].sum() / 1e3),
        "St_model_K2": St_model,
        "St_meas_disc_K2": St_meas,
        "St_meas_full_K2": St_full,
        "solar_model_GWh": float(solar_real.sum() / 1e3),
        "demand_model_GWh": float(demand_model.sum() / 1e3),
        "solar_fraction_%": float(100 * solar_real.sum() / max(demand_model.sum(), 1e-9)),
        # removed by the interlayer flux of the model: sum_t sum_l p_l (C_l - C_{l+1})
        "standing_loss_model_MWh": interlayer_loss_mwh(res, win),
        # measured: net metered heat input minus the change of the measured energy content
        "standing_loss_meas_MWh": float(site.charge.reindex(win).sum() - site.discharge.reindex(win).sum()
                                         - (ms.dropna().iloc[-1] - ms.dropna().iloc[0])),
        "objective_EUR": float(n.objective),
    }


# ---------------------------------------------------------------------------
# Figure D.2
# ---------------------------------------------------------------------------
def plot_monthly_profiles(res):
    """Figure D.2: vertical temperature profiles in a 2x4 grid: the initial state, the
    last hour of each month and the final state. Measured profile dashed black, its
    energy-conserving projection onto the layers dotted grey, the model as a step
    profile coloured by layer temperature. Triangles on the lower axis mark the
    volume-weighted mean temperatures; their difference is in the panel title."""
    plt = V._mpl()
    from matplotlib.legend_handler import HandlerTuple
    from matplotlib.lines import Line2D
    n, cfg = res.network, res.cfg
    site, geo = V.load_dronninglund(), V.DRONNINGLUND_GEO
    lt = np.asarray(cfg["ptes"]["layer_temperatures"], dtype=float)
    z = np.asarray(site.heights)
    zf = np.linspace(0.0, geo.depth, 400)[1:]   # the floor point itself belongs to no layer
    vol = analysis.layer_soc_m3(n, cfg)
    store = f"{cfg['node']} {cfg['heat_system']} water pits"
    e_nom = float(n.stores.loc[store, "e_nom"])
    idx = n.snapshots
    lasts = [idx[idx.to_period("M") == p][-1] for p in idx.to_period("M").unique()]
    panels = [idx[0]] + lasts          # initialisation profile + last day of each month
    notes = {0: "initialisation", len(panels) - 1: "terminal state"}
    cmap = plt.get_cmap("coolwarm")
    rc = {"font.size": 8.5, "axes.titlesize": 8.5, "axes.labelsize": 8.5, "legend.fontsize": 7.5,
          "xtick.labelsize": 8, "ytick.labelsize": 8}

    def vw_mean_meas(Tm):
        df = pd.DataFrame([Tm], index=[0], columns=site.temperatures.columns)
        m, _ = V._vol_weighted_mean_std(geo, df, z)
        return float(m.iloc[0])

    def meas_at(t):  # nearest available measured profile (the last hour may be missing)
        j = site.temperatures.index.get_indexer([t], method="nearest")[0]
        return site.temperatures.iloc[j].to_numpy()

    with plt.rc_context(rc):
        fig, axes = plt.subplots(2, 4, figsize=(7.0, 4.6), sharex=True, sharey=True,
                                 layout="constrained")
        for i, (ax, t) in enumerate(zip(axes.ravel(), panels)):
            Tm = meas_at(t)
            # energy-conserving projection of the measured profile onto the model layers:
            # the operation that sets the model's initial layer volumes and that the SOC
            # metrics use, so at initialisation it coincides with the model by construction
            Vd = geo.project_profile_to_layers(Tm, z, lt) * (e_nom / geo.volume)
            if i == 0:   # the state the model starts from (e_initial)
                V0 = np.array([float(n.stores.loc[f"{store} layer {li}", "e_initial"])
                               for li in range(len(lt))])
            else:
                V0 = vol.loc[t].to_numpy()
            ax.plot(geo.volumes_to_profile(Vd, lt, zf), zf, color="0.5", ls=":", lw=1.3)
            V.plot_step_profile(ax, geo.volumes_to_profile(V0, lt, zf), zf, lw=1.8)
            ax.plot(Tm, z, "k--", lw=1.1, marker="o", ms=1.8, mfc="0.6", mec="0.6")
            Tbar_m, Tbar_mod = vw_mean_meas(Tm), float((V0 * lt).sum() / V0.sum())
            ax.plot(Tbar_m, 0.0, "^", color="k", ms=5, clip_on=False, zorder=5)
            ax.plot(Tbar_mod, 0.0, "^", color=V.MODEL_C, mec="k", mew=0.4, ms=5, clip_on=False, zorder=6)
            note = notes.get(i, rf"$\Delta\bar T={Tbar_mod - Tbar_m:+.0f}$ K")
            ax.set_title(f"({'abcdefgh'[i]}) {t:%d %b}, {note}", loc="left")
            ax.set(xlim=(5, 95), ylim=(0, geo.depth))
            ax.set_xticks(range(10, 100, 20))
            ax.grid(alpha=0.3)
        for ax in axes[:, 0]:
            ax.set_ylabel("height [m]")
        for ax in axes[-1]:
            ax.set_xlabel("temperature [°C]")
        tri = tuple(Line2D([], [], color=cmap(v), lw=1.8) for v in (1.0, 0.5, 0.0))
        means = (Line2D([], [], marker="^", color="k", ls="", ms=5),
                 Line2D([], [], marker="^", color=V.MODEL_C, mec="k", mew=0.4, ls="", ms=5))
        handles = [Line2D([], [], color="k", ls="--", lw=1.1, marker="o", ms=1.8, mfc="0.6", mec="0.6"),
                   Line2D([], [], color="0.5", ls=":", lw=1.3), tri, means]
        labels = ["measured", "measured, projected onto the layers", "model, coloured by layer temperature",
                  r"volume-weighted mean $\bar T$: measured, model"]
        fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False,
                   handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)})
    return fig

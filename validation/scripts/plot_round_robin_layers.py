"""Layer-count sensitivity of the Task 39 comparison (PTES-1-C, year 5).

The layered model with 3, 5, 9 and 17 layers between 90 and 10 degC and the
catalogue loss law (k = 7.58e-5 1/h on the energy above T0 = 34 degC; nothing
fitted), driven by the stage-1 protocol and scored against the ten Task 39 models.

Outputs (results/round_robin/):
    layer_counts.csv   annual flows, outlet, internal-energy and profile
                                    errors per layer count (Table C.2 of the paper)
    outlet.{png,pdf}      outlet temperatures, L = 3/5/9/17 (Figure C.1)

Run: python scripts/plot_round_robin_layers.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path

from _loss_law import K_DEA, T0_DEA, dea_weights  # noqa: E402
from _round_robin import (CH_END, DC_END, ENSEMBLE, HOURS_YEAR, IDLE1_END, LAYER_SETS, N_YEARS,
                          PTES_1_C, REF_PROFILE_HOURS, REF_PROFILES, REF_QIE, REF_YEAR5, SENSOR_H,
                          _hourly_array, annual_flows, rmse_nan, simulate_layered, year_slice)

OUT = Path(__file__).resolve().parent.parent / "results" / "round_robin"
OUT.mkdir(parents=True, exist_ok=True)
Y5 = year_slice(N_YEARS)
Y5_OFF = Y5.start
HY = np.arange(HOURS_YEAR)
N_PART = len(ENSEMBLE["pids"])
V_C = PTES_1_C.volume


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ===========================================================================
# The DEA-consistent loss law: the catalogue's 0.08 K/day at 78 degC and
# 0.04 K/day at 56 degC solve to dT/dt = -k (T - T0) with T0 = 34 degC and
# k = 0.08/44 per day = 7.58e-5 1/h. Applied per layer: loss_l = k rho c_p
# max(T_l - T0, 0) v_l, i.e. weights w_l = max(T_l - T0, 0)/(T_l - T_bot) on the
# existing gamma C_l v_l form with gamma = k. No parameter is fitted here.
# ===========================================================================


runs = {f"L{L} DEA-law": simulate_layered(np.asarray(LAYER_SETS[L]), V_C, K_DEA,
                                          gamma_weights=dea_weights(LAYER_SETS[L]))
        for L in (9, 5, 17, 3)}
print(f"DEA-consistent law: T0 = {T0_DEA} degC, k = {K_DEA:.3e} 1/h; weights L=9 "
      f"{np.round(dea_weights(LAYER_SETS[9]), 3).tolist()}, L=5 {np.round(dea_weights(LAYER_SETS[5]), 3).tolist()}")


def profile_rmse(res, geo=PTES_1_C):
    """RMSE [K] of the model step profile sampled at the ten sensor heights against the
    participant mean, per snapshot."""
    out = {}
    for pname, hour in REF_PROFILE_HOURS.items():
        m = geo.volumes_to_profile(res.volumes[Y5_OFF + hour - 1], res.layer_temperatures,
                                   SENSOR_H * geo.depth)
        out[pname] = float(np.sqrt(np.mean((m - REF_PROFILES[pname]) ** 2)))
    return out


def participant_profile_spread():
    """Each participant's profile RMSE against the ensemble mean, per snapshot (mean/max)."""
    out = {}
    for pname in REF_PROFILE_HOURS:
        pf = ENSEMBLE["profiles"][pname]
        r = [float(np.sqrt(np.mean((pf[pid].to_numpy() - REF_PROFILES[pname]) ** 2)))
             for pid in ENSEMBLE["pids"]]
        out[pname] = (float(np.mean(r)), float(np.max(r)))
    return out


spread = participant_profile_spread()
rows = []
for label in ("L3 DEA-law", "L5 DEA-law", "L9 DEA-law", "L17 DEA-law"):
    res = runs[label]
    fl = annual_flows(res.q_ch, res.q_dc, res.q_loss, res.energy)
    ch, dc = res.t_out_ch[Y5], res.t_out_dc[Y5]
    e = res.energy[Y5]
    r = {"run": label, "gamma [1/h]": res.gamma,
         "effective rate QL/sumE [1/h]": float(res.q_loss[Y5].sum() / e.sum()), **fl,
         "dQCH vs ref [%]": (fl["QCH [MWh/a]"] / REF_YEAR5["QCH"] - 1) * 100,
         "dQDC vs ref [%]": (fl["QDC [MWh/a]"] / REF_YEAR5["QDC"] - 1) * 100,
         "dQLTOT vs ref [%]": (fl["QLtot [MWh/a]"] / REF_YEAR5["QLTOT"] - 1) * 100,
         "T_out_ch RMSE [K]": rmse_nan(ch, _hourly_array(ENSEMBLE["t_out_ch"], "mean")),
         "T_out_dc RMSE [K]": rmse_nan(dc, _hourly_array(ENSEMBLE["t_out_dc"], "mean")),
         "QIE RMSE [MWh]": rmse_nan(e, REF_QIE), "QIE max |dev| [MWh]": float(np.nanmax(np.abs(e - REF_QIE))),
         "QIE start of year 5 [MWh]": float(e[0]), "QIE annual min [MWh]": float(e.min()),
         "QIE swing [MWh]": float(e.max() - e.min()), "curtailed h (5 a)": res.curtailed_hours}
    for pname, v in profile_rmse(res).items():
        r[f"profile RMSE {pname} [K]"] = v
    rows.append(r)
qie_min = ENSEMBLE["qie"].min()
qie_swing = ENSEMBLE["qie"].max() - qie_min
ref = {"run": f"participant mean (n={N_PART})", "QCH [MWh/a]": REF_YEAR5["QCH"],
       "QDC [MWh/a]": REF_YEAR5["QDC"], "QLtot [MWh/a]": REF_YEAR5["QLTOT"],
       "dQIE [MWh/a]": REF_YEAR5["DQIE"], "QIE start of year 5 [MWh]": float(REF_QIE[0]),
       "QIE annual min [MWh]": float(qie_min.mean()),
       "QIE annual min range [MWh]": f"{qie_min.min():.0f}-{qie_min.max():.0f}",
       "QIE swing [MWh]": float(qie_swing.mean()),
       "QIE swing range [MWh]": f"{qie_swing.min():.0f}-{qie_swing.max():.0f}"}
for pname, (mn, mx) in spread.items():
    ref[f"profile RMSE {pname} [K]"] = f"scatter {mn:.1f} (max {mx:.1f})"
val2 = pd.DataFrame([ref] + rows)
val2.to_csv(OUT / "layer_counts.csv", index=False)
with pd.option_context("display.width", 320, "display.max_columns", 40):
    print()
    print(val2.round(2).to_string(index=False))

# ===========================================================================
# Outlet temperatures of the Task 39 models (range, mean) and of the layered model
# with 3, 5, 9 and 17 layers (Figure C.1)
# ===========================================================================
OUTLET_SEL = [("L3 DEA-law", "#fdae61", "L = 3"), ("L5 DEA-law", "#1b7837", "L = 5 (this study)"),
              ("L9 DEA-law", "#2c7bb6", "L = 9"), ("L17 DEA-law", "#7b3294", "L = 17")]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
ch_lo, ch_hi = _hourly_array(ENSEMBLE["t_out_ch"], "min"), _hourly_array(ENSEMBLE["t_out_ch"], "max")
dc_lo, dc_hi = _hourly_array(ENSEMBLE["t_out_dc"], "min"), _hourly_array(ENSEMBLE["t_out_dc"], "max")
ch_m, dc_m = _hourly_array(ENSEMBLE["t_out_ch"], "mean"), _hourly_array(ENSEMBLE["t_out_dc"], "mean")
axes[0].fill_between(HY[:CH_END], ch_lo[:CH_END], ch_hi[:CH_END], color="0.6", alpha=0.35, lw=0,
                     label=f"Task 39 models (n = {N_PART}): range")
axes[0].plot(HY[:CH_END], ch_m[:CH_END], "k--", lw=1.1, label="Task 39 model mean")
axes[1].fill_between(HY[IDLE1_END:DC_END], dc_lo[IDLE1_END:DC_END], dc_hi[IDLE1_END:DC_END],
                     color="0.6", alpha=0.35, lw=0)
axes[1].plot(HY[IDLE1_END:DC_END], dc_m[IDLE1_END:DC_END], "k--", lw=1.1)
for label, c, leg in OUTLET_SEL:
    res = runs[label]
    axes[0].plot(HY[:CH_END], res.t_out_ch[Y5][:CH_END], color=c, lw=1.2, label=leg)
    axes[1].plot(HY[IDLE1_END:DC_END], res.t_out_dc[Y5][IDLE1_END:DC_END], color=c, lw=1.2)
axes[0].set(xlabel="hour of year 5", ylabel="outlet temperature [°C]", xlim=(0, CH_END))
axes[0].set_title("(a) charging: bottom outlet", fontsize=10, loc="left")
axes[1].set(xlabel="hour of year 5", xlim=(IDLE1_END, DC_END))
axes[1].set_title("(b) discharging: top outlet", fontsize=10, loc="left")
axes[0].legend(fontsize=8, loc="upper left")
for ax in axes:
    ax.grid(alpha=0.3)
fig.subplots_adjust(wspace=0.08)
save(fig, "outlet")
print(f"\nwrote layer_counts.csv and outlet to {OUT}")

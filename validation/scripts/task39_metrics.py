"""Every value of the paper's Task 39 table (Table C.1), from one run.

Round robin PTES-1-C, year 5, five layers (90 70 50 30 10 degC), catalogue loss
law (7.58e-5 1/h on the energy above 34 degC), against the ten Task 39 models.
Forward emulator only, no optimisation. One CSV row per table row; values carry
one digit more than the table prints.

    flows, internal energy  model against the ensemble mean (range over the ten models)
    RMSE / MAE              against the ensemble mean, over the hours (internal energy,
                            outlets within their phase) or the ten sensor heights
                            (profiles); nan hours skipped as in ``rmse_nan``
    scatter                 the same RMSE of each Task 39 model against the ensemble
                            mean: mean over the ten models (maximum)
    normalisation           internal energy by the usable capacity rho c_p V (90 - 10 K),
                            temperatures by the 60 K spread between charge and return
    St                      the Task's ten-sensor definition at the three instants

Run: python scripts/task39_metrics.py
Output: results/round_robin/task39_metrics.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from _loss_law import K_DEA, dea_weights  # noqa: E402
from _round_robin import (  # noqa: E402
    ENSEMBLE, LAYER_SETS, N_YEARS, PTES_1_C, REF_PROFILES, REF_QIE, REF_T_OUT_CH,
    REF_T_OUT_DC, REF_YEAR5, REF_YEAR5_MAX, REF_YEAR5_MIN, RHOCP, SNAPSHOT_HOURS, T_CH_IN,
    T_DC_IN, T_REF, _hourly_array, annual_flows, model_profile, model_st_sensor,
    outlet_rmse_hourly, participant_spread_rmse, rmse_nan, simulate_layered, year5_outlet,
    year_slice,
)


OUT = ROOT / "results" / "round_robin" / "task39_metrics.csv"
OUT.parent.mkdir(parents=True, exist_ok=True)

Y5 = year_slice(N_YEARS)
CAPACITY = PTES_1_C.volume * RHOCP * (T_CH_IN - T_REF)      # MWh
SPREAD = T_CH_IN - T_DC_IN                                  # K


def mae_nan(model, ref) -> float:
    """MAE over the hours where both series are defined (mirror of ``rmse_nan``)."""
    m = ~np.isnan(model) & ~np.isnan(ref)
    return float(np.mean(np.abs(model[m] - ref[m])))


def join(values, fmt) -> str:
    return " / ".join(format(v, fmt) for v in values)


def rel(model, ref) -> float:
    return (model / ref - 1) * 100


def flow_row(name, model, key) -> dict:
    ref = f"{REF_YEAR5[key]:.1f} ({REF_YEAR5_MIN[key]:.1f}-{REF_YEAR5_MAX[key]:.1f})"
    return {"quantity": name, "unit": "MWh", "Task 39 models": ref,
            "layered model": f"{model:.1f}", "relative": f"{rel(model, REF_YEAR5[key]):+.2f} %"}


def energy_row(name, model, per_model) -> dict:
    ref = f"{per_model.mean():.1f} ({per_model.min():.1f}-{per_model.max():.1f})"
    return {"quantity": name, "unit": "MWh", "Task 39 models": ref,
            "layered model": f"{model:.1f}", "relative": f"{rel(model, per_model.mean()):+.1f} %"}


def main():
    lt = np.asarray(LAYER_SETS[5], float)
    res = simulate_layered(lt, PTES_1_C.volume, K_DEA, gamma_weights=dea_weights(lt))
    fl = annual_flows(res.q_ch, res.q_dc, res.q_loss, res.energy)
    e = res.energy[Y5]
    qie = ENSEMBLE["qie"]
    rows = [flow_row("Heat charged", fl["QCH [MWh/a]"], "QCH"),
            flow_row("Heat discharged", fl["QDC [MWh/a]"], "QDC"),
            flow_row("Standing loss", fl["QLtot [MWh/a]"], "QLTOT"),
            energy_row("Internal energy, annual minimum", e.min(), qie.min()),
            energy_row("Seasonally stored energy", e.max() - e.min(), qie.max() - qie.min())]

    e_err = [rmse_nan(e, REF_QIE), mae_nan(e, REF_QIE)]
    e_scatter = [rmse_nan(_hourly_array(qie[[pid]], "mean"), REF_QIE) for pid in ENSEMBLE["pids"]]
    rows.append({"quantity": "Internal energy RMSE / MAE", "unit": "MWh",
                 "Task 39 models": f"scatter {np.mean(e_scatter):.1f} ({np.max(e_scatter):.1f})",
                 "layered model": join(e_err, ".1f"),
                 "relative": join(np.array(e_err) / CAPACITY * 100, ".2f") + " % of capacity"})

    out_rmse = outlet_rmse_hourly(res)
    scatter = participant_spread_rmse()
    model_out = dict(zip(("ch", "dc"), year5_outlet(res)))
    for phase, ref, label in (("ch", REF_T_OUT_CH, "charging"), ("dc", REF_T_OUT_DC, "discharging")):
        err = [out_rmse[f"T_out_{phase} RMSE(hourly) [K]"], mae_nan(model_out[phase], ref)]
        rows.append({"quantity": f"Outlet RMSE / MAE, {label}", "unit": "K",
                     "Task 39 models": f"scatter {scatter[phase].mean():.2f} ({scatter[phase].max():.2f})",
                     "layered model": join(err, ".2f"),
                     "relative": join(np.array(err) / SPREAD * 100, ".1f") + " % of spread"})

    p_rmse, p_mae, p_mean, p_max, st, st_ref = [], [], [], [], [], []
    for name, hour in SNAPSHOT_HOURS.items():
        dev = model_profile(res, PTES_1_C, Y5.start + hour - 1) - REF_PROFILES[name]
        p_rmse.append(np.sqrt(np.mean(dev ** 2)))
        p_mae.append(np.mean(np.abs(dev)))
        per_model = np.sqrt(((ENSEMBLE["profiles"][name].sub(REF_PROFILES[name], axis=0)) ** 2).mean())
        p_mean.append(per_model.mean())
        p_max.append(per_model.max())
        st.append(model_st_sensor(res, PTES_1_C, Y5.start + hour - 1))
        st_ref.append(REF_YEAR5[f"St {name}"])
    rows.append({"quantity": "Profile RMSE, three instants", "unit": "K",
                 "Task 39 models": f"scatter {join(p_mean, '.2f')} ({max(p_max):.2f})",
                 "layered model": join(p_rmse, ".2f"),
                 "relative": join(np.array(p_rmse) / SPREAD * 100, ".1f") + " % of spread"})
    rows.append({"quantity": "Profile MAE, three instants", "unit": "K", "Task 39 models": "--",
                 "layered model": join(p_mae, ".2f"),
                 "relative": join(np.array(p_mae) / SPREAD * 100, ".1f") + " % of spread"})
    rows.append({"quantity": "Stratification St, three instants", "unit": "K2",
                 "Task 39 models": join(st_ref, ".1f"), "layered model": join(st, ".1f"),
                 "relative": join(rel(np.array(st), np.array(st_ref)), "+.1f") + " %"})

    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)
    with pd.option_context("display.width", 250, "display.max_colwidth", 60):
        print(df.to_string(index=False))
    print(f"usable capacity {CAPACITY:.0f} MWh, spread {SPREAD:.0f} K; wrote {OUT}")


if __name__ == "__main__":
    main()

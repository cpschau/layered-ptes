"""IEA ES Task 39 (LTES) Subtask C round-robin, stage 1 -- PTES test cases.

Simulate test case PTES-1-C of Deliverable C2a and compare the fifth year
with the participant results in Deliverable C3b.

Protocol (stage 1, all PTES cases; 730-h months, no leap years):
    hours [0, 2920):     charge, inlet 90 degC at top diffuser, 30 m3/h
    hours [2920, 3650):  idle
    hours [3650, 6570):  discharge, inlet 30 degC at bottom diffuser, 30 m3/h
    hours [6570, 8760):  idle
    repeated for 5 years (43,800 h); TES + ground initially 10 degC.

The forward integrator moves water from the coldest occupied layer to the
90 degC layer when charging and from the hottest occupied layer to the
30 degC layer when discharging. Interlayer flows represent standing losses.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _validation import PitGeometry  # noqa: E402  (square-root-area frustum)

# Test-case constants (Deliverable C2a, Tables 1-2)
# ---------------------------------------------------------------------------
RHO_W = 988.1                      # kg/m3 at 50 degC
CP_W = 4181.0                      # J/(kg K)
RHOCP = RHO_W * CP_W / 3.6e9       # MWh/(m3 K) = 1.1476e-3

HOURS_MONTH = 730
HOURS_YEAR = 8760
N_YEARS = 5
CH_END, IDLE1_END, DC_END = 4 * HOURS_MONTH, 5 * HOURS_MONTH, 9 * HOURS_MONTH

FLOW = 30.0                        # m3/h, both directions
T_CH_IN = 90.0                     # degC charge inlet (top diffuser)
T_DC_IN = 30.0                     # degC discharge inlet (bottom diffuser)
T_INIT = 10.0                      # degC initial TES temperature
T_REF = 10.0                       # degC reference for internal energy QIE

# Geometries: cross-section area profiles (sqrt-area linear in z -- exact for
# both the truncated cone and the truncated pyramid, wall slope 1:2, H = 16 m).
PTES_1_C = PitGeometry(bottom_area=np.pi / 4 * 55.0**2,
                       top_area=np.pi / 4 * 119.0**2, depth=16.0)  # 99,404 m3

# ---------------------------------------------------------------------------
# Reference results: the per-participant hourly result files of Deliverable C3b
# (data/task39_participants/, extracted by scripts/extract_task39_participants.py;
# 10 participations for PTES-1-C), aggregated below into an ensemble mean with the
# full participant range.
# ---------------------------------------------------------------------------
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PARTICIPANTS_DIR = DATA_DIR / "task39_participants"

SENSOR_H = np.array([0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95])
SENSOR_COLS = [f"T_v{h:.2f}" for h in SENSOR_H]          # bottom .. top
SNAPSHOT_HOURS = {"after 2 months charging": 1460, "end of charging": 2920,
                  "after 2 months discharging": 5110}   # C2a Sec. 4.2 item 6


# ---------------------------------------------------------------------------
# Participant result files (Deliverable C3b) -> the exact reference
# ---------------------------------------------------------------------------
def load_participants(case: str = "PTES-1-C", path: Path = PARTICIPANTS_DIR) -> dict:
    """Hourly year-5 series per participation, {pid: DataFrame indexed by hour
    0..8760}. Columns as written by extract_task39_participants.py, with the
    circuit columns cleaned:

    * ``T_out_C`` is kept only inside the active phases (charging hours 1..2920,
      discharging hours 3651..6570) and only where 5 < T < 100 degC -- several
      files put 0, -273.15 or blank into the first/last hour of a phase;
    * ``V_out_m3h`` is made positive (some files flip the sign on discharge) and
      converted from m3/s where a participant reported it that way;
    * ``St`` is recomputed from the ten sensor temperatures with the template's
      10-slice mass weights (``st_sensor``), so model and reference use one
      definition; ``St_reported`` is the workbook's own cached value."""
    f = path / f"hourly_{case}.csv.gz"
    if not f.exists():
        raise FileNotFoundError(f"{f} -- run python scripts/extract_task39_participants.py --source <folder>")
    big = pd.read_csv(f)
    out = {}
    for pid, df in big.groupby("pid", sort=True):
        df = df.drop(columns="pid").set_index("hour").sort_index()
        h = df.index.to_numpy()
        active = ((h >= 1) & (h <= CH_END)) | ((h > IDLE1_END) & (h <= DC_END))
        t = df["T_out_C"].to_numpy(float)
        t[~active | ~((t > 5.0) & (t < 100.0))] = np.nan
        df["T_out_C"] = t
        v = np.abs(df["V_out_m3h"].to_numpy(float))
        if np.nanmedian(v[active]) < 1.0:          # reported in m3/s
            v = v * 3600.0
        df["V_out_m3h"] = v
        df["St"] = st_sensor(df[SENSOR_COLS].to_numpy(float), case)
        out[pid] = df
    return out


def load_st_weights(case: str = "PTES-1-C", path: Path = PARTICIPANTS_DIR) -> np.ndarray:
    """Template mass weights [kg] of the ten 10 %-height slices, bottom..top
    (workbook cells AQ3:AQ12, identical in every participant file of a case)."""
    w = pd.read_csv(path / "st_weights.csv", index_col=0)[case]
    return w.reindex(SENSOR_H).to_numpy(float)


def st_sensor(profiles: np.ndarray, case: str = "PTES-1-C") -> np.ndarray:
    """The round robin's stratification coefficient St [K^2] on the ten sensor
    temperatures (bottom..top), exactly as the C3b template computes it:
    mass-weighted variance of the ten slice temperatures around their
    *unweighted* mean. Works on one profile (shape (10,)) or many ((T, 10))."""
    p = np.atleast_2d(np.asarray(profiles, dtype=float))
    w = load_st_weights(case)
    t_avg = p.mean(axis=1, keepdims=True)
    st = ((p - t_avg) ** 2 * w).sum(axis=1) / w.sum()
    return st if st.size > 1 else float(st[0])


def participant_annual(parts: dict) -> pd.DataFrame:
    """Year-5 totals per participation [MWh]: QCH, QDC, top/side/bottom and total
    loss, dQIE (QIE at hour 8760 minus hour 1), the energy-balance residual
    QCH - QDC - QLtot - dQIE, and the sensor-based St at the three snapshots."""
    rows = {}
    for pid, df in parts.items():
        y = df.loc[1:HOURS_YEAR]
        r = {"QCH": y.QCH_kW.sum() / 1e3, "QDC": y.QDC_kW.sum() / 1e3,
             "QLt": y.QLt_kW.sum() / 1e3, "QLs": y.QLs_kW.sum() / 1e3,
             "QLb": y.QLb_kW.sum() / 1e3}
        r["QLTOT"] = r["QLt"] + r["QLs"] + r["QLb"]
        r["DQIE"] = float(y.QIE_MWh.iloc[-1] - y.QIE_MWh.iloc[0])
        r["QIE_start"] = float(y.QIE_MWh.iloc[0])
        r["balance residual"] = r["QCH"] - r["QDC"] - r["QLTOT"] - r["DQIE"]
        for name, h in SNAPSHOT_HOURS.items():
            r[f"St {name}"] = float(df.loc[h, "St"])
        rows[pid] = r
    return pd.DataFrame(rows).T.rename_axis("pid")


def participant_ensemble(case: str = "PTES-1-C") -> dict:
    """Ensemble view of one test case: ``annual`` (per-pid table), ``YEAR5`` /
    ``YEAR5_MIN`` / ``YEAR5_MAX`` (mean and range of QCH, QDC, QLTOT, DQIE, ...),
    ``t_out_ch`` / ``t_out_dc`` (hour x pid, within the phase windows), ``qie``
    (hour x pid, hours 1..8760), ``st`` (hour x pid), ``profiles`` (snapshot ->
    rel. height x pid) and ``monthly`` (month x pid for QCH/QDC/QLtot)."""
    parts = load_participants(case)
    ann = participant_annual(parts)
    pids = list(parts)
    hours = np.arange(0, HOURS_YEAR + 1)

    def frame(col):
        return pd.DataFrame({pid: parts[pid][col].reindex(hours) for pid in pids}, index=hours)

    t_out = frame("T_out_C")
    qie = frame("QIE_MWh").loc[1:HOURS_YEAR]
    st = frame("St")
    profiles = {name: pd.DataFrame({pid: parts[pid].loc[h, SENSOR_COLS].to_numpy(float)
                                    for pid in pids}, index=SENSOR_H)
                for name, h in SNAPSHOT_HOURS.items()}
    month = ((np.arange(1, HOURS_YEAR + 1) - 1) // HOURS_MONTH) + 1
    monthly = {}
    for key, col in (("QCH", "QCH_kW"), ("QDC", "QDC_kW")):
        m = pd.DataFrame({pid: parts[pid][col].loc[1:HOURS_YEAR].to_numpy() for pid in pids})
        monthly[key] = m.groupby(month).sum() / 1e3
    ql = pd.DataFrame({pid: (parts[pid][["QLt_kW", "QLs_kW", "QLb_kW"]].sum(axis=1)
                             .loc[1:HOURS_YEAR].to_numpy()) for pid in pids})
    monthly["QLTOT"] = ql.groupby(month).sum() / 1e3
    return {"case": case, "pids": pids, "parts": parts, "annual": ann,
            "YEAR5": ann.mean().to_dict(), "YEAR5_MIN": ann.min().to_dict(),
            "YEAR5_MAX": ann.max().to_dict(),
            "t_out_ch": t_out.loc[1:CH_END], "t_out_dc": t_out.loc[IDLE1_END + 1:DC_END],
            "qie": qie, "st": st, "profiles": profiles, "monthly": monthly}


ENSEMBLE = participant_ensemble("PTES-1-C")
REF_ANNUAL = ENSEMBLE["annual"]        # per-participation year-5 totals [MWh]
REF_YEAR5 = ENSEMBLE["YEAR5"]          # ensemble mean: QCH, QDC, QLt, QLs, QLb, QLTOT, DQIE, ...
REF_YEAR5_MIN = ENSEMBLE["YEAR5_MIN"]  # participant minimum
REF_YEAR5_MAX = ENSEMBLE["YEAR5_MAX"]  # participant maximum
REF_PROFILE_H = SENSOR_H               # relative sensor heights (bottom..top)
REF_PROFILE_HOURS = SNAPSHOT_HOURS     # snapshot name -> hour in year
REF_PROFILES = {name: df.mean(axis=1).to_numpy() for name, df in ENSEMBLE["profiles"].items()}


def _hourly_array(frame: pd.DataFrame, stat: str) -> np.ndarray:
    """Participant statistic on the emulator's hour-in-year grid (index t =
    participant hour t+1); nan outside the frame's phase window."""
    out = np.full(HOURS_YEAR, np.nan)
    s = frame.agg(stat, axis=1)
    out[s.index.to_numpy() - 1] = s.to_numpy()
    return out


# Hourly reference outlet curves on the emulator grid (index = hour-in-year t):
# ensemble mean, and the participant band (min/max) around it.
REF_T_OUT_CH = _hourly_array(ENSEMBLE["t_out_ch"], "mean")
REF_T_OUT_DC = _hourly_array(ENSEMBLE["t_out_dc"], "mean")
REF_QIE = _hourly_array(ENSEMBLE["qie"], "mean")     # MWh, 10 degC reference
REF_QIE_BAND = (_hourly_array(ENSEMBLE["qie"], "min"), _hourly_array(ENSEMBLE["qie"], "max"))


def phase_of(hour_in_year: int) -> str:
    if hour_in_year < CH_END:
        return "charge"
    if hour_in_year < IDLE1_END:
        return "idle"
    if hour_in_year < DC_END:
        return "discharge"
    return "idle"


# ---------------------------------------------------------------------------
# Layered (stratified) model -- forward integration of the prescribed dispatch
# ---------------------------------------------------------------------------
@dataclass
class LayeredResult:
    layer_temperatures: np.ndarray          # degC, hottest first
    volumes: np.ndarray                     # (T, L) m3, state after each hour
    q_ch: np.ndarray                        # MWh/h charged (positive, circuit-side)
    q_dc: np.ndarray                        # MWh/h discharged (positive)
    q_loss: np.ndarray                      # MWh/h standing loss (positive)
    q_mix: np.ndarray                       # MWh/h charge-mixing loss (nonzero only when
                                            # the destination layer is colder than the inlet)
    t_out_ch: np.ndarray                    # degC bottom-outlet temp (nan outside charging)
    t_out_dc: np.ndarray                    # degC top-outlet temp (nan outside discharging)
    curtailed_hours: int
    gamma: float
    v_total: float

    @property
    def c_l(self) -> np.ndarray:
        return RHOCP * (self.layer_temperatures - T_REF)

    @property
    def energy(self) -> np.ndarray:
        """QIE [MWh] referenced to 10 degC (= the round robin's reference)."""
        return self.volumes @ self.c_l


def simulate_layered(layer_temperatures, v_total: float, gamma: float,
                     n_hours: int = N_YEARS * HOURS_YEAR,
                     gamma_weights=None) -> LayeredResult:
    """gamma_weights: optional per-layer multipliers w_l (hottest-first, length L)
    on the interlayer loss flux, phi_l = gamma*w_l*C_l*v_l/(C_l - C_{l+1});
    default all ones (the uniform single-rate form of the LP model).

    Charging draws from the coldest occupied layer, discharge from the hottest.
    """
    lt = np.asarray(sorted(layer_temperatures, reverse=True), dtype=float)
    L = len(lt)
    w = np.ones(L) if gamma_weights is None else np.asarray(gamma_weights, dtype=float)
    dest_ch = int(np.argmin(np.abs(lt - T_CH_IN)))
    dep_dc = int(np.argmin(np.abs(lt - T_DC_IN)))
    ch_order = range(L - 1, dest_ch, -1)
    dc_order = range(dep_dc)
    # circuit heat is referenced to the physical inlet temperatures; if the
    # destination layer is colder than the 90 degC inlet, the difference is an
    # explicit charge-mixing loss (store credit uses the layer temperature).
    mix_per_m3 = RHOCP * (T_CH_IN - lt[dest_ch])

    v = np.zeros(L)
    v[int(np.argmin(np.abs(lt - T_INIT)))] = v_total  # uniform 10 degC start

    vols = np.empty((n_hours, L))
    q_ch = np.zeros(n_hours)
    q_dc = np.zeros(n_hours)
    q_loss = np.zeros(n_hours)
    q_mix = np.zeros(n_hours)
    t_out_ch = np.full(n_hours, np.nan)
    t_out_dc = np.full(n_hours, np.nan)
    curtailed = 0

    for t in range(n_hours):
        ph = phase_of(t % HOURS_YEAR)

        if ph == "charge":
            # bottom outlet: draw FLOW m3 from the coldest occupied layers,
            # lift into the destination layer nearest the 90 degC inlet.
            need, heat, tv = FLOW, 0.0, 0.0
            for s in ch_order:                      # plugflow: coldest -> warmer
                if need <= 0 or v[s] <= 0:
                    continue
                dv = min(v[s], need)
                v[s] -= dv
                heat += RHOCP * (T_CH_IN - lt[s]) * dv
                tv += lt[s] * dv
                need -= dv
            moved = FLOW - need
            v[dest_ch] += moved
            if moved > 0:
                q_ch[t] = heat
                q_mix[t] = mix_per_m3 * moved
                t_out_ch[t] = tv / moved
            if need > 1e-9:
                curtailed += 1

        elif ph == "discharge":
            # top outlet: draw FLOW m3 from the hottest occupied layers that are
            # warmer than the 30 degC injection layer; reinject at 30 degC.
            need, heat, tv = FLOW, 0.0, 0.0
            for s in dc_order:                     # plugflow: hottest -> colder
                if need <= 0 or v[s] <= 0:
                    continue
                dv = min(v[s], need)
                v[s] -= dv
                heat += RHOCP * (lt[s] - lt[dep_dc]) * dv
                tv += lt[s] * dv
                need -= dv
            moved = FLOW - need
            v[dep_dc] += moved
            if moved > 0:
                q_dc[t] = heat
                t_out_dc[t] = tv / moved
            if need > 1e-9:
                # store drawn down to the injection level: outlet at 30 degC
                t_out_dc[t] = (tv + lt[dep_dc] * need) / FLOW
                curtailed += 1

        # standing loss: downward interlayer volume flux; with unit weights the
        # total energy loss is gamma*E as in the LP constraint
        c = RHOCP * (lt - T_REF)
        for layer_idx in range(L - 1):
            dcl = c[layer_idx] - c[layer_idx + 1]
            if dcl <= 0 or v[layer_idx] <= 0 or w[layer_idx] == 0.0:
                continue
            phi = min(gamma * w[layer_idx] * c[layer_idx] * v[layer_idx] / dcl, v[layer_idx])
            v[layer_idx] -= phi
            v[layer_idx + 1] += phi
            q_loss[t] += dcl * phi

        vols[t] = v

    return LayeredResult(lt, vols, q_ch, q_dc, q_loss, q_mix, t_out_ch, t_out_dc,
                         curtailed, gamma, v_total)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def year_slice(year: int) -> slice:      # year = 1..5
    return slice((year - 1) * HOURS_YEAR, year * HOURS_YEAR)


def annual_flows(q_ch, q_dc, q_loss, energy, year: int = N_YEARS) -> dict:
    """Calculate annual charge, discharge, standing loss and change in energy."""
    s = year_slice(year)
    e_prev = energy[s.start - 1] if s.start > 0 else 0.0
    return {
        "QCH [MWh/a]": float(q_ch[s].sum()),
        "QDC [MWh/a]": float(q_dc[s].sum()),
        "QLtot [MWh/a]": float(q_loss[s].sum()),
        "dQIE [MWh/a]": float(energy[s.stop - 1] - e_prev),
    }


def rmse_nan(model: np.ndarray, ref: np.ndarray) -> float:
    """RMSE over the hours where both series are defined (nan elsewhere)."""
    m = ~np.isnan(model) & ~np.isnan(ref)
    return float(np.sqrt(np.mean((model[m] - ref[m]) ** 2))) if m.any() else float("nan")


def year5_outlet(res: LayeredResult, year: int = N_YEARS) -> tuple[np.ndarray, np.ndarray]:
    """Model charge/discharge outlet series on the hour-in-year grid of one year."""
    s = year_slice(year)
    return res.t_out_ch[s], res.t_out_dc[s]


def outlet_rmse_hourly(res: LayeredResult, year: int = N_YEARS) -> dict:
    """Hourly RMSE of the model's outlet temperature against the participant
    ensemble mean, over each phase window (charging hours 0..2919, discharging
    3650..6569 on the emulator grid). Model hours with no volume drawn (nan) are
    skipped."""
    ch, dc = year5_outlet(res, year)
    return {"T_out_ch RMSE(hourly) [K]": rmse_nan(ch, REF_T_OUT_CH),
            "T_out_dc RMSE(hourly) [K]": rmse_nan(dc, REF_T_OUT_DC)}


def participant_spread_rmse(ens: dict = ENSEMBLE) -> pd.DataFrame:
    """Hourly outlet temperature RMSE for each participant against the ensemble mean."""
    rows = {}
    for pid in ens["pids"]:
        rows[pid] = {"ch": rmse_nan(_hourly_array(ens["t_out_ch"][[pid]], "mean"), REF_T_OUT_CH),
                     "dc": rmse_nan(_hourly_array(ens["t_out_dc"][[pid]], "mean"), REF_T_OUT_DC)}
    return pd.DataFrame(rows).T.rename_axis("pid")


def model_st_sensor(res: LayeredResult, geo: PitGeometry, hour_idx: int,
                    case: str = "PTES-1-C") -> float:
    """Model St on the template definition: step profile sampled at the ten
    sensor heights, mass-weighted over the ten slices."""
    prof = geo.volumes_to_profile(res.volumes[hour_idx], res.layer_temperatures,
                                  SENSOR_H * geo.depth)
    return float(st_sensor(prof, case))


def model_profile(res: LayeredResult, geo: PitGeometry, hour: int) -> np.ndarray:
    """Model step profile at the reference sensor heights for a given hour."""
    z = REF_PROFILE_H * geo.depth
    return geo.volumes_to_profile(res.volumes[hour], res.layer_temperatures, z)


LAYER_SETS = {
    3: [90.0, 30.0, 10.0],
    5: [90.0, 70.0, 50.0, 30.0, 10.0],
    9: [90.0, 80.0, 70.0, 60.0, 50.0, 40.0, 30.0, 20.0, 10.0],
    17: list(np.arange(90.0, 9.9, -5.0)),
}

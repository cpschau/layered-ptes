"""Checks on the Task 39 participant reference data (Deliverable C3b extract).

Guards the data files in ``data/task39_participants/`` and the ensemble
built from them in ``scripts/_round_robin.py``: completeness, the
participants' own energy balance and the template's St definition (weights and
recomputation). Skipped when the data have not been extracted
(``scripts/extract_task39_participants.py``).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "data" / "task39_participants" / "hourly_PTES-1-C.csv.gz").exists():
    pytest.skip("Task 39 participant data not extracted", allow_module_level=True)

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import _round_robin as rr  # noqa: E402
from _loss_law import K_DEA, dea_weights  # noqa: E402


def test_participant_files_complete():
    parts = rr.load_participants("PTES-1-C")
    assert len(parts) == 10
    for df in parts.values():
        assert df.index.min() == 0 and df.index.max() == rr.HOURS_YEAR
        assert df.loc[1:rr.HOURS_YEAR, ["QCH_kW", "QDC_kW", "QIE_MWh"]].notna().all().all()


def test_meta_matches_files():
    meta = pd.read_csv(rr.PARTICIPANTS_DIR / "meta.csv")
    assert set(meta[meta.case == "PTES-1-C"].pid) == set(rr.ENSEMBLE["pids"])
    assert len(meta[meta.case == "PTES-1-C"]) == 10


def test_outlet_cleaning_keeps_active_hours_only():
    for df in rr.load_participants("PTES-1-C").values():
        t = df["T_out_C"]
        h = df.index.to_numpy()
        active = ((h >= 1) & (h <= rr.CH_END)) | ((h > rr.IDLE1_END) & (h <= rr.DC_END))
        assert t[~active].isna().all()
        # at most the first/last hour of each phase may be missing
        assert t[active].notna().sum() >= 2 * 2920 - 4
        assert ((t.dropna() > 20) & (t.dropna() < 95)).all()
        v = df["V_out_m3h"]
        assert abs(np.nanmedian(v[active]) - rr.FLOW) < 0.2


def test_participant_energy_balance_closes():
    ann = rr.REF_ANNUAL
    resid = ann["balance residual"].abs()
    # one workbook (UIBK_Matlab) carries a ~113 MWh residual in its own QIE
    # column; every other participation closes QCH - QDC - QL - dQIE to < 10 MWh
    assert (resid.drop("UIBK_Matlab") < 10).all(), resid.to_dict()
    assert resid["UIBK_Matlab"] < 150


def test_st_weights_match_geometry():
    w = rr.load_st_weights("PTES-1-C") / rr.RHO_W          # kg -> m3 per 10 % slice
    zf, cum = rr.PTES_1_C._cum_from_floor()
    edges = np.interp(np.linspace(0, 1, 11) * rr.PTES_1_C.depth, zf, cum)
    assert np.allclose(w, np.diff(edges), rtol=1e-6)
    assert abs(w.sum() - rr.PTES_1_C.volume) < 1e-3 * rr.PTES_1_C.volume


def test_st_recomputed_matches_workbook():
    for pid, df in rr.load_participants("PTES-1-C").items():
        d = (df["St"] - df["St_reported"]).abs().dropna()
        assert d.max() < 1.0, (pid, d.max())        # 0.01 K rounding of the stored sensors


def test_ensemble_mean_inside_range():
    for k in ("QCH", "QDC", "QLTOT", "DQIE"):
        assert rr.REF_YEAR5_MIN[k] <= rr.REF_YEAR5[k] <= rr.REF_YEAR5_MAX[k]
    assert set(rr.ENSEMBLE["t_out_ch"].index) == set(range(1, rr.CH_END + 1))
    assert set(rr.ENSEMBLE["t_out_dc"].index) == set(range(rr.IDLE1_END + 1, rr.DC_END + 1))


def test_loss_split_shares():
    y = rr.REF_YEAR5
    shares = np.array([y["QLt"], y["QLs"], y["QLb"]]) / y["QLTOT"]
    assert abs(shares.sum() - 1.0) < 1e-9
    assert shares[2] < 0.06                            # bottom losses are marginal
    assert shares[0] > 0.4 and shares[1] > 0.4          # lid and walls carry the loss


def test_participant_spread_small_against_model_error():
    spread = rr.participant_spread_rmse()
    assert spread.max().max() < 2.5                     # inter-model scatter [K]
    layers = rr.LAYER_SETS[9]
    res = rr.simulate_layered(layers, rr.PTES_1_C.volume, K_DEA, gamma_weights=dea_weights(layers))
    e = rr.outlet_rmse_hourly(res)
    assert e["T_out_ch RMSE(hourly) [K]"] > 3 * spread["ch"].max()
    assert e["T_out_dc RMSE(hourly) [K]"] > 3 * spread["dc"].max()

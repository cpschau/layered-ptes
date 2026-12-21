"""Volume and energy conservation, loss-free dispatch and idle decay in Task 39."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "data" / "task39_participants" / "hourly_PTES-1-C.csv.gz").exists():
    pytest.skip("Task 39 participant data not extracted", allow_module_level=True)

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from _round_robin import (  # noqa: E402
    FLOW, HOURS_YEAR, PTES_1_C, RHOCP, annual_flows,
    simulate_layered,
)

GAMMA = 7.8e-5  # uniform hourly loss rate for the analytic checks
V = PTES_1_C.volume
LAYERS = [90, 70, 50, 30, 10]


def test_volume_conservation():
    res = simulate_layered(LAYERS, V, GAMMA, n_hours=2 * HOURS_YEAR)
    vol_err = np.abs(res.volumes.sum(axis=1) - V).max()
    assert vol_err < 1e-6 * V, f"max |dV| = {vol_err:.2e} m3"


def test_energy_bookkeeping():
    res = simulate_layered(LAYERS, V, GAMMA, n_hours=2 * HOURS_YEAR)
    E = res.energy
    dE = np.diff(np.concatenate([[0.0], E]))
    bal = np.abs(dE - (res.q_ch - res.q_mix - res.q_dc - res.q_loss)).max()
    assert bal < 1e-9 * max(E.max(), 1.0), f"max residual = {bal:.2e} MWh"


def _year1_gamma0():
    res0 = simulate_layered(LAYERS, V, 0.0, n_hours=HOURS_YEAR)
    return res0, annual_flows(res0.q_ch, res0.q_dc, res0.q_loss, res0.energy, year=1)


def test_year1_qch_analytic():
    _, f0 = _year1_gamma0()
    qch_exact = RHOCP * (90 - 10) * FLOW * 2920
    assert abs(f0["QCH [MWh/a]"] - qch_exact) < 1e-6


def test_year1_qdc_analytic():
    _, f0 = _year1_gamma0()
    qdc_exact = RHOCP * (90 - 30) * FLOW * 2920
    assert abs(f0["QDC [MWh/a]"] - qdc_exact) < 1e-6


def test_year1_charge_outlet_10C():
    res0, _ = _year1_gamma0()
    tch = res0.t_out_ch[:2920]
    assert np.nanmax(np.abs(tch - 10.0)) < 1e-9


def test_year1_discharge_outlet_90C():
    res0, _ = _year1_gamma0()
    tdc = res0.t_out_dc[3650:6570]
    assert np.nanmax(np.abs(tdc - 90.0)) < 1e-9


def test_year1_dqie_balance():
    _, f0 = _year1_gamma0()
    qch_exact = RHOCP * (90 - 10) * FLOW * 2920
    qdc_exact = RHOCP * (90 - 30) * FLOW * 2920
    assert abs(f0["dQIE [MWh/a]"] - (qch_exact - qdc_exact)) < 1e-6


def test_idle_phase_decay():
    res = simulate_layered(LAYERS, V, GAMMA, n_hours=2 * HOURS_YEAR)
    e0, e1 = res.energy[9 * 730 - 1], res.energy[HOURS_YEAR - 1]
    n = HOURS_YEAR - 9 * 730
    ratio, expect = e1 / e0, (1 - GAMMA) ** n
    assert abs(ratio - expect) < 5e-4, f"ratio {ratio:.6f} vs {expect:.6f}"

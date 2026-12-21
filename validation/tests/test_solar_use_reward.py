"""Opt-in tie-breaks on surplus solar heat (``profiles.solar_thermal``).

Surplus solar heat can be stored or curtailed at equal cost, so the amount stored is
not fixed by the optimum. A small reward per MWh of solar heat used
(``use_reward_EUR_MWh``) selects the equal-cost operation that stores whenever the
store can take it; a small cost per MWh of solar heat charged into the store
(``charge_cost_EUR_MWh``) selects the one that stores only when needed. Off (0,
default), the collector and its chargers have no marginal cost.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import layered_ptes as tp  # noqa: E402
from layered_ptes.solve import solve_network  # noqa: E402

DRONNINGLUND = ROOT / "config" / "dronninglund_2014.yaml"
SOLAR = "Dronninglund urban central solar thermal"
REWARD = 5e-4


def _summer_days(reward=0.0, charge_cost=0.0):
    """Three July days of the Dronninglund system with a cyclic pit, solved with HiGHS;
    returns the solar heat used [MWh] and the objective without the tie-break terms."""
    rules = {"use_reward_EUR_MWh": reward, "charge_cost_EUR_MWh": charge_cost}
    overrides = {"snapshots": {"start": "2014-07-01", "end": "2014-07-03 23:00"},
                 "profiles": {"solar_thermal": rules}}
    res = tp.run(DRONNINGLUND, overrides=overrides, solve=False)
    cfg = {**res.cfg, "solver": {"name": "highs", "options": {}}}
    n = solve_network(res.network, cfg, res.ptes_ds)
    used = float(n.generators_t.p[SOLAR].sum())
    charged = float(n.links_t.p0.filter(like="solar thermal charger").sum().sum())
    return used, float(n.objective) + reward * used - charge_cost * charged


def test_reward_stores_the_most_solar_heat_at_equal_cost():
    used, cost = _summer_days(REWARD)
    used_penalised, cost_penalised = _summer_days(-REWARD)
    used_off, cost_off = _summer_days(0.0)

    # The rule only selects among equal-cost operations ...
    assert cost == pytest.approx(cost_off, abs=1e-3)
    assert cost_penalised == pytest.approx(cost_off, abs=1e-3)
    # ... and the reward selects the one that uses the most solar heat.
    assert used >= used_off - 1e-6
    assert used > used_penalised + 1.0


def test_charge_cost_stores_the_least_solar_heat_at_equal_cost():
    used, cost = _summer_days(charge_cost=REWARD)
    used_rewarded, _ = _summer_days(reward=REWARD)
    used_off, cost_off = _summer_days()

    assert cost == pytest.approx(cost_off, abs=1e-3)
    assert used <= used_off + 1e-6
    assert used < used_rewarded - 1.0

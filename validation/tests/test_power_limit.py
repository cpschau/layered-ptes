"""Power limit of the layered pit: in every step, the volume flow of all charging
routes, the solar route included, plus the volume flow of all discharges is at most
the pit volume divided by the energy-to-power ratio R."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import layered_ptes as tp  # noqa: E402
from layered_ptes.solve import solve_network  # noqa: E402

DRONNINGLUND = ROOT / "config" / "dronninglund_2014.yaml"
PIT_VOLUME = 60000.0
# Small enough to bind on summer days: V / R = 20 m3/h.
RATIO = 3000.0


def _summer_days():
    """Three July days of the Dronninglund system with a cyclic pit, solved with HiGHS."""
    overrides = {"snapshots": {"start": "2014-07-01", "end": "2014-07-03 23:00"},
                 "ptes": {"energy_to_power_ratio_h": RATIO}}
    res = tp.run(DRONNINGLUND, overrides=overrides, solve=False)
    cfg = {**res.cfg, "solver": {"name": "highs", "options": {}}}
    return solve_network(res.network, cfg, res.ptes_ds)


def test_volume_flow_of_all_charging_routes_and_discharges_is_at_most_v_over_r():
    n = _summer_days()
    links = n.links
    # Every charger fills a layer and raises `efficiency` m3 per MWh of heat drawn.
    chargers = links.index[links.bus1.str.contains("water pits layer")
                           & links.index.str.contains("charger")]
    charged = n.links_t.p0[chargers].mul(links.loc[chargers, "efficiency"])
    solar = charged.filter(like="solar thermal charger").sum(axis=1)
    discharged = n.links_t.p0.filter(like="water pits discharger").sum(axis=1)
    flow = charged.sum(axis=1) + discharged
    limit = PIT_VOLUME / RATIO

    assert flow.max() == pytest.approx(limit)
    # The limit binds in hours in which the solar route charges.
    assert solar[flow > limit - 1e-6].max() > 1.0

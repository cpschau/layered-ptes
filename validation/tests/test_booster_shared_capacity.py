"""Opt-in booster capacity shared per time step (``ptes.booster_shared_capacity``).

The per-layer booster heat pumps of a layered pit share the paid capacity of the
dummy heat pump. Off (default): the per-layer capacities sum to at most the paid
one, a split fixed for the whole period. On: in every step the summed condenser
heat of the layer boosters is at most the paid capacity, and no layer is limited
by a capacity of its own.

``ptes.booster_source_capacity`` moves the shared limit to the source side: the
heat the boosters draw from the pit (delivered heat minus electricity), summed over
layers, is at most the paid capacity in every step.
"""

import sys
from pathlib import Path

import numpy as np
import pypsa
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from layered_ptes.solve import add_heat_pump_capacity_constraint  # noqa: E402

LAYER_HPS = ["x ptes layer 0 heat pump", "x ptes layer 1 heat pump"]
# Electricity per unit delivered heat (1/COP): COP 4 and 2; layer 1 as a series, as
# the network builds it.
ELEC_PER_HEAT = (0.25, [0.5, 0.5])
ONE_LAYER_PER_STEP = ([-1.0, 0.0], [0.0, -1.0])


def _solve(shared, paid_capacity=None, source=None, load=1.0,
           availability=ONE_LAYER_PER_STEP, elec_capacity=10.0):
    """Two steps with a ``load`` MW heat load; by default the layer-0 booster can run
    only in step 0 and the layer-1 booster only in step 1; an expensive boiler covers
    the rest. The paid booster capacity is extendable (cost 10 per MW) or fixed at
    ``paid_capacity``."""
    n = pypsa.Network()
    n.set_snapshots([0, 1])
    n.add("Bus", ["x heat", "x elec"])
    n.add("Load", "x heat load", bus="x heat", p_set=load)
    n.add("Generator", "x elec", bus="x elec", p_nom=elec_capacity, marginal_cost=10.0)
    n.add("Generator", "x boiler", bus="x heat", p_nom=10.0, marginal_cost=1000.0)
    for hp, available, elec in zip(LAYER_HPS, availability, ELEC_PER_HEAT):
        n.add("Link", hp, bus0="x heat", bus1="x elec", efficiency=elec,
              p_min_pu=available, p_max_pu=0.0, p_nom_extendable=True)
    paid = ({"p_nom": paid_capacity} if paid_capacity is not None
            else {"p_nom_extendable": True, "capital_cost": 10.0})
    n.add("Link", "x ptes heat pump", bus0="x heat", bus1="x elec",
          p_min_pu=0.0, p_max_pu=0.0, **paid)
    options = {"booster_shared_capacity": shared, "booster_source_capacity": source}
    cfg = {"ptes": {k: v for k, v in options.items() if v is not None}}
    status, _ = n.optimize(
        solver_name="highs",
        extra_functionality=lambda nn, _sn: add_heat_pump_capacity_constraint(nn, None, cfg),
    )
    assert status == "ok"
    return n


def _booster_heat(n):
    return -n.links_t.p0[LAYER_HPS]


@pytest.mark.parametrize(
    ("shared", "source", "paid"),
    # Source side: 1 MW delivered at COP 4 and 2 draws 0.75 and 0.5 MW from the pit.
    [(False, None, 2.0), (True, None, 1.0), (True, True, 0.75)],
)
def test_paid_booster_capacity_follows_the_capacity_rule(shared, source, paid):
    n = _solve(shared, source=source)

    assert n.links.at["x ptes heat pump", "p_nom_opt"] == pytest.approx(paid)
    np.testing.assert_allclose(_booster_heat(n).sum(axis=1), 1.0)


def test_shared_capacity_bounds_the_summed_booster_heat_in_every_step():
    n = _solve(True)
    paid = n.links.at["x ptes heat pump", "p_nom_opt"]

    assert (_booster_heat(n).sum(axis=1) <= paid + 1e-9).all()
    # No layer is limited by a capacity of its own: each carries the paid one.
    np.testing.assert_allclose(n.links.loc[LAYER_HPS, "p_nom_opt"], paid)


@pytest.mark.parametrize(("shared", "booster_heat"), [(False, 1.0), (True, 2.0)])
def test_fixed_paid_capacity_is_shared_between_steps_only_when_enabled(shared, booster_heat):
    n = _solve(shared, paid_capacity=1.0)

    assert _booster_heat(n).sum().sum() == pytest.approx(booster_heat)
    assert n.generators_t.p["x boiler"].sum() == pytest.approx(2.0 - booster_heat)


def test_default_keeps_the_split_capacity():
    n = _solve(None, paid_capacity=1.0)

    assert n.generators_t.p["x boiler"].sum() == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("source", "delivered", "drawn"),
    [(None, [1.0, 1.0], [0.75, 0.5]), (False, [1.0, 1.0], [0.75, 0.5]),
     (True, [4 / 3, 2.0], [1.0, 1.0])],
)
def test_fixed_paid_capacity_bounds_the_heat_drawn_from_the_pit_only_when_enabled(
        source, delivered, drawn):
    """Paid capacity 1 MW, load 3 MW; drawn heat = delivered heat - electricity."""
    n = _solve(True, paid_capacity=1.0, source=source, load=3.0)
    heat = _booster_heat(n).sum(axis=1)

    np.testing.assert_allclose(heat, delivered)
    np.testing.assert_allclose(heat - n.generators_t.p["x elec"], drawn)


def test_source_capacity_bounds_the_heat_drawn_by_two_layers_in_one_step():
    """Both boosters can run in both steps and electricity is short (0.75 MW): the
    optimum runs both, and their summed drawn heat meets the 1 MW limit."""
    n = _solve(True, paid_capacity=1.0, source=True, load=3.0,
               availability=([-1.0, -1.0], [-1.0, -1.0]), elec_capacity=0.75)
    heat = _booster_heat(n)

    np.testing.assert_allclose(heat.to_numpy(), [[0.5, 1.25], [0.5, 1.25]])
    np.testing.assert_allclose(heat.sum(axis=1) - n.generators_t.p["x elec"], 1.0)


def test_source_capacity_needs_the_shared_rule():
    with pytest.raises(ValueError, match="booster_shared_capacity"):
        _solve(False, paid_capacity=1.0, source=True)

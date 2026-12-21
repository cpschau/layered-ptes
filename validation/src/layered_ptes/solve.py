"""Constraints of the layered PTES and the optimisation entry point.

The four constraints correspond to the ``add_layered_ptes_*`` functions of
``pypsa-de/scripts/lib/tes_constraints.py``, written here for one node and an
aggregate store in m3:

1. volume capacity  -- sum_l e_l(t) = e_agg (the pit is always full)
2. interlayer flow  -- (C_l - C_{l+1}) p_{l->l+1} = gamma w_l C_l e_l per layer (standing loss)
3. booster capacity -- sum_l p_nom(layer_hp) <= p_nom(dummy_hp)
                       (``ptes.booster_shared_capacity``: sum_l q_l(t) <= p_nom(dummy_hp) for all t;
                       ``ptes.booster_source_capacity``: sum_l (1 - 1/COP_l) q_l(t) <= p_nom(dummy_hp))
4. power limit      -- sum_ch eta_ch p_ch + sum_l p_dis <= e_agg / R (all charging routes)
"""

from __future__ import annotations

import numpy as np
import pypsa


def _e_nom_term(n, store_name):
    if n.stores.at[store_name, "e_nom_extendable"]:
        return n.model["Store-e_nom"].loc[store_name]
    return float(n.stores.at[store_name, "e_nom"])


def _link_p_nom_term(n, link_name):
    if n.links.at[link_name, "p_nom_extendable"]:
        return n.model["Link-p_nom"].loc[link_name]
    return float(n.links.at[link_name, "p_nom"])


def _has_layered_ptes(n) -> bool:
    """True if the network contains per-layer PTES volume stores."""
    return bool(n.stores.index.str.contains("water pits layer").any())


# ---------------------------------------------------------------------------
# Constraints
# ---------------------------------------------------------------------------
def add_volume_capacity_constraint(n, ptes_ds=None):
    """sum_l e_l(t) [m3] = e_agg [m3] for every t (the pit is always full).

    The energy bound sum_l e_l C_l <= e_agg C_top follows, since C_l <= C_top.
    The aggregate store is in m3, so no division by C_top is needed.
    """
    layer_stores = n.stores.index[n.stores.index.str.contains("water pits layer")]
    agg_stores = n.stores.index[
        n.stores.index.str.contains("water pits")
        & ~n.stores.index.str.contains("layer")
    ]
    for agg in agg_stores:
        prefix = agg.split("water pits")[0] + "water pits layer"
        layers = layer_stores[layer_stores.str.startswith(prefix)]
        if layers.empty:
            continue
        sum_layers = sum(n.model["Store-e"].loc[:, ls] for ls in layers)
        n.model.add_constraints(
            sum_layers - _e_nom_term(n, agg) == 0,
            name=f"layered_ptes_volume_capacity__{agg.replace(' ', '_')}",
        )


def add_heat_pump_capacity_constraint(n, ptes_ds=None, cfg=None):
    """sum_l p_nom(layer_l_hp) <= p_nom(dummy_hp) per node.

    Layer booster heat pumps carry capital_cost=0; the dummy heat pump carries the
    investment. This ties their capacities so that the dummy heat pump is sized to
    the sum of the layer capacities. The split between layers then holds for the
    whole period; ``ptes.booster_shared_capacity``
    shares the paid capacity in every step instead
    (:func:`_add_shared_heat_pump_capacity_constraint`), and
    ``ptes.booster_source_capacity`` moves that shared limit from the delivered heat
    to the heat drawn from the pit.

    Raises
    ------
    ValueError
        If ``booster_source_capacity`` is set without ``booster_shared_capacity``.
    """
    shared = cfg is not None and cfg["ptes"].get("booster_shared_capacity", False)
    source = cfg is not None and cfg["ptes"].get("booster_source_capacity", False)
    if source and not shared:
        raise ValueError(
            "ptes.booster_source_capacity bounds the heat drawn from the pit, summed "
            "over layers in every step, and needs ptes.booster_shared_capacity: true"
        )
    layer_hps = n.links.index[
        n.links.index.str.contains("ptes layer")
        & n.links.index.str.contains("heat pump")
    ]
    dummy_hps = n.links.index[
        n.links.index.str.contains("ptes heat pump")
        & ~n.links.index.str.contains("layer")
    ]
    for dummy in dummy_hps:
        node_prefix = dummy.replace(" ptes heat pump", "")
        matching = layer_hps[layer_hps.str.startswith(node_prefix + " ptes layer")]
        if matching.empty:
            continue
        if shared:
            _add_shared_heat_pump_capacity_constraint(n, dummy, matching, source)
            continue
        layer_sum = sum(_link_p_nom_term(n, hp) for hp in matching)
        n.model.add_constraints(
            layer_sum - _link_p_nom_term(n, dummy) <= 0,
            name=f"layered_ptes_heat_pump_capacity__{dummy.replace(' ', '_')}",
        )


def _add_shared_heat_pump_capacity_constraint(n, dummy, layer_hps, source=False):
    """sum_l w_l(t) q_l(t) <= p_nom(dummy_hp) for every t, with q_l(t) = -p0 >= 0 the
    condenser heat of layer booster l on the heat bus (bus0, the port the paid
    capacity measures).

    By default w_l = 1: the paid capacity bounds the delivered heat. With ``source``
    it bounds the heat drawn from the pit, the evaporator heat q_l - eta_l q_l, so
    w_l(t) = 1 - eta_l(t) with eta_l = 1/COP_l the electricity per unit heat (bus1
    efficiency); the delivered heat may then exceed the paid capacity by the
    electricity. Under ``booster_min_lift`` q_l of a layer above the return layer is
    the lift heat alone, and the weight is the same.

    The capacity of each layer heat pump is the largest heat the sum lets it
    deliver, p_nom(layer_l_hp) = p_nom(dummy_hp) / min_t w_l(t); since every
    w_l q_l(t) >= 0 is bounded by the sum, that capacity never binds. A fixed paid
    capacity enters both rows as a constant.
    """
    paid = _link_p_nom_term(n, dummy)
    tag = dummy.replace(" ", "_")
    elec = n.get_switchable_as_dense("Link", "efficiency")
    weight = {hp: (1.0 - elec[hp]) if source else 1.0 for hp in layer_hps}
    heat = sum(-n.model["Link-p"].loc[:, hp] * weight[hp] for hp in layer_hps)
    n.model.add_constraints(
        heat - paid <= 0, name=f"layered_ptes_heat_pump_shared_capacity__{tag}"
    )
    for hp in layer_hps:
        n.model.add_constraints(
            _link_p_nom_term(n, hp) - paid / np.min(weight[hp]) == 0,
            name=f"layered_ptes_heat_pump_layer_capacity__{hp.replace(' ', '_')}",
        )


def add_interlayer_flow_constraint(n, ptes_ds, cfg=None):
    """Standing loss as a per-layer downward interlayer flux:

        (C_l - C_{l+1}) p_{l->l+1}(t) = gamma w_l C_l e_l(t)   for every upper layer l and t,

    where C_l = m3_to_mwh[l], gamma is the standing-loss rate of the aggregate
    store and w_l the per-layer weight ``standing_loss_weights`` of ``ptes_ds``
    (all ones without a loss reference temperature). Each layer loses energy in
    proportion to its own content, and the loss moves its volume one layer down;
    the coldest layer (C = 0, no link below) loses nothing.

    An aggregate form sum_l (C_l - C_{l+1}) p = gamma E would fix only the total and
    let the optimiser move the loss volume to the floor, filling the coldest layer
    in summer; the per-layer form keeps the cold layers empty until the booster
    cools the pit in winter. The per-layer stores have ``standing_loss`` 0.
    """
    m3_to_mwh = np.asarray(ptes_ds["m3_to_mwh"].values, dtype=float)
    if "standing_loss_weights" in ptes_ds:
        weights = np.asarray(ptes_ds["standing_loss_weights"].values, dtype=float)
    else:
        weights = np.ones_like(m3_to_mwh)
    agg_stores = n.stores.index[
        n.stores.index.str.contains("water pits")
        & ~n.stores.index.str.contains("layer")
    ]
    for agg in agg_stores:
        prefix = agg.split("water pits")[0]
        gamma = float(n.stores.at[agg, "standing_loss"])

        layer_stores = {
            int(n.stores.at[s, "bus"].split("layer")[-1].strip()): s
            for s in n.stores.index
            if s.startswith(prefix + "water pits layer")
        }
        if not layer_stores:
            continue
        interlayer_links = n.links.index[
            n.links.index.str.startswith(prefix + "water pits inter")
        ]
        for link in interlayer_links:
            upper = int(n.links.at[link, "bus0"].split("layer")[-1].strip())
            delta_c = m3_to_mwh[upper] - m3_to_mwh[upper + 1]
            p = n.model["Link-p"].loc[:, link]
            e_upper = n.model["Store-e"].loc[:, layer_stores[upper]]
            n.model.add_constraints(
                delta_c * p - gamma * weights[upper] * m3_to_mwh[upper] * e_upper == 0,
                name=f"layered_ptes_interlayer_flow__{link.replace(' ', '_')}",
            )


def add_throughput_constraint(n, ptes_ds, cfg):
    """Power limit on the volume flow through the diffusers [m3/h]:

        sum_ch eta_ch * p_ch(t) + sum_l p_dis_l(t) <= V / R   for every t.

    The chargers are all routes that fill a layer (network heat and solar heat);
    charger Link-p is heat [MW] and its efficiency eta_ch the volume it raises per
    MWh [m3/MWh]. Discharger Link-p is the volume leaving layer l [m3/h]. V [m3] is
    the aggregate store (the pit volume) and R [h] the energy-to-power ratio
    ``ptes.energy_to_power_ratio_h``. A full exchange between the top and the
    bottom layer then moves at most V C_top / R of heat.
    """
    e2p_h = float(cfg["ptes"]["energy_to_power_ratio_h"])
    agg_stores = n.stores.index[
        n.stores.index.str.contains("water pits")
        & ~n.stores.index.str.contains("layer")
    ]
    p = n.model["Link-p"]
    for agg in agg_stores:
        chargers = n.links.index[
            n.links.bus1.str.startswith(agg + " layer ")
            & n.links.index.str.contains("charger")
        ]
        dischargers = n.links.index[n.links.index.str.startswith(agg + " discharger")]
        volume = sum(float(n.links.at[ch, "efficiency"]) * p.loc[:, ch] for ch in chargers)
        volume = volume + sum(p.loc[:, dis] for dis in dischargers)
        n.model.add_constraints(
            volume - _e_nom_term(n, agg) / e2p_h <= 0,
            name=f"layered_ptes_throughput__{agg.replace(' ', '_')}",
        )


def add_all_constraints(n, ptes_ds, cfg):
    """Attach all layered-PTES constraints (used as extra_functionality)."""
    if not _has_layered_ptes(n):
        return
    add_volume_capacity_constraint(n, ptes_ds)
    add_interlayer_flow_constraint(n, ptes_ds, cfg)
    add_heat_pump_capacity_constraint(n, ptes_ds, cfg)
    add_throughput_constraint(n, ptes_ds, cfg)


# ---------------------------------------------------------------------------
# Optimisation
# ---------------------------------------------------------------------------
def solve_network(n: pypsa.Network, cfg: dict, ptes_ds) -> pypsa.Network:
    """Optimise the network in place with the layered-PTES constraints attached."""
    solver = cfg["solver"]
    n.optimize(
        solver_name=solver["name"],
        solver_options=solver.get("options", {}),
        extra_functionality=lambda nn, _sn: add_all_constraints(nn, ptes_ds, cfg),
    )
    return n

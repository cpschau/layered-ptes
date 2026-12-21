"""Build the single-node district-heating PyPSA network with a layered PTES.

The PTES is wired as in the sector network of PyPSA-DE (``prepare_sector_network.py``).
All per-link PTES efficiencies come pre-computed from
:class:`~layered_ptes.approximators.ptes.PtesApproximator` (in ``ptes_ds``); this
module only adds components:

* one m3 ``Store`` per layer,
* volume-trade chargers (one per destination and colder source layer),
* per non-bottom layer a discharger multilink (direct heat exchange and volume
  routing), a booster heat-pump link and a downward interlayer link,
* an aggregate store carrying the storage capacity and cost, and a dummy heat pump
  carrying the booster capacity.

Besides the PTES the district-heating bus carries an air heat pump, a resistive
heater, a gas boiler, an optional oil boiler and an optional solar-thermal field,
all oriented ``bus0 = heat`` so that ``p_nom`` measures thermal output.
"""

from __future__ import annotations

import numpy as np
import pypsa

RHO = 1000.0                     # kg/m3
C_P_MWH_PER_KGK = 4184.0 / 3.6e9  # MWh/(kg*K)


def _set_or_fix(kwargs: dict, extendable: bool, fixed_value: float, capex) -> dict:
    if extendable:
        kwargs["p_nom_extendable"] = True
        if capex is not None:
            kwargs["capital_cost"] = capex
    else:
        kwargs["p_nom_extendable"] = False
        kwargs["p_nom"] = fixed_value
    return kwargs


def _set_or_fix_store(kwargs: dict, extendable: bool, fixed_value: float, capex) -> dict:
    if extendable:
        kwargs["e_nom_extendable"] = True
        if capex is not None:
            kwargs["capital_cost"] = capex
    else:
        kwargs["e_nom_extendable"] = False
        kwargs["e_nom"] = fixed_value
    return kwargs


def _series(da, node, snapshots):
    """Per-node time series from a (..., name, time) DataArray, reindexed."""
    return da.sel(name=node).to_pandas().reindex(snapshots)


def build_network(cfg: dict, profiles: dict, cops: dict, ptes_ds) -> pypsa.Network:
    """Assemble the district-heating network with the layered PTES."""
    node = cfg["node"]
    hs = cfg["heat_system"]
    invest = cfg["investment_mode"]
    fix = cfg["fixed_capacities"]
    capex = cfg["capex"]
    snapshots = profiles["snapshots"]

    layers_T = np.asarray(ptes_ds["layer_temperatures"].values, dtype=float)
    L = len(layers_T)
    if not ptes_ds.attrs["is_layered"]:
        raise ValueError(f"The layered PTES needs at least three layers, got {L}.")
    e_max_pu = float(ptes_ds["e_max_pu"])
    sigma = float(cfg["ptes"]["standing_loss_per_hour"])

    # ----------------- Base network + comparison supply techs -----------------
    n = pypsa.Network()
    n.set_snapshots(snapshots)

    for c in [
        "electricity", "gas", f"{hs} heat", "air HP", "resistive heater", "gas boiler",
        f"{hs} water pits", f"{hs} ptes hp source", f"{hs} ptes hp input",
        f"{hs} water pits interlayer", f"{hs} ptes heat pump",
    ]:
        n.add("Carrier", c)
    for li in range(L):
        n.add("Carrier", f"{hs} water pits layer {li}")
        n.add("Carrier", f"{hs} water pits charger layer {li}")
        n.add("Carrier", f"{hs} water pits discharger layer {li}")
        n.add("Carrier", f"{hs} ptes layer {li} heat pump")

    n.add("Bus", node, carrier="electricity")
    n.add("Bus", f"{node} gas", carrier="gas")
    n.add("Bus", f"{node} {hs} heat", carrier=f"{hs} heat")

    n.add("Generator", f"{node} elec", bus=node, carrier="electricity",
          p_nom=1e6, marginal_cost=profiles["elec_price"].values)
    gas_marginal_cost = (
        cfg["gas_price_EUR_MWh"]
        + cfg.get("co2_price_EUR_per_t", 0.0)
        * cfg.get("co2_intensity_t_per_MWh", {}).get("gas", 0.0)
    )
    n.add("Generator", f"{node} gas", bus=f"{node} gas", carrier="gas",
          p_nom=1e6, marginal_cost=gas_marginal_cost)
    n.add("Load", f"{node} {hs} heat load", bus=f"{node} {hs} heat",
          carrier=f"{hs} heat", p_set=profiles["heat_load"].values)

    # Heat-supply links: bus0 = heat (p_nom = MW_th), p_min_pu=-1, p_max_pu=0.
    cop_air = cops["cop_air"].sel(name=node).to_pandas().reindex(snapshots).clip(lower=0.001).values
    n.add("Link", f"{node} {hs} air heat pump",
          **_set_or_fix(dict(
              bus0=f"{node} {hs} heat", bus1=node,
              efficiency=1.0 / cop_air, carrier="air HP",
              p_min_pu=-1.0, p_max_pu=0.0),
              invest, fix["air_hp_MW"], capex["heat_pump_EUR_per_MW"]))
    n.add("Link", f"{node} {hs} resistive heater",
          **_set_or_fix(dict(
              bus0=f"{node} {hs} heat", bus1=node,
              efficiency=1.0 / 0.99, carrier="resistive heater",
              p_min_pu=-1.0, p_max_pu=0.0),
              invest, fix["resistive_heater_MW"], capex["resistive_heater_EUR_per_MW"]))
    n.add("Link", f"{node} {hs} gas boiler",
          **_set_or_fix(dict(
              bus0=f"{node} {hs} heat", bus1=f"{node} gas",
              efficiency=1.0 / 0.95, carrier="gas boiler",
              p_min_pu=-1.0, p_max_pu=0.0),
              invest, fix["gas_boiler_MW"], capex["gas_boiler_EUR_per_MW"]))

    # Optional oil boiler, wired like the gas boiler.
    if cfg.get("include", {}).get("oil_boiler", False):
        n.add("Carrier", "oil")
        n.add("Carrier", "oil boiler")
        n.add("Bus", f"{node} oil", carrier="oil")
        oil_marginal_cost = (
            cfg.get("oil_price_EUR_MWh", 70.0)
            + cfg.get("co2_price_EUR_per_t", 0.0)
            * cfg.get("co2_intensity_t_per_MWh", {}).get("oil", 0.0)
        )
        n.add("Generator", f"{node} oil", bus=f"{node} oil", carrier="oil",
              p_nom=1e6, marginal_cost=oil_marginal_cost)
        n.add("Link", f"{node} {hs} oil boiler",
              **_set_or_fix(dict(
                  bus0=f"{node} {hs} heat", bus1=f"{node} oil",
                  efficiency=1.0 / cfg.get("oil_boiler_efficiency", 0.90), carrier="oil boiler",
                  p_min_pu=-1.0, p_max_pu=0.0),
                  invest, fix.get("oil_boiler_MW", 0.0), capex.get("oil_boiler_EUR_per_MW")))

    _build_layered_ptes(n, cfg, ptes_ds, node, hs, layers_T, snapshots, invest, fix, capex,
                        e_max_pu, sigma)
    _build_solar_thermal(n, cfg, profiles, ptes_ds, node, hs, layers_T, snapshots, invest, fix,
                         capex)

    return n


def _build_layered_ptes(n, cfg, ptes_ds, node, hs, layers_T, snapshots, invest, fix, capex,
                        e_max_pu, sigma):
    L = len(layers_T)
    # A small cost per MWh on the volume-trade chargers removes circular
    # charge-discharge flows of equal cost.
    charger_mc = float(cfg["ptes"].get("charger_marginal_cost", 0.0))
    # Read from the config, not the dataset, so a dataset without the boosted
    # volume fraction fails instead of boosting all.
    boosted_share = (
        "booster_volume_fraction"
        if cfg["ptes"].get("booster_min_lift", False)
        else "layer_needs_boosting"
    )

    # Pass 1: per-layer bus + store, so later links can reference forward layers.
    for li in range(L):
        ls = f" layer {li}"
        n.add("Bus", f"{node} {hs} water pits{ls}", carrier=f"{hs} water pits", unit="m3")
        # standing_loss = 0: the loss is carried by the interlayer flow constraint
        # (add_interlayer_flow_constraint). A PyPSA standing_loss here would count it
        # twice and destroy volume, breaking sum_l e_l = e_agg.
        n.add("Store", f"{node} {hs} water pits{ls}", bus=f"{node} {hs} water pits{ls}",
              e_initial=0.0, e_cyclic=True, e_nom_extendable=True,
              carrier=f"{hs} water pits layer {li}", standing_loss=0.0)

    # Pass 2: chargers, discharger multilink, booster HP, interlayer links.
    for li in range(L):
        ls = f" layer {li}"
        store_bus = f"{node} {hs} water pits{ls}"

        # --- Volume-trade chargers: one per (dest = li, colder source) pair ---
        availability = _series(
            ptes_ds["charging_availability"].sel(layer=li), node, snapshots
        ).astype(float).fillna(0.0)
        for s in range(L):
            valid = bool(
                ptes_ds["charger_validity"].sel(layer_dest=li, layer_source=s, name=node).item()
            )
            if not valid:
                continue
            eff = float(
                ptes_ds["charger_efficiency_by_source"].sel(layer_dest=li, layer_source=s).item()
            )
            cname = f"{node} {hs} water pits charger{ls} from layer {s}"
            n.add("Link", cname,
                  bus0=f"{node} {hs} heat", bus1=store_bus,
                  bus2=f"{node} {hs} water pits layer {s}",
                  efficiency=eff, efficiency2=-eff,
                  carrier=f"{hs} water pits charger layer {li}",
                  p_nom_extendable=True, marginal_cost=charger_mc,
                  p_max_pu=availability.values)

        # The discharge chain only exists for non-bottom layers.
        if li >= L - 1:
            continue

        # Volume transit bus feeding the booster heat pump (m3).
        hp_src_bus = f"{node} {hs} ptes hp source{ls}"
        n.add("Bus", hp_src_bus, carrier=f"{hs} ptes hp source", unit="m3")

        # --- Discharger multilink (folds discharger + preheater) ---
        # 1 m3 from layer li -> direct heat to DH (bus1) + volume routed to the
        # return-level layer (bus2, no boost) or the hp-source bus (bus3, boost).
        boost = _series(ptes_ds[boosted_share].sel(layer=li), node, snapshots)
        disch_heat_eff = float(
            ptes_ds["discharger_heat_efficiency"].sel(layer=li, name=node).item()
        )
        return_layer = int(
            ptes_ds["preheater_return_layer"].sel(layer=li, name=node).item()
        )
        n.add("Link", f"{node} {hs} water pits discharger{ls}",
              bus0=store_bus, bus1=f"{node} {hs} heat",
              bus2=f"{node} {hs} water pits layer {return_layer}", bus3=hp_src_bus,
              efficiency=disch_heat_eff,
              efficiency2=(1.0 - boost).values, efficiency3=boost.values,
              carrier=f"{hs} water pits discharger layer {li}",
              marginal_cost=0.0, p_nom_extendable=True)

        # --- Booster heat pump (single link, bus0 = district heat, p <= 0) ---
        # Delivers q_out to DH (bus0), drawing 1/COP electricity (bus1) and the
        # boosted volume off the hp-source bus (bus2), depositing it at the
        # (colder) hp-return layer (bus3). Electricity MUST be bus1.
        elec_eff = _series(ptes_ds["booster_elec_efficiency"].sel(layer=li), node, snapshots)
        vol_eff = _series(ptes_ds["booster_volume_efficiency"].sel(layer=li), node, snapshots)
        hp_return = int(ptes_ds["hp_return_layer"].sel(layer=li, name=node).item())
        n.add("Link", f"{node} {hs} ptes layer {li} heat pump",
              bus0=f"{node} {hs} heat", bus1=node, bus2=hp_src_bus,
              bus3=f"{node} {hs} water pits layer {hp_return}",
              efficiency=elec_eff.values, efficiency2=vol_eff.values,
              efficiency3=-vol_eff.values,
              carrier=f"{hs} ptes layer {li} heat pump",
              capital_cost=0.0, p_max_pu=0.0, p_min_pu=-1.0, p_nom_extendable=True)

        # Inter-layer slow downward flux (standing-loss channel).
        n.add("Link", f"{node} {hs} water pits inter{ls}- layer {li + 1}",
              bus0=store_bus, bus1=f"{node} {hs} water pits layer {li + 1}",
              carrier=f"{hs} water pits interlayer", p_nom_extendable=True)

    # Aggregate store (m3): carries the PTES capacity and storage cost; the layer
    # volumes are tied to it in solve_network. Its standing_loss carries the loss
    # rate gamma (read by the interlayer-flow constraint); no link touches its bus,
    # so its own state stays 0 and the PyPSA loss has no effect.
    n.add("Bus", f"{node} {hs} water pits", carrier=f"{hs} water pits", unit="m3")
    agg_kwargs = dict(
        bus=f"{node} {hs} water pits", e_cyclic=True, e_max_pu=e_max_pu,
        carrier=f"{hs} water pits", standing_loss=sigma,
    )
    n.add("Store", f"{node} {hs} water pits",
          **_set_or_fix_store(agg_kwargs, invest, fix["ptes_e_nom_m3"],
                              capex["ptes_storage_EUR_per_m3"]))

    # Dummy heat pump carrying the booster cost (layer heat pumps have
    # capital_cost=0); the capacity constraint ties sum_l p_nom(layer_hp) <= p_nom(dummy).
    dummy_hp_kwargs = dict(
        bus0=f"{node} {hs} heat", bus1=node, p_max_pu=0.0, p_min_pu=0.0,
        carrier=f"{hs} ptes heat pump",
    )
    n.add("Link", f"{node} {hs} ptes heat pump",
          **_set_or_fix(dummy_hp_kwargs, invest, fix["ptes_hp_MW"], capex["ptes_hp_EUR_per_MW"]))


def _build_solar_thermal(n, cfg, profiles, ptes_ds, node, hs, layers_T, snapshots, invest,
                         fix, capex):
    """Solar-thermal field that supplies the district-heating bus and charges the top layer.

    The field feeds its own bus; from there one link delivers heat to the network
    and volume-trade chargers (one per colder source layer, with the charger
    efficiency of the approximator) store the surplus in the top layer.
    """
    st_cf = profiles.get("solar_thermal_cf")
    if st_cf is None:
        return
    L = len(layers_T)
    top_li = int(np.argmax(layers_T))
    T_top = float(layers_T[top_li])
    n.add("Carrier", f"{hs} solar thermal")
    solar_bus = f"{node} {hs} solar thermal"
    n.add("Bus", solar_bus, carrier=f"{hs} solar thermal", unit="MWh")
    # Optional reward on solar heat used: stores surplus solar heat whenever the
    # store can take it instead of leaving storing and curtailing at equal cost.
    use_reward = float(cfg["profiles"]["solar_thermal"].get("use_reward_EUR_MWh", 0.0))
    solar_kwargs = dict(
        bus=solar_bus, carrier=f"{hs} solar thermal", marginal_cost=-use_reward,
        p_max_pu=st_cf.reindex(snapshots).values,
    )
    n.add("Generator", f"{node} {hs} solar thermal",
          **_set_or_fix(solar_kwargs, invest, fix.get("solar_thermal_MW", 0.0),
                        capex["solar_thermal_EUR_per_MW"]))
    # Direct supply to the district-heating bus: solar heat serves the network first.
    n.add("Link", f"{node} {hs} solar thermal to heat",
          bus0=solar_bus, bus1=f"{node} {hs} heat", efficiency=1.0,
          carrier=f"{hs} solar thermal", capital_cost=0.0, p_nom_extendable=True)
    # The surplus charges the top layer. An optional cost on solar heat charged
    # stores surplus solar heat only when needed.
    charge_cost = float(cfg["profiles"]["solar_thermal"].get("charge_cost_EUR_MWh", 0.0))
    for s in range(L):
        if layers_T[s] >= T_top:
            continue
        eff = float(
            ptes_ds["charger_efficiency_by_source"].sel(layer_dest=top_li, layer_source=s).item()
        )
        n.add("Link", f"{node} {hs} solar thermal charger from layer {s}",
              bus0=solar_bus, bus1=f"{node} {hs} water pits layer {top_li}",
              bus2=f"{node} {hs} water pits layer {s}",
              efficiency=eff, efficiency2=-eff, carrier=f"{hs} solar thermal",
              capital_cost=0.0, p_nom_extendable=True, marginal_cost=charge_cost)

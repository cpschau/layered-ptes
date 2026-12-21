# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""Add pit thermal energy storage (PTES) components to a sector network."""

import logging

import numpy as np
import pandas as pd
import pypsa
import xarray as xr

from scripts.build_tes_operations.ptes_approximator import standing_loss_weights
from scripts.definitions.heat_source import HeatSource
from scripts.definitions.heat_system import HeatSystem
from scripts.definitions.tes_carrier import TesCarrier

logger = logging.getLogger(__name__)


def add_ptes_top_charging_heat_pump_route(
    n: pypsa.Network,
    heat_nodes: pd.Index,
    parent_of_subnode: pd.Series,
    cop: pd.DataFrame,
) -> None:
    """Add the cost-free central-ASHP operating route to the PTES top bus."""
    cop_raw = cop.reindex(index=n.snapshots, columns=heat_nodes)
    if cop_raw.isna().any().any() or not np.isfinite(cop_raw.to_numpy()).all():
        raise ValueError(
            "PTES top-charging ASHP COP must cover every heat node and snapshot "
            "with finite values."
        )
    cop_clipped = cop_raw.clip(lower=0.001)
    n.add("Carrier", str(TesCarrier.PTES_TOP_CHARGING_ASHP))
    n.add(
        "Link",
        heat_nodes,
        suffix=f" {TesCarrier.PTES_TOP_CHARGING_ASHP}",
        bus0=heat_nodes + f" {TesCarrier.PTES_TOP_CHARGING_HEAT}",
        bus1=parent_of_subnode.loc[heat_nodes].values,
        carrier=str(TesCarrier.PTES_TOP_CHARGING_ASHP),
        efficiency=1 / cop_clipped,
        p_min_pu=-(cop_raw > 0).astype(float),
        p_max_pu=0,
        p_nom_extendable=True,
        lifetime=float("inf"),
    )


def add_ptes_resistive_booster_routes(
    n: pypsa.Network,
    heat_system: HeatSystem,
    heat_nodes: pd.Index,
    ptes_options: dict,
) -> pd.Index:
    """Add shared central-resistive-heater routes and return its output bus."""
    discharge_boosting = ptes_options["discharge_resistive_boosting"]
    top_charging = ptes_options.get("top_temperature_charging", False)
    if not (
        heat_system == HeatSystem.URBAN_CENTRAL
        and ptes_options["enable"]
        and (discharge_boosting or top_charging)
    ):
        return heat_nodes + f" {heat_system} heat"

    n.add("Carrier", f"{heat_system} resistive heat")
    n.add(
        "Bus",
        heat_nodes + f" {heat_system} resistive heat",
        location=heat_nodes,
        carrier=f"{heat_system} resistive heat",
        unit="MWh",
    )
    n.add(
        "Link",
        heat_nodes,
        suffix=f" {heat_system} resistive heater stand-alone",
        bus0=heat_nodes + f" {heat_system} resistive heat",
        bus1=heat_nodes + f" {heat_system} heat",
        efficiency=1.0,
        carrier=str(TesCarrier.CENTRAL_RESISTIVE_HEATER_STANDALONE),
        p_nom_extendable=True,
        lifetime=float("inf"),
    )
    if discharge_boosting:
        n.add(
            "Link",
            heat_nodes,
            suffix=f" {heat_system} water pits resistive booster",
            bus0=heat_nodes + f" {heat_system} resistive heat",
            bus1=heat_nodes + f" {heat_system} heat",
            bus2=heat_nodes + f" {heat_system} ptes boost demand",
            efficiency=1.0,
            efficiency2=-1.0,
            carrier=str(TesCarrier.PTES_RESISTIVE_BOOSTER),
            p_nom_extendable=True,
            lifetime=float("inf"),
        )
    if top_charging:
        n.add("Carrier", str(TesCarrier.PTES_TOP_CHARGING_RESISTIVE))
        n.add(
            "Link",
            heat_nodes,
            suffix=f" {TesCarrier.PTES_TOP_CHARGING_RESISTIVE}",
            bus0=heat_nodes + f" {heat_system} resistive heat",
            bus1=heat_nodes + f" {TesCarrier.PTES_TOP_CHARGING_HEAT}",
            efficiency=1.0,
            carrier=str(TesCarrier.PTES_TOP_CHARGING_RESISTIVE),
            p_nom_extendable=True,
            lifetime=float("inf"),
        )
    return heat_nodes + f" {heat_system} resistive heat"


def add_ptes(
    n: pypsa.Network,
    costs: pd.DataFrame,
    operations_file: str | None,
    volume_potentials: pd.Series,
    heat_system: HeatSystem,
    heat_nodes: pd.Index,
    parent_of_subnode: pd.Series,
    options: dict,
    overdim_factor: float,
) -> None:
    """
    Add simple or layered PTES components for an urban-central heat system.

    ``volume_potentials`` is a per-node physical storage-volume ceiling in m3
    (``np.inf`` where unconstrained); the energy ceiling is derived here at the
    model's effective temperature spread.
    """
    if (
        heat_system == HeatSystem.URBAN_CENTRAL
        and options["district_heating"]["ptes"]["enable"]
    ):
        if operations_file is None:
            raise ValueError(
                "Layered/simple PTES is enabled, but no build_ptes_operations "
                "dataset was provided."
            )
        ptes_ds = xr.open_dataset(operations_file)
        num_layers = int(ptes_ds.attrs["num_layers"])
        # Model selection is made by the approximator (build_ptes_operations)
        # and read back here, so the threshold lives in one place.
        ptes_is_layered = bool(ptes_ds.attrs["is_layered"])
        # Whether the simple store boosts discharge above its top temperature.
        # Read from the dataset so the network can never disagree with the
        # profiles it was built from.
        discharge_boosting = bool(ptes_ds.attrs["discharge_boosting"])
        top_temperature_charging = options["district_heating"]["ptes"].get(
            "top_temperature_charging", False
        )
        top_charging_booster = options["district_heating"]["ptes"].get(
            "top_charging_booster", False
        )
        # Read from the config, not the dataset, so a stale operations file
        # without the boosted volume fraction fails instead of boosting all.
        booster_min_lift = options["district_heating"]["ptes"].get(
            "booster_min_lift", False
        )
        if top_charging_booster and not top_temperature_charging:
            raise ValueError(
                "district_heating.ptes.top_charging_booster requires "
                "top_temperature_charging."
            )

        energy_to_power_ratio_water_pit = costs.at[
            "central water pit storage", "energy to power ratio"
        ]
        # Conversion efficiencies from the cost database (currently 1.0,
        # but kept as a hook should the technology data change). They scale
        # the heat side of the chargers/dischargers; volume channels stay
        # mass-conserving.
        water_pit_charger_efficiency = costs.at[
            "central water pit charger", "efficiency"
        ]
        water_pit_discharger_efficiency = costs.at[
            "central water pit discharger", "efficiency"
        ]
        # Capacity scaling against the design temperature spread: a scalar
        # for constant top/bottom temperatures, or a (time, name) profile
        # when 'forward'/'return' dynamic temperatures are configured.
        e_max_pu = ptes_ds["e_max_pu"]
        if e_max_pu.ndim == 0:
            e_max_pu = float(e_max_pu)
        else:
            e_max_pu = (
                e_max_pu.transpose("time", "name")
                .to_pandas()
                .reindex(index=n.snapshots, columns=heat_nodes)
            )

        # Discharge boosting mode: resistive boosting instead of booster
        # heat pumps. Discharged volume then never cools below the return
        # level (no evaporator); the required boost heat is tied to the
        # discharge via the per-node boost-demand bus and served by the
        # dual-use resistive heater (see the resistive_heaters section).
        resistive_boosting = options["district_heating"]["ptes"][
            "discharge_resistive_boosting"
        ]
        if resistive_boosting and not options["resistive_heaters"]:
            raise ValueError(
                "district_heating.ptes.discharge_resistive_boosting requires "
                "sector.resistive_heaters: the boost demand is served by the "
                "dual-use central resistive heater."
            )
        if resistive_boosting and top_charging_booster:
            raise ValueError(
                "district_heating.ptes.top_charging_booster requires booster "
                "heat pumps (discharge_resistive_boosting: false)."
            )
        if resistive_boosting and booster_min_lift:
            raise ValueError(
                "district_heating.ptes.booster_min_lift requires booster heat "
                "pumps (discharge_resistive_boosting: false)."
            )

        if not resistive_boosting:
            heat_pump_costs_name = heat_system.heat_pump_costs_name(HeatSource.PTES)
            booster_capital_cost = options["district_heating"]["ptes"].get(
                "booster_capital_cost"
            )
            if booster_capital_cost is None:
                booster_capital_cost = costs.at[heat_pump_costs_name, "capital_cost"]
            booster_onight_cost = costs.at[heat_pump_costs_name, "investment"]
            booster_lifetime = costs.at[heat_pump_costs_name, "lifetime"]

        # ----------------------------------------------------------------
        # CAPEX consistency across PTES model variants.
        #
        # The cost database prices the pit per MWh of energy capacity at its
        # own declared design spread (Top/Bottom storage temperature). Each
        # variant maps e_nom onto physical volume through a different
        # effective spread dT_eff, so an identical EUR/MWh silently buys a
        # different EUR/m3:
        #
        #   layered   dT_eff = max(layer_temperatures) - min(...)
        #   simple, numeric top/bottom and temperature_dependent_capacity=False
        #             dT_eff = top_temperature - bottom_temperature
        #   simple, temperature-dependent capacity or dynamic top/bottom specs
        #             dT_eff = configured design spread; when temperature-
        #             dependent capacity is enabled, e_max_pu maps this nominal
        #             capacity to the operating spread
        #
        # Rescaling capital_cost by dT_database/dT_eff makes the realised
        # EUR/m3 identical in every variant (a given EUR/MWh at the database
        # spread priced onto the physical volume at dT_eff). The site limit is
        # kept as a physical VOLUME (m3) and converted to an energy ceiling at
        # dT_eff below, so it stays independent of the cost-database spread and
        # a colder bottom raises -- not shrinks -- the energy a volume can hold.
        # ----------------------------------------------------------------
        rho_cp_mwh_per_m3_k = float(ptes_ds.attrs["rho"]) * float(ptes_ds.attrs["c_p"])
        nominal_m3_to_mwh = float(ptes_ds["nominal_m3_to_mwh"].item())
        if (
            not np.isfinite(rho_cp_mwh_per_m3_k)
            or rho_cp_mwh_per_m3_k <= 0
            or not np.isfinite(nominal_m3_to_mwh)
            or nominal_m3_to_mwh <= 0
        ):
            raise ValueError(
                "PTES operations data require finite positive volumetric heat "
                "capacity and nominal_m3_to_mwh coefficients."
            )
        dt_database = float(
            costs.at["central water pit storage", "Top storage temperature"]
            - costs.at["central water pit storage", "Bottom storage temperature"]
        )
        if not np.isfinite(dt_database) or dt_database <= 0:
            raise ValueError(
                "The cost-database PTES temperature spread must be positive, got "
                f"{dt_database} K."
            )
        dt_eff = nominal_m3_to_mwh / rho_cp_mwh_per_m3_k
        pit_capital_cost = costs.at["central water pit storage", "capital_cost"] * (
            dt_database / dt_eff
        )
        pit_onight_cost = costs.at["central water pit storage", "investment"] * (
            dt_database / dt_eff
        )
        pit_energy_ceiling = (
            (volume_potentials * nominal_m3_to_mwh).reindex(heat_nodes).fillna(np.inf)
        )
        logger.info(
            "PTES CAPEX consistency: dT_eff=%.0f K (database spread %.0f K), "
            "capital_cost %.3f -> %.3f EUR/MWh/a, equivalent to %.2f EUR/m3",
            dt_eff,
            dt_database,
            costs.at["central water pit storage", "capital_cost"],
            pit_capital_cost,
            costs.at["central water pit storage", "investment"]
            * rho_cp_mwh_per_m3_k
            * dt_database,
        )

        n.add("Carrier", str(TesCarrier.PTES_STORE))

        standing_loss = options["district_heating"]["ptes"].get(
            "standing_loss_per_hour"
        )
        if standing_loss is None:
            standing_loss = (
                costs.at["central water pit storage", "standing_losses"] / 100
            )

        # Fail fast: the layered standing-loss weights (applied in
        # solve_network's extra_functionality) require the reference temperature
        # below the hottest layer. Validate at build time so a mis-set T_ref
        # cannot burn a queued solve slot.
        if ptes_is_layered:
            standing_loss_weights(
                ptes_ds["layer_temperatures"].values,
                options["district_heating"]["ptes"].get(
                    "standing_loss_reference_temperature"
                ),
            )

        if resistive_boosting:
            # Boost-demand bus: dischargers inject their required boost
            # ENERGY (b * p_discharge, with b = (T_fwd - T_layer) /
            # (T_layer - T_return)) here; the resistive-booster routing link
            # must consume exactly that amount per unit of heat it delivers
            # to DH, so the energy ratio is enforced by the bus balance
            # alone.
            n.add("Carrier", str(TesCarrier.PTES_BOOST_DEMAND))
            n.add(
                "Bus",
                heat_nodes + f" {heat_system} ptes boost demand",
                location=heat_nodes,
                carrier=str(TesCarrier.PTES_BOOST_DEMAND),
                unit="MWh",
            )

        if top_temperature_charging:
            # One high-temperature charging bus per node in every pit
            # representation. The store is raised to its top temperature only
            # from this bus, fed by the paid resistive and air-heat-pump boost
            # routes and by the free network route below.
            n.add("Carrier", str(TesCarrier.PTES_TOP_CHARGING_HEAT))
            n.add(
                "Bus",
                heat_nodes + f" {TesCarrier.PTES_TOP_CHARGING_HEAT}",
                location=heat_nodes,
                carrier=str(TesCarrier.PTES_TOP_CHARGING_HEAT),
                unit="MWh_th",
            )
            # Network base: already-produced district-heating water at the
            # forward temperature, carried onto the charging bus at no extra
            # cost. Its per-snapshot share of the charge is capped by
            # add_ptes_top_charging_network_base_constraint at the enthalpy the
            # forward temperature can physically supply; the rest must be paid
            # boost.
            n.add("Carrier", str(TesCarrier.PTES_NETWORK_BASE))
            n.add(
                "Link",
                heat_nodes,
                suffix=f" {TesCarrier.PTES_NETWORK_BASE}",
                bus0=heat_nodes + f" {heat_system} heat",
                bus1=heat_nodes + f" {TesCarrier.PTES_TOP_CHARGING_HEAT}",
                efficiency=1.0,
                carrier=str(TesCarrier.PTES_NETWORK_BASE),
                capital_cost=0.0,
                marginal_cost=0.0,
                p_nom_extendable=True,
                lifetime=float("inf"),
            )

        if ptes_is_layered:
            # ============================================================
            # Layered volume model (>= 3 layers): per-layer m3 stores,
            # volume-trade chargers, a discharger multilink and -- depending
            # on the boosting mode -- a booster HP per layer or a single
            # resistive booster per node. All per-link efficiencies are
            # pre-computed in PtesApproximator -- this block only wires
            # components.
            # ============================================================
            layer_volume_ceiling = pit_energy_ceiling / nominal_m3_to_mwh
            finite_volume_ceiling = np.isfinite(layer_volume_ceiling)

            if not resistive_boosting:
                # Volume transits the discharger -> booster-HP chain on this bus.
                n.add("Carrier", str(TesCarrier.PTES_HEAT_PUMP_SOURCE))

            # Layer routes are cost-free operating components shared by all
            # paid aggregate-Store vintages. Their physical dispatch and
            # nominal bounds are derived from those Stores in solve_network.
            for layer in range(num_layers):
                layer_suffix = f" layer {layer}"

                n.add(
                    "Bus",
                    heat_nodes + f" {heat_system} water pits{layer_suffix}",
                    location=heat_nodes,
                    carrier=str(TesCarrier.PTES_STORE),
                    unit="m3",
                )

                # --- Volume-trade chargers ---
                # One charger per (destination = this layer, source) pair: 1 m3
                # is raised from a colder source layer up to this hotter layer,
                # drawing rho*c_p*(T_dest - T_source) of DH heat. Mass-conserving
                # (efficiency2 = -efficiency) and net-energy-exact. Emitted only
                # for nodes where this (dest, source) pair is valid;
                # charging_availability then gates, per snapshot, which
                # destination charges.
                availability = (
                    ptes_ds["charging_availability"]
                    .sel(layer=layer)
                    .transpose("time", "name")
                    .to_pandas()
                    .reindex(columns=heat_nodes)
                    .astype(float)
                    .fillna(0.0)
                )
                for source in range(num_layers):
                    valid = (
                        ptes_ds["charger_validity"]
                        .sel(layer_dest=layer, layer_source=source)
                        .to_pandas()
                        .reindex(heat_nodes)
                        .fillna(False)
                    )
                    valid_nodes = heat_nodes[valid.to_numpy()]
                    if valid_nodes.empty:
                        continue
                    # Scaling both volume channels by the charger efficiency
                    # keeps the layer trade mass-conserving; the loss shows
                    # up as less volume raised per MWh of heat drawn.
                    charger_efficiency = (
                        float(
                            ptes_ds["charger_efficiency_by_source"].sel(
                                layer_dest=layer, layer_source=source
                            )
                        )
                        * water_pit_charger_efficiency
                    )
                    n.add(
                        "Link",
                        valid_nodes,
                        suffix=f" {heat_system} water pits charger{layer_suffix} from layer {source}",
                        bus0=valid_nodes + f" {heat_system} heat",
                        bus1=valid_nodes + f" {heat_system} water pits{layer_suffix}",
                        bus2=valid_nodes + f" {heat_system} water pits layer {source}",
                        efficiency=charger_efficiency,
                        efficiency2=-charger_efficiency,
                        carrier=TesCarrier.ptes_layer_charger(layer),
                        p_nom_extendable=True,
                        marginal_cost=costs.at[
                            "central water pit charger", "marginal_cost"
                        ],
                        p_max_pu=availability[valid_nodes],
                    )

                # The discharge chain only exists for non-bottom layers: the
                # coldest layer has nothing colder to deposit into, so it
                # acts purely as a charge source / deposit target and is
                # never discharged.
                if layer < num_layers - 1:
                    # --- Discharger multilink (folds discharger + preheater) ---
                    # Draws 1 m3 from this layer and delivers the direct
                    # (above-return) heat to DH. The boosting mode only
                    # reparametrizes the boost channel:
                    #  - booster HP: volume routes either to the return-level
                    #    layer (no boost) or to the hp-source bus (boost);
                    #    volume conserved (efficiency2 + efficiency3 = 1).
                    #  - resistive: volume always returns to the return-level
                    #    layer (no sub-return cooling without an evaporator);
                    #    bus3 instead injects the boost ENERGY demand
                    #    q_boost = rho*c_p*max(T_fwd - T_layer, 0) per m3
                    #    [MWh/m3],
                    #    served by the dual-use resistive heater. Layers
                    #    at/below the return level have zero efficiencies
                    #    (cannot be discharged resistively).
                    discharger_heat_efficiency = (
                        ptes_ds["discharger_heat_efficiency"]
                        .sel(layer=layer)
                        .to_pandas()
                        .reindex(heat_nodes)
                    ) * water_pit_discharger_efficiency
                    return_layer_bus = (
                        heat_nodes
                        + f" {heat_system} water pits layer "
                        + ptes_ds["preheater_return_layer"]
                        .sel(layer=layer)
                        .to_pandas()
                        .astype(int)
                        .astype(str)
                        .reindex(heat_nodes)
                    )
                    if resistive_boosting:
                        boost_bus = heat_nodes + f" {heat_system} ptes boost demand"
                        return_volume_efficiency = 1.0
                        boost_efficiency = (
                            ptes_ds["resistive_boost_per_m3"]
                            .sel(layer=layer)
                            .transpose("time", "name")
                            .to_pandas()
                            .reindex(columns=heat_nodes)
                        )
                    else:
                        # Volume transit bus at the discharger outlet and booster
                        # evaporator inlet (m3). The evaporator outlet is the colder
                        # deposit-layer bus connected as bus3 of the HP below.
                        n.add(
                            "Bus",
                            heat_nodes + f" {heat_system} ptes hp source{layer_suffix}",
                            location=heat_nodes,
                            carrier=str(TesCarrier.PTES_HEAT_PUMP_SOURCE),
                            unit="m3",
                        )
                        boost_bus = (
                            heat_nodes + f" {heat_system} ptes hp source{layer_suffix}"
                        )
                        boosted_share = (
                            "booster_volume_fraction"
                            if booster_min_lift
                            else "layer_needs_boosting"
                        )
                        boost_efficiency = (
                            ptes_ds[boosted_share]
                            .sel(layer=layer)
                            .transpose("time", "name")
                            .to_pandas()
                            .reindex(columns=heat_nodes)
                        )
                        if booster_min_lift:
                            # The lift carries the discharger efficiency of the
                            # direct heat: a boosted m3 delivers efficiency x
                            # rho*c_p*(T_fwd - T_return_layer). Layers without
                            # direct heat boost all their volume.
                            lift_scale = pd.Series(
                                water_pit_discharger_efficiency, index=heat_nodes
                            ).where(discharger_heat_efficiency > 0, 1.0)
                            boost_efficiency = boost_efficiency.mul(lift_scale, axis=1)
                        return_volume_efficiency = 1.0 - boost_efficiency

                    n.add(
                        "Link",
                        heat_nodes,
                        suffix=f" {heat_system} water pits discharger{layer_suffix}",
                        bus0=heat_nodes + f" {heat_system} water pits{layer_suffix}",
                        bus1=heat_nodes + f" {heat_system} heat",
                        bus2=return_layer_bus,
                        bus3=boost_bus,
                        efficiency=discharger_heat_efficiency,
                        efficiency2=return_volume_efficiency,
                        efficiency3=boost_efficiency,
                        carrier=TesCarrier.ptes_layer_discharger(layer),
                        marginal_cost=costs.at[
                            "central water pit discharger", "marginal_cost"
                        ],
                        p_nom_extendable=True,
                    )

                if layer < num_layers - 1 and not resistive_boosting:
                    # --- Booster heat pump (single link, bus0 = UCH heat) ---
                    # Reversed-flow HP (p <= 0): delivers q_out heat to DH on
                    # bus0, drawing electricity (bus1) and boosted volume from the
                    # discharger-outlet / evaporator-inlet bus (bus2), then depositing
                    # the same volume at the colder hp-return layer (bus3).
                    # bus0 = heat keeps p_nom in
                    # MW_th. Electricity is bus1 and remains connected at the
                    # transmission level for urban-central DH. Per unit q_out:
                    # elec = 1/COP; volume drawn =
                    # (COP-1)/(COP*E_hp); volume conserved so bus3 = -bus2.
                    booster_elec_efficiency = (
                        ptes_ds["booster_elec_efficiency"]  # 1 / COP
                        .sel(layer=layer)
                        .transpose("time", "name")
                        .to_pandas()
                        .reindex(columns=heat_nodes)
                    )
                    booster_volume_efficiency = (
                        ptes_ds["booster_volume_efficiency"]  # (COP-1)/(COP*E_hp)
                        .sel(layer=layer)
                        .transpose("time", "name")
                        .to_pandas()
                        .reindex(columns=heat_nodes)
                    )
                    hp_return_layer_bus = (
                        heat_nodes
                        + f" {heat_system} water pits layer "
                        + ptes_ds["hp_return_layer"]
                        .sel(layer=layer)
                        .to_pandas()
                        .astype(int)
                        .astype(str)
                        .reindex(heat_nodes)
                    )
                    n.add(
                        "Link",
                        heat_nodes,
                        suffix=f" {heat_system} ptes{layer_suffix} heat pump",
                        bus0=heat_nodes + f" {heat_system} heat",
                        bus1=parent_of_subnode.loc[heat_nodes].values,
                        bus2=heat_nodes
                        + f" {heat_system} ptes hp source{layer_suffix}",
                        bus3=hp_return_layer_bus,
                        efficiency=booster_elec_efficiency,
                        efficiency2=booster_volume_efficiency,
                        efficiency3=-booster_volume_efficiency,
                        capital_cost=0,
                        p_max_pu=0,
                        # A zero volume efficiency means the booster has no
                        # evaporator (no deposit layer below the return
                        # temperature): forbid operation there instead of
                        # letting the link create heat from electricity
                        # alone.
                        p_min_pu=-(booster_volume_efficiency > 0).astype(float),
                        p_nom_extendable=True,
                        carrier=TesCarrier.ptes_layer_heat_pump(layer),
                    )

                if top_charging_booster and 0 < layer < num_layers - 1:
                    # --- Top-charging booster (same HP, condenser at T_top) ---
                    # Lifts the discharged volume's heat onto the top-charging
                    # bus instead of the network: the top chargers then raise
                    # a colder source layer to the top layer, so volume moves
                    # from the middle of the pit to the top and to the deposit
                    # layer. Net-energy-exact: the store gains exactly the
                    # electricity spent. Shares the paid dummy-HP capacity with
                    # the forward-temperature booster routes. The top layer
                    # itself has no lift and gets no route.
                    top_elec_efficiency = (
                        ptes_ds["top_charging_booster_elec_efficiency"]
                        .sel(layer=layer)
                        .transpose("time", "name")
                        .to_pandas()
                        .reindex(columns=heat_nodes)
                    )
                    top_volume_efficiency = (
                        ptes_ds["top_charging_booster_volume_efficiency"]
                        .sel(layer=layer)
                        .transpose("time", "name")
                        .to_pandas()
                        .reindex(columns=heat_nodes)
                    )
                    n.add(
                        "Link",
                        heat_nodes,
                        suffix=f" {heat_system} ptes{layer_suffix} top charging heat pump",
                        bus0=heat_nodes + f" {TesCarrier.PTES_TOP_CHARGING_HEAT}",
                        bus1=parent_of_subnode.loc[heat_nodes].values,
                        bus2=heat_nodes
                        + f" {heat_system} ptes hp source{layer_suffix}",
                        bus3=hp_return_layer_bus,
                        efficiency=top_elec_efficiency,
                        efficiency2=top_volume_efficiency,
                        efficiency3=-top_volume_efficiency,
                        capital_cost=0,
                        p_max_pu=0,
                        p_min_pu=-(top_volume_efficiency > 0).astype(float),
                        p_nom_extendable=True,
                        carrier=TesCarrier.ptes_layer_top_charging_heat_pump(layer),
                    )

                # Per-layer volume store. The mass-conserving volume-trade
                # charger keeps the PyPSA standing loss at 0; the standing loss
                # is carried by the interlayer-flow constraint in solve_network.
                n.add(
                    "Store",
                    heat_nodes,
                    suffix=f" {heat_system} water pits{layer_suffix}",
                    bus=heat_nodes + f" {heat_system} water pits{layer_suffix}",
                    e_initial=0,
                    # Every virtual layer may hold the full physical pit volume.
                    # Finite site potentials therefore become fixed Store bounds
                    # and need no zero-cost nominal investment variable. Unlimited
                    # sites retain a variable that solve_network ties exactly to
                    # the paid aggregate volume envelope.
                    e_nom=layer_volume_ceiling.where(finite_volume_ceiling, 0.0),
                    e_nom_extendable=~finite_volume_ceiling,
                    e_cyclic=True,
                    carrier=TesCarrier.ptes_layer_store(layer),
                    standing_loss=0.0,
                )

                # Inter-layer links: bidirectional flow between adjacent layers.
                if layer < num_layers - 1:
                    lower_layer = f" layer {layer + 1}"
                    n.add(
                        "Link",
                        heat_nodes,
                        suffix=f" {heat_system} water pits inter{layer_suffix}-{lower_layer}",
                        bus0=heat_nodes + f" {heat_system} water pits{layer_suffix}",
                        bus1=heat_nodes + f" {heat_system} water pits{lower_layer}",
                        carrier=str(TesCarrier.PTES_INTERLAYER),
                        p_nom_extendable=True,
                    )

            if top_temperature_charging:
                # Direct ASHP/RH heat is produced at the fixed top-layer
                # temperature, so these top-only chargers are valid at every
                # snapshot independently of the DH forward temperature.
                for source in range(1, num_layers):
                    charger_efficiency = (
                        float(
                            ptes_ds["charger_efficiency_by_source"].sel(
                                layer_dest=0, layer_source=source
                            )
                        )
                        * water_pit_charger_efficiency
                    )
                    n.add(
                        "Link",
                        heat_nodes,
                        suffix=(
                            f" {heat_system} water pits top charger from layer {source}"
                        ),
                        bus0=heat_nodes + f" {TesCarrier.PTES_TOP_CHARGING_HEAT}",
                        bus1=heat_nodes + f" {heat_system} water pits layer 0",
                        bus2=heat_nodes + f" {heat_system} water pits layer {source}",
                        efficiency=charger_efficiency,
                        efficiency2=-charger_efficiency,
                        carrier=TesCarrier.ptes_layer_charger(0),
                        p_nom_extendable=True,
                        marginal_cost=costs.at[
                            "central water pit charger", "marginal_cost"
                        ],
                        p_max_pu=1.0,
                        lifetime=float("inf"),
                    )

            # Aggregate store: carries the PTES energy capacity (MWh) and its
            # capital cost; the per-layer volume SOC is tied to it in
            # solve_network.
            n.add(
                "Bus",
                heat_nodes + f" {heat_system} water pits",
                location=heat_nodes,
                carrier=str(TesCarrier.PTES_STORE),
                unit="m3",
            )
            # No e_max_pu here: the aggregate store only carries capacity
            # and cost (its own SOC is unused); the layered volume model
            # handles operating temperatures intrinsically.
            n.add(
                "Store",
                heat_nodes,
                suffix=f" {heat_system} water pits",
                bus=heat_nodes + f" {heat_system} water pits",
                e_cyclic=True,
                e_nom_extendable=True,
                e_nom_max=pit_energy_ceiling,
                carrier=str(TesCarrier.PTES_STORE),
                standing_loss=standing_loss,
                capital_cost=pit_capital_cost,
                onight_cost=pit_onight_cost,
                lifetime=costs.at["central water pit storage", "lifetime"],
            )
            n.stores.loc[
                heat_nodes + f" {heat_system} water pits", "energy to power ratio"
            ] = energy_to_power_ratio_water_pit

            if not resistive_boosting:
                # Dummy HP: single extendable link that carries all layer-HP
                # investment cost (layer HPs have capital_cost=0); the capacity
                # constraint in solve_network ties sum_l(p_nom_layer_hp) <=
                # p_nom_dummy_hp. bus0 = heat keeps both sides in MW_th.
                n.add("Carrier", str(TesCarrier.PTES_DUMMY_HEAT_PUMP))
                n.add(
                    "Link",
                    heat_nodes,
                    suffix=f" {heat_system} ptes heat pump",
                    bus0=heat_nodes + f" {heat_system} heat",
                    bus1=parent_of_subnode.loc[heat_nodes].values,
                    p_max_pu=0,
                    p_min_pu=0,
                    carrier=str(TesCarrier.PTES_DUMMY_HEAT_PUMP),
                    capital_cost=booster_capital_cost * overdim_factor,
                    onight_cost=booster_onight_cost * overdim_factor,
                    p_nom_extendable=True,
                    lifetime=booster_lifetime,
                )
        else:
            # ============================================================
            # Simple energy-only model (< 3 layers): one MWh store at the top
            # temperature. On discharge q_dis is split between heat delivered
            # directly to DH and -- depending on the boosting mode -- heat
            # routed to the booster HP evaporator or boost demand served by
            # the resistive booster. Boosting only occurs when
            # T_forward > T_top. No volume, no per-layer bookkeeping, no
            # vents.
            # ============================================================
            n.add(
                "Bus",
                heat_nodes + f" {heat_system} water pits",
                location=heat_nodes,
                carrier=str(TesCarrier.PTES_STORE),
                unit="MWh",
            )
            if discharge_boosting and not resistive_boosting:
                n.add("Carrier", str(TesCarrier.PTES_HEAT_PUMP_INPUT))
                n.add(
                    "Bus",
                    heat_nodes + f" {heat_system} ptes hp input",
                    location=heat_nodes,
                    carrier=str(TesCarrier.PTES_HEAT_PUMP_INPUT),
                    unit="MWh",
                )

            # Energy store (MWh), capacity scaled by the operating temperature
            # spread via e_max_pu.
            n.add(
                "Store",
                heat_nodes,
                suffix=f" {heat_system} water pits",
                bus=heat_nodes + f" {heat_system} water pits",
                e_cyclic=True,
                e_nom_extendable=True,
                e_nom_max=pit_energy_ceiling,
                e_max_pu=e_max_pu,
                carrier=str(TesCarrier.PTES_STORE),
                standing_loss=standing_loss,
                capital_cost=pit_capital_cost,
                onight_cost=pit_onight_cost,
                lifetime=costs.at["central water pit storage", "lifetime"],
            )
            n.stores.loc[
                heat_nodes + f" {heat_system} water pits", "energy to power ratio"
            ] = energy_to_power_ratio_water_pit

            # Charger: UCH heat -> store, or the top-charging bus -> store when
            # the store is filled at its top temperature. The network then
            # reaches the store only through the capped free network-base link,
            # so every kelvin above the forward temperature is paid boost.
            charger_bus0 = (
                f" {TesCarrier.PTES_TOP_CHARGING_HEAT}"
                if top_temperature_charging
                else f" {heat_system} heat"
            )
            n.add(
                "Link",
                heat_nodes,
                suffix=f" {heat_system} water pits charger",
                bus0=heat_nodes + charger_bus0,
                bus1=heat_nodes + f" {heat_system} water pits",
                efficiency=water_pit_charger_efficiency,
                carrier=str(TesCarrier.PTES_CHARGER),
                p_nom_extendable=True,
                marginal_cost=costs.at["central water pit charger", "marginal_cost"],
            )

            # Discharger: store -> direct DH heat (efficiency) + boost
            # channel (efficiency2). The boosting mode only reparametrizes
            # the boost channel:
            #  - booster HP: store heat splits between direct delivery and
            #    the HP evaporator input (fractions sum to 1, store debit
            #    conserved).
            #  - resistive: all store heat goes directly to DH; bus2
            #    instead injects the boost ENERGY demand
            #    b = (T_fwd - T_top)+/(T_top - T_ret) per unit discharge,
            #    served by the dual-use resistive heater.
            #  - discharge_boosting disabled: no boost channel at all; the store
            #    delivers its top temperature into the network regardless.
            if not discharge_boosting:
                boost_bus = ""
                direct_efficiency = 1.0
                boost_efficiency = 1.0
            elif resistive_boosting:
                boost_bus = heat_nodes + f" {heat_system} ptes boost demand"
                direct_efficiency = 1.0
                boost_efficiency = (
                    ptes_ds["simple_resistive_boost_per_discharge"]
                    .transpose("time", "name")
                    .to_pandas()
                    .reindex(columns=heat_nodes)
                )
            else:
                boost_bus = heat_nodes + f" {heat_system} ptes hp input"
                direct_efficiency = (
                    ptes_ds["simple_discharger_direct_efficiency"]
                    .transpose("time", "name")
                    .to_pandas()
                    .reindex(columns=heat_nodes)
                )
                boost_efficiency = (
                    ptes_ds["simple_discharger_hp_efficiency"]
                    .transpose("time", "name")
                    .to_pandas()
                    .reindex(columns=heat_nodes)
                )
            n.add(
                "Link",
                heat_nodes,
                suffix=f" {heat_system} water pits discharger",
                bus0=heat_nodes + f" {heat_system} water pits",
                bus1=heat_nodes + f" {heat_system} heat",
                bus2=boost_bus,
                efficiency=water_pit_discharger_efficiency * direct_efficiency,
                efficiency2=boost_efficiency,
                carrier=str(TesCarrier.PTES_DISCHARGER),
                marginal_cost=costs.at["central water pit discharger", "marginal_cost"],
                p_nom_extendable=True,
            )
            # A time-varying ``efficiency`` is stored only in ``links_t`` and
            # leaves PyPSA's static value at its default 1.0.  Keep the
            # technology efficiency statically as the nominal output rating
            # used by the TES capacity constraint; dispatch continues to use
            # the full temperature-dependent profile above.
            n.links.loc[
                heat_nodes + f" {heat_system} water pits discharger", "efficiency"
            ] = water_pit_discharger_efficiency

            if discharge_boosting and not resistive_boosting:
                # Booster HP (reversed, bus0 = UCH heat): delivers q_out to DH,
                # drawing 1/COP electricity (bus1) and (COP-1)/COP store heat off
                # the hp-input bus (bus2). Runs only when forward-boosting is
                # needed. Electricity remains on the transmission bus for
                # urban-central district heating.
                needs_boosting = (
                    ptes_ds["simple_needs_boosting"]
                    .transpose("time", "name")
                    .to_pandas()
                    .reindex(columns=heat_nodes)
                )
                hp_elec_efficiency = (
                    ptes_ds["simple_hp_elec_efficiency"]
                    .transpose("time", "name")
                    .to_pandas()
                    .reindex(columns=heat_nodes)
                )
                hp_input_to_heat_efficiency = (
                    ptes_ds["simple_hp_input_efficiency"]
                    .transpose("time", "name")
                    .to_pandas()
                    .reindex(columns=heat_nodes)
                )
                n.add("Carrier", str(TesCarrier.PTES_DUMMY_HEAT_PUMP))
                n.add(
                    "Link",
                    heat_nodes,
                    suffix=f" {heat_system} ptes heat pump",
                    bus0=heat_nodes + f" {heat_system} heat",
                    bus1=parent_of_subnode.loc[heat_nodes].values,
                    bus2=heat_nodes + f" {heat_system} ptes hp input",
                    efficiency=hp_elec_efficiency,
                    efficiency2=hp_input_to_heat_efficiency,
                    carrier=str(TesCarrier.PTES_DUMMY_HEAT_PUMP),
                    capital_cost=booster_capital_cost * overdim_factor,
                    onight_cost=booster_onight_cost * overdim_factor,
                    p_max_pu=0,
                    p_min_pu=-needs_boosting,
                    p_nom_extendable=True,
                    lifetime=booster_lifetime,
                )

        # Persist the exact nominal energy-density conversion on the paid Store.
        # It is a custom static attribute and survives PyPSA NetCDF round trips,
        # allowing summaries to recover physical volume without assumptions about
        # the configured temperature spread.
        n.stores.loc[heat_nodes + f" {heat_system} water pits", "nominal_m3_to_mwh"] = (
            nominal_m3_to_mwh
        )
        ptes_ds.close()

# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT

import logging
from functools import cached_property

import numpy as np
import pandas as pd
import xarray as xr

from scripts.build_heat_source_profiles.central_heating_cop_approximator import (
    CentralHeatingCopApproximator,
)

logger = logging.getLogger(__name__)

# Number of layers at/above which the layered volume model is used. Fewer layers
# fall back to the simple energy-only model (one store at the top temperature).
LAYERED_MODEL_MIN_LAYERS = 3

# ``layer_temperatures`` values that derive the layers per planning horizon.
AUTO_LAYER_SPECS = ("auto",)


def return_centered_layers(
    top_temperature: float,
    bottom_temperature: float,
    return_temperature: float,
    num_layers: int,
) -> list[float]:
    """
    Layer temperatures with the network return level on the central layer.

    Builds ``[top, ..., return, ..., bottom]`` with intermediate layers linearly
    spaced between top and return and between return and bottom.
    ``num_layers`` must be odd and ``>= LAYERED_MODEL_MIN_LAYERS``
    so the return level lands exactly on the middle layer.

    Parameters
    ----------
    top_temperature, bottom_temperature, return_temperature : float
        Hottest, coldest and return-level layer temperatures [degC]. Must satisfy
        ``top > return > bottom``.
    num_layers : int
        Odd number of layers.

    Returns
    -------
    list[float]
        Strictly decreasing layer temperatures, hottest first, rounded to 0.1 K.
    """
    if num_layers < LAYERED_MODEL_MIN_LAYERS or num_layers % 2 == 0:
        raise ValueError(
            "return-centred layers need an odd count >= "
            f"{LAYERED_MODEL_MIN_LAYERS}, got {num_layers}"
        )
    if not top_temperature > return_temperature > bottom_temperature:
        raise ValueError(
            "require top_temperature > return_temperature > bottom_temperature, "
            f"got {top_temperature} > {return_temperature} > {bottom_temperature}"
        )
    half = num_layers // 2
    upper = np.linspace(top_temperature, return_temperature, half + 1)
    lower = np.linspace(return_temperature, bottom_temperature, half + 1)
    return [round(float(t), 1) for t in np.concatenate([upper[:-1], lower])]


def _country_nodes(profile: xr.DataArray, countries: tuple[str, ...]) -> xr.DataArray:
    """Profile restricted to the nodes of ``countries``, or all nodes if none match."""
    names = np.asarray(profile["name"].astype(str).values)
    mask = np.array([n.startswith(tuple(countries)) for n in names])
    return profile.sel(name=names[mask]) if mask.any() else profile


def resolve_layer_temperatures(
    spec,
    num_layers: int,
    top_temperature: float,
    bottom_temperature: float,
    return_temperature: xr.DataArray,
    countries: tuple[str, ...] = ("DE",),
) -> list[float]:
    """
    Resolve the ``layer_temperatures`` config, deriving them when automatic.

    A list passes through unchanged (backward compatible). ``"auto"`` centres the
    layers on the mean network return temperature of the ``countries`` district-
    heating nodes (falling back to all nodes), so the stratification tracks the
    declining return level per planning horizon.
    """
    if spec not in AUTO_LAYER_SPECS:
        return list(spec)
    if not (
        isinstance(top_temperature, (int, float))
        and isinstance(bottom_temperature, (int, float))
    ):
        raise ValueError(
            "auto layer_temperatures require numeric top_temperature and "
            "bottom_temperature (the layer endpoints)."
        )
    mean_return = float(_country_nodes(return_temperature, countries).mean())
    layers = return_centered_layers(
        top_temperature, bottom_temperature, mean_return, num_layers
    )
    logger.info(
        "Auto PTES layer_temperatures (mean %s return %.1f degC): %s",
        "/".join(countries),
        mean_return,
        layers,
    )
    return layers


def standing_loss_weights(
    layer_temperatures: np.ndarray, reference_temperature: float | None
) -> np.ndarray:
    """
    Per-layer weights on the interlayer standing-loss flux, hottest first.

    With a reference temperature T_ref the weight of layer l is
    w_l = max(T_l - T_ref, 0) / (T_l - T_L), so that
    gamma * w_l * C_l * v_l = gamma * rho c_p * max(T_l - T_ref, 0) * v_l:
    the catalogue rate applies to the energy above T_ref, the form of the DEA
    temperature-decay data (T_ref about 34 degC). Layers at or below T_ref and
    the coldest layer (no downward link) get weight 0. ``None`` returns all
    ones, the uniform form gamma * C_l * v_l.

    Parameters
    ----------
    layer_temperatures : np.ndarray
        Layer temperatures [degC], hottest first.
    reference_temperature : float or None
        Temperature [degC] above which stored energy decays.

    Returns
    -------
    np.ndarray
        One weight per layer.
    """
    t = np.asarray(layer_temperatures, dtype=float)
    if reference_temperature is None:
        return np.ones(t.size)
    t_ref = float(reference_temperature)
    if t_ref >= t.max():
        raise ValueError(
            f"standing_loss_reference_temperature {t_ref:.1f} degC is not below "
            f"the hottest PTES layer ({t.max():.1f} degC): no layer loses energy."
        )
    t_bot = float(t[-1])
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(t > t_bot, np.clip(t - t_ref, 0.0, None) / (t - t_bot), 0.0)


class PtesApproximator:
    def __init__(
        self,
        forward_temperature: xr.DataArray,
        return_temperature: xr.DataArray,
        layer_temperatures: list[float] | np.ndarray,
        top_temperature: float,
        bottom_temperature: float,
        design_top_temperature: float,
        design_bottom_temperature: float,
        design_standing_losses: float,
        cop_approximation_params: dict,
        booster_source_dt: float,
        temperature_dependent_capacity: bool = False,
        discharge_boosting: bool = True,
        top_temperature_charging: bool = False,
        booster_min_lift: bool = False,
        countries: tuple[str, ...] = ("DE",),
        rho=1000,
        # Specific heat in MWh/kg/K to keep rho*c_p*DeltaT in MWh/m3.
        c_p=4184 / 3.6e9,
    ):
        self.forward_temperature = forward_temperature
        self.return_temperature = return_temperature

        layer_temperatures = np.asarray(layer_temperatures, dtype=float)

        self._layer_temperatures = layer_temperatures
        self.num_layers = int(layer_temperatures.size)
        # Operating spread comes from the configured top/bottom temperatures (the
        # physical store boundaries), not from the layer list -- a single-layer
        # configuration [90] would otherwise give a zero spread.
        # 'forward'/'return' select dynamic profiles from the district heating
        # network (top clipped to the design top temperature); numeric values
        # give constant temperatures.
        self._top_temperature_spec = top_temperature
        self._bottom_temperature_spec = bottom_temperature
        if isinstance(top_temperature, str):
            if top_temperature != "forward":
                raise ValueError(
                    f"Invalid top_temperature: {top_temperature!r}. "
                    "Must be 'forward' or a numeric value."
                )
            self.top_temperature = forward_temperature.clip(max=design_top_temperature)
        else:
            self.top_temperature = float(top_temperature)
        if isinstance(bottom_temperature, str):
            if bottom_temperature != "return":
                raise ValueError(
                    f"Invalid bottom_temperature: {bottom_temperature!r}. "
                    "Must be 'return' or a numeric value."
                )
            self.bottom_temperature = return_temperature
        else:
            self.bottom_temperature = float(bottom_temperature)
        if self.is_layered and (
            isinstance(top_temperature, str) or isinstance(bottom_temperature, str)
        ):
            raise ValueError(
                "Dynamic top/bottom temperatures ('forward'/'return') are not "
                "supported by the layered volume model; layer temperatures are "
                "fixed constants."
            )
        # Coldest modelled layer: the m3 -> MWh reference for the volume model.
        self.coldest_layer_temperature = float(layer_temperatures[-1])
        self.design_top_temperature = design_top_temperature
        self.design_bottom_temperature = design_bottom_temperature
        self.design_standing_losses = design_standing_losses
        self.cop_approximation_params = cop_approximation_params
        self.booster_source_dt = booster_source_dt
        self.temperature_dependent_capacity = temperature_dependent_capacity
        if not discharge_boosting and (
            self.is_layered or isinstance(top_temperature, str)
        ):
            raise ValueError(
                "discharge_boosting: false is only defined for the simple model "
                "with a constant top_temperature; the layered model boosts per "
                "layer and a dynamic top follows the network by construction."
            )
        self.discharge_boosting = discharge_boosting
        self.top_temperature_charging = top_temperature_charging
        if booster_min_lift and not discharge_boosting:
            raise ValueError(
                "booster_min_lift requires discharge_boosting: true; a store "
                "that never boosts has no booster to size."
            )
        self.booster_min_lift = booster_min_lift
        self.countries = tuple(countries)
        self.rho = rho
        self.c_p = c_p

        self._time_dim = [d for d in forward_temperature.dims if d != "name"][0]

        if top_temperature_charging and not self.is_layered:
            self._validate_simple_top_charging(top_temperature)

    def _validate_simple_top_charging(self, top_temperature) -> None:
        """
        Fail fast when the charging-bus sink temperature is ambiguous.

        ``build_heat_source_profiles`` builds the boost COP at the hottest layer
        temperature while the store is booked to ``top_temperature`` here, so
        the two must name the same pit top; otherwise the charge is priced at
        one temperature and booked at another.

        ``bottom_temperature`` is deliberately NOT tied to the network return.
        It sets the energy a cubic metre holds and the EUR/m3 that follows from
        it, and the simple model keeps it below the return to stand in for a
        cool-down that the layered model reaches through its booster heat pump
        and this one does not represent. What the store exchanges with the
        network happens at the return level instead, on charge through
        :attr:`top_charging_network_share` and on discharge through
        :attr:`simple_discharger_direct_efficiency`.
        """
        if isinstance(top_temperature, str):
            raise ValueError(
                "top_temperature_charging on the simple PTES model requires a "
                "numeric top_temperature; the boost COP needs a fixed sink."
            )
        if float(self.layer_temperatures[0]) != float(top_temperature):
            raise ValueError(
                "top_temperature_charging on the simple PTES model requires the "
                f"hottest layer temperature ({self.layer_temperatures[0]}) to "
                f"equal top_temperature ({top_temperature}); the charging-bus "
                "boost COP is built at the layer temperature."
            )

    @cached_property
    def is_layered(self) -> bool:
        """Whether the layered volume model applies (else the energy-only model)."""
        return self.num_layers >= LAYERED_MODEL_MIN_LAYERS

    def _central_heating_cop(
        self,
        sink_outlet,
        sink_inlet,
        source_inlet,
        source_outlet,
        min_delta_t_lift=None,
    ) -> xr.DataArray:
        """Run the central-heating COP approximator with the configured params."""
        p = self.cop_approximation_params
        return CentralHeatingCopApproximator(
            sink_outlet_temperature_celsius=sink_outlet,
            sink_inlet_temperature_celsius=sink_inlet,
            source_inlet_temperature_celsius=source_inlet,
            source_outlet_temperature_celsius=source_outlet,
            refrigerant=p["refrigerant"],
            delta_t_pinch_point=p["heat_exchanger_pinch_point_temperature_difference"],
            isentropic_compressor_efficiency=p["isentropic_compressor_efficiency"],
            heat_loss=p["heat_loss"],
            min_delta_t_lift=(
                p["min_delta_t_lift"] if min_delta_t_lift is None else min_delta_t_lift
            ),
        ).cop

    @cached_property
    def layer_temperatures(self) -> np.ndarray:
        """Fixed temperature of each layer [°C], hottest first."""
        return self._layer_temperatures

    @cached_property
    def layer_temperatures_da(self) -> xr.DataArray:
        """Fixed temperature of each layer [°C], hottest first."""
        return xr.DataArray(
            self._layer_temperatures,
            dims=["layer"],
            coords={"layer": np.arange(len(self._layer_temperatures))},
        )

    @cached_property
    def charging_availability(self) -> xr.DataArray:
        """
        Binary charging availability Φ⁺_{l,t}.

        For each timestep, only the hottest layer at or below the district-
        heating forward temperature can receive ordinary DH charge. If the
        forward temperature is below the coldest layer, no ordinary charger is
        available. Heating a destination above the forward temperature requires
        a separate temperature-boosting route and must not receive free exergy
        through the ordinary charger.

        Returns a DataArray with dimensions (snapshot, name, layer).
        """

        eligible = self.layer_temperatures_da <= self.forward_temperature
        temperature_gap = (self.forward_temperature - self.layer_temperatures_da).where(
            eligible, np.inf
        )
        hottest_eligible_layer = temperature_gap.argmin(dim="layer")
        has_eligible_layer = eligible.any(dim="layer")

        return xr.concat(
            [
                (hottest_eligible_layer == layer) & has_eligible_layer
                for layer in range(self.num_layers)
            ],
            dim=pd.Index(np.arange(self.num_layers), name="layer"),
        )

    @cached_property
    def top_charging_network_share(self) -> xr.DataArray:
        """
        Share of the top-charging lift that network heat can supply.

        Raising one unit of water from its cold end ``T_s`` to the pit top
        ``T_top`` needs the enthalpy ``T_top - T_s``; district-heating water at
        the forward temperature covers at most ``min(T_fwd, T_top) - T_s`` of
        it:

            g_s = clip(min(T_fwd, T_top) - T_s, 0) / (T_top - T_s)

        The remaining ``1 - g_s`` has to come from the paid boost routes.
        ``g_s`` is 1 when the network is at or above the top temperature (no
        boost needed) and 0 when it is no hotter than the water being lifted.

        The layered model takes each source layer's own temperature as the cold
        end, dims ``(time, name, layer_source)`` over the source layers 1..L-1.
        The simple store takes the network return, the level at which it
        exchanges heat with the network on both charge and discharge, dims
        ``(time, name)``. Its ``bottom_temperature`` sits below that return and
        governs the energy a cubic metre holds, not this lift.
        """
        if self.is_layered:
            top = float(self.layer_temperatures[0])
            cold_end = self.layer_temperatures_da.isel(layer=slice(1, None)).rename(
                {"layer": "layer_source"}
            )
        else:
            top = self.top_temperature
            cold_end = self.return_temperature
        lift = top - cold_end
        network_lift = (self.forward_temperature.clip(max=top) - cold_end).clip(min=0.0)
        return (network_lift / lift.where(lift > 0)).fillna(0.0)

    @cached_property
    def layer_needs_boosting(self) -> xr.DataArray:
        """
        Binary indicator whether a layer requires boosting to reach forward temperature.

        Returns dimensions (snapshot, name, layer).
        """
        return xr.where(self.forward_temperature > self.layer_temperatures_da, 1, 0)

    @cached_property
    def m3_to_mwh(self) -> xr.DataArray:
        """Per-layer conversion from volume state to energy equivalent [MWh/m3]."""
        return (
            self.rho
            * self.c_p
            * (self.layer_temperatures_da - self.coldest_layer_temperature)
        )

    @cached_property
    def nominal_m3_to_mwh(self) -> float:
        """Energy represented by one cubic metre of nominal PTES capacity."""
        if self.is_layered:
            temperature_spread = (
                self.layer_temperatures.max() - self.layer_temperatures.min()
            )
        elif (
            self.temperature_dependent_capacity
            or isinstance(self._top_temperature_spec, str)
            or isinstance(self._bottom_temperature_spec, str)
        ):
            temperature_spread = (
                self.design_top_temperature - self.design_bottom_temperature
            )
        else:
            temperature_spread = self.top_temperature - self.bottom_temperature

        temperature_spread = float(temperature_spread)
        if not np.isfinite(temperature_spread) or temperature_spread <= 0:
            raise ValueError(
                "PTES nominal temperature spread must be finite and positive, got "
                f"{temperature_spread} K."
            )
        return float(self.rho * self.c_p * temperature_spread)

    @cached_property
    def e_max_pu(self) -> float | xr.DataArray:
        """
        PTES capacity scaling against the design temperature spread.

        1.0 when ``temperature_dependent_capacity`` is disabled (capacity
        independent of network temperatures; discharge boosting remains
        temperature-dependent). Otherwise this is the operating
        spread divided by the design spread: a scalar for constant top/bottom
        temperatures, or a (time, name) profile when 'forward'/'return' dynamic
        temperatures are configured. Values above 1 are intentionally retained:
        ``e_nom`` prices the design-energy content of a constant physical volume,
        while a larger operating temperature spread stores more energy in that
        same volume.
        """
        design_delta_t = self.design_top_temperature - self.design_bottom_temperature
        if design_delta_t <= 0:
            raise ValueError(
                "design_top_temperature must be larger than design_bottom_temperature"
            )

        if not self.temperature_dependent_capacity:
            return 1.0

        ratio = (self.top_temperature - self.bottom_temperature) / design_delta_t
        if isinstance(ratio, xr.DataArray):
            return ratio.clip(min=0.0)
        return max(ratio, 0.0)

    @cached_property
    def return_temp_layer(self) -> xr.DataArray:
        """Closest layer index to node-wise mean return temperature."""

        return (
            np.abs(self.layer_temperatures_da - self.return_temperature)
            .argmin(dim="layer")
            .astype(int)
        )

    @cached_property
    def return_layer_temperature(self) -> xr.DataArray:
        """Discrete temperature [°C] of each node's return layer. Dims ``(name,)``."""
        return self.layer_temperatures_da.isel(layer=self.return_temp_layer)

    @cached_property
    def preheater_return_layer(self) -> xr.DataArray:
        """
        Reinjection layer index for the discharger's no-boost return volume.

        For each source layer l and node:
          a) T_l > T_ret and l is not the closest-to-T_ret layer: target = closest-to-T_ret
          b) T_l > T_ret and l is the closest-to-T_ret layer: target = min(l + 1, num_layers - 1)
             (next colder modelled layer; prevents the self-loop that produces phantom heat)
          c) T_l <= T_ret: no physical feedback; placeholder = num_layers - 1.
             The discharger's efficiency2 (= 1 - layer_needs_boosting) masks this flow
             to 0 because any layer colder than T_ret always needs boosting
             (T_fwd > T_ret >= T_l).

        Returns dimensions (layer, name).

        Future work: distribute the volume across the two layers adjacent to the
        target temperature, weighted by proximity, instead of snapping to nearest.
        """
        ret_layer = self.return_temp_layer
        next_colder = xr.where(
            ret_layer < self.num_layers - 1, ret_layer + 1, self.num_layers - 1
        )
        layer_idx = self.layer_temperatures_da.layer

        return xr.where(
            layer_idx < ret_layer,
            ret_layer,
            xr.where(
                layer_idx == ret_layer,
                next_colder,
                self.num_layers - 1,
            ),
        ).astype(int)

    @cached_property
    def _hp_inlet_temperature(self) -> xr.DataArray:
        """
        Temperature [°C] at which the discharged volume enters the booster
        evaporator, dims ``(layer, name)``.

        Layers warmer than the (discrete) return layer have already given up their
        above-return heat directly, so they enter at the return-layer temperature;
        layers at/below the return layer enter at their own temperature.
        """
        t_ret_layer = self.return_layer_temperature
        t_layer = self.layer_temperatures_da
        return xr.where(t_layer > t_ret_layer, t_ret_layer, t_layer)

    @cached_property
    def hp_return_layer(self) -> xr.DataArray:
        """
        Layer index corresponding to the booster heat pump outlet, dims
        ``(layer, name)``.

        Non-iterative selection: the booster cools the discharged volume from the
        HP inlet by the configured ``booster_source_dt`` and deposits it at the
        nearest layer to that target temperature that is strictly colder than the
        HP inlet layer (so volume always moves down). The deposit -- and hence the
        evaporator enthalpy E_hp, and hence net-energy-exactness -- is fixed by
        temperatures alone; the COP only rescales the elec/heat split, so no
        COP <-> deposit Picard fixed point is needed.

        Future work: a Picard pass would matter only if the source ΔT itself were
        made COP-dependent, e.g. demanding
        ``(T_fwd - T_top) / (T_top - T_ret + dT) == q_hp_out / q_dis``.
        """
        target_temp = self._hp_inlet_temperature - self.booster_source_dt

        ret_val = []
        for l in range(self.num_layers):
            # The water enters the evaporator at the colder of the source and
            # return layers, so the deposit must be strictly colder than that
            # inlet layer (clamped to the bottom layer for the coldest source).
            inlet_idx = np.maximum(l, self.return_temp_layer)
            colder_floor = np.minimum(inlet_idx + 1, self.num_layers - 1)
            closest_layer = abs(
                self.layer_temperatures_da - target_temp.sel(layer=l)
            ).argmin(dim="layer")
            closest_layer = xr.where(
                closest_layer <= inlet_idx, colder_floor, closest_layer
            )
            ret_val.append(closest_layer.astype(int))

        return xr.concat(
            ret_val, dim=pd.Index(np.arange(self.num_layers), name="layer")
        )

    @cached_property
    def _deposit_layer_temperature(self) -> xr.DataArray:
        """Layer temperature [°C] of the booster deposit (snapped), dims ``(layer, name)``."""
        deposit = self.hp_return_layer
        return xr.DataArray(
            np.asarray(self._layer_temperatures)[deposit.values],
            dims=deposit.dims,
            coords=deposit.coords,
        )

    @cached_property
    def _booster_evaporator_dt(self) -> xr.DataArray:
        """
        Per-m3 evaporator temperature drop the booster realises [K], dims
        ``(layer, name)``: ``T_HP_inlet - T_deposit_layer`` using the snapped
        deposit layer, so ``E_hp = rho*c_p*dt`` matches the bottom-referenced store
        debit exactly (net-energy-exact regardless of the COP value).
        """
        return (self._hp_inlet_temperature - self._deposit_layer_temperature).clip(
            min=0.0
        )

    @cached_property
    def booster_cop(self) -> xr.DataArray:
        """
        Per-layer COP of the layered-PTES booster heat pump, dims
        ``(layer, name, time)``.

        Computed directly from the discrete layer geometry (rather than in
        build_heat_source_profiles) so the evaporator outlet is the *snapped* deposit
        layer temperature -- consistent with the evaporator enthalpy ``E_hp`` used
        for the volume bookkeeping. Geometry:
          - sink_outlet  = T_forward (DH water leaves the condenser at forward T)
          - sink_inlet   = T_layer for layers above the return layer (already
            preheated by the direct heat exchanger), else the return-layer T
          - source_inlet = T_HP_inlet (the discrete temperature the volume enters
            the evaporator at)
          - source_outlet = T(deposit layer) -- the snapped deposit
        """
        t_layer = self.layer_temperatures_da
        t_ret_layer = self.return_layer_temperature
        sink_inlet = xr.where(t_layer > t_ret_layer, t_layer, t_ret_layer)
        # Direct-vs-boosted routing is already decided from the physical layer
        # and forward temperatures.  For a positive lift, evaluate the same
        # central-HP approximation at the actual temperatures instead of using
        # its generic 10 K feasibility gate: turning a low lift into COP=0 and
        # subsequently clipping it would otherwise model an almost-resistive
        # COP of 1.001.  Non-positive lifts remain zero here and are served by
        # the direct discharge route.
        return self._central_heating_cop(
            sink_outlet=self.forward_temperature,
            sink_inlet=sink_inlet,
            source_inlet=self._hp_inlet_temperature,
            source_outlet=self._deposit_layer_temperature,
            min_delta_t_lift=0.0,
        )

    @cached_property
    def booster_elec_efficiency(self) -> xr.DataArray:
        """
        Electricity drawn per unit heat delivered by the booster HP (``1/COP``),
        dims ``(layer, name, time)`` -- the bus1 efficiency on the reversed-flow
        booster link (bus0 = UCH heat).
        """
        return 1.0 / self.booster_cop.clip(min=1.0 + 1e-3)

    @cached_property
    def booster_volume_efficiency(self) -> xr.DataArray:
        """
        Volume drawn from the hp-source bus per unit heat delivered by the booster
        HP [m3/MWh], dims ``(layer, name, time)``:
        ``(COP - 1) / (COP * E_hp)`` with ``E_hp = rho*c_p*(T_HP_inlet -
        T_deposit)``. The booster deposits the same volume at the hp-return layer
        (``efficiency3 = -booster_volume_efficiency``), conserving mass.
        """
        cop = self.booster_cop.clip(min=1.0 + 1e-3)
        e_hp = self.rho * self.c_p * self._booster_evaporator_dt
        return ((cop - 1.0) / (cop * e_hp).where(e_hp > 0)).fillna(0.0)

    @cached_property
    def booster_volume_fraction(self) -> xr.DataArray:
        """
        Share of each discharged m3 that the booster evaporator cools [-], dims
        ``(layer, name, time)``; used with ``booster_min_lift``.

        A layer above the return layer preheats the network water to its own
        temperature in the direct heat exchanger, so with equal mass flows the
        booster only lifts it from ``T_layer`` to ``T_fwd``: condenser heat
        ``q_c = rho*c_p*max(T_fwd - T_layer, 0)`` per discharged m3. The
        evaporator takes ``q_c (COP - 1) / COP`` of it and one m3 routed through
        it releases ``E_hp = rho*c_p*(T_HP_inlet - T_deposit)``, so

            phi = q_c (COP - 1) / (COP E_hp) = q_c * booster_volume_efficiency

        and ``1 - phi`` returns uncooled to the return layer. Layers at or below
        the return layer have no direct heat and keep ``layer_needs_boosting``
        (all their volume through the booster), as does a layer whose booster
        has no evaporator, whose boosted discharge therefore stays blocked.
        ``add_ptes`` books the lift with the discharger efficiency of the
        direct heat.

        ``phi > 1`` means the deposit layer sits too close below the return
        layer to carry the evaporator heat of the lift. On the nodes of
        ``countries`` (all nodes if none match), whose temperatures the layer
        set is designed for, this raises. Elsewhere such steps keep the
        full-flow rule ``phi = 1`` with a warning; the studies fix those foreign
        pits to the no-storage reference.

        Raises
        ------
        ValueError
            Where ``phi > 1`` on a node of ``countries``.
        """
        # The resistive boost is the same lift heat, already 0 at/below return.
        lift_heat = self.resistive_boost_per_m3
        volume = self.booster_volume_efficiency
        phi = xr.where(
            (self.discharger_heat_efficiency > 0) & (volume > 0),
            lift_heat * volume,
            self.layer_needs_boosting,
        )
        over = (phi > 1.0).sum(self._time_dim).transpose("layer", "name")
        guarded = _country_nodes(over, self.countries).to_series()[lambda s: s > 0]
        if not guarded.empty:
            raise ValueError(
                "booster_min_lift: the booster evaporator needs more than the "
                f"discharged volume (phi > 1, max {float(phi.max()):.3f}); the "
                "deposit layer sits too close below the return layer. Steps per "
                f"layer and node: {self._layer_node_steps(guarded)}"
            )
        lenient = over.to_series()[lambda s: s > 0]
        if not lenient.empty:
            logger.warning(
                "booster_min_lift: phi > 1 outside %s; these steps keep the "
                "full-flow rule (phi = 1). Steps per layer and node: %s",
                "/".join(self.countries),
                self._layer_node_steps(lenient),
            )
        return phi.clip(max=1.0)

    def _layer_node_steps(self, counts: pd.Series) -> str:
        """Readable ``(layer, name)`` step counts with the layer temperatures."""
        return ", ".join(
            f"layer {layer} ({self.layer_temperatures[layer]:g} degC) at {node}: "
            f"{count}"
            for (layer, node), count in counts.items()
        )

    @cached_property
    def top_charging_booster_cop(self) -> xr.DataArray:
        """
        Per-layer COP of the booster with its condenser at the top-layer
        temperature, dims ``(layer, name, time)``.

        Same evaporator geometry as :attr:`booster_cop`, but the condenser
        lifts return-level water to ``T_top`` (hottest layer) for the
        top-temperature charging bus instead of heating network water to the
        forward temperature, so discharged volume is lifted back into the top
        layer rather than leaving the store.
        """
        sink_outlet = xr.full_like(
            self.forward_temperature, float(self.layer_temperatures[0])
        )
        return self._central_heating_cop(
            sink_outlet=sink_outlet,
            sink_inlet=self.return_layer_temperature,
            source_inlet=self._hp_inlet_temperature,
            source_outlet=self._deposit_layer_temperature,
            min_delta_t_lift=0.0,
        )

    @cached_property
    def top_charging_booster_elec_efficiency(self) -> xr.DataArray:
        """Electricity per unit top-charging heat delivered by the booster (``1/COP``)."""
        return 1.0 / self.top_charging_booster_cop.clip(min=1.0 + 1e-3)

    @cached_property
    def top_charging_booster_volume_efficiency(self) -> xr.DataArray:
        """
        Volume drawn per unit top-charging heat [m3/MWh], dims
        ``(layer, name, time)``: ``(COP - 1) / (COP * E_hp)`` as for the
        forward-temperature booster. Zero for the top layer itself (no lift)
        and wherever the booster has no deposit layer, which disables the route.
        """
        cop = self.top_charging_booster_cop.clip(min=1.0 + 1e-3)
        e_hp = self.rho * self.c_p * self._booster_evaporator_dt
        lifted = self.layer_temperatures_da < float(self.layer_temperatures[0])
        volume = ((cop - 1.0) / (cop * e_hp).where(e_hp > 0)).fillna(0.0)
        return volume.where(lifted, 0.0)

    @cached_property
    def discharger_heat_efficiency(self) -> xr.DataArray:
        """
        Direct (above-return) heat delivered to DH per m3 discharged [MWh/m3],
        dims ``(layer, name)``.

        ``rho*c_p * clip(T_layer - T_return_layer, 0)``, referenced to the
        DISCRETE return layer (not the actual return temperature) so the discrete
        LP stays net-energy-exact: delivered direct heat + (booster heat - elec)
        equals the bottom-referenced store debit exactly. Layers at/below the
        return layer get 0 (all their enthalpy goes through the booster).
        """
        drop = (self.layer_temperatures_da - self.return_layer_temperature).clip(
            min=0.0
        )
        return self.rho * self.c_p * drop

    @cached_property
    def resistive_boost_per_m3(self) -> xr.DataArray:
        """
        Resistive boost heat required per m3 discharged [MWh/m3], dims
        ``(layer, time, name)``.

        With constant mass streams, boosting the forward stream from T_layer to
        T_forward requires ``p_rh / p_dis = (T_fwd - T_l) / (T_l - T_ret)``.
        Multiplying by the per-m3 direct heat ``E_l = rho*c_p*(T_l - T_ret)``
        gives the per-m3 boost directly:

            boost = rho*c_p * clip(T_fwd - T_layer, 0)

        Masked to 0 for layers at/below the return layer (E_l = 0): without an
        evaporator there is no way to extract sub-return heat, so those layers
        cannot be discharged resistively at all.
        """
        boost = (
            self.rho
            * self.c_p
            * (self.forward_temperature - self.layer_temperatures_da).clip(min=0.0)
        )
        return boost.where(self.discharger_heat_efficiency > 0, 0.0)

    @cached_property
    def charger_efficiency_by_source(self) -> xr.DataArray:
        """
        Volume gained per unit DH heat for the volume-trade charger [m3/MWh].

        Raising 1 m3 from a colder source layer to a hotter destination layer
        draws rho*c_p*(T_dest - T_source) of DH heat, i.e.
        ``m3_to_mwh[dest] - m3_to_mwh[source]``. The efficiency is its inverse,
        defined only where T_source < T_dest (0 otherwise). Dims
        ``(layer_dest, layer_source)`` -- layer-only, node-independent.
        """
        dest = self.m3_to_mwh.rename({"layer": "layer_dest"})
        source = self.m3_to_mwh.rename({"layer": "layer_source"})
        delta = dest - source
        return (1.0 / delta.where(delta > 0)).fillna(0.0)

    @cached_property
    def charger_validity(self) -> xr.DataArray:
        """
        Boolean mask of which volume-trade chargers to wire, dims
        ``(name, layer_dest, layer_source)``.

        A (destination, source) pair is valid at a node iff the destination is
        the hottest temperature-feasible layer in at least one snapshot (the
        charging-availability mask) and the source layer is colder than the
        destination. Per-snapshot gating is handled separately by
        ``charging_availability``.
        """
        dest_available = self.charging_availability.any(dim=self._time_dim).rename(
            {"layer": "layer_dest"}
        )
        t_dest = self.layer_temperatures_da.rename({"layer": "layer_dest"})
        t_source = self.layer_temperatures_da.rename({"layer": "layer_source"})
        return dest_available & (t_source < t_dest)

    @cached_property
    def standing_losses(self) -> np.ndarray:
        """Per-layer standing-loss design value [-]."""
        return np.full(self.num_layers, self.design_standing_losses)

    # ------------------------------------------------------------------
    # Simple energy-only model (num_layers < LAYERED_MODEL_MIN_LAYERS)
    #
    # One MWh store at the top temperature. On discharge, q_dis is split between
    # heat delivered directly to DH and heat routed to the booster HP evaporator;
    # the HP runs only when the forward temperature exceeds the top temperature.
    # No volume, no per-layer bookkeeping.
    # ------------------------------------------------------------------

    @cached_property
    def simple_needs_boosting(self) -> xr.DataArray:
        """
        Binary indicator that forward T exceeds the store top T.

        Always 0 when ``discharge_boosting`` is disabled: that store is
        deliberately temperature-blind on discharge and delivers its top
        temperature into the network whatever the network asks for. This is the
        only switch that suppresses the boost path.

        ``temperature_dependent_capacity`` does NOT suppress it -- it scales
        capacity only. ``bottom_temperature='return'`` likewise limits capacity
        to the above-return band without disabling boosting. The heat-pump
        variant still cools its source by ``booster_source_dt`` in boost hours;
        the resistive variant has no evaporator. With
        ``top_temperature='forward'``, boosting persists above the configured
        design-top clip.

        Returns dimensions ``(time, name)``.
        """
        if not self.discharge_boosting:
            return xr.zeros_like(self.forward_temperature, dtype=int)
        return xr.where(self.forward_temperature > self.top_temperature, 1, 0)

    @cached_property
    def simple_discharger_direct_efficiency(self) -> xr.DataArray:
        """
        Fraction of the store debit delivered directly to DH on discharge, dims
        ``(time, name)``.

        When not boosting (T_fwd <= T_top) all the heat is delivered directly
        (= 1). When boosting, the volume is split between direct delivery as it
        cools T_top -> T_ret and the booster evaporator as it cools further by
        ``booster_source_dt``:
            direct = (T_top - T_ret) / (T_top - T_ret + dT)
        so that direct + hp = 1 and the store debit is conserved.

        With ``booster_min_lift`` the split follows the lift instead. The
        booster lifts the direct heat from T_top to T_fwd, i.e. by
        ``alpha`` = :attr:`simple_resistive_boost_per_discharge` per unit of
        direct heat, and its evaporator draws ``(COP - 1) / COP`` of the lift
        heat from the store:
            phi = 1 / (1 + alpha (COP - 1) / COP)
        with the COP of :attr:`simple_hp_input_efficiency`. The booster then
        delivers ``alpha * phi`` per unit store debit, its condenser share of
        the delivery is (T_fwd - T_top) / (T_fwd - T_ret), phi -> 1 as T_fwd
        -> T_top, and direct + hp = 1 still holds.
        """
        if self.booster_min_lift:
            evaporator = (
                self.simple_resistive_boost_per_discharge
                * self.simple_hp_input_efficiency
            )
            return 1.0 / (1.0 + evaporator)
        direct_drop = self.top_temperature - self.return_temperature
        total = direct_drop + self.booster_source_dt
        boosting_direct = (direct_drop / total.where(total > 0)).fillna(1.0)
        return xr.where(self.simple_needs_boosting == 1, boosting_direct, 1.0)

    @cached_property
    def simple_discharger_hp_efficiency(self) -> xr.DataArray:
        """Fraction of the store debit routed to the booster HP. Dims ``(time, name)``."""
        return 1.0 - self.simple_discharger_direct_efficiency

    @cached_property
    def simple_hp_cop(self) -> xr.DataArray:
        """
        COP of the simple-model booster HP, dims ``(time, name)``. Lifts the DH
        water from the store top temperature to the forward temperature, with the
        evaporator drawing from the mean of the return and bottom temperatures and
        cooling by ``booster_source_dt``.
        """
        source_inlet = (self.return_temperature + self.bottom_temperature) / 2.0
        return self._central_heating_cop(
            sink_outlet=self.forward_temperature,
            sink_inlet=self.top_temperature,
            source_inlet=source_inlet,
            source_outlet=source_inlet - self.booster_source_dt,
        )

    @cached_property
    def simple_hp_elec_efficiency(self) -> xr.DataArray:
        """Electricity drawn per unit heat delivered by the simple HP (``1/COP``)."""
        return 1.0 / self.simple_hp_cop.clip(min=1.0 + 1e-3)

    @cached_property
    def simple_hp_input_efficiency(self) -> xr.DataArray:
        """
        Store heat drawn from the hp-input bus per unit heat delivered by the
        simple HP, dims ``(time, name)``: ``(COP - 1) / COP``.
        """
        cop = self.simple_hp_cop.clip(min=1.0 + 1e-3)
        return (cop - 1.0) / cop

    @cached_property
    def simple_resistive_boost_per_discharge(self) -> xr.DataArray:
        """
        Resistive boost heat required per unit store discharge [-], dims
        ``(time, name)``.

        Single-store analogue of :attr:`resistive_boost_per_m3` with the layer
        temperature equal to the store top temperature:

            b = clip(T_fwd - T_top, 0) / (T_top - T_ret)

        0 where the store cannot deliver above-return heat (T_top <= T_ret), and
        0 throughout when ``discharge_boosting`` is disabled.
        """
        drop = self.top_temperature - self.return_temperature
        boost = (self.forward_temperature - self.top_temperature).clip(min=0.0)
        per_discharge = (boost / drop.where(drop > 0)).fillna(0.0)
        return per_discharge.where(self.simple_needs_boosting == 1, 0.0)

    def to_dataset(self) -> xr.Dataset:
        """Export the pre-computed PTES parameters as a single xr.Dataset."""
        layer_coord = np.arange(self.num_layers)

        ds = xr.Dataset(
            {
                "layer_temperatures": xr.DataArray(
                    self.layer_temperatures,
                    dims=["layer"],
                    coords={"layer": layer_coord},
                ),
                "return_temperature_layer": self.return_temp_layer,
                "m3_to_mwh": self.m3_to_mwh,
                "nominal_m3_to_mwh": self.nominal_m3_to_mwh,
                "e_max_pu": self.e_max_pu,
            },
            attrs={
                "num_layers": self.num_layers,
                "is_layered": int(self.is_layered),
                "discharge_boosting": int(self.discharge_boosting),
                "booster_source_dt": self.booster_source_dt,
                # the configured spec ('forward'/'return' or the numeric value)
                "top_temperature": self._top_temperature_spec,
                "bottom_temperature": self._bottom_temperature_spec,
                "storage_height": 15,  # m, assumed for interlayer coefficient calculation
                "design_top_temperature": self.design_top_temperature,
                "design_bottom_temperature": self.design_bottom_temperature,
                "design_standing_losses": self.design_standing_losses,
                "rho": self.rho,
                "c_p": self.c_p,
            },
        )

        if self.is_layered:
            # The booster heat pump deposits the discharged volume at a layer
            # below the return-temperature layer. If the return layer IS the
            # bottom layer, there is nothing colder to deposit into: the
            # booster cannot operate (its volume efficiencies are zero) and
            # discharge requiring a boost becomes infeasible.
            degenerate = self.return_temp_layer == self.num_layers - 1
            if bool(degenerate.any()):
                if self._time_dim in degenerate.dims:
                    degenerate = degenerate.any(dim=self._time_dim)
                affected = list(degenerate["name"].values[degenerate.values])
                logger.warning(
                    "The return-temperature layer is the coldest modelled "
                    f"layer for nodes {affected}: the booster heat pump has "
                    "no deposit layer below the return temperature and cannot "
                    "operate (boosted discharge is disabled there). Add a "
                    "layer below the district heating return temperature to "
                    "sector.district_heating.ptes.layered.layer_temperatures."
                )

            ds["charging_availability"] = self.charging_availability
            ds["layer_needs_boosting"] = self.layer_needs_boosting
            ds["charger_efficiency_by_source"] = self.charger_efficiency_by_source
            ds["charger_validity"] = self.charger_validity
            ds["discharger_heat_efficiency"] = self.discharger_heat_efficiency
            ds["preheater_return_layer"] = self.preheater_return_layer
            ds["hp_return_layer"] = self.hp_return_layer
            ds["booster_elec_efficiency"] = self.booster_elec_efficiency
            ds["booster_volume_efficiency"] = self.booster_volume_efficiency
            if self.booster_min_lift:
                ds["booster_volume_fraction"] = self.booster_volume_fraction
            ds["top_charging_booster_elec_efficiency"] = (
                self.top_charging_booster_elec_efficiency
            )
            ds["top_charging_booster_volume_efficiency"] = (
                self.top_charging_booster_volume_efficiency
            )
            ds["resistive_boost_per_m3"] = self.resistive_boost_per_m3
            ds["standing_losses"] = xr.DataArray(
                self.standing_losses,
                dims=["layer"],
                coords={"layer": layer_coord},
            )
        else:
            ds["simple_needs_boosting"] = self.simple_needs_boosting
            ds["simple_discharger_direct_efficiency"] = (
                self.simple_discharger_direct_efficiency
            )
            ds["simple_discharger_hp_efficiency"] = self.simple_discharger_hp_efficiency
            ds["simple_hp_elec_efficiency"] = self.simple_hp_elec_efficiency
            ds["simple_hp_input_efficiency"] = self.simple_hp_input_efficiency
            ds["simple_resistive_boost_per_discharge"] = (
                self.simple_resistive_boost_per_discharge
            )

        if self.top_temperature_charging:
            ds["top_charging_network_share"] = self.top_charging_network_share

        return ds
